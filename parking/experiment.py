"""Imitation, residual learning and paired closed-loop evaluation."""
import argparse
import csv
import json
import math
from pathlib import Path
import numpy as np
from .core import Parking, validate_action
from .residual import LEGACY, PARKING, residual_command
from .artifacts import provenance, sha256, write_json
from .policies import RidgePolicy,RemotePi,load_residual
from .visual_data import CAMERAS

def make_backend(args):
    if args.backend=="bike": return Parking()
    from .carla_backend import CarlaParking
    backend = CarlaParking(args.host, args.carla_port)
    backend.prevent_collisions = not args.no_collision_guard
    backend.precise_stop = bool(args.guided)
    backend.challenge = args.challenge
    return backend

def nominal(args):
    if args.policy=="expert": return lambda env:env.expert()
    if args.policy=="pi05":
        if args.backend!="carla": raise ValueError("pi05 requires camera images from CARLA")
        remote = RemotePi(args.pi_host or args.host, args.pi_port)
        if getattr(args, "guided", None):
            from .guided import GuidedPolicy
            try:
                return GuidedPolicy(remote, args.guided, args.replan_every)
            except Exception:
                remote.close()
                raise
        return remote
    return RidgePolicy.load((args.model_dir or args.out)/"imitation.npz")

def make_rl(core,policy,seed_start=0,seed_count=100000,residual_penalty=0.0,
            residual_profile=LEGACY):
    import gymnasium as gym
    from gymnasium import spaces
    class ResidualEnv(gym.Env):
        observation_space=spaces.Box(-np.inf,np.inf,(9,),dtype=np.float32)
        action_space=spaces.Box(-1.,1.,(2,),dtype=np.float32)
        def observe(self):
            self.base=validate_action(policy(core))
            return np.concatenate((core.obs(),self.base)).astype(np.float32)
        def reset(self,*,seed=None,options=None):
            super().reset(seed=seed)
            core.reset(int(self.np_random.integers(seed_start,seed_start+seed_count)))
            self.prev_dist=float(np.linalg.norm(core.state.q[:2]-core.path[0,:2]))
            self.prev_act=np.zeros(2)
            return self.observe(),{}
        def step(self,action):
            pose = core.state.q if residual_profile == PARKING else None
            cmd = residual_command(self.base, action, pose, residual_profile)
            _,s=core.step(cmd)
            applied = getattr(core, "applied_command", cmd)
            reward=2*(self.prev_dist-s["distance_m"])-.025-.04*sum(abs(applied-self.prev_act))
            reward-=residual_penalty*float(np.square(cmd-self.base).sum())
            reward-=.5*float(s.get("safety_brake", False))
            reward-=.1*float(s.get("safety_slowdown", False))
            reward+=20*s["success"]-24*s["collision"]-4*s["timeout"]
            self.prev_act=applied
            self.prev_dist=s["distance_m"]
            done=s["terminal"] or s["timeout"]
            obs=np.concatenate((core.obs(),np.zeros(2))).astype(np.float32) if done else self.observe()
            # A time-limit transition is bootstrapped by SAC and needs a valid nominal.
            if s["timeout"]: obs=self.observe()
            return obs,float(reward),s["terminal"],s["timeout"],s
    return ResidualEnv()

def demos(args,core):
    x,y=[],[]
    raw=args.out/"episodes"
    if args.save_images:
        raw.mkdir(exist_ok=True)
        if any(raw.glob("episode_*.npz")):
            raise FileExistsError("choose a fresh --out for camera demonstrations")
    accepted=0
    outcomes=[]
    for seed in range(args.seed,args.seed+args.episodes):
        core.reset(seed)
        states,commands=[],[]
        cameras = {name: [] for name in CAMERAS}
        interventions = 0
        frames,timestamps=[],[]
        while True:
            states.append(core.obs())
            cmd=core.expert()
            commands.append(cmd)
            if args.save_images:
                for name, image in zip(CAMERAS, core.images(), strict=True):
                    cameras[name].append(image)
                frames.append(core.frame); timestamps.append(core.timestamp)
            _,result=core.step(cmd)
            commands[-1] = getattr(core, "applied_command", cmd)
            interventions += int(result.get("safety_brake", False))
            if result["terminal"] or result["timeout"]: break
        outcomes.append({"seed":seed, **result, "safety_brakes": interventions})
        if result["success"]:
            x.extend(states); y.extend(commands); accepted+=1
            if args.save_images:
                np.savez_compressed(raw/f"episode_{seed}.npz",state=states,actions=commands,
                                    frame=frames,timestamp=timestamps, **cameras)
        print(f"Demonstration {seed}: success={result['success']}, collision={result['collision']}", flush=True)
    write_json(args.out/"collection.json", {"metadata":provenance(args), "episodes":outcomes,
               "accepted":accepted, "attempted":args.episodes})
    if not x: raise RuntimeError("no successful demonstrations; inspect scenario geometry")
    if args.save_images:
        print(f"Accepted {accepted}/{args.episodes} camera demonstrations ({len(x)} frames); no model trained")
        return
    model=RidgePolicy.fit(np.asarray(x),np.asarray(y))
    if args.backend=="bike":
        # Query the geometric teacher on learner-visited states, including recovery states.
        for iteration in range(3):
            for j in range(min(args.episodes,20)):
                core.reset(args.seed+j)
                for step in range(230):
                    teacher=core.expert()
                    learner=model(core)
                    x.append(core.obs()); y.append(teacher)
                    mixture=.15*teacher+.85*learner if iteration==0 else learner
                    _,s=core.step(mixture)
                    if s["terminal"] or s["timeout"]: break
            model=RidgePolicy.fit(np.asarray(x),np.asarray(y))
    model.save(args.out/"imitation.npz")
    print(f"Accepted {accepted}/{args.episodes} demonstrations, {len(x)} labelled states including recovery data")

def evaluate(args,core,base):
    agent = None
    profile = LEGACY
    model_dir = getattr(args, "model_dir", None) or args.out
    if args.compare_rl:
        metadata_path = model_dir / "training_metadata.json"
        if metadata_path.is_file():
            training_metadata = json.loads(metadata_path.read_text(encoding="utf8"))
            profile = training_metadata.get("residual_profile", LEGACY)
        agent = load_residual(model_dir / "residual")
    rows=[]
    trace_rows=[]
    policies = ["nominal", "residual"] if agent else ["nominal"]
    if getattr(args, "guided", None):
        policies = ["guided_sac"]
    for name in policies:
        for seed in range(args.seed,args.seed+args.episodes):
            core.reset(seed)
            example = None
            initial_calls = getattr(base, "calls", 0)
            precision_steps = 0
            if getattr(args, "illustrate", False):
                from .example import Rollout
                example = Rollout(core)
            interventions = 0
            slowdowns = 0
            while True:
                b=validate_action(base(core))
                action=b
                if name=="residual":
                    state=np.concatenate((core.obs(),b)).astype(np.float32)
                    res,_=agent.predict(state,deterministic=True)
                    action = residual_command(b, res, core.state.q, profile)
                prior=core.state.q.copy()
                _,s=core.step(action)
                precision_steps += int(getattr(core, "finishing", False))
                if example is not None:
                    example.record(core)
                interventions += int(s.get("safety_brake", False))
                slowdowns += int(s.get("safety_slowdown", False))
                applied = getattr(core, "applied_command", action)
                trace_rows.append(dict(policy=name,seed=seed,step=s["steps"],
                    x_before=prior[0],y_before=prior[1],yaw_before=prior[2],
                    x_after=core.state.q[0],y_after=core.state.q[1],yaw_after=core.state.q[2],
                    nominal_steer=b[0],nominal_speed=b[1],requested_steer=action[0], requested_speed=action[1],
                    applied_steer=applied[0], applied_speed=applied[1],
                    measured_mps=core.state.speed,contact=s["collision"],
                    safety_brake=s.get("safety_brake", False), parking_stop=s.get("parking_stop", False),
                    safety_slowdown=s.get("safety_slowdown", False),
                    precision_stop=getattr(core, "finishing", False),
                    inside_bay=s.get("inside_bay", False), settled_steps=s.get("settled_steps", 0)))
                if s["terminal"] or s["timeout"]: break
            print(f"Evaluation {name} {seed}: success={s['success']}, collision={s['collision']}", flush=True)
            rows.append({"policy":name,"seed":seed,**s,"safety_brakes":interventions,"safety_slowdowns":slowdowns})
            if getattr(args, "guided", None):
                rows[-1].update(profile=core.profile, side=core.side, precision_steps=precision_steps,
                                visual_calls=base.calls - initial_calls)
                print(f"  {core.profile} error={s['center_error_m']:.3f} m, heading={s['heading_deg']:.2f} deg, "
                      f"steps={s['steps']}, visual calls={base.calls-initial_calls}", flush=True)
            if example is not None:
                example.render(args.out, rows[-1])
    with (args.out/"evaluation.csv").open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    for filename, traces in (
        ("episode_traces.csv", trace_rows),
        ("first_episode_trace.csv", [row for row in trace_rows if row["seed"] == args.seed]),
    ):
        with (args.out / filename).open("w", newline="", encoding="utf8") as f:
            writer = csv.DictWriter(f, fieldnames=trace_rows[0].keys())
            writer.writeheader()
            writer.writerows(traces)
    report={}
    for name in dict.fromkeys(r["policy"] for r in rows):
        group=[r for r in rows if r["policy"]==name]
        report[name]={k:float(np.mean([r[k] for r in group])) for k in
            ("success","collision","timeout","center_error_m","heading_deg","steps","safety_brakes","safety_slowdowns")}
        if name == "guided_sac":
            report[name]["visual_calls"] = float(np.mean([r["visual_calls"] for r in group]))
            report[name]["parking_stop"] = float(np.mean([r["parking_stop"] for r in group]))
    (args.out/"evaluation.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    metadata=provenance(args)
    metadata["policy_server"]=getattr(base,"metadata",None)
    metadata["residual_profile"] = profile if agent is not None else None
    metadata["models"]={}
    for filename in ("imitation.npz","residual.zip"):
        path=model_dir/filename
        if path.is_file(): metadata["models"][filename]=sha256(path)
    write_json(args.out/"evaluation_metadata.json",metadata)
    print(json.dumps(report,indent=2))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["demos","train-rl","evaluate"])
    p.add_argument("--backend",choices=["bike","carla"],default="bike")
    p.add_argument("--policy",choices=["ridge","expert","pi05"],default="ridge")
    p.add_argument("--out",type=Path,default=Path("runs/parking"))
    p.add_argument("--model-dir",type=Path,help="directory containing imitation.npz and/or residual.zip")
    p.add_argument("--seed",type=int,help="default: 0 for collection/training, 2000000 for evaluation")
    p.add_argument("--episodes",type=int,default=40)
    p.add_argument("--steps",type=int,default=30000)
    p.add_argument("--compare-rl",action="store_true")
    p.add_argument("--illustrate", action="store_true", help="Render one CARLA evaluation with four camera views")
    p.add_argument("--guided", type=Path, help="Evaluate the learned SAC actor with the visual policy")
    p.add_argument("--challenge", action="store_true", help="Vary the starting pose, neighbors and weather")
    p.add_argument("--replan-every", type=int, choices=range(1, 11), default=4,
                   help="Ticks per visual prediction during guided evaluation")
    p.add_argument("--no-collision-guard", action="store_true",
                   help="Disable predictive braking in CARLA for an ablation")
    p.add_argument("--residual-profile", choices=[LEGACY, PARKING],
                   help="Action limits for new SAC training; default depends on backend")
    p.add_argument("--residual-penalty",type=float,default=0.0,
                   help="Reward penalty coefficient for the squared residual request before safety filtering")
    p.add_argument("--save-rl-every",type=int,default=0,
                   help="Save an intermediate SAC checkpoint at this step interval")
    p.add_argument("--save-images",action="store_true")
    p.add_argument("--host",default="127.0.0.1")
    p.add_argument("--pi-host",help="policy server host, defaults to --host")
    p.add_argument("--carla-port",type=int,default=2000)
    p.add_argument("--pi-port",type=int,default=8000)
    args=p.parse_args()
    if args.seed is None: args.seed=2000000 if args.stage=="evaluate" else 0
    if args.seed<0: p.error("--seed must be nonnegative")
    if args.save_images and args.backend!="carla": p.error("record cameras with --backend carla")
    if args.save_images and args.stage!="demos": p.error("--save-images is only used by demos")
    if args.compare_rl and args.stage != "evaluate":
        p.error("residual evaluation flags require evaluate")
    if args.illustrate and (args.stage != "evaluate" or args.backend != "carla" or args.episodes != 1 or args.compare_rl):
        p.error("--illustrate requires one CARLA evaluation episode and one policy")
    if args.policy=="pi05" and args.backend!="carla": p.error("pi05 requires --backend carla")
    if args.guided and (args.stage != "evaluate" or args.policy != "pi05" or args.compare_rl):
        p.error("--guided requires a stand-alone pi05 evaluation")
    if args.challenge and (args.stage != "evaluate" or args.backend != "carla"):
        p.error("--challenge requires evaluation in CARLA")
    if args.guided and args.no_collision_guard:
        p.error("Guided parking requires the predictive collision guard")
    if args.episodes<1 or args.steps<1: p.error("positive steps and episodes required")
    if not math.isfinite(args.residual_penalty) or args.residual_penalty<0:
        p.error("--residual-penalty must be finite and nonnegative")
    if args.residual_profile and args.stage != "train-rl":
        p.error("--residual-profile applies to train-rl; evaluation reads the training metadata")
    if args.save_rl_every<0: p.error("--save-rl-every must be nonnegative")
    args.out.mkdir(parents=True,exist_ok=True)
    if args.stage=="train-rl" and (args.out/"residual.zip").exists():
        p.error("residual.zip already exists; choose a fresh --out")
    # Check files / policy connectivity before replacing a CARLA server's map.
    base=None if args.stage=="demos" else nominal(args)
    if args.compare_rl and not ((args.model_dir or args.out)/"residual.zip").is_file():
        p.error("residual.zip missing from --model-dir (or --out)")
    core=None
    try:
        core=make_backend(args)
        if args.stage=="demos": return demos(args,core)
        if args.stage=="evaluate": return evaluate(args,core,base)
        import torch
        from stable_baselines3 import SAC
        from stable_baselines3.common.callbacks import CheckpointCallback
        from stable_baselines3.common.monitor import Monitor
        from stable_baselines3.common.logger import configure as configure_logger
        torch.set_num_threads(1)
        profile = args.residual_profile or (PARKING if args.backend == "carla" else LEGACY)
        metadata=provenance(args)
        metadata["residual_profile"] = profile
        metadata["policy_server"]=getattr(base,"metadata",None)
        metadata["scenario_seed_range"]=[0,99999]
        source=(args.model_dir or args.out)/"imitation.npz"
        if args.policy=="ridge": metadata["imitation_sha256"]=sha256(source)
        write_json(args.out/"training_metadata.json",metadata)
        env=Monitor(make_rl(core,base,residual_penalty=args.residual_penalty,residual_profile=profile),str(args.out/"monitor.csv"))
        model=SAC("MlpPolicy",env,device="cpu",seed=args.seed,learning_rate=3e-4,
                  buffer_size=100000,learning_starts=256,batch_size=128,gamma=.98,tau=.005,
                  policy_kwargs={"net_arch":[64,64]},verbose=1)
        model.set_logger(configure_logger(str(args.out),["stdout","csv"]))
        callback=(CheckpointCallback(args.save_rl_every, str(args.out/"checkpoints"), name_prefix="residual")
                  if args.save_rl_every else None)
        model.learn(total_timesteps=args.steps, callback=callback, log_interval=1)
        model.save(args.out/"residual")
    finally:
        if hasattr(core,"close"): core.close()
        if hasattr(base,"close"): base.close()

if __name__=="__main__": main()
