"""Imitation, residual learning and paired closed-loop evaluation."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from .core import Parking
from .policies import RidgePolicy,RemotePi

def make_backend(args):
    if args.backend=="bike": return Parking()
    from .carla_backend import CarlaParking
    return CarlaParking(args.host,args.carla_port)

def nominal(args):
    if args.policy=="expert": return lambda env:env.expert()
    if args.policy=="pi05":
        if args.backend!="carla": raise ValueError("pi05 requires camera images from CARLA")
        return RemotePi(args.host,args.pi_port)
    return RidgePolicy.load(args.out/"imitation.npz")

def make_rl(core,policy):
    import gymnasium as gym
    from gymnasium import spaces
    class ResidualEnv(gym.Env):
        observation_space=spaces.Box(-np.inf,np.inf,(9,),dtype=np.float32)
        action_space=spaces.Box(-1.,1.,(2,),dtype=np.float32)
        def observe(self):
            self.base=policy(core)
            return np.concatenate((core.obs(),self.base)).astype(np.float32)
        def reset(self,*,seed=None,options=None):
            super().reset(seed=seed)
            core.reset(int(self.np_random.integers(0,1000000)))
            self.prev_dist=float(np.linalg.norm(core.state.q[:2]-core.path[0,:2]))
            self.prev_act=np.zeros(2)
            return self.observe(),{}
        def step(self,action):
            cmd=np.clip(self.base+np.asarray(action)*[.22,.20],-1,1)
            _,s=core.step(cmd)
            reward=2*(self.prev_dist-s["distance_m"])-.025-.04*sum(abs(cmd-self.prev_act))
            reward+=20*s["success"]-24*s["collision"]-4*s["timeout"]
            self.prev_act=cmd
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
    for seed in range(args.seed,args.seed+args.episodes):
        core.reset(seed)
        states,commands,front,rear=[],[],[],[]
        frames,timestamps=[],[]
        while True:
            states.append(core.obs())
            cmd=core.expert()
            commands.append(cmd)
            if args.save_images:
                a,b=core.images()
                front.append(a); rear.append(b)
                frames.append(core.frame); timestamps.append(core.timestamp)
            _,result=core.step(cmd)
            if result["terminal"] or result["timeout"]: break
        if result["success"]:
            x.extend(states); y.extend(commands); accepted+=1
            if args.save_images:
                np.savez_compressed(raw/f"episode_{seed}.npz",state=states,actions=commands,front=front,rear=rear,
                                    frame=frames,timestamp=timestamps)
    if not x: raise RuntimeError("no successful demonstrations; inspect scenario geometry")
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
    agent=None
    if args.compare_rl:
        from stable_baselines3 import SAC
        agent=SAC.load(args.out/"residual")
    rows=[]
    trace_rows=[]
    for name in (["nominal","residual"] if agent else ["nominal"]):
        for seed in range(args.seed,args.seed+args.episodes):
            core.reset(seed)
            while True:
                b=base(core)
                action=b
                if name=="residual":
                    state=np.concatenate((core.obs(),b)).astype(np.float32)
                    res,_=agent.predict(state,deterministic=True)
                    action=np.clip(b+res*[.22,.20],-1,1)
                prior=core.state.q.copy()
                _,s=core.step(action)
                if seed==args.seed:
                    trace_rows.append(dict(policy=name,seed=seed,step=s["steps"],
                        x_before=prior[0],y_before=prior[1],yaw_before=prior[2],
                        x_after=core.state.q[0],y_after=core.state.q[1],yaw_after=core.state.q[2],
                        nominal_steer=b[0],nominal_speed=b[1],applied_steer=action[0],
                        applied_speed=action[1],measured_mps=core.state.speed,contact=s["collision"]))
                if s["terminal"] or s["timeout"]: break
            rows.append({"policy":name,"seed":seed,**s})
    with (args.out/"evaluation.csv").open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    with (args.out/"first_episode_trace.csv").open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=trace_rows[0].keys());w.writeheader();w.writerows(trace_rows)
    report={}
    for name in dict.fromkeys(r["policy"] for r in rows):
        group=[r for r in rows if r["policy"]==name]
        report[name]={k:float(np.mean([r[k] for r in group])) for k in
            ("success","collision","timeout","center_error_m","heading_deg","steps")}
    (args.out/"evaluation.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    print(json.dumps(report,indent=2))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["demos","train-rl","evaluate"])
    p.add_argument("--backend",choices=["bike","carla"],default="bike")
    p.add_argument("--policy",choices=["ridge","expert","pi05"],default="ridge")
    p.add_argument("--out",type=Path,default=Path("runs/parking"))
    p.add_argument("--seed",type=int,default=0)
    p.add_argument("--episodes",type=int,default=40)
    p.add_argument("--steps",type=int,default=30000)
    p.add_argument("--compare-rl",action="store_true")
    p.add_argument("--save-images",action="store_true")
    p.add_argument("--host",default="127.0.0.1")
    p.add_argument("--carla-port",type=int,default=2000)
    p.add_argument("--pi-port",type=int,default=8000)
    args=p.parse_args()
    if args.save_images and args.backend!="carla": p.error("record cameras with --backend carla")
    if args.episodes<1 or args.steps<1: p.error("positive steps and episodes required")
    args.out.mkdir(parents=True,exist_ok=True)
    core=make_backend(args)
    try:
        if args.stage=="demos": return demos(args,core)
        base=nominal(args)
        if args.stage=="evaluate": return evaluate(args,core,base)
        import torch
        from stable_baselines3 import SAC
        torch.set_num_threads(1)
        model=SAC("MlpPolicy",make_rl(core,base),device="cpu",seed=args.seed,learning_rate=3e-4,
                  buffer_size=100000,learning_starts=256,batch_size=128,gamma=.98,tau=.005,
                  policy_kwargs={"net_arch":[64,64]},verbose=0)
        model.learn(total_timesteps=args.steps)
        model.save(args.out/"residual")
    finally:
        if hasattr(core,"close"): core.close()

if __name__=="__main__": main()
