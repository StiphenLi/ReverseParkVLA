"""LeRobot conversion, JAX LoRA training and inference server for a pinned openpi checkout."""
import argparse
from dataclasses import replace
import inspect
from pathlib import Path
import runpy
import subprocess
import textwrap
import numpy as np

REV="215abfb217dbac7d5f1273282331b9b1866c0479"
DATASET="local/central_parking"
NAME="pi05_central_parking"
TASK="Reverse into the marked central bay and stop."

def convert(folder):
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset,HF_LEROBOT_HOME
    files=sorted(folder.glob("episode_*.npz"))
    if not files: raise ValueError("no camera episodes; collect successful CARLA demonstrations first")
    if (Path(HF_LEROBOT_HOME)/DATASET).exists(): raise FileExistsError("choose a fresh HF_LEROBOT_HOME")
    features={k:{"dtype":"image","shape":(224,224,3),"names":["height","width","channel"]}
              for k in ["image","wrist_image"]}
    features.update({"state":{"dtype":"float32","shape":(7,),"names":["state"]},
                     "actions":{"dtype":"float32","shape":(2,),"names":["actions"]}})
    dataset=LeRobotDataset.create(repo_id=DATASET,robot_type="sim_car",fps=10,features=features,
                                  image_writer_threads=4,image_writer_processes=0)
    for path in files:
        with np.load(path) as ep:
            assert len(ep["state"])==len(ep["front"])==len(ep["rear"])==len(ep["actions"])
            for x,u,a,b in zip(ep["state"],ep["actions"],ep["front"],ep["rear"]):
                dataset.add_frame({"state":x.astype(np.float32),"actions":u.astype(np.float32),
                                   "image":a,"wrist_image":b,"task":TASK})
            dataset.save_episode()

def configure(args):
    import flax.nnx as nnx
    from openpi.shared import nnx_utils
    from openpi.training import config as cfg
    from openpi.training import optimizer
    from openpi.models.pi0_config import Pi0Config
    base=cfg.get_config("pi05_libero")
    model=Pi0Config(pi05=True,action_horizon=10,discrete_state_input=True,
                    action_expert_variant="gemma_300m_lora")
    cfg_data=replace(base.data,repo_id=DATASET,extra_delta_transform=False)
    config=replace(base,name=NAME,model=model,data=cfg_data,batch_size=args.batch,
                   exp_name=args.experiment,num_train_steps=args.steps,ema_decay=None,
                   freeze_filter=nnx.Not(nnx_utils.PathRegex(".*lora.*")),
                   lr_schedule=optimizer.CosineDecaySchedule(warmup_steps=min(100,max(1,args.steps//10)),
                       peak_lr=1e-4,decay_steps=max(2,args.steps),decay_lr=1e-5),
                   wandb_enabled=False,save_interval=max(1,min(500,args.steps//2)),num_workers=2,
                   assets_base_dir=str(args.work/"assets"),checkpoint_base_dir=str(args.work/"checkpoints"),
                   resume=args.resume)
    cfg._CONFIGS_DICT[NAME]=config
    return config

def mask_action_loss():
    # Restrict the upstream flow field regression to the two car controls.
    # Keep the original JAX implementation, decorators and batching semantics.
    from openpi.models import pi0
    source=textwrap.dedent(inspect.getsource(pi0.Pi0.compute_loss))
    original="jnp.square(v_t - u_t)"
    if source.count(original)!=1: raise RuntimeError("openpi loss differs from pinned implementation")
    source=source.replace(original,"jnp.square(v_t[..., :2] - u_t[..., :2])")
    ns=dict(vars(pi0))
    exec(compile(source,"<parking_flow_matching>","exec"),ns)
    pi0.Pi0.compute_loss=ns["compute_loss"]

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage",choices=["convert","stats","train","serve"])
    ap.add_argument("--openpi",type=Path,required=True)
    ap.add_argument("--episodes",type=Path,default=Path("runs/carla/episodes"))
    ap.add_argument("--work",type=Path,default=Path("runs/pi05"))
    ap.add_argument("--experiment",default="parking_lora")
    ap.add_argument("--steps",type=int,default=4000)
    ap.add_argument("--batch",type=int,default=2)
    ap.add_argument("--checkpoint",type=Path)
    ap.add_argument("--resume",action="store_true")
    ap.add_argument("--port",type=int,default=8000)
    args=ap.parse_args()
    rev=subprocess.check_output(["git","-C",str(args.openpi),"rev-parse","HEAD"],text=True).strip()
    if rev!=REV: raise ValueError("expected openpi revision "+REV)
    args.work=args.work.resolve()
    if args.stage=="convert": return convert(args.episodes)
    config=configure(args)
    if args.stage=="stats":
        return runpy.run_path(str(args.openpi/"scripts/compute_norm_stats.py"),run_name="parking_stats")["main"](NAME)
    if args.stage=="train":
        mask_action_loss()
        return runpy.run_path(str(args.openpi/"scripts/train.py"),run_name="parking_train")["main"](config)
    if not args.checkpoint: ap.error("--checkpoint required for serve")
    from openpi.policies.policy_config import create_trained_policy
    from openpi.serving.websocket_policy_server import WebsocketPolicyServer
    policy=create_trained_policy(config,args.checkpoint)
    WebsocketPolicyServer(policy=policy,host="127.0.0.1",port=args.port).serve_forever()

if __name__=="__main__": main()
