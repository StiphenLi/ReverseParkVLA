"""LeRobot conversion, JAX LoRA training and inference server for a pinned openpi checkout."""
import argparse
import json
import importlib
import logging
import os
from dataclasses import replace
from pathlib import Path
import subprocess
import sys
import numpy as np
from parking.core import PROMPT
from parking.visual_data import CAMERAS, CAMERA_LAYOUT, load_episode, policy_observation, policy_views
from parking.artifacts import provenance, sha256, write_json

REV="215abfb217dbac7d5f1273282331b9b1866c0479"
DATASET="local/central_parking_surround"
NAME="pi05_central_parking_surround"
TASK=PROMPT
BUNDLED=Path(__file__).resolve().parent/"vendor"/"openpi"

def import_runtime_script(root, name):
    # A normal import is essential: Torch workers use spawn and must be able to
    # import classes such as compute_norm_stats.RemoveStrings when unpickling.
    scripts=str((Path(root)/"scripts").resolve())
    if scripts not in sys.path: sys.path.insert(0,scripts)
    return importlib.import_module(name)

def convert(folder):
    files=sorted(folder.glob("episode_*.npz"))
    if not files: raise ValueError("no camera episodes; collect successful CARLA demonstrations first")
    # Validate the whole collection before creating a partially usable dataset.
    for path in files:
        load_episode(path, require_timing=True, surround=True)
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset,HF_LEROBOT_HOME
    if (Path(HF_LEROBOT_HOME)/DATASET).exists(): raise FileExistsError("choose a fresh HF_LEROBOT_HOME")
    features={k:{"dtype":"image","shape":(224,224,3),"names":["height","width","channel"]}
              for k in ["image","wrist_image","lateral_image"]}
    features.update({"state":{"dtype":"float32","shape":(7,),
                               "names":["goal_longitudinal","goal_lateral","heading_sin","heading_cos","speed","steer","side"]},
                     "actions":{"dtype":"float32","shape":(2,),"names":["steering","signed_speed"]}})
    dataset=LeRobotDataset.create(repo_id=DATASET,robot_type="sim_car",fps=10,features=features,
                                  image_writer_threads=4,image_writer_processes=0)
    try:
        for path in files:
            states, actions, *cameras = load_episode(path, require_timing=True, surround=True)
            for x, u, *views in zip(states, actions, *cameras, strict=True):
                front, rear, sides = policy_views(views)
                dataset.add_frame({"state":x.astype(np.float32),"actions":u.astype(np.float32),
                                   "image":front,"wrist_image":rear,"lateral_image":sides,"task":TASK})
            dataset.save_episode()
    finally:
        dataset.stop_image_writer()
    write_json(Path(dataset.root)/"source_manifest.json", {
        "dataset":DATASET, "prompt":TASK, "fps":10, "cameras":CAMERAS, "camera_layout":CAMERA_LAYOUT,
        "sources":[{"file":p.name,"sha256":sha256(p)} for p in files]})
    print(f"Converted {len(files)} episodes to {dataset.root}")

def configure(args):
    import flax.nnx as nnx
    from openpi.shared import nnx_utils
    from openpi.training import config as cfg
    from openpi.training import optimizer
    from parking.pi05_model import ParkingConfig, ParkingDataConfig
    base=cfg.get_config("pi05_libero")
    model=ParkingConfig(pi05=True,action_horizon=10,discrete_state_input=True,
                    action_expert_variant="gemma_300m_lora")
    cfg_data=ParkingDataConfig(repo_id=DATASET,base_config=base.data.base_config,
                               extra_delta_transform=False)
    config=replace(base,name=NAME,model=model,data=cfg_data,batch_size=args.batch,
                   exp_name=args.experiment,num_train_steps=args.steps,ema_decay=None,
                   freeze_filter=nnx.Not(nnx_utils.PathRegex(".*lora.*")),
                   lr_schedule=optimizer.CosineDecaySchedule(warmup_steps=min(100,max(1,args.steps//10)),
                       peak_lr=1e-4,decay_steps=max(2,args.steps),decay_lr=1e-5),
                   wandb_enabled=False,save_interval=max(1,min(500,args.steps//2)),num_workers=2,
                   assets_base_dir=str(args.work/"assets"),checkpoint_base_dir=str(args.work/"checkpoints"),
                   resume=args.resume)
    config=replace(config,seed=args.seed,num_workers=args.workers,
                   keep_period=args.keep_period,
                   policy_metadata={"task":TASK,"action_channels":["steering","signed_speed"],
                                    "action_horizon":10,"openpi_revision":REV,"camera_layout":CAMERA_LAYOUT})
    if args.weights:
        from parking.pi05_model import FrozenBaseLoader
        config=replace(config,weight_loader=FrozenBaseLoader(str(args.weights.resolve())))
    cfg._CONFIGS_DICT[NAME]=config
    return config


def check_runtime(config, *, dataset=False):
    """Check actual imports / GPU and optionally consume a transformed batch, without training."""
    import jax
    from openpi.training import data_loader
    result={"devices":[str(d) for d in jax.devices()],
            "gpu_available":any(d.platform=="gpu" for d in jax.devices()),
            "dataset_home":os.environ.get("HF_LEROBOT_HOME"),
            "assets":str(config.assets_dirs),"checkpoint_dir":str(config.checkpoint_dir)}
    if dataset:
        # Includes normalization, image ordering, tokenization and action chunks.
        loader=data_loader.create_data_loader(replace(config,num_workers=0),shuffle=False)
        obs,actions=next(iter(loader))
        if actions.shape != (config.batch_size,10,32) or not np.isfinite(np.asarray(actions)).all():
            raise ValueError(f"invalid transformed action batch: {actions.shape}")
        if not np.asarray(obs.image_masks["right_wrist_0_rgb"]).all():
            raise ValueError("lateral camera slot is masked")
        result.update(action_shape=list(actions.shape),state_shape=list(obs.state.shape),
                      images={k:list(v.shape) for k,v in obs.images.items()})
        import flax.nnx as nnx
        def parameter_shapes(rng):
            return nnx.state(config.model.create(rng))
        params=jax.eval_shape(parameter_shapes,jax.random.key(config.seed))
        trainable=params.filter(config.trainable_filter)
        count=lambda tree:sum(int(np.prod(x.shape)) for x in jax.tree.leaves(tree))
        result.update(total_parameters=count(params),trainable_parameters=count(trainable))
        if not result["trainable_parameters"] or result["trainable_parameters"]>=result["total_parameters"]:
            raise ValueError("invalid LoRA parameter filter")
    print(json.dumps(result,indent=2))
    return result

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage",choices=["convert","stats","train","serve","download","doctor","check"])
    ap.add_argument("--openpi",type=Path,default=BUNDLED)
    ap.add_argument("--episodes",type=Path,default=Path("runs/carla/episodes"))
    ap.add_argument("--work",type=Path,default=Path("runs/pi05"))
    ap.add_argument("--experiment",default="parking_lora")
    ap.add_argument("--steps",type=int,default=4000)
    ap.add_argument("--batch",type=int,default=2)
    ap.add_argument("--checkpoint",type=Path)
    ap.add_argument("--resume",action="store_true")
    ap.add_argument("--seed",type=int,default=42)
    ap.add_argument("--workers",type=int,default=2)
    ap.add_argument("--keep-period", type=int, help="Also retain every Nth checkpoint")
    ap.add_argument("--weights",type=Path,help="local pi05_base/params directory")
    ap.add_argument("--warmup-episode", type=Path)
    ap.add_argument("--port",type=int,default=8000)
    args=ap.parse_args()
    if args.steps < 2 or args.batch < 1:
        ap.error("at least 2 steps and positive batch size required")
    if args.seed<0 or args.workers<0: ap.error("seed and workers must be nonnegative")
    if args.keep_period is not None and args.keep_period < 1:
        ap.error("--keep-period must be positive")
    if not args.experiment or Path(args.experiment).name!=args.experiment or args.experiment in (".",".."):
        ap.error("--experiment must be a single directory name")
    logging.basicConfig(level=logging.INFO)
    if args.openpi.resolve() != BUNDLED:
        rev=subprocess.check_output(["git","-C",str(args.openpi),"rev-parse","HEAD"],text=True).strip()
        if rev!=REV: raise ValueError("expected openpi revision "+REV)
    args.work=args.work.resolve()
    if args.stage=="convert": return convert(args.episodes)
    if args.stage=="download":
        from openpi.shared.download import maybe_download
        print(maybe_download("gs://big_vision/paligemma_tokenizer.model",gs={"token":"anon"}))
        print(maybe_download("gs://openpi-assets/checkpoints/pi05_base/params"))
        return
    config=configure(args)
    if args.stage in ("doctor","check"):
        result=check_runtime(config,dataset=args.stage=="check")
        write_json(args.work/(args.stage+".json"),result)
        if not result["gpu_available"]: ap.error("JAX cannot see a GPU; install the NVIDIA driver and check CUDA visibility")
        return
    if args.stage=="stats":
        return import_runtime_script(args.openpi,"compute_norm_stats").main(NAME)
    if args.stage=="train":
        import jax
        if not any(d.platform=="gpu" for d in jax.devices()): ap.error("training requires a JAX GPU")
        stats_path=config.assets_dirs/DATASET/"norm_stats.json"
        if not stats_path.is_file(): ap.error("normalization statistics missing; run stats with the same --work first")
        if args.resume and not config.checkpoint_dir.is_dir(): ap.error("no experiment to resume; check --work and --experiment")
        log_dir=args.work/"logs"/args.experiment
        log_dir.mkdir(parents=True,exist_ok=True)
        logging.getLogger().addHandler(logging.FileHandler(log_dir/"train.log",encoding="utf8"))
        write_json(log_dir/("resume_metadata.json" if args.resume else "training_metadata.json"),
                   {**provenance(args),"norm_stats_sha256":sha256(stats_path),
                    "dataset_home":os.environ.get("HF_LEROBOT_HOME")})
        return import_runtime_script(args.openpi,"train").main(config)
    if not args.checkpoint: ap.error("--checkpoint required for serve")
    args.checkpoint=args.checkpoint.resolve()
    if not (args.checkpoint/"params").is_dir() or not (args.checkpoint/"assets"/DATASET/"norm_stats.json").is_file():
        ap.error("select a completed checkpoint STEP containing params/ and assets/local/central_parking_surround/norm_stats.json")
    from openpi.policies.policy_config import create_trained_policy
    from openpi.serving.websocket_policy_server import WebsocketPolicyServer
    policy=create_trained_policy(config,args.checkpoint)
    if args.warmup_episode:
        states, _, *views = load_episode(args.warmup_episode, require_timing=True, surround=True)
        warmup = policy_observation(states[0], [view[0] for view in views], TASK)
    else:
        # Compile before opening the server even when only the released adapter is installed.
        warmup = policy_observation(np.zeros(7, np.float32), [np.zeros((224,224,3), np.uint8) for _ in CAMERAS], TASK)
    logging.info("Compiling the four-camera policy")
    initial_rng = policy._rng
    result = policy.infer(warmup)
    policy._rng = initial_rng
    actions = np.asarray(result["actions"])
    if actions.shape != (10, 2) or not np.isfinite(actions).all():
        raise ValueError("Invalid policy warm-up prediction")
    logging.info("Policy warm-up completed with finite actions")
    metadata={**config.policy_metadata,"checkpoint":str(args.checkpoint),
              "norm_stats_sha256":sha256(args.checkpoint/"assets"/DATASET/"norm_stats.json")}
    WebsocketPolicyServer(policy=policy,host="127.0.0.1",port=args.port,metadata=metadata).serve_forever()

if __name__=="__main__": main()
