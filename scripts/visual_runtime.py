"""Install the bundled JAX training runtime or run a stage in its pinned environment."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT/"vendor"/"openpi"

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("setup","convert","stats","train","serve","offline","download","doctor","check"))
    args, more = p.parse_known_args()
    if sys.platform!="linux":
        p.error("the pinned JAX/CUDA runtime requires Linux; use Ubuntu 22.04 on the GPU machine (CPU/CARLA clients have separate environments)")
    uv = shutil.which("uv")
    if not uv:
        p.error("install uv and ensure it is on PATH")
    env = dict(os.environ)
    env.setdefault("HF_LEROBOT_HOME", str(ROOT/"runs"/"lerobot"))
    env.setdefault("GIT_LFS_SKIP_SMUDGE", "1")
    env.setdefault("OPENPI_DATA_HOME",str(ROOT/"runs"/"openpi-cache"))
    # CARLA and the policy may share a GPU; do not reserve 75% of VRAM at import.
    env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE","false")
    if args.stage == "setup":
        if more:
            p.error("setup takes no arguments")
        command = [uv, "sync", "--project", str(VENDOR), "--locked", "--no-dev", "--python", "3.11"]
    else:
        entry = ROOT/("visual_eval.py" if args.stage=="offline" else "pi05_pipeline.py")
        stages = [] if args.stage=="offline" else [args.stage]
        command = [uv,"run","--project",str(VENDOR),"--locked","--no-dev","python",str(entry),*stages,*more]
    subprocess.run(command, cwd=ROOT, env=env, check=True)

if __name__=="__main__":
    main()
