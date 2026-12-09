"""Evaluate the small CPU reference models without retraining them."""
from pathlib import Path
import argparse
from shutil import copyfile
from parking.core import Parking
from parking.experiment import evaluate
from parking.policies import RidgePolicy

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=Path("runs/replay"))
    parser.add_argument("--episodes",type=int,default=20)
    args=parser.parse_args()
    if args.episodes<1: parser.error("--episodes must be positive")
    if args.out.exists() and list(args.out.iterdir()): parser.error("choose an empty --out")
    args.out.mkdir(parents=True,exist_ok=True)
    root=Path(__file__).parent/"reference"
    copyfile(root/"residual.zip",args.out/"residual.zip")
    args.compare_rl=True
    args.model_dir=root
    args.seed=2000000
    evaluate(args,Parking(),RidgePolicy.load(root/"imitation.npz"))
