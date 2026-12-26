"""Validate camera collections, reject split leakage and export camera previews."""
import argparse
from pathlib import Path
import numpy as np
from .artifacts import sha256, write_json
from .visual_data import CAMERAS, load_episode


def audit_collections(folders, *, surround=False):
    seen_seeds, seen_hashes = {}, {}
    report = {}
    for split, folder in folders.items():
        paths = sorted(Path(folder).glob("episode_*.npz"))
        if not paths:
            raise ValueError(f"{split}: no episode_*.npz in {folder}")
        episodes = []
        sides = set()
        for path in paths:
            try:
                seed = int(path.stem.removeprefix("episode_"))
            except ValueError as exc:
                raise ValueError(f"{path}: filename must contain the collection seed") from exc
            if seed < 0:
                raise ValueError(f"{path}: seed must be nonnegative")
            state, actions, *_ = load_episode(path, require_timing=True, surround=surround)
            digest = sha256(path)
            if seed in seen_seeds:
                raise ValueError(f"seed {seed} reused in {seen_seeds[seed]} and {split}")
            if digest in seen_hashes:
                raise ValueError(f"duplicate episode in {seen_hashes[digest]} and {split}: {path}")
            seen_seeds[seed], seen_hashes[digest] = split, split
            if not np.isin(state[:, 6], [-1, 1]).all() or not np.all(state[:, 6] == state[0, 6]):
                raise ValueError(f"{path}: approach side must remain -1 or +1")
            sides.add(int(state[0, 6]))
            episodes.append({"file":path.name, "seed":seed, "frames":len(state), "sha256":digest,
                             "action_min":actions.min(0).tolist(), "action_max":actions.max(0).tolist()})
        report[split] = {"folder":str(Path(folder).resolve()), "episodes":episodes,
                         "total_episodes":len(episodes), "total_frames":sum(e["frames"] for e in episodes),
                         "approach_sides":sorted(sides)}
    return report


def preview(path, output, *, surround=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _, _, *views = load_episode(path, require_timing=True, surround=surround)
    count = len(views[0])
    indices = [0, count // 2, count - 1]
    fig, axes = plt.subplots(len(views), 3, figsize=(10, 3 * len(views)), constrained_layout=True)
    for row, (name, images) in enumerate(zip(CAMERAS[:len(views)], views, strict=True)):
        for col, index in enumerate(indices):
            axes[row, col].imshow(images[index])
            axes[row, col].set_title(f"{name} | step {index}")
            axes[row, col].axis("off")
    fig.savefig(output, dpi=130)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path)
    parser.add_argument("--test", type=Path)
    parser.add_argument("--out", type=Path, default=Path("runs/data-check"))
    args = parser.parse_args()
    folders = {name:getattr(args,name) for name in ("train","validation","test") if getattr(args,name)}
    report = audit_collections(folders, surround=True)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, folder in folders.items():
        preview(sorted(folder.glob("episode_*.npz"))[0], args.out/f"{name}-cameras.png", surround=True)
    write_json(args.out/"manifest.json", report)
    for name, data in report.items():
        print(f"{name}: {data['total_episodes']} episodes, {data['total_frames']} frames, sides {data['approach_sides']}")
    print(f"Inspect camera previews and manifest in {args.out.resolve()}")


if __name__ == "__main__":
    main()
