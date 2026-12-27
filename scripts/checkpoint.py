"""Pack the learned tensors, or rebuild and verify an OpenPI inference checkpoint."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax.numpy as jnp
import numpy as np
from flax.traverse_util import flatten_dict, unflatten_dict
from openpi.models.model import restore_params
import orbax.checkpoint as ocp

from parking.artifacts import sha256, write_json
from parking.guided import GuidedPolicy

STATS = Path("assets/local/central_parking_surround/norm_stats.json")
PACKAGE = Path(__file__).resolve().parents[1] / "model"


def read_params(path, dtype=None):
    tree = restore_params(path.resolve(), restore_type=np.ndarray, dtype=dtype)
    return flatten_dict(tree, sep=".")


def fingerprint(params):
    """Hash every byte, including the frozen weights, in a stable order."""
    digest = hashlib.sha256()
    for name, value in sorted(params.items()):
        digest.update(json.dumps([name, str(value.dtype), value.shape]).encode())
        digest.update(np.ascontiguousarray(value).view(np.uint8))
    return digest.hexdigest()


def is_adapter(name):
    return name.endswith((".lora_a", ".lora_b", "_lora_a", "_lora_b"))


def export(checkpoint, package, controller):
    params = read_params(checkpoint / "params")
    learned = {name: value for name, value in params.items() if is_adapter(name)}
    if not learned or any(x.dtype != np.float32 or not np.isfinite(x).all() for x in learned.values()):
        raise ValueError("Expected finite float32 LoRA matrices")
    if any(x.dtype != jnp.bfloat16 for name, x in params.items() if name not in learned):
        raise ValueError("Unexpected dtype in the frozen base")
    actor = GuidedPolicy(None, controller)
    correction = {}
    for i, (w, b) in enumerate(actor.layers):
        correction[f"sac.w{i}"] = w
        correction[f"sac.b{i}"] = b
    package.mkdir(exist_ok=False, parents=True)
    np.savez_compressed(package / "policy.npz", **learned, **correction)
    shutil.copyfile(checkpoint / STATS, package / "norm_stats.json")
    manifest = {
        "base": "gs://openpi-assets/checkpoints/pi05_base/params",
        "step": int(checkpoint.name),
        "parameters_sha256": fingerprint(params),
        "files": {name: sha256(package / name) for name in ("policy.npz", "norm_stats.json")},
        "tensors": {name: list(x.shape) for name, x in sorted(learned.items())},
        "controller": "guided_sac",
        "actor_tensors": {name: list(x.shape) for name, x in sorted(correction.items())},
        "actor_parameters": sum(x.size for x in correction.values()),
        "trainable_parameters": sum(x.size for x in learned.values()),
    }
    write_json(package / "manifest.json", manifest)
    print(f"Exported {len(learned)} LoRA and {len(correction)} actor tensors to {package}")


def verify(checkpoint, manifest):
    if sha256(checkpoint / STATS) != manifest["files"]["norm_stats.json"]:
        raise ValueError("Normalization statistics differ from the release")
    params = read_params(checkpoint / "params")
    if fingerprint(params) != manifest["parameters_sha256"]:
        raise ValueError("Parameter mismatch after restore")
    print(f"Verified all {len(params)} tensors and normalization statistics")


def install(base, destination, package):
    manifest = json.loads((package / "manifest.json").read_text(encoding="utf8"))
    for name in ("policy.npz", "norm_stats.json"):
        if sha256(package / name) != manifest["files"][name]:
            raise ValueError(f"Incorrect checksum for {name}")
    GuidedPolicy(None, package / "policy.npz")
    with np.load(package / "policy.npz", allow_pickle=False) as archive:
        if set(archive.files) != manifest["tensors"].keys() | manifest["actor_tensors"].keys():
            raise ValueError("Incorrect policy keys")
    if destination.exists():
        verify(destination, manifest)
        return
    params = read_params(base, dtype=jnp.bfloat16)
    with np.load(package / "policy.npz", allow_pickle=False) as archive:
        for key, shape in manifest["tensors"].items():
            value = archive[key]
            if (
                key in params
                or not is_adapter(key)
                or value.dtype != np.float32
                or list(value.shape) != shape
            ):
                raise ValueError(f"Invalid LoRA matrix {key}")
            params[key] = value
    if fingerprint(params) != manifest["parameters_sha256"]:
        raise ValueError("Rebuilt parameters differ from training. Verify the pi05_base download.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp) / "checkpoint"
        (stage / STATS).parent.mkdir(parents=True)
        shutil.copyfile(package / "norm_stats.json", stage / STATS)
        with ocp.PyTreeCheckpointer() as saver:
            saver.save(stage / "params", {"params": unflatten_dict(params, sep=".")})
        del params
        verify(stage, manifest)
        stage.rename(destination)
    print(f"Installed {destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    pack = commands.add_parser(
        "export", help="Pack a visual training step and its learned SAC controller"
    )
    pack.add_argument("--checkpoint", required=True, type=Path)
    pack.add_argument("--controller", required=True, type=Path)
    pack.add_argument("--package", required=True, type=Path)
    unpack = commands.add_parser("install", help="Reconstruct the inference checkpoint on CPU")
    unpack.add_argument("--base", required=True, type=Path, help="Official pi05_base/params directory")
    unpack.add_argument("--output", required=True, type=Path)
    unpack.add_argument("--package", default=PACKAGE, type=Path)
    args = parser.parse_args()
    if args.command == "export":
        export(args.checkpoint, args.package, args.controller)
    else:
        install(args.base, args.output.resolve(), args.package)


if __name__ == "__main__":
    main()
