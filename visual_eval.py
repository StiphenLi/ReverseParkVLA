"""Teacher-forced evaluation of first-step steering and speed on held-out camera episodes."""
import argparse
import json
from pathlib import Path
import numpy as np
from parking.core import PROMPT, MAX_STEER, MAX_SPEED
from parking.artifacts import provenance
from parking.visual_data import CAMERA_LAYOUT, load_episode, policy_observation

def evaluate(paths, infer, *, surround=False):
    absolute = np.zeros(2)
    squared = np.zeros(2)
    frames = 0
    episodes = 0
    for path in paths:
        states, controls, *views = load_episode(path, require_timing=True, surround=surround)
        episodes += 1
        for state, action, *images in zip(states, controls, *views, strict=True):
            if surround:
                obs = policy_observation(state, images, PROMPT)
            else:
                obs = {"observation/state": state, "observation/image": images[0],
                       "observation/wrist_image": images[1], "prompt": PROMPT}
            chunk = np.asarray(infer(obs)["actions"])
            if chunk.ndim != 2 or not len(chunk) or chunk.shape[1]!=2 or not np.isfinite(chunk).all():
                raise ValueError("policy returned an invalid action chunk")
            error = np.clip(chunk[0,:2], -1, 1) - action
            absolute += np.abs(error)
            squared += error**2
            frames += 1
    if not frames:
        raise ValueError("provide at least one held-out episode_*.npz")
    return dict(episodes=episodes, frames=frames, channels=["steering","signed_speed"],
                normalized_mae=(absolute/frames).tolist(), normalized_rmse=np.sqrt(squared/frames).tolist(),
                physical_units=["rad","m/s"],
                physical_mae=(absolute/frames*[MAX_STEER,MAX_SPEED]).tolist(),
                physical_rmse=(np.sqrt(squared/frames)*[MAX_STEER,MAX_SPEED]).tolist())

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--episodes", type=Path, required=True)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--out", type=Path, default=Path("runs/pi05/offline.json"))
    args = p.parse_args()
    paths=sorted(args.episodes.glob("episode_*.npz"))
    if not paths: p.error("no held-out episode_*.npz found")
    for path in paths: load_episode(path,require_timing=True)
    from openpi_client.websocket_client_policy import WebsocketClientPolicy
    client = WebsocketClientPolicy(host=args.host, port=args.port)
    try:
        surround = client.get_server_metadata().get("camera_layout") == CAMERA_LAYOUT
        result = evaluate(paths, client.infer, surround=surround)
    finally:
        client.close()
    result["metadata"]={**provenance(args),"policy_server":client.get_server_metadata()}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2)+"\n", encoding="utf8")
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
