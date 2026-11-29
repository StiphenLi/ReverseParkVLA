"""Validate the CARLA observation contract before creating a LeRobot dataset."""
from pathlib import Path
import numpy as np

def load_episode(path):
    with np.load(Path(path), allow_pickle=False) as archive:
        state, actions, front, rear = (archive[key] for key in ("state", "actions", "front", "rear"))
    n = len(state)
    if n == 0 or state.shape != (n, 7) or actions.shape != (n, 2):
        raise ValueError(f"{path}: expected N×7 states and N×2 actions")
    for rgb in (front, rear):
        if rgb.dtype != np.uint8 or rgb.shape != (n, 224, 224, 3):
            raise ValueError(f"{path}: expected aligned 224×224 RGB uint8 frames")
    if not np.isfinite(state).all() or not np.isfinite(actions).all() or np.any(np.abs(actions)>1.00001):
        raise ValueError(f"{path}: invalid state or out-of-range control")
    return state, actions, front, rear
