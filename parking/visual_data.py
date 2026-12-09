"""Validate the CARLA observation contract before creating a LeRobot dataset."""
from pathlib import Path
import numpy as np


class ParkingOutputs:
    """After unnormalization, discard the pretrained head's unlabelled channels."""
    def __call__(self, data):
        actions = np.asarray(data["actions"])
        if actions.ndim != 2 or not len(actions) or actions.shape[1] < 2 or not np.isfinite(actions[..., :2]).all():
            raise ValueError("expected a nonempty action chunk with steering and signed speed")
        return {"actions": actions[..., :2]}

def load_episode(path, *, require_timing=False):
    try:
        with np.load(Path(path), allow_pickle=False) as archive:
            state, actions, front, rear = (archive[key] for key in ("state", "actions", "front", "rear"))
            timing = {key: archive[key] for key in ("frame", "timestamp") if key in archive}
    except KeyError as exc:
        raise ValueError(f"{path}: missing observation field {exc}") from exc
    if state.ndim != 2:
        raise ValueError(f"{path}: expected N×7 states and N×2 actions")
    n = len(state)
    if n == 0 or state.shape != (n, 7) or actions.shape != (n, 2):
        raise ValueError(f"{path}: expected N×7 states and N×2 actions")
    for rgb in (front, rear):
        if rgb.dtype != np.uint8 or rgb.shape != (n, 224, 224, 3):
            raise ValueError(f"{path}: expected aligned 224×224 RGB uint8 frames")
    if (not np.issubdtype(state.dtype, np.number) or not np.issubdtype(actions.dtype, np.number)
            or np.iscomplexobj(state) or np.iscomplexobj(actions)
            or not np.isfinite(state).all() or not np.isfinite(actions).all() or np.any(np.abs(actions)>1.00001)):
        raise ValueError(f"{path}: invalid state or out-of-range control")
    if require_timing or timing:
        if set(timing) != {"frame", "timestamp"}:
            raise ValueError(f"{path}: frame and timestamp required; recollect legacy episodes")
        frame, timestamp = timing["frame"], timing["timestamp"]
        if (frame.shape != (n,) or timestamp.shape != (n,) or
                not np.issubdtype(frame.dtype, np.integer) or
                not np.issubdtype(timestamp.dtype, np.number) or np.iscomplexobj(timestamp) or
                not np.isfinite(timestamp).all() or np.any(frame < 0) or np.any(timestamp < 0) or
                np.any(np.diff(frame) != 1) or
                not np.allclose(np.diff(timestamp), .1, rtol=0, atol=1e-5)):
            raise ValueError(f"{path}: frames must be consecutive and timestamps spaced by 0.1 s")
    return state, actions, front, rear
