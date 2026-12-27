"""A bounded SAC residual for the fixed parking course. No expert calls during inference."""

from pathlib import Path

import numpy as np

from .artifacts import sha256
from .core import validate_action

FEATURES = 12
WIDTH = 128
LIMIT = np.array([0.85, 0.32], np.float32)
LAYERS = ((WIDTH, FEATURES), (WIDTH, WIDTH), (2, WIDTH))


def observation(core, nominal):
    """Describe a point 1.2 m ahead on the reverse path in vehicle coordinates."""
    x, y, heading = core.state.q
    offset = core.path[:, :2] - [x, y]
    index = int(np.argmin(np.sum(offset**2, axis=1)))
    dx, dy = offset[max(index - 12, 0)]
    c, s = np.cos(heading), np.sin(heading)
    preview = [c * dx + s * dy, 4 * (c * dy - s * dx), min(index / 12, 1)]
    return np.concatenate((core.obs(), validate_action(nominal), preview)).astype(np.float32)


def corrected(nominal, residual):
    cmd = validate_action(nominal) + LIMIT * validate_action(residual)
    # The reverse maneuver can slow to a stop. The residual cannot request forward gear.
    return np.clip(cmd, [-1, -1], [1, 0]).astype(np.float32)


class GuidedPolicy:
    """Run just the deterministic mean of the SAC actor, with no Python object deserialization."""

    def __init__(self, base, path, replan_every=1):
        if not 1 <= replan_every <= 10:
            raise ValueError("Replanning interval must fit the ten-action horizon")
        self.base = base
        self.replan_every = replan_every
        self.chunk = None
        self.next_tick = None
        self.calls = 0
        self.layers = []
        with np.load(path, allow_pickle=False) as archive:
            for i, shape in enumerate(LAYERS):
                w, b = archive[f"sac.w{i}"], archive[f"sac.b{i}"]
                if w.shape != shape or b.shape != (shape[0],):
                    raise ValueError(f"Invalid residual layer {i}")
                for value in (w, b):
                    if value.dtype != np.float32 or not np.all(np.isfinite(value)):
                        raise ValueError(f"Invalid parameters in residual layer {i}")
                self.layers.append((w, b))
        self.metadata = {
            **getattr(base, "metadata", {}),
            "controller": "guided-sac",
            "replan_every": self.replan_every,
            "controller_sha256": sha256(Path(path)),
        }

    def residual(self, x):
        for w, b in self.layers[:-1]:
            x = np.maximum(w @ x + b, 0)
        w, b = self.layers[-1]
        return np.tanh(w @ x + b)

    def __call__(self, core):
        # Only the visual prediction is reused. The actor and guard still run at 10 Hz.
        tick = core.state.step
        if tick == 0 or tick != self.next_tick or getattr(core, "replan", False):
            self.chunk = None
        if self.chunk is None or not len(self.chunk):
            if self.replan_every == 1:
                self.chunk = np.asarray([self.base(core)])
            else:
                self.chunk = self.base.predict_chunk(core)[:self.replan_every]
            self.calls += 1
        nominal, self.chunk = self.chunk[0], self.chunk[1:]
        self.next_tick = tick + 1
        return corrected(nominal, self.residual(observation(core, nominal)))

    def close(self):
        if hasattr(self.base, "close"):
            self.base.close()
