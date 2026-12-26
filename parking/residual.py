"""Shared SAC action mapping for training and evaluation."""
import numpy as np

from .core import GOAL, MAX_SPEED, validate_action

LEGACY = "legacy"
PARKING = "parking-v1"


def residual_command(base, action, pose, profile):
    base = validate_action(base)
    action = validate_action(action)
    if profile == LEGACY:
        return np.clip(base + action * [.22, .20], -1, 1).astype(np.float32)
    if profile != PARKING:
        raise ValueError(f"Unknown residual profile: {profile}")

    distance = np.linalg.norm(pose[:2] - GOAL[:2])
    blend = np.clip((distance - .35) / .85, 0.0, 1.0)
    if blend == 0 or abs(base[1]) * MAX_SPEED < .035:
        return base

    # Let SAC make small corrections while retaining the nominal gear.
    steer = np.clip(base[0] + blend * .10 * action[0], -1, 1)
    speed = np.clip(base[1] * (1 + blend * .15 * action[1]), -1, 1)
    return np.array([steer, speed], dtype=np.float32)
