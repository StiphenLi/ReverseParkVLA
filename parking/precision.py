"""Low-speed alignment inside the marked bay, using CARLA's measured vehicle footprint."""

import math

import numpy as np

from .core import BAY, DT, GOAL, MAX_SPEED, TARGET_CENTER, wrap

MAX_APPROACH_SPEED = 0.45


def final_command(pose, body, speed):
    """Creep straight back only when already parked and the remaining corridor fits.

    Outside the permitted envelope the caller retains the original stop rule.
    The normal swept collision check still filters all motion.
    """
    stop = np.zeros(2, np.float32)
    center = body.mean(axis=0)
    remaining = center[1] - TARGET_CENTER[1]
    yaw = wrap(pose[2] - GOAL[2])
    brake_at = max(0.008, 0.65 * DT * abs(speed))
    if (
        not np.isfinite([*center, yaw, speed]).all()
        or not (brake_at < remaining <= 0.45)
        or abs(center[0] - TARGET_CENTER[0]) > 0.08
        or abs(yaw) > math.radians(2)
        or not (-MAX_APPROACH_SPEED <= speed <= 0.035)
        or not (np.all(body >= BAY.min(0)) and np.all(body <= BAY.max(0)))
    ):
        return stop

    # Project the body's corners along the current heading through to the target.
    # Reserve 8 cm behind and on each side, including a small braking allowance.
    end = body + [(remaining + 0.02) * math.tan(yaw), -remaining - 0.02]
    if np.any(end < BAY.min(0) + 0.08) or np.any(end[:, 0] > BAY[:, 0].max() - 0.08):
        return stop
    # Compensate for low-speed drag and remove throttle as the car accelerates.
    # This is a set point for the simulator's existing speed loop.
    cruise = min(0.46, 0.40 + 0.2 * remaining)
    # Cap the speed loop's positive error so it cannot accumulate high torque
    # after a brief dip in speed. Respect the existing overspeed brake above.
    # Near standstill the drivetrain needs more throttle to overcome drag.
    error_limit = 0.30 + 0.11 * np.clip((0.14 - abs(speed)) / 0.07, 0.0, 1.0)
    target_mps = min(abs(speed) + error_limit, cruise)
    return np.array([0.0, -target_mps / MAX_SPEED], dtype=np.float32)
