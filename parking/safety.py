"""Predict low-speed contact with stationary CARLA actors from simulator geometry."""
import numpy as np

from .core import DT, advance, overlap


def predicted_contact(pose, body, obstacles, speed, steer, target_speed, target_steer):
    """Check the swept vehicle envelope over reaction and braking distance."""
    if not obstacles or max(abs(speed), abs(target_speed)) < .035:
        return False

    relative = body - pose[:2]
    # Expand the measured rectangle by 6 cm at each edge.
    center = relative.mean(axis=0)
    offsets = relative - center
    edges = np.stack((offsets[1] - offsets[0], offsets[2] - offsets[1]))
    lengths = np.linalg.norm(edges, axis=1)
    axes = edges / lengths[:, None]
    padded = (offsets @ axes.T * (1 + .12 / lengths)) @ axes + center

    # Account for both current momentum and the requested movement, including
    # commands that change direction. Use small distance increments at low speed.
    for velocity in (speed, target_speed):
        if abs(velocity) < .035:
            continue
        distance = abs(velocity) * DT + velocity**2 / (2 * 1.5)
        steps = max(1, int(np.ceil(distance / .04)))
        for angle in (steer, target_steer, (steer + target_steer) / 2):
            for distance_step in np.linspace(distance / steps, distance, steps):
                future = advance(pose, np.copysign(distance_step, velocity), angle)
                yaw = future[2] - pose[2]
                c, s = np.cos(yaw), np.sin(yaw)
                swept = padded @ np.array([[c, s], [-s, c]]) + future[:2]
                if any(overlap(swept, obstacle) for obstacle in obstacles):
                    return True
    return False


def safe_target_speed(pose, body, obstacles, speed, steer, target_speed, target_steer):
    """Try slower commands before stopping against a stationary obstacle."""
    for scale in (1.0, .5, .25):
        candidate = target_speed * scale
        if scale < 1 and abs(candidate) < .035:
            break
        if not predicted_contact(pose, body, obstacles, speed, steer, candidate, target_steer):
            return candidate
    return 0.0
