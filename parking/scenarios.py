"""Deterministic CARLA evaluation conditions outside the training distribution."""

from dataclasses import dataclass

import numpy as np

from .core import NEIGHBOURS, reference

PROFILES = ("offset", "narrow", "heavy_rain", "night")
TESLA = "vehicle.tesla.model3"


@dataclass(frozen=True)
class Scenario:
    name: str
    weather: str
    side: int
    start: np.ndarray
    parked: tuple


def challenge(seed):
    """Alternate sides in each profile. Eight consecutive seeds cover both directions."""
    rng = np.random.default_rng(seed)
    name = PROFILES[seed % len(PROFILES)]
    side = 1 if (seed // len(PROFILES)) % 2 == 0 else -1
    start = reference(side)[-1].copy()
    start[:2] += rng.uniform(-0.18, 0.18, 2)
    start[2] += rng.uniform(-0.045, 0.045)
    if name in ("offset", "night"):
        start[0] += rng.uniform(-0.35, 0.35)
        start[1] += rng.choice([-1, 1]) * rng.uniform(0.20, 0.32)
        start[2] += np.deg2rad(rng.choice([-1, 1]) * rng.uniform(2, 5))

    weather = {"heavy_rain": "HardRainNoon", "night": "WetCloudyNight"}.get(name, "ClearNoon")
    vehicles = (TESLA, TESLA) if name in ("offset", "narrow") else ("vehicle.audi.tt", "vehicle.ford.mustang")
    parked = []
    for x, vehicle in zip(NEIGHBOURS, vehicles, strict=True):
        y, yaw = -1.88, np.pi / 2
        if name == "narrow":
            x = np.sign(x) * 2.75
            y += rng.uniform(-0.20, 0.20)
            yaw += np.deg2rad(rng.uniform(-2.0, 2.0))
        parked.append((vehicle, (x, y, yaw)))
    return Scenario(name, weather, side, start, tuple(parked))
