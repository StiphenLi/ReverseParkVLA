"""Camera and release regressions that run without the simulator."""

import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from parking.core import rectangle
from parking.example import Rollout
from parking.experiment import main
from parking.visual_data import CAMERAS


class ReleaseTests(unittest.TestCase):
    def test_illustration_requires_one_carla_episode(self):
        args = ["experiment", "evaluate", "--backend", "carla", "--illustrate", "--episodes", "2"]
        with patch.object(sys, "argv", args), patch("parking.experiment.make_backend") as backend:
            with self.assertRaises(SystemExit):
                main()
            backend.assert_not_called()

    def test_three_ticks_include_start_and_terminal_frame(self):
        with tempfile.TemporaryDirectory() as d:
            core = SimpleNamespace(
                parked=[],
                ego=object(),
                frame=19,
                images=lambda: tuple(np.zeros((16, 16, 3), np.uint8) for _ in CAMERAS),
                actor_rectangle=lambda _: rectangle([0, 0], 0, 4.2, 1.8),
            )
            example = Rollout(core)
            for frame in range(20, 25):
                core.frame = frame
                example.record(core)
            example.render(
                Path(d),
                dict(
                    policy="nominal",
                    seed=5,
                    success=False,
                    collision=False,
                    timeout=True,
                    center_error_m=1.1,
                    heading_deg=5.6,
                    safety_brakes=1,
                    safety_slowdowns=2,
                ),
            )
            data = json.loads((Path(d) / "example.json").read_text())
            self.assertEqual(data["views"], list(CAMERAS))
            self.assertEqual(data["sample_steps"], [0, 2, 5])
            self.assertEqual(data["carla_frames"], [19, 21, 24])
            self.assertTrue(data["timeout"])
            self.assertTrue((Path(d) / "trajectory.png").is_file())
            self.assertTrue((Path(d) / "cameras.png").is_file())

    def test_published_package_has_only_inference_tensors(self):
        from parking.artifacts import sha256
        from parking.guided import GuidedPolicy

        model = Path(__file__).resolve().parent / "model"
        manifest = json.loads((model / "manifest.json").read_text(encoding="utf8"))
        for name in ("norm_stats.json", "policy.npz"):
            self.assertEqual(sha256(model / name), manifest["files"][name])
        policy = GuidedPolicy(None, model / "policy.npz")
        actor_names = {f"sac.{key}{i}" for key in "wb" for i in range(len(policy.layers))}
        self.assertEqual(actor_names, set(manifest["actor_tensors"]))
        with np.load(model / "policy.npz", allow_pickle=False) as arrays:
            self.assertEqual(set(arrays.files), set(manifest["tensors"]) | actor_names)
            self.assertEqual(sum(arrays[k].size for k in actor_names), manifest["actor_parameters"])
            count = 0
            for name, shape in manifest["tensors"].items():
                self.assertTrue(name.endswith((".lora_a", ".lora_b", "_lora_a", "_lora_b")))
                value = arrays[name]
                self.assertEqual(list(value.shape), shape)
                self.assertEqual(value.dtype, np.float32)
                self.assertTrue(np.isfinite(value).all())
                count += value.size
        self.assertEqual(count, 22_118_400)
        self.assertEqual(count, manifest["trainable_parameters"])


if __name__ == "__main__":
    unittest.main()
