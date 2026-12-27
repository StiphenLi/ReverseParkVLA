"""Regression tests for the bounded residual and its inference contract."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from parking.core import Parking
from parking.guided import FEATURES, LIMIT, GuidedPolicy, corrected, observation
from parking.train_guided import GuidedSAC, teacher_target


class GuidedTests(unittest.TestCase):
    def test_preview_and_control_bounds(self):
        core = Parking()
        for seed in range(4):
            core.reset(seed)
            for nominal in ([0.3, -0.6], [-0.9, -0.1], [1, -1]):
                state = observation(core, nominal)
                self.assertEqual(state.shape, (FEATURES,))
                np.testing.assert_allclose(state[:7], core.obs())
                np.testing.assert_allclose(state[7:9], nominal)
                self.assertTrue(np.isfinite(state).all())
                for intent in ([-1, -1], [1, 1], [0, 0]):
                    actual = corrected(nominal, intent)
                    self.assertLessEqual(actual[1], 0)
                    self.assertTrue((np.abs(actual) <= 1).all())
                    self.assertTrue((np.abs(actual - nominal) <= LIMIT + 1e-6).all())

    def test_export_uses_only_the_learned_mean(self):
        torch.manual_seed(0)
        model = GuidedSAC(128)
        core = Parking()
        core.reset(22)
        nominal = np.array([-0.22, -0.8], np.float32)
        state = observation(core, nominal)
        truth = model.actor(torch.from_numpy(state)).detach().numpy()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "residual.npz"
            model.actor.export(path)
            controller = GuidedPolicy(lambda _: nominal, path)
            with patch.object(
                core, "expert", side_effect=AssertionError("Expert called during inference")
            ):
                np.testing.assert_allclose(controller(core), corrected(nominal, truth), atol=1e-6)

    def test_corrective_labels_never_change_the_state(self):
        core = Parking()
        core.reset(23)
        before = core.state.q.copy()
        base = np.array([0, -0.2], np.float32)
        label = teacher_target(core, base)
        self.assertTrue((np.abs(label) <= 1).all())
        np.testing.assert_array_equal(before, core.state.q)


if __name__ == "__main__":
    unittest.main()
