"""Regression tests for the four camera contract and CARLA braking geometry."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from parking.core import GOAL, rectangle
from parking.policies import RemotePi
from parking.residual import LEGACY, PARKING, residual_command
from parking.safety import predicted_contact, safe_target_speed
from parking.visual_data import CAMERAS, CAMERA_LAYOUT, load_episode
from visual_eval import evaluate


class SurroundTests(unittest.TestCase):
    def test_camera_archive_and_both_inference_paths_agree(self):
        views = tuple(np.full((224, 224, 3), i, np.uint8) for i in range(4))
        state = np.zeros(7, np.float32)
        seen = []

        def infer(obs):
            seen.append(obs)
            return {"actions": np.zeros((10, 2))}

        policy = RemotePi.__new__(RemotePi)
        policy.metadata = {"camera_layout": CAMERA_LAYOUT}
        policy.policy = SimpleNamespace(infer=infer)
        policy(SimpleNamespace(images=lambda: views, obs=lambda: state))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "episode_42.npz"
            fields = dict(state=state[None], actions=np.zeros((1, 2)),
                          frame=[42], timestamp=[4.2])
            np.savez(path, **fields, **{name: image[None] for name, image in zip(CAMERAS, views)})
            self.assertEqual(evaluate([path], infer, surround=True)["frames"], 1)
            for key in seen[0]:
                np.testing.assert_equal(seen[0][key], seen[1][key])
            np.testing.assert_array_equal(seen[0]["observation/lateral_image"][:, :112], 2)
            np.testing.assert_array_equal(seen[0]["observation/lateral_image"][:, 112:], 3)
            np.savez(path, **fields, front=views[0][None], rear=views[1][None])
            with self.assertRaisesRegex(ValueError, "recollect four-view episodes"):
                load_episode(path, require_timing=True, surround=True)

    def test_guard_checks_reverse_and_momentum_during_direction_change(self):
        pose = np.zeros(3)
        body = rectangle([1.17, 0], 0, 4.38, 1.82)
        behind = rectangle([-1.65, 0], 0, .5, 1.)
        self.assertTrue(predicted_contact(pose, body, [behind], 0, 0, -1.3, 0))
        self.assertTrue(predicted_contact(pose, body, [behind], -1.3, 0, .2, 0))
        self.assertFalse(predicted_contact(pose, body, [behind], 0, 0, 1.3, 0))
        self.assertFalse(predicted_contact(pose, body, [behind], 0, 0, -.1, 0))

    def test_guard_accounts_for_front_corner_swing_when_reversing(self):
        pose = np.zeros(3)
        body = rectangle([1.17, 0], 0, 4.38, 1.82)
        adjacent = rectangle([2.85, -1.29], 0, .3, .15)
        self.assertFalse(predicted_contact(pose, body, [adjacent], 0, 0, -1.3, 0))
        self.assertTrue(predicted_contact(pose, body, [adjacent], 0, 0, -1.3, .58))


    def test_guard_slows_if_possible_and_brakes_if_momentum_is_unsafe(self):
        pose = np.zeros(3)
        body = rectangle([1.17, 0], 0, 4.38, 1.82)
        behind = rectangle([-1.65, 0], 0, .5, 1.)
        self.assertEqual(safe_target_speed(pose, body, [behind], 0, 0, -1.3, 0), -.65)
        self.assertEqual(safe_target_speed(pose, body, [behind], -1.3, 0, -1.3, 0), 0)
        self.assertEqual(safe_target_speed(pose, body, [behind], 0, 0, 1.3, 0), 1.3)

    def test_residual_keeps_gear_stop_and_final_approach(self):
        far = GOAL + [2., 0., 0.]
        np.testing.assert_allclose(residual_command([.2, -.04], [1, 1], far, PARKING),
                                   [.30, -.046])
        np.testing.assert_allclose(residual_command([.2, 0], [-1, 1], far, PARKING), [.2, 0])
        np.testing.assert_allclose(residual_command([.2, -.04], [1, 1], GOAL, PARKING),
                                   [.2, -.04])
        np.testing.assert_allclose(residual_command([.2, -.04], [1, 1], GOAL, LEGACY),
                                   [.42, .16])

    def test_sac_environment_uses_the_shared_residual_mapping(self):
        from parking.experiment import make_rl
        pose = GOAL + [2., 0., 0.]
        state = np.zeros(7, np.float32)
        applied = []
        def step(action):
            applied.append(action)
            return state, dict(distance_m=2., success=False, collision=False,
                               timeout=False, terminal=False)
        core = SimpleNamespace(state=SimpleNamespace(q=pose), obs=lambda: state, step=step)
        env = make_rl(core, lambda _: np.array([.2, -.04]), residual_profile=PARKING)
        env.base = np.array([.2, -.04])
        env.prev_dist = 2.
        env.prev_act = np.zeros(2)
        env.step([1, 1])
        np.testing.assert_allclose(applied[0], [.30, -.046])
