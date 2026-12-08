"""Fixed fixtures only: no simulation, rollout, training or external service."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from queue import Queue
import numpy as np
from parking.core import Parking, State
from parking.policies import RemotePi
from parking.visual_data import load_episode


class Contracts(unittest.TestCase):
    def test_timeout_bootstraps_with_real_nominal_not_terminal_zero_padding(self):
        from parking.experiment import make_rl
        state = np.arange(7, dtype=np.float32)
        core = SimpleNamespace(obs=lambda: state)
        # A fixed transition supplied at the backend boundary. No physics runs.
        core.step = lambda command: (state, dict(distance_m=2., success=False,
            collision=False, timeout=True, terminal=False))
        env = make_rl(core, lambda backend: np.array([.3, -.5], np.float32))
        env.base = np.array([.3, -.5], np.float32)
        env.prev_dist = 2.
        env.prev_act = np.zeros(2)
        obs, reward, terminated, truncated, info = env.step(np.zeros(2))
        self.assertFalse(terminated)
        self.assertTrue(truncated)
        np.testing.assert_allclose(obs[-2:], [.3, -.5])
        self.assertAlmostEqual(reward, -4.057, places=5)

    def test_camera_reads_exact_frame_and_converts_bgra_to_rgb(self):
        from parking.carla_backend import CarlaParking
        backend = CarlaParking.__new__(CarlaParking)
        backend.world = SimpleNamespace(tick=lambda: 41)
        backend.queues = [Queue(), Queue()]
        for queue in backend.queues:
            for frame in (40, 41):
                queue.put(SimpleNamespace(frame=frame, timestamp=frame/10,
                    raw_data=bytes([10, 20, 30, 255]), height=1, width=1))
        backend.tick()
        np.testing.assert_array_equal(backend.images()[0][0, 0], [30, 20, 10])
        self.assertEqual(backend.frame, 41)
        self.assertAlmostEqual(backend.timestamp, 4.1)

    def test_parking_output_discards_unlabelled_pretrained_channels(self):
        from parking.visual_data import ParkingOutputs
        raw = np.zeros((10, 32))
        raw[0, :3] = [.25, -.75, 99.]
        result = ParkingOutputs()({"actions": raw})["actions"]
        self.assertEqual(result.shape, (10, 2))
        np.testing.assert_array_equal(result[0], [.25, -.75])

    def test_strict_conversion_rejects_legacy_before_importing_lerobot(self):
        from pi05_pipeline import convert
        with tempfile.TemporaryDirectory() as d:
            image = np.zeros((1, 224, 224, 3), np.uint8)
            np.savez(Path(d)/"episode_1.npz", state=np.zeros((1, 7)),
                     actions=np.zeros((1, 2)), front=image, rear=image)
            with self.assertRaisesRegex(ValueError, "frame and timestamp"):
                convert(Path(d))

    def test_real_body_does_not_collide_with_fictitious_cpu_obstacle(self):
        env = Parking()
        env.side = 1
        env.state = State(np.array([0., 0., 0.]))
        # Deliberately intersects the CPU's right-hand neighbour, but CARLA has
        # already checked its own actual parked bodies and reports no contact.
        body = np.array([[2., -2.], [4., -2.], [4., -1.], [2., -1.]])
        self.assertFalse(env.score(body=body)[1]["collision"])
        self.assertTrue(env.score(body=body, extra_contact=True)[1]["collision"])

    def test_remote_rejects_empty_and_nonfinite_chunks(self):
        policy = RemotePi.__new__(RemotePi)
        image = np.zeros((224, 224, 3), np.uint8)
        env = SimpleNamespace(images=lambda: (image, image), obs=lambda: np.zeros(7))
        for chunk in (np.empty((0, 2)), np.array([[0., 0.], [np.nan, 0.]]), np.zeros((1, 7))):
            policy.policy = SimpleNamespace(infer=lambda obs: {"actions": chunk})
            with self.subTest(shape=chunk.shape), self.assertRaises(ValueError):
                policy(env)

    def test_episode_rejects_dropped_camera_time(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"episode_1.npz"
            image = np.zeros((2, 224, 224, 3), np.uint8)
            np.savez(path, state=np.zeros((2, 7)), actions=np.zeros((2, 2)),
                     front=image, rear=image, frame=np.array([40, 42]),
                     timestamp=np.array([4., 4.2]))
            with self.assertRaises(ValueError):
                load_episode(path)


if __name__ == "__main__":
    unittest.main()
