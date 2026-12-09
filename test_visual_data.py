import tempfile
from pathlib import Path
import unittest
import numpy as np
from visual_eval import evaluate
from parking.visual_data import load_episode

class VisualContract(unittest.TestCase):
    def test_channel_order_and_malformed_observation(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"episode_1.npz"
            image = np.zeros((2,224,224,3), dtype=np.uint8)
            fields = dict(state=np.zeros((2,7)), actions=np.array([[.2,-.4],[.2,-.4]]),
                          front=image,rear=image,frame=np.array([40,41]),timestamp=np.array([4.,4.1]))
            np.savez_compressed(path, **fields)
            def infer(obs):
                self.assertEqual(obs["observation/state"].shape, (7,))
                return {"actions": np.array([[.4,-.8]])}
            report = evaluate([path], infer)
            np.testing.assert_allclose(report["normalized_rmse"], [.2,.4])
            fields["rear"] = image[:1]
            np.savez_compressed(path, **fields)
            with self.assertRaises(ValueError):
                load_episode(path)
