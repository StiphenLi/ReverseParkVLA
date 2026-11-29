import unittest
import numpy as np
from parking.core import Parking,GOAL,footprint,obstacles,overlap,advance,wrap

class ParkingTests(unittest.TestCase):
    def test_geometry(self):
        self.assertFalse(any(overlap(footprint(GOAL),o) for o in obstacles()))
        self.assertTrue(overlap(footprint(GOAL),footprint(GOAL)))
        self.assertLess(advance([0.,0.,0.],-.3,.2)[2],0)
    def test_expert_both_sides(self):
        sides=set()
        for seed in range(7):
            env=Parking();env.reset(seed);sides.add(env.side)
            for _ in range(230):
                _,s=env.step(env.expert())
                if s["terminal"] or s["timeout"]: break
            self.assertTrue(s["success"],s)
        self.assertEqual(sides,{-1,1})
    def test_contact_sticks(self):
        env=Parking();env.reset(8)
        _,s=env.score(extra_contact=True)
        self.assertTrue(s["terminal"] and s["collision"])
        self.assertTrue(env.score()[1]["collision"])
