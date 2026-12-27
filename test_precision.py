"""Closed-loop contracts for guided control, camera cadence and parking scenarios."""
from pathlib import Path
from queue import Queue
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from parking.carla_backend import CarlaParking
from parking.core import BAY, GOAL, Parking, State, TARGET_CENTER, rectangle
from parking.guided import GuidedPolicy
from parking.precision import final_command
from parking.scenarios import PROFILES, challenge
from parking.report import guided_summary
from parking.verify_run import verify_episode


class FinishTests(unittest.TestCase):
    @staticmethod
    def body(x, y, length=4.78):
        return rectangle(TARGET_CENTER + [x, y], GOAL[2], length, 2.1)

    def test_short_straight_roll_then_brake(self):
        commands = [final_command(GOAL, self.body(0, y), -.20) for y in [.31, .12, .05, .005, -.05]]
        self.assertTrue(all(c[0] == 0.0 for c in commands))
        speeds = [float(c[1]) for c in commands]
        self.assertTrue(-.50 < speeds[0] < speeds[1] < speeds[2] < 0)
        self.assertEqual(speeds[-2:], [0, 0])

    def test_higher_speed_requires_earlier_braking(self):
        body = self.body(0, .02)
        self.assertLess(final_command(GOAL, body, -.12)[1], 0)
        self.assertEqual(final_command(GOAL, body, -.4)[1], 0)
        body = self.body(0, .25)
        self.assertLessEqual(abs(final_command(GOAL, body, -.05)[1]) * 1.35, .46 + 1e-6)

    def test_brake_on_misalignment_or_missing_clearance(self):
        body = self.body(0, .15)
        for q, footprint, speed in (
            (GOAL, self.body(.09, .15), -.15),
            (GOAL, self.body(0, .15, 5.10), -.15),
            (GOAL, self.body(0, .6), -.15),
            (GOAL + [0, 0, .05], body, -.15),
            (GOAL, body, -.7),
            (GOAL, body, .2),
        ):
            with self.subTest(speed=speed, yaw=q[2]):
                np.testing.assert_array_equal(final_command(q, footprint, speed), [0, 0])

    def test_original_score_and_settling_time(self):
        env = Parking()
        env.reset(1)
        env.state.q = GOAL.copy()
        for step in range(6):
            _, info = env.score(body=self.body(0, .12))
            self.assertEqual(info["success"], step == 5)
            self.assertAlmostEqual(info["center_error_m"], .12)
        _, info = env.score(extra_contact=True, body=self.body(0, .12))
        self.assertFalse(info["success"])

    def test_speed_pause_needs_rest_and_clearance_before_resuming(self):
        core = CarlaParking.__new__(CarlaParking)
        core.state = State(GOAL + [0, .15, 0], speed=-.5)
        core.side = 1
        core.precise_stop = core.prevent_collisions = core.reverse = True
        core.finishing = core.hold_brake = core.speed_pause = False
        core.parked = []
        core.contacts = Queue()
        core.ego = SimpleNamespace(apply_control=lambda cmd: None)
        core.c = SimpleNamespace(VehicleControl=SimpleNamespace)
        core.actor_rectangle = lambda _: self.body(0, .15)
        core.tick = core.read_pose = lambda: None
        core.wheel_limit = .7
        with patch("parking.carla_backend.safe_target_speed", return_value=0) as guard:
            for speed in (-.5, -.10):
                core.state.speed = speed
                _, info = core.step([0, -.2])
                self.assertTrue(info["parking_stop"])
                self.assertTrue(core.speed_pause)
                self.assertFalse(core.hold_brake)
            guard.assert_not_called()
            core.state.speed = 0.
            _, info = core.step([0, -.2])
            guard.assert_called_once()
            self.assertTrue(info["safety_brake"])
            self.assertEqual(core.applied_command[1], 0)
        core.actor_rectangle = lambda _: self.body(0, 0)
        core.step([0, -.2])
        self.assertTrue(core.hold_brake)
        core.actor_rectangle = lambda _: self.body(0, .03)
        core.step([0, -.2])
        self.assertEqual(core.applied_command[1], 0)


class CameraCadenceTests(unittest.TestCase):
    def test_each_tick_consumes_the_next_action_and_recomputes_residual(self):
        calls = []
        def predict(core):
            calls.append(core.state.step)
            return np.column_stack([np.arange(10) / 10, np.full(10, -.5)])

        policy = GuidedPolicy(SimpleNamespace(predict_chunk=predict),
                              Path(__file__).parent / "model/policy.npz", replan_every=4)
        seen = []
        policy.residual = lambda obs: seen.append(obs.copy()) or np.zeros(2, np.float32)
        core = Parking()
        core.reset(2)
        controls = []
        for step in range(7):
            core.state.step = step
            core.state.speed = -.05 * step
            core.replan = step == 6
            controls.append(policy(core)[0])
        core.reset(3)
        core.replan = False
        controls.append(policy(core)[0])
        np.testing.assert_allclose(controls, [0, .1, .2, .3, 0, .1, 0, 0])
        self.assertEqual(calls, [0, 4, 6, 0])
        self.assertEqual(len(seen), 8)
        self.assertEqual(len({float(x[4]) for x in seen}), 7)

    def test_replanning_rejects_invalid_horizon(self):
        for interval in (0, 11):
            with self.assertRaises(ValueError):
                GuidedPolicy(None, "unused", replan_every=interval)


class TraceTests(unittest.TestCase):
    def setUp(self):
        self.trace = [dict(policy="guided_sac", seed=1, step=t, measured_mps=0, yaw_after=GOAL[2],
                           contact=False, parking_stop=True, applied_speed=0, precision_stop=True,
                           inside_bay=True, settled_steps=t, safety_brake=False, safety_slowdown=False)
                      for t in range(1, 7)]
        self.row = dict(seed=1, steps=6, success=True, collision=False, timeout=False,
                        parking_stop=True, inside_bay=True, visual_calls=2, heading_deg=0,
                        precision_steps=6, settled_steps=6, safety_brakes=0, safety_slowdowns=0)

    def test_replay_counts_replanning_and_brake_hold(self):
        self.assertEqual(verify_episode(self.row, self.trace, 4), (True, 0))
        self.trace[0].update(parking_stop=False, safety_brake=True)
        self.row["safety_brakes"] = 1
        with self.assertRaisesRegex(ValueError, "visual_calls"):
            verify_episode(self.row, self.trace, 4)
        self.row["visual_calls"] = 3
        self.assertEqual(verify_episode(self.row, self.trace, 4), (False, 0))

    def test_replay_rejects_missing_ticks_and_unsupported_success(self):
        with self.assertRaisesRegex(ValueError, "length"):
            verify_episode(self.row, self.trace[:-1], 4)
        for change in (dict(step=5), dict(measured_mps=.055), dict(contact=True),
                       dict(inside_bay=False), dict(applied_speed=.03), dict(yaw_after=0)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                verify_episode(self.row, self.trace[:-1] + [{**self.trace[-1], **change}], 4)


class ScenarioTests(unittest.TestCase):
    def test_summary_counts_failed_parking_and_rejects_duplicated_scenarios(self):
        first = dict(seed="1", success="True", collision="False", timeout="False",
                     center_error_m="0.01", heading_deg="0.2", steps="176",
                     visual_calls="44", safety_brakes="0", safety_slowdowns="0", parking_stop="True")
        second = dict(first, seed="2", success="False", timeout="True", center_error_m="1.0",
                      steps="230", visual_calls="58", parking_stop="False")
        report = guided_summary([first, second])
        self.assertEqual(report["mean_center_error_m"], .505)
        self.assertEqual(report["visual_calls"], 102)
        self.assertEqual(report["brake_held_at_end"], 1)
        self.assertEqual(report["success_percent"], 50.0)
        with self.assertRaises(ValueError):
            guided_summary([first, first])
        with self.assertRaises(ValueError):
            guided_summary([first, dict(second, success="True")])

    def test_balanced_reproducible_challenge(self):
        for first, count in [(300000, 8), (3000000, 32)]:
            cases = [challenge(seed) for seed in range(first, first + count)]
            for name in PROFILES:
                for side in (-1, 1):
                    self.assertEqual(sum(s.name == name and s.side == side for s in cases), count // 8)
            for seed, scenario in enumerate(cases, start=first):
                self.assertEqual(len(scenario.parked), 2)
                self.assertEqual(scenario.parked, challenge(seed).parked)
                np.testing.assert_array_equal(scenario.start, challenge(seed).start)
                self.assertTrue(all(abs(pose[0]) > BAY[:, 0].max() for _, pose in scenario.parked))
