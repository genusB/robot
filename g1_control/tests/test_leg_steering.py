"""Walking steered by your body: LegSteering's gestures (with MediaPipe-like jitter, and from head and shoulders
alone), the torso's twist for the waist, Controller.camera_walk (the drive pad's heartbeat does not cancel it,
the pad wins while pressed, it stops when stale or ended), and the Teleop loop (spot from the countdown,
march -> walk, the waist follows the twist, the end gesture and ending control stop it)."""
import math
import threading
import time
import unittest
from unittest.mock import patch

import numpy as np

from g1_control import leg_steering as L
from g1_control.controller import CAMERA_WALK_FRESH, ControlError, Controller
from g1_control.tests.fake_sdk import FakeSDK
from g1_control.tests.fake_tracker import person

RATE = 30.0


def body(pose, t, rng=None, hide=()):
    """The fake tracker's person, optionally with webcam-like jitter (measured on MediaPipe with real
    video: knee-difference jitter about 0.02-0.03 torso lengths, turn about 1 degree)."""
    b = dict(person(pose, t), detected=True, time=t)
    if rng is not None:
        b["image"] = (np.array(b["image"]) + rng.normal(0, 2.0, (33, 2))).tolist()        # ~0.02 torso per point
        b["world"] = (np.array(b["world"]) + rng.normal(0, 0.004, (33, 3))).tolist()      # ~1 degree of turn
    if hide:
        b["visibility"] = [0.1 if i in hide else v for i, v in enumerate(b["visibility"])]
    return b


def run(steer, pose, seconds, t0=0.0, **kw):
    """Feed `seconds` of a pose at 30 results/s; returns (velocities, end time)."""
    out, t = [], t0
    for _ in range(int(seconds * RATE)):
        out.append(steer.update(body(pose, t, **kw), t))
        t += 1 / RATE
    return out, t


def calibrated(mirror=False, rng=None):
    steer = L.LegSteering(mirror)
    t = 0.0
    for _ in range(int(RATE)):
        steer.observe(body("stand", t, rng), t)
        t += 1 / RATE
    return steer, t


SEATED = (23, 24, 25, 26, 27, 28, 29, 30, 31, 32)   # a desk webcam: hips and legs out of the picture


class LegSteeringTests(unittest.TestCase):
    def test_each_gesture(self):
        expected = {"stand": (0, 0, 0), "march": (1, 0, 0), "closer": (1, 0, 0), "back": (-1, 0, 0), "left": (0, 1, 0),
                    "turn": (0, 0, 1)}
        for pose, signs in expected.items():
            steer, t = calibrated()
            out, _ = run(steer, pose, 4.0, t)
            self.assertEqual(tuple(int(np.sign(v)) for v in out[-1]), signs, (pose, out[-1], steer.note))
        steer, t = calibrated()
        out, _ = run(steer, "march", 4.0, t)
        self.assertAlmostEqual(out[-1][0], L.MAX_FORWARD * 2 / 1.1 / L.FULL_CADENCE, delta=0.02)   # 1.8 steps/s
        steer, t = calibrated()
        out, _ = run(steer, "turn", 2.0, t)                                       # 30 degrees: half of full speed
        self.assertAlmostEqual(out[-1][2], L.MAX_TURN * (30 - L.TURN_START) / (L.TURN_FULL - L.TURN_START), delta=0.03)
        steer, t = calibrated()
        out, _ = run(steer, "closer", 2.0, t)                                     # 0.5 m closer from 2.5 m: 20 %
        lean = (0.2 - L.DEPTH_START) / (L.DEPTH_FULL - L.DEPTH_START)
        self.assertAlmostEqual(out[-1][0], L.MIN_FORWARD + (L.MAX_FORWARD - L.MIN_FORWARD) * lean, delta=0.02)
        self.assertAlmostEqual(steer.view()["depth"], -0.2, delta=0.01)

    def test_head_and_shoulders_are_enough(self):
        """Sitting at a desk: no hips, no knees. Leaning in, back, aside and turning still steer."""
        for pose, index, sign in (("closer", 0, 1), ("back", 0, -1), ("left", 1, 1), ("turn", 2, 1)):
            steer = L.LegSteering()
            t = 0.0
            for _ in range(int(RATE)):
                steer.observe(body("stand", t, hide=SEATED), t)
                t += 1 / RATE
            out, _ = run(steer, pose, 3.0, t, hide=SEATED)
            self.assertEqual(np.sign(out[-1][index]), sign, (pose, out[-1], steer.note))
            self.assertEqual(steer.view()["fit"], "upper")
        steer, t = calibrated()
        out, _ = run(steer, "stand", 0.5, t, hide=(11, 12))                  # shoulders hidden: stand still
        self.assertEqual(out[-1], [0.0, 0.0, 0.0])
        self.assertFalse(steer.seen)

    def test_walking_waits_for_a_held_lean(self):
        steer, t = calibrated()
        out, t = run(steer, "closer", 0.3, t)                                # a short lean: no walking yet
        self.assertTrue(all(v[0] == 0 for v in out))
        out, t = run(steer, "closer", 1.0, t)
        first = next(i for i, v in enumerate(out) if v[0] > 0)
        self.assertLessEqual((first + 9) / RATE, L.DEPTH_HOLD + 0.25)       # about DEPTH_HOLD after the lean
        out, _ = run(steer, "stand", 1.0, t)                                 # back on the spot: stops
        self.assertEqual(out[-1], [0.0, 0.0, 0.0])

    def test_twist_for_the_waist(self):
        steer, t = calibrated()
        run(steer, "turn", 2.0, t)
        self.assertAlmostEqual(math.degrees(steer.twist()), 30.0, delta=2.0)
        steer, t = calibrated(mirror=True)
        run(steer, "turn", 2.0, t)
        self.assertAlmostEqual(math.degrees(steer.twist()), -30.0, delta=2.0)
        steer, t = calibrated()
        run(steer, "stand", 2.0, t)
        self.assertLess(abs(math.degrees(steer.twist())), 1.0)

    def test_mirror_reflects_sideways_and_turning(self):
        for pose, index in (("left", 1), ("turn", 2)):
            steer, t = calibrated(mirror=True)
            out, _ = run(steer, pose, 2.0, t)
            self.assertLess(out[-1][index], 0, pose)
        steer, t = calibrated(mirror=True)
        self.assertGreater(run(steer, "march", 3.0, t)[0][-1][0], 0)        # forward stays forward
        steer, t = calibrated(mirror=True)
        self.assertGreater(run(steer, "closer", 2.0, t)[0][-1][0], 0)

    def test_marching_starts_after_two_steps_and_stops_after_the_last(self):
        steer, t = calibrated()
        out, t = run(steer, "march", 3.0, t)
        first = next(i for i, v in enumerate(out) if v[0] > 0) / RATE
        self.assertLess(first, 1.0)                                          # the second step comes about 0.55 s in
        self.assertGreater(first, 0.3)                                       # but not on the first lift
        out, _ = run(steer, "stand", 2.0, t)
        stopped = next(i for i, v in enumerate(out) if v[0] == 0) / RATE
        self.assertLessEqual(stopped, L.STEP_TIMEOUT + 0.1)
        self.assertEqual(out[-1], [0.0, 0.0, 0.0])

    def test_one_knee_held_up_is_not_walking(self):
        steer, t = calibrated()
        for _ in range(60):
            b = body("stand", t)
            b["image"][25] = [b["image"][25][0], b["image"][25][1] - 40]       # left knee lifted and kept there
            v = steer.update(b, t)
            t += 1 / RATE
        self.assertEqual(v, [0.0, 0.0, 0.0])

    def test_hidden_knees(self):
        steer, t = calibrated()
        out, t = run(steer, "march", 3.0, t, hide=(25, 26))                  # knees out of the picture: no marching
        self.assertTrue(all(v[0] == 0 for v in out))
        out, t = run(steer, "turn", 2.0, t, hide=(25, 26))                   # but turning still works
        self.assertGreater(out[-1][2], 0)

    def test_calibration_waits_for_enough_samples(self):
        steer = L.LegSteering()
        self.assertEqual(steer.update(body("left", 0.0), 0.0), [0.0, 0.0, 0.0])   # no spot yet: stand
        self.assertIsNone(steer.spot)
        out, _ = run(steer, "stand", 1.0, 0.1)                                 # the spot is taken after the countdown
        self.assertIsNotNone(steer.spot)
        self.assertEqual(out[-1], [0.0, 0.0, 0.0])

    def test_jitter_does_not_move_a_still_person(self):
        for hide in ((), SEATED):
            rng = np.random.default_rng(3)
            steer = L.LegSteering()
            t = 0.0
            for _ in range(int(RATE)):
                steer.observe(body("stand", t, rng, hide), t)
                t += 1 / RATE
            out, t = run(steer, "stand", 20.0, t, rng=rng, hide=hide)
            moving = sum(any(v) for v in out) / len(out)
            self.assertLess(moving, 0.01, (hide, steer.note))
            out, _ = run(steer, "closer", 4.0, t, rng=rng, hide=hide)          # and real moves still get through
            self.assertGreater(out[-1][0], 0.15)

    def test_combined_speed_stays_within_the_console_limit(self):
        steer, t = calibrated()
        self.assertTrue(steer._calibrate())                                  # (otherwise taken on the first update)
        steer.spot["x"] -= 0.2                                               # as if you stood far to your left
        out, _ = run(steer, "march", 3.0, t)
        self.assertGreater(out[-1][1], 0)
        self.assertLessEqual(math.hypot(out[-1][0], out[-1][1]), L.MAX_LINEAR + 1e-6)


class ControllerCameraWalkTests(unittest.TestCase):
    class SimSDK(FakeSDK):
        methods = FakeSDK.methods | {"Ping", "ArmSdk"}

    def setUp(self):
        self.sdk = self.SimSDK(fsm=500)
        self.clock = [100.0]
        self.c = Controller(clock=lambda: self.clock[0])
        with patch("g1_control.controller.SimulatorSDK", return_value=self.sdk):
            self.c.connect("sim", "127.0.0.1")
        self.gen = self.c.arm("browser-0001", {})["generation"]
        self.seq = 0

    def heartbeat(self, velocity=(0.0, 0.0, 0.0)):
        self.seq += 1
        self.c.drive("browser-0001", self.gen, self.seq, list(velocity))

    def sent(self):
        return [args[:3] for method, args in self.sdk.calls if method == "SetVelocity"]

    def test_camera_velocity_and_the_drive_pad(self):
        c = self.c
        c.camera_walk("browser-0001", self.gen, [0.2, 0.0, 0.1])
        self.assertEqual(self.sdk.velocity, [0.2, 0.0, 0.1])
        self.heartbeat()                                                    # the pad's zeros do not stop it
        self.assertEqual(self.sdk.velocity, [0.2, 0.0, 0.1])
        self.heartbeat([0.0, 0.0, -0.3])                                    # pressing the pad wins
        self.assertEqual(self.sdk.velocity, [0.0, 0.0, -0.3])
        self.heartbeat()                                                    # released: back to the camera
        self.assertEqual(self.sdk.velocity, [0.2, 0.0, 0.1])
        calls = len(self.sent())
        c.camera_walk("browser-0001", self.gen, [0.2, 0.0, 0.1])          # unchanged within 0.15 s: no RPC
        self.assertEqual(len(self.sent()), calls)
        self.clock[0] += CAMERA_WALK_FRESH + 0.05                           # the camera went quiet: stale, stop
        self.heartbeat()
        self.assertEqual(self.sdk.velocity, [0.0, 0.0, 0.0])
        c.camera_walk("browser-0001", self.gen, [0.1, 0.0, 0.0])
        c.end_camera_walk()                                                 # control ended: stop
        self.assertEqual(self.sdk.velocity, [0.0, 0.0, 0.0])
        self.assertFalse(c.snapshot()["camera_walk"])
        c.camera_walk("browser-0001", self.gen, [0.1, 0.0, 0.0])
        c.stop("test", disarm=True)                                         # Stop & disarm clears it too
        self.assertIsNone(c.camera_velocity)
        self.assertEqual(self.sdk.velocity, [0.0, 0.0, 0.0])

    def test_rules(self):
        c = self.c
        for bad in ([0.4, 0.0, 0.0], [0.25, 0.25, 0.0], [0.0, 0.0, 0.5], [float("nan"), 0, 0], [0.1, 0.0], "fast"):
            with self.assertRaises(ControlError, msg=bad):
                c.camera_walk("browser-0001", self.gen, bad)
        with self.assertRaises(ControlError):
            c.camera_walk("browser-0002", self.gen, [0.1, 0.0, 0.0])        # another browser
        c.fsm = self.sdk.fsm = 4
        with self.assertRaises(ControlError):
            c.camera_walk("browser-0001", self.gen, [0.1, 0.0, 0.0])        # Lock Stand: no walking
        c.camera_walk("browser-0001", self.gen, [0.0, 0.0, 0.0])            # standing still is fine
        c.fsm = self.sdk.fsm = 500
        c.mode = "robot"
        with self.assertRaises(ControlError):
            c.camera_walk("browser-0001", self.gen, [0.1, 0.0, 0.0])        # simulator only
        c.mode = "sim"
        self.clock[0] += 1.0                                                # the browser's lease ran out
        with self.assertRaises(ControlError):
            c.camera_walk("browser-0001", self.gen, [0.1, 0.0, 0.0])
        self.assertFalse(c.armed)


class TeleopLegsTests(unittest.TestCase):
    class FakeController:
        def __init__(self, fsm=500):
            self.lock = threading.RLock()
            self.armed, self.owner, self.generation, self.mode, self.fsm = True, "browser-0001", "g1", "sim", fsm
            self.walks, self.ended = [], 0

        def camera_walk(self, owner, generation, velocity):
            self.walks.append((list(velocity), time.monotonic()))

        def end_camera_walk(self):
            self.ended += 1

        def arm_sdk(self, *args, **kwargs):
            return True

    def make(self, fsm=500):
        from g1_control import teleop as T
        state = {"pose": "stand", "start": time.time(), "values": [800] * 6}

        def tracker():
            now = time.time()
            hand = {"detected": True, "confidence": 0.9, "time": now, "values": state["values"]}
            return {"body": dict(person(state["pose"], now - state["start"]), detected=True, time=now),
                    "hands": {"left": dict(hand), "right": dict(hand)}}
        controller = self.FakeController(fsm)
        return T, T.Teleop(controller, {}, tracker), controller, state

    def beat(self, teleop, seconds):
        from g1_control import teleop as T
        for _ in range(int(seconds * 10)):
            time.sleep(0.1)
            try:
                teleop.beat("browser-0001", "g1")
            except T.TeleopError:
                return

    def test_march_walks_and_ending_stops(self):
        T, teleop, controller, state = self.make()
        teleop.start("browser-0001", "g1", arms=False, legs=True, countdown=1.2, end_gesture=True)
        self.beat(teleop, 1.0)
        self.assertEqual(controller.walks, [])                              # nothing sent during the countdown
        self.beat(teleop, 0.5)
        status = teleop.status()
        self.assertTrue(status["legs"]["calibrated"], status)                # the spot came from the countdown
        self.assertEqual(status["state"], "streaming")
        state["pose"] = "march"
        self.beat(teleop, 2.5)
        self.assertGreater(controller.walks[-1][0][0], 0.2)
        times = [w[1] for w in controller.walks[-10:]]
        self.assertLess(np.mean(np.diff(times)), 0.2)                        # about every 0.1 s
        self.assertIn("marching", teleop.status()["legs"]["note"])
        state["values"] = [100, 100, 900, 900, 500, 500]                      # the end gesture: stop at once
        self.beat(teleop, 0.4)
        self.assertEqual(controller.walks[-1][0], [0.0, 0.0, 0.0])
        self.beat(teleop, 1.5)
        time.sleep(0.3)
        self.assertFalse(teleop.status()["running"])
        self.assertEqual(teleop.status()["last"]["reason"], "End gesture")
        self.assertEqual(controller.ended, 1)

    def test_lost_body_and_end_control(self):
        T, teleop, controller, state = self.make()
        teleop.start("browser-0001", "g1", arms=False, legs=True, countdown=1.0, end_gesture=False)
        self.beat(teleop, 1.3)
        state["pose"] = "turn"
        self.beat(teleop, 1.0)
        self.assertGreater(controller.walks[-1][0][2], 0.15)                 # 30 degrees: 0.2 rad/s
        teleop.stop("End control")
        time.sleep(0.3)
        self.assertFalse(teleop.status()["running"])
        self.assertEqual(controller.ended, 1)

    def test_torso_turns_the_waist(self):
        T, teleop, controller, state = self.make()
        sent = []
        controller.arm_sdk = lambda owner, generation, q, *args, **kw: sent.append(list(q)) or True
        teleop.start("browser-0001", "g1", arms=True, torso=True, countdown=1.0, end_gesture=False)
        self.beat(teleop, 1.6)
        self.assertLess(abs(sent[-1][T.WAIST]), 0.05)                       # facing the camera: waist straight
        state["pose"] = "turn"
        self.beat(teleop, 1.5)
        self.assertAlmostEqual(sent[-1][T.WAIST], math.radians(30), delta=0.06)
        self.assertAlmostEqual(teleop.status()["waist"], math.radians(30), delta=0.06)
        self.assertEqual(controller.walks, [])                              # the torso alone does not walk
        teleop.stop("End control")
        time.sleep(0.3)
        state["pose"] = "stand"                                             # walking too: the waist turns less
        teleop.start("browser-0001", "g1", arms=True, torso=True, legs=True, countdown=1.0, end_gesture=False)
        self.beat(teleop, 1.6)
        state["pose"] = "turn"
        self.beat(teleop, 1.5)
        self.assertGreater(controller.walks[-1][0][2], 0.15)
        self.assertAlmostEqual(sent[-1][T.WAIST], T.WAIST_WALKING, delta=0.01)
        self.assertTrue(teleop.status()["waist_limited"])
        teleop.stop("End control")
        time.sleep(0.3)
        with self.assertRaises(T.TeleopError):                              # the torso goes with the arms
            teleop.start("browser-0001", "g1", arms=False, torso=True, legs=True, countdown=0)

    def test_legs_need_main_operation_control(self):
        T, teleop, controller, state = self.make(fsm=4)
        with self.assertRaises(T.TeleopError):
            teleop.start("browser-0001", "g1", arms=False, legs=True, countdown=0)
        with self.assertRaises(T.TeleopError):
            teleop.start("browser-0001", "g1", arms=False, legs=False, countdown=0)    # nothing chosen


if __name__ == "__main__":
    unittest.main()
