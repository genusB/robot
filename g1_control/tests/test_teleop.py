"""Camera teleoperation: arm retargeting (upright frame, which arms are followed, the robot's joint axes, the
elbow's stop, wrists from your hands' axes, MediaPipe's arm depth rebuilt), the rt/arm_sdk message and its
emulation, Controller.arm_sdk's rules, and the Teleop loop (ramp in, follow, wrists, hand back on lease loss)."""
import math
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from g1_control.controller import ControlError, Controller
from g1_control.tests.fake_sdk import FakeSDK

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "unitree_mujoco" / "unitree_robots" / "g1" / "g1_29dof.xml"
AVAILABLE = MODEL.is_file()


@unittest.skipUnless(AVAILABLE, "needs unitree_mujoco")
class RetargetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from g1_control import teleop
        from g1_control.tests.fake_tracker import BodyModel
        cls.T, cls.body = teleop, BodyModel()
        cls.r = cls.body.r

    def directions(self, angles, mirror=False):
        return self.T.arm_directions(self.body.landmarks(angles), [1.0] * 33, mirror)

    def test_recovers_arm_directions_from_any_start(self):
        rng = np.random.default_rng(1)
        errors = []
        for _ in range(60):
            angles = {}
            for side in self.T.SIDES:
                arm = self.r.arms[side]
                q = rng.uniform(arm["lo"], arm["hi"])
                q[3] = rng.uniform(0.3, arm["hi"][3])
                angles[side] = q
            dirs = self.directions(angles)
            for side in self.T.SIDES:
                q = self.r.retarget(side, *dirs[side], np.zeros(4))
                errors.append(self.r.error(side, q, *dirs[side]))
        self.assertLess(np.percentile(errors, 95), 2.0)

    def test_follows_a_moving_arm_and_respects_limits(self):
        q = np.zeros(4)
        for k in range(50):
            s = k / 49
            angles = {"right": [-1.5 * s, -0.8 * s, 0.4 * s, 0.4 + 0.8 * s], "left": [0.0, 0.3, 0.0, 0.5]}
            dirs = self.directions(angles)
            q = self.r.retarget("right", *dirs["right"], q)
            self.assertLess(self.r.error("right", q, *dirs["right"]), 0.5)
            arm = self.r.arms["right"]
            self.assertTrue(np.all(q >= arm["lo"] - 1e-9) and np.all(q <= arm["hi"] + 1e-9))
        np.testing.assert_allclose(q, [-1.5, -0.8, 0.4, 1.2], atol=0.05)

    def test_mirror_and_hidden_arms(self):
        angles = {"right": [-1.0, -0.6, 0.0, 0.8], "left": [0.0, 0.3, 0.0, 0.5]}
        plain, mirrored = self.directions(angles), self.directions(angles, mirror=True)
        np.testing.assert_allclose(mirrored["left"][0], plain["right"][0] * [1, -1, 1], atol=1e-9)
        visibility = [1.0] * 33
        visibility[self.T.LANDMARK["left"]["elbow"]] = 0.2
        seen = self.T.arm_directions(self.body.landmarks(angles), visibility)
        self.assertEqual(sorted(seen), ["right"])
        targets = self.T.arm_targets(self.r, seen, np.full(17, 0.123))
        np.testing.assert_allclose(targets[3:10], 0.123)          # the hidden left arm keeps its last targets
        np.testing.assert_allclose(targets[1:3], 0.0)             # waist roll and pitch neutral
        self.assertAlmostEqual(targets[0], 0.123)                  # waist yaw: the torso's, kept

    def test_elbow_bend_maps_one_to_one_and_stops_at_straight(self):
        for bend in (0, 30, 60, 90, 120, 145):
            b = math.radians(bend)
            q = self.r.retarget("left", [0, 0, -1.0], [math.sin(b), 0, -math.cos(b)], np.array([0, 0.3, 0, 1.0]))
            self.assertAlmostEqual(q[3], math.pi / 2 - b, delta=0.02, msg=bend)     # elbow pi/2 = straight
        for side in self.T.SIDES:
            self.assertLessEqual(self.r.arms[side]["hi"][3], math.pi / 2)              # never bent backwards

    def test_upright_frame_ignores_a_lean_and_guessed_hips(self):
        """Arms hanging straight down while you lean towards the desk (or MediaPipe puts your hidden hips
        behind you): read as hanging down, not raised forward."""
        w = np.zeros((33, 3))
        w[11], w[12] = [0.18, -0.45, -0.2], [-0.18, -0.45, -0.2]          # shoulders towards the camera...
        w[23], w[24] = [0.1, 0, 0.0], [-0.1, 0, 0.0]                      # ...of the hips: leaning 24 degrees
        w[13], w[14] = w[11] + [0, 0.28, 0], w[12] + [0, 0.28, 0]          # upper arms straight down
        w[15], w[16] = w[13] + [0, 0, -0.25], w[14] + [0, 0, -0.25]        # forearms horizontal, at the camera
        seen = self.T.arm_directions(w, [1.0] * 33)
        for side in self.T.SIDES:
            np.testing.assert_allclose(seen[side][0], [0, 0, -1], atol=1e-9)
            np.testing.assert_allclose(seen[side][1], [1, 0, 0], atol=1e-9)

    def test_which_arms_are_followed(self):
        angles = {"right": [-1.0, -0.6, 0.0, 0.8], "left": [0.0, 0.3, 0.0, 0.5]}
        world, visibility = self.body.landmarks(angles), [0.35] * 33        # in front of you, MediaPipe is unsure
        self.assertEqual(sorted(self.T.arm_directions(world, visibility)), ["left", "right"])
        image = [[320.0, 240.0]] * 33
        image[self.T.LANDMARK["left"]["elbow"]] = [300.0, 478.0]            # your left elbow at the picture's edge
        self.assertEqual(sorted(self.T.arm_directions(world, visibility, image=image, size=[640, 480])), ["right"])
        visibility[self.T.LANDMARK["right"]["wrist"]] = 0.2
        self.assertEqual(sorted(self.T.arm_directions(world, visibility)), ["left"])

    def test_wrist_turns_the_hand_like_yours(self):
        rng = np.random.default_rng(4)
        for side in self.T.SIDES:
            arm = self.r.arms[side]
            for _ in range(20):
                q = rng.uniform(arm["lo"], arm["hi"])
                w = rng.uniform(arm["wrist_lo"] * 0.9, arm["wrist_hi"] * 0.9)
                fingers, across = self.r.hand(side, q, w)
                got = self.r.wrist(side, q, fingers, across, np.zeros(3))
                f2, a2 = self.r.hand(side, q, got)
                self.assertLess(max(self.T.angle_error(f2, fingers), self.T.angle_error(a2, across)), 0.5)
        q = np.zeros(4)                                                      # forearm forward, wrist straight:
        fingers, across = self.r.hand("left", q, np.zeros(3))
        np.testing.assert_allclose(fingers, [1, 0, 0], atol=0.02)          # fingers forward
        np.testing.assert_allclose(across, [0, 0, -1], atol=0.02)          # little finger down (thumb up)
        palm_down = self.r.wrist("left", q, [1, 0, 0], [0, -1, 0], np.zeros(3))   # turn the palm down
        self.assertAlmostEqual(abs(palm_down[0]), math.pi / 2, delta=0.05)          # a wrist roll of 90 degrees
        np.testing.assert_allclose(palm_down[1:], 0.0, atol=0.05)


class ArmSdkMessageTests(unittest.TestCase):
    def test_slots_weight_and_crc(self):
        from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
        from g1_control.connectors.crc import lowcmd_crc
        from g1_control.transport import fill_arm_sdk
        msg = unitree_hg_msg_dds__LowCmd_()
        fill_arm_sdk(msg, [0.1 * i for i in range(17)], 0.75, [60.0] * 17, [1.5] * 17)
        self.assertAlmostEqual(msg.motor_cmd[12].q, 0.0)
        self.assertAlmostEqual(msg.motor_cmd[28].q, 1.6, places=5)
        self.assertEqual((msg.motor_cmd[11].mode, msg.motor_cmd[12].mode, msg.motor_cmd[28].kp), (0, 1, 60.0))
        self.assertAlmostEqual(msg.motor_cmd[29].q, 0.75)
        crc = msg.crc
        msg.crc = 0
        self.assertEqual(crc, lowcmd_crc(msg))


@unittest.skipUnless(AVAILABLE, "needs unitree_mujoco")
class ArmSdkEmulationTests(unittest.TestCase):
    def setUp(self):
        import mujoco
        from g1_control.sim import motion_service as MS
        self.MS = MS
        self.model = mujoco.MjModel.from_xml_path(str(MODEL))
        self.data = mujoco.MjData(self.model)
        self.service = MS.SimMotionService(self.model, self.data, band=None)

    def message(self, q, weight, kp=50.0, kd=1.0):
        cmd = [SimpleNamespace(q=0.0, kp=0.0, kd=0.0) for _ in range(35)]
        for i in range(12, 29):
            cmd[i] = SimpleNamespace(q=q, kp=kp, kd=kd)
        cmd[29].q = weight
        return SimpleNamespace(motor_cmd=cmd)

    def blend(self):
        target, kp, kd = np.zeros(29), np.full(29, 10.0), np.full(29, 1.0)
        self.service._blend_arm_sdk(target, kp, kd, float(self.data.time))
        return target, kp

    def test_weight_blends_in_motion_modes_only_and_decays_when_stale(self):
        s = self.service
        s.note_arm_sdk(self.message(0.4, 0.5))
        s.fsm = 1                                       # Damping Mode: ignored
        target, _ = self.blend()
        self.assertEqual((s.arm_sdk_weight, float(target[20])), (0.0, 0.0))
        s.fsm = 500
        target, kp = self.blend()
        self.assertAlmostEqual(target[20], 0.2)         # halfway between 0 and 0.4
        self.assertAlmostEqual(kp[20], 30.0)
        self.assertEqual(float(target[5]), 0.0)         # legs untouched
        self.data.time += self.MS.ARM_SDK_STALE + 0.3   # no message for a while: decays at 1/s
        self.blend()
        self.assertAlmostEqual(s.arm_sdk_weight, 0.2, places=6)
        s.note_arm_sdk(self.message(float("nan"), 1.0))  # non-finite messages are dropped
        self.assertAlmostEqual(float(s.arm_sdk["q"][0]), 0.4)
        s.note_arm_sdk(self.message(0.1, 7.0, kp=900.0))
        self.assertEqual((s.arm_sdk["weight"], float(s.arm_sdk["kp"][0])), (1.0, self.MS.ARM_SDK_MAX_KP))


class ControllerArmSdkTests(unittest.TestCase):
    class SimSDK(FakeSDK):
        methods = FakeSDK.methods | {"Ping", "ArmSdk"}

    def setUp(self):
        from unittest.mock import patch
        self.sdk = self.SimSDK(fsm=500)
        self.c = Controller()
        with patch("g1_control.controller.SimulatorSDK", return_value=self.sdk):
            self.c.connect("sim", "127.0.0.1")
        self.gen = self.c.arm("browser-0001", {})["generation"]
        self.args = ([0.0] * 17, 1.0, [60.0] * 17, [1.5] * 17)

    def test_rules(self):
        c, args = self.c, self.args
        self.assertTrue(c.arm_sdk("browser-0001", self.gen, *args))
        with self.assertRaises(ControlError):
            c.arm_sdk("browser-0002", self.gen, *args)                       # another browser
        with self.assertRaises(ControlError):
            c.arm_sdk("browser-0001", self.gen, [float("nan")] + [0.0] * 16, *args[1:])
        with self.assertRaises(ControlError):
            c.arm_sdk("browser-0001", self.gen, args[0], 1.0, [500.0] * 17, args[3])
        c.arm_sdk("browser-0001", self.gen, args[0], 0.5, *args[2:])
        with self.assertRaises(ControlError):
            c.arm_sdk(None, None, args[0], 0.8, *args[2:], release=True)      # releasing never raises the weight
        c.stop("test", disarm=True)
        self.assertTrue(c.arm_sdk(None, None, args[0], 0.2, *args[2:], release=True))
        self.assertEqual(c.arm_weight, 0.2)
        c.arm("browser-0001", {})
        c.fsm = self.sdk.fsm = 1
        with self.assertRaises(ControlError):
            c.arm_sdk("browser-0001", c.generation, *args)                     # needs a standing robot
        c.mode = "robot"
        with self.assertRaises(ControlError):
            c.arm_sdk(None, None, args[0], 0.0, *args[2:], release=True)      # simulator only


@unittest.skipUnless(AVAILABLE, "needs unitree_mujoco")
class TeleopLoopTests(unittest.TestCase):
    class FakeController:
        def __init__(self):
            self.lock = threading.RLock()
            self.armed, self.owner, self.generation, self.mode = True, "browser-0001", "g1", "sim"
            self.calls = []

        def arm_sdk(self, owner, generation, q, weight, kp, kd, release=False):
            self.calls.append((list(q), weight, release, time.monotonic()))
            return True

    class FakeHand:
        def __init__(self):
            self.events = []

        def start_stream(self, owner, generation, source=None, countdown=0.0, freeze_on_gesture=False, deadband=6):
            self.deadband = deadband
            self.events.append(("start", generation, source, countdown))

        def stream_beat(self, owner, generation):
            self.events.append(("beat",))

        def stop_stream(self, reason=None):
            self.events.append(("stop",))

        def pause_stream(self, paused):
            self.events.append(("pause", paused))

        def set_stream_deadband(self, deadband):
            self.events.append(("deadband", deadband))

    def test_ramp_follow_and_hand_back(self):
        from g1_control import teleop as T
        from g1_control.tests.fake_tracker import BodyModel
        body_model = BodyModel()
        angles = {"right": [-1.0, -0.5, 0.2, 0.9], "left": [-0.3, 0.8, 0.0, 0.6]}
        world = body_model.landmarks(angles)
        tracker = lambda: {"body": {"detected": True, "time": time.time(), "world": world, "visibility": [0.99] * 33}}
        controller, hands = self.FakeController(), {"left": self.FakeHand(), "right": self.FakeHand()}
        teleop = T.Teleop(controller, hands, tracker, retargeter=body_model.r)
        with self.assertRaises(T.TeleopError):
            teleop.start("browser-0002", "g1")                                   # not the arming browser
        teleop.start("browser-0001", "g1", arms=True, hands={"right": "h1"}, mirror=True, countdown=0, end_gesture=False)
        self.assertEqual(hands["right"].events[0], ("start", "h1", "left", 0))   # mirrored: your left hand
        for _ in range(16):                                                      # 1.6 s of beats
            time.sleep(0.1)
            teleop.beat("browser-0001", "g1")
        status = teleop.status()
        self.assertEqual((status["state"], status["weight"]), ("streaming", 1.0))
        q, weight, release, _ = controller.calls[-1]
        self.assertFalse(release)
        np.testing.assert_allclose(q[3:7], [-1.0, 0.5, -0.2, 0.9], atol=0.05)    # robot left arm = your right, mirrored
        weights = [c[1] for c in controller.calls]
        self.assertTrue(all(b - a <= 1 / (T.RATE * T.RAMP_SECONDS) + 1e-9 for a, b in zip(weights, weights[1:])))
        time.sleep(T.LEASE_SECONDS + T.RAMP_SECONDS + 0.5)                       # no more beats: lease runs out
        self.assertFalse(teleop.status()["running"])
        self.assertIn("renewing", teleop.status()["last"]["reason"])
        tail = [c for c in controller.calls if c[2]]
        self.assertGreater(len(tail), 10)
        self.assertEqual(tail[-1][1], 0.0)
        self.assertTrue(all(b[1] <= a[1] for a, b in zip(tail, tail[1:])))      # releasing only lowers the weight
        self.assertIn(("stop",), hands["right"].events)

    def test_wrists_follow_your_hands(self):
        """With Wrists on, the robot's wrists turn like your hands (WiLoR's axes), mirrored with the arms; a hand
        out of sight holds its wrist; without the option the wrists stay straight."""
        from g1_control import teleop as T
        from g1_control.tests.fake_tracker import BodyModel
        body_model = BodyModel()
        r = body_model.r
        angles = {"right": [-0.6, -0.3, 0.0, 0.3], "left": [-0.6, 0.3, 0.0, 0.3]}
        world = body_model.landmarks(angles)
        wrist = {"right": np.array([0.6, 0.3, -0.2]), "left": np.array([-0.4, -0.2, 0.3])}
        camera = lambda v: [float(v[1]), float(-v[2]), float(-v[0])]      # torso frame -> camera (x right, y down, z away)

        def hand(person_side):                                              # your hand as the robot's would be, unmirrored
            fingers, across = r.hand(person_side, angles[person_side], wrist[person_side])
            return {"detected": True, "time": time.time(), "axes": [camera(fingers), camera(across)]}
        state = {"hands": {"left": hand("left"), "right": hand("right")}}

        def tracker():
            for side, h in state["hands"].items():
                if h.get("detected"):
                    h["time"] = time.time()
            return {"body": {"detected": True, "time": time.time(), "world": world, "visibility": [0.99] * 33},
                    "hands": state["hands"]}
        controller = self.FakeController()
        teleop = T.Teleop(controller, {}, tracker, retargeter=r)
        with self.assertRaises(T.TeleopError):
            teleop.start("browser-0001", "g1", arms=False, wrists=True, countdown=0)
        beat = lambda seconds: [(time.sleep(0.1), teleop.beat("browser-0001", "g1")) for _ in range(int(seconds * 10))]
        teleop.start("browser-0001", "g1", arms=True, wrists=True, countdown=0, end_gesture=False)
        beat(2.5)
        q = np.array(controller.calls[-1][0])
        np.testing.assert_allclose(q[14:17], wrist["right"], atol=0.06)    # robot right wrist = your right hand
        np.testing.assert_allclose(q[7:10], wrist["left"], atol=0.06)
        self.assertEqual(teleop.status()["wrists"], ["left", "right"])
        state["hands"]["right"] = {"detected": False}                       # your right hand leaves the picture
        wrist["left"] = np.array([0.2, -0.5, 0.1])
        state["hands"]["left"] = hand("left")
        beat(2.0)
        q = np.array(controller.calls[-1][0])
        np.testing.assert_allclose(q[14:17], wrist["right"], atol=0.06)    # held
        np.testing.assert_allclose(q[7:10], wrist["left"], atol=0.06)      # followed
        self.assertEqual(teleop.status()["wrists"], ["left"])
        teleop.stop()
        time.sleep(T.RAMP_SECONDS + 0.3)
        controller.calls.clear()
        state["hands"]["right"] = hand("right")
        teleop.start("browser-0001", "g1", arms=True, countdown=0, end_gesture=False)    # Wrists off
        beat(1.5)
        np.testing.assert_allclose(np.array(controller.calls[-1][0])[[7, 8, 9, 14, 15, 16]], 0.0)
        self.assertIsNone(teleop.status()["wrists"])
        teleop.stop()
        time.sleep(T.RAMP_SECONDS + 0.3)

    def test_an_arm_out_of_view_holds(self):
        """With the default One-Euro filter, an arm whose wrist leaves the picture (visibility 0, as NLF marks
        joints at the image border) holds its pose while the other arm keeps following."""
        from g1_control import teleop as T
        from g1_control.tests.fake_tracker import BodyModel
        body_model = BodyModel()
        state = {"angles": {"right": [-1.0, -0.5, 0.2, 0.9], "left": [-0.3, 0.8, 0.0, 0.6]}, "visibility": [0.99] * 33}
        tracker = lambda: {"body": {"detected": True, "time": time.time(), "world": body_model.landmarks(state["angles"]),
                                    "visibility": state["visibility"]}}
        controller = self.FakeController()
        teleop = T.Teleop(controller, {}, tracker, retargeter=body_model.r)
        self.assertEqual(teleop.settings["arm_filter"], 1)
        teleop.start("browser-0001", "g1", arms=True, countdown=0, end_gesture=False)
        beat = lambda seconds: [(time.sleep(0.1), teleop.beat("browser-0001", "g1")) for _ in range(int(seconds * 10))]
        beat(2.0)
        before = np.array(controller.calls[-1][0])
        np.testing.assert_allclose(before[10:14], state["angles"]["right"], atol=0.05)
        visibility = list(state["visibility"])
        visibility[16] = 0.0                                   # your right wrist leaves the picture...
        state["visibility"] = visibility
        state["angles"] = {"right": [-0.2, -0.2, 0.0, 0.3], "left": [-0.8, 0.5, 0.0, 1.0]}   # ...while both arms move
        beat(2.5)
        after = np.array(controller.calls[-1][0])
        np.testing.assert_allclose(after[10:14], before[10:14], atol=0.02)                  # the right arm held
        np.testing.assert_allclose(after[3:7], state["angles"]["left"], atol=0.05)          # the left one followed
        self.assertEqual(teleop.status()["arm_modes"], {"left": "follow", "right": "hold"})
        teleop.stop()
        time.sleep(T.RAMP_SECONDS + 0.3)
        self.assertFalse(teleop.status()["running"])


@unittest.skipUnless(AVAILABLE, "needs unitree_mujoco")
class StartEndControlTests(unittest.TestCase):
    """Start control counts down before anything is sent; peace signs with both hands end it."""

    def test_countdown_then_end_gesture(self):
        from g1_control import teleop as T
        from g1_control.tests.fake_tracker import BodyModel
        body_model = BodyModel()
        world = body_model.landmarks({"right": [-1.0, -0.5, 0.2, 0.9], "left": [-0.3, 0.8, 0.0, 0.6]})
        pose = {"values": [800] * 6}

        def tracker():
            now = time.time()
            hand = {"detected": True, "confidence": 0.9, "time": now, "values": pose["values"]}
            return {"body": {"detected": True, "time": now, "world": world, "visibility": [0.99] * 33},
                    "hands": {"left": dict(hand), "right": dict(hand)}}
        controller, hands = TeleopLoopTests.FakeController(), {"left": TeleopLoopTests.FakeHand(), "right": TeleopLoopTests.FakeHand()}
        teleop = T.Teleop(controller, hands, tracker, retargeter=body_model.r)
        started = time.monotonic()
        teleop.start("browser-0001", "g1", arms=True, hands={"left": "h1"}, countdown=1.0)
        self.assertEqual(hands["left"].events[0][3], 1.0)                 # the hand counts down too
        self.assertEqual(teleop.status()["state"], "countdown")
        beat = lambda seconds: [(time.sleep(0.1), teleop.beat("browser-0001", "g1")) for _ in range(int(seconds * 10))]
        beat(0.8)
        self.assertGreater(teleop.status()["countdown"], 0)
        self.assertEqual(controller.calls, [])                            # nothing sent during the countdown
        beat(1.7)
        self.assertGreater(controller.calls[0][3] - started, 0.95)
        self.assertEqual(teleop.status()["weight"], 1.0)
        frozen = controller.calls[-1][0]
        pose["values"] = [100, 100, 900, 900, 500, 500]                   # peace signs, both hands
        beat(0.5)
        status = teleop.status()
        self.assertTrue(status["running"] and status["ending"] > 0 and status["state"].startswith("ending"))
        self.assertIn(("pause", True), hands["left"].events)
        np.testing.assert_allclose(controller.calls[-1][0], frozen, atol=1e-9)   # the arms froze
        for _ in range(15):                                               # keep control alive until the gesture ends it
            time.sleep(0.1)
            try:
                teleop.beat("browser-0001", "g1")
            except T.TeleopError:
                break
        time.sleep(T.RAMP_SECONDS + 0.3)
        self.assertFalse(teleop.status()["running"])
        self.assertEqual(teleop.status()["last"]["reason"], "End gesture")
        self.assertEqual(controller.calls[-1][1], 0.0)
        self.assertIn(("stop",), hands["left"].events)

    def test_dropping_the_gesture_resumes(self):
        from g1_control.tracking.gestures import END_SECONDS, EndGesture, both_hands_peace, peace_sign
        self.assertTrue(peace_sign([100, 200, 900, 950, 0, 0]))
        for values in ([900] * 6, [0] * 6, [100, 100, 100, 900, 500, 500], [900, 100, 900, 900, 0, 0]):
            self.assertFalse(peace_sign(values), values)          # open, fist, point, three
        now = time.time()
        hand = {"detected": True, "confidence": 0.9, "time": now, "values": [100, 100, 900, 900, 0, 0]}
        self.assertTrue(both_hands_peace({"hands": {"left": hand, "right": hand}}, now))
        self.assertFalse(both_hands_peace({"hands": {"left": hand}}, now))                         # one hand is not enough
        self.assertFalse(both_hands_peace({"hands": {"left": hand, "right": dict(hand, confidence=0.2)}}, now))
        self.assertFalse(both_hands_peace({"hands": {"left": hand, "right": hand}}, now + 1.0))     # stale
        clock = [0.0]
        g = EndGesture(clock=lambda: clock[0])
        both = {"hands": {"left": hand, "right": hand}}
        g.update(both, now)
        clock[0] = 0.2
        g.update({"hands": {}}, now)                                 # a short dropout keeps the hold
        self.assertTrue(g.holding)
        clock[0] = END_SECONDS + 0.01
        g.update(both, now)
        self.assertTrue(g.done)
        clock[0] = 5.0
        g.update({"hands": {}}, now)                                 # dropped for longer: starts over
        self.assertFalse(g.holding)


class StabilizerTests(unittest.TestCase):
    """The robot's arm ignores jitter within the interval, follows real moves, and holds once you are still."""

    @staticmethod
    def direction(degrees):
        a = np.radians(degrees)
        return np.array([math.cos(a), math.sin(a), 0.0])

    def test_jitter_is_held_and_moves_are_followed(self):
        from g1_control.teleop import SETTLE_SECONDS, Stabilizer, angle_error
        settings = {"interval_deg": 8.0, "smoothing_s": 0.2}
        s = Stabilizer(settings)
        rng = np.random.default_rng(3)
        t = 0.0
        held, moved = s.update("left", self.direction(0), self.direction(90), t)
        self.assertTrue(moved)
        changes = 0
        for _ in range(150):                                    # 6 s of +-5 degree noise at 25 Hz: still
            t += 0.04
            _, moved = s.update("left", self.direction(rng.uniform(-5, 5)), self.direction(90 + rng.uniform(-5, 5)), t)
            changes += moved
        self.assertEqual(changes, 0)
        self.assertEqual(s.mode("left"), "hold")
        for k in range(50):                                     # a real move: 60 degrees in 2 s
            t += 0.04
            held, moved = s.update("left", self.direction(60 * (k + 1) / 50), self.direction(90), t)
        self.assertEqual(s.mode("left"), "follow")
        for _ in range(int((SETTLE_SECONDS + 1.0) / 0.04)):     # then still again
            t += 0.04
            held, moved = s.update("left", self.direction(60), self.direction(90), t)
        self.assertEqual(s.mode("left"), "hold")
        self.assertLess(angle_error(held[0], self.direction(60)), 1.0)   # it caught up before holding
        settings["interval_deg"] = 0.0                          # live change: no interval, every sample moves
        settings["smoothing_s"] = 0.0
        t += 0.04
        self.assertTrue(s.update("left", self.direction(61), self.direction(90), t)[1])

    def test_one_euro_smooths_follows_and_holds(self):
        """The default arm filter: steadier than the raw directions when still, catches up after a move, and
        settles on an arm's last seen directions while it is out of view."""
        from g1_control.teleop import DEFAULT_SETTINGS, OneEuroArms, angle_error
        d = self.direction
        f = OneEuroArms(dict(DEFAULT_SETTINGS))
        rng = np.random.default_rng(4)
        t, raw, out = 0.0, [], []
        for _ in range(150):                                    # 5 s still at 30 frames/s, 3 degree noise
            t += 1 / 30
            u = d(rng.normal(0, 3))
            (su, _), moved = f.update("left", u, d(90 + rng.normal(0, 3)), t)
            self.assertTrue(moved)
            raw.append(angle_error(u, d(0)))
            out.append(angle_error(su, d(0)))
        self.assertLess(np.mean(out[30:]), np.mean(raw[30:]) / 3)
        self.assertEqual(f.mode("left"), "follow")
        for k in range(30):                                     # a 60 degree move in 1 s
            t += 1 / 30
            f.update("left", d(60 * (k + 1) / 30), d(90), t)
        for _ in range(15):                                     # half a second later it has nearly caught up
            t += 1 / 30
            (su, _), _ = f.update("left", d(60), d(90), t)
        self.assertLess(angle_error(su, d(60)), 5.0)
        for _ in range(60):                                     # out of view for 2 s: settles on the last seen pose
            t += 1 / 30
            (su, sf), _ = f.hold("left", t)
        self.assertEqual(f.mode("left"), "hold")
        self.assertLess(max(angle_error(su, d(60)), angle_error(sf, d(90))), 0.5)
        t += 1.0                                                # back after a gap: starts from the new reading
        (su, _), _ = f.update("left", d(-30), d(90), t)
        self.assertLess(angle_error(su, d(-30)), 1e-6)

    def test_depth_fix_rebuilds_depth_from_lengths(self):
        """A forearm pointing towards the camera with noisy depth: the rebuilt depth keeps the right sign
        and size, from its image-plane length and the arm's own length (learnt while it lay flat)."""
        from g1_control.teleop import DepthFix
        rng = np.random.default_rng(5)
        fix = DepthFix()

        def body(forearm):
            w = np.zeros((33, 3))
            w[11], w[12], w[23], w[24] = [0.18, -0.45, 0], [-0.18, -0.45, 0], [0.1, 0, 0], [-0.1, 0, 0]
            w[13], w[14] = w[11] + [0.05, 0.25, 0], w[12] + [-0.05, 0.25, 0]
            w[15], w[16] = w[13] + forearm, w[14] + [-0.25, 0, 0]
            return w
        for _ in range(40):                                       # the forearm sideways, flat to the camera
            fix.correct(body(np.array([0.25, 0.0, 0.0]) + rng.normal(0, 0.01, 3)))
        true = np.array([0.1, 0.0, -np.sqrt(0.25 ** 2 - 0.1 ** 2)])   # then towards the camera (z < 0)
        rebuilt, raw = [], []
        for _ in range(40):
            noisy = true + [0, 0, rng.normal(0, 0.08)]
            out = fix.correct(body(noisy))
            rebuilt.append(out[15][2] - out[13][2]); raw.append(noisy[2])
        self.assertLess(abs(np.median(rebuilt) - true[2]), 0.03)
        self.assertLess(np.std(rebuilt), np.std(raw) / 2)
        self.assertTrue(all(z < 0 for z in rebuilt))

    def test_arm_depth_restores_a_flattened_elbow_bend(self):
        """MediaPipe makes a forearm pointing at the camera too flat (too little depth): rebuilt from its picture
        length and the arm's own length, the elbow bend comes back."""
        from g1_control.teleop import ArmDepth, angle_error
        focal, depth = 500.0, 0.8                                            # a desk webcam, you 0.8 m away
        rng = np.random.default_rng(6)

        def body(forearm, flatten):
            w = np.zeros((33, 3))
            for i, p in {0: [0, -0.62, -0.05], 2: [0.03, -0.66, -0.03], 5: [-0.03, -0.66, -0.03], 7: [0.07, -0.64, 0.02],
                         8: [-0.07, -0.64, 0.02], 9: [0.02, -0.57, -0.04], 10: [-0.02, -0.57, -0.04],
                         11: [0.18, -0.45, 0], 12: [-0.18, -0.45, 0], 23: [0.1, 0, 0], 24: [-0.1, 0, 0]}.items():
                w[i] = p
            w[13], w[14] = w[11] + [0.02, 0.27, 0.0], w[12] + [-0.02, 0.27, 0.0]
            w[15], w[16] = w[13] + forearm, w[14] + [-0.25, 0, 0]
            image = np.array([[320 + focal * p[0] / (depth + p[2]), 240 + focal * p[1] / (depth + p[2])] for p in w])
            seen = w.copy()
            seen[15, 2] = seen[13, 2] + flatten * (w[15, 2] - w[13, 2]) + rng.normal(0, 0.01)
            return seen, image
        fix = ArmDepth()
        for _ in range(40):                                                   # the forearm sideways, flat to the camera
            fix.correct(*body(np.array([0.25, 0.0, 0.0]), 1.0), [1.0] * 33)
        true = 0.25 * np.array([0.0, 0.35, -0.94]) / np.linalg.norm([0.0, 0.35, -0.94])   # then at the camera, a bit down
        bend = lambda p: angle_error(p[13] - p[11], p[15] - p[13])
        truth = bend(body(true, 1.0)[0])
        before, after = [], []
        for _ in range(20):
            seen, image = body(true, 0.3)                                     # MediaPipe: a third of the depth
            out = fix.correct(seen, image, [1.0] * 33)
            before.append(abs(bend(seen) - truth)); after.append(abs(bend(out) - truth))
        self.assertGreater(np.median(before), 20)
        self.assertLess(np.median(after), np.median(before) / 2)

    def test_settings_are_checked(self):
        from g1_control.teleop import TeleopError, check_settings
        self.assertEqual(check_settings({"interval_deg": 5, "hand_interval": 30.0}), {"interval_deg": 5.0, "hand_interval": 30})
        self.assertEqual(check_settings({"arm_depth": 1}), {"arm_depth": 1})
        self.assertEqual(check_settings({"arm_filter": 0, "cutoff_hz": 2}), {"arm_filter": 0, "cutoff_hz": 2.0})
        for bad in ({"interval_deg": 90}, {"smoothing_s": -1}, {"speed": 3}, {"hand_interval": float("nan")}, {"arm_depth": 2},
                    {"arm_filter": 2}, {"cutoff_hz": 0}, {"cutoff_hz": True}):
            with self.assertRaises(TeleopError):
                check_settings(bad)


if __name__ == "__main__":
    unittest.main()
