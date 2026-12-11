"""Camera hand control: retargeting maths, MANO conversion, and the console's streaming safety gates.

Runs in the console's environment (numpy only); the WiLoR GPU part is checked by hand, see docs/hand.md.
"""
import math
import pickle
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path

import numpy as np

from g1_control.hand.controller import STREAM_LEASE, HandController, HandError
from g1_control.tests.test_hand import FakeHand, serve
from g1_control.tracking.retarget import Calibration, OneEuro, features, hand_axes


def synthetic_hand(finger_flex=(0.0, 0.0, 0.0, 0.0), thumb_bend=0.0, thumb_out=0.6):
    """21 OpenPose keypoints of a right hand: palm along +y, fingers bending towards -z.
    finger_flex: total flexion (rad) per finger little..index, split evenly over MCP, PIP, DIP."""
    p = np.zeros((21, 3))
    knuckles = {17: -0.03, 13: -0.01, 9: 0.01, 5: 0.03}   # x of each finger's MCP
    for (mcp, flex) in zip((17, 13, 9, 5), finger_flex):
        p[mcp] = [knuckles[mcp], 0.09, 0.0]
        angle, point = 0.0, p[mcp].copy()
        for k, length in enumerate((0.045, 0.028, 0.022)):
            angle += flex / 3
            point = point + length * np.array([0.0, math.cos(angle), -math.sin(angle)])
            p[mcp + 1 + k] = point
    # Thumb: metacarpal leaves the wrist at `thumb_out` from the palm's index->little line.
    p[1] = [0.02, 0.02, 0.0]
    direction = np.array([math.cos(thumb_out), math.sin(thumb_out), 0.0])
    p[2] = p[1] + 0.04 * direction
    bend_axis_dir = direction.copy()
    for k, length in enumerate((0.032, 0.028)):
        a = thumb_bend / 2 * (k + 1)
        d = math.cos(a) * bend_axis_dir + math.sin(a) * np.array([0, 0, -1.0])
        p[3 + k] = p[2 + k] + length * d
    return p


class RetargetTests(unittest.TestCase):
    def test_features_measure_flexion(self):
        straight = features(synthetic_hand())
        curled = features(synthetic_hand(finger_flex=(3.0, 3.0, 3.0, 3.0), thumb_bend=1.2))
        for dof in range(4):
            self.assertLess(straight[dof], 0.1)
            self.assertAlmostEqual(curled[dof], 3.0, delta=0.05)
        self.assertLess(straight[4], 0.05)
        self.assertAlmostEqual(curled[4], 1.2, delta=0.05)

    def test_spreading_fingers_is_not_bending(self):
        hand = synthetic_hand()
        spread = hand.copy()
        for mcp, angle in ((5, 0.25), (17, -0.25)):  # index and little fan out in the palm plane
            c, s_ = math.cos(angle), math.sin(angle)
            for k in range(1, 4):
                d = hand[mcp + k] - hand[mcp]
                spread[mcp + k] = hand[mcp] + np.array([c * d[0] - s_ * d[1], s_ * d[0] + c * d[1], d[2]])
        np.testing.assert_allclose(features(spread)[:4], features(hand)[:4], atol=0.02)

    def test_thumb_rotation_and_invariance(self):
        out, across = features(synthetic_hand(thumb_out=0.4))[5], features(synthetic_hand(thumb_out=1.6))[5]
        self.assertGreater(across, out + 0.8)
        # Rotating and moving the whole hand changes nothing.
        hand = synthetic_hand(finger_flex=(1.0, 2.0, 0.5, 2.5), thumb_bend=0.6)
        c, s = math.cos(0.7), math.sin(0.7)
        rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
        moved = hand @ rot.T + np.array([0.3, -0.2, 0.5])
        np.testing.assert_allclose(features(hand), features(moved), atol=1e-9)

    def test_hand_axes_turn_with_the_hand_not_the_fingers(self):
        fingers, across = hand_axes(synthetic_hand())           # palm along +y, index at +x, little at -x
        np.testing.assert_allclose(fingers, [0, 1, 0], atol=1e-9)
        np.testing.assert_allclose(across, [-1, 0, 0], atol=1e-9)
        curled = hand_axes(synthetic_hand(finger_flex=(3.0, 3.0, 3.0, 3.0), thumb_bend=1.2))
        np.testing.assert_allclose(np.concatenate(curled), np.concatenate((fingers, across)), atol=1e-9)   # a fist: same
        c, s = math.cos(0.7), math.sin(0.7)
        rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
        turned = hand_axes(synthetic_hand() @ rot.T + [0.3, -0.2, 0.5])
        np.testing.assert_allclose(turned[0], rot @ fingers, atol=1e-9)
        np.testing.assert_allclose(turned[1], rot @ across, atol=1e-9)

    def test_calibration_maps_open_to_1000_and_fist_to_0(self):
        cal = Calibration()
        open_raw = features(synthetic_hand(thumb_out=0.5))
        fist_raw = features(synthetic_hand(finger_flex=(3.1,) * 4, thumb_bend=1.3, thumb_out=1.5))
        cal.set("open", open_raw)
        cal.set("closed", fist_raw)
        self.assertEqual(cal.values(open_raw), [1000] * 6)
        self.assertEqual(cal.values(fist_raw)[:4], [0] * 4)        # a fist calibrates the four fingers;
        self.assertEqual(cal.closed[4:], Calibration().closed[4:])   # the thumb keeps its closed range
        half = cal.values(features(synthetic_hand(finger_flex=(1.55,) * 4)))
        self.assertTrue(all(400 < v < 600 for v in half[:4]), half)
        with self.assertRaisesRegex(ValueError, "too alike"):
            cal.set("closed", open_raw)

    def test_one_euro_smooths_noise_and_follows_steps(self):
        f, rng = OneEuro(channels=1), np.random.default_rng(1)
        noisy = [f([500 + rng.normal(0, 40)], i / 30)[0] for i in range(60)]
        self.assertLess(np.std(noisy[30:]), 25)
        stepped = [f([900], 2 + i / 30)[0] for i in range(30)]
        self.assertGreater(stepped[-1], 850)


class ManoConversionTests(unittest.TestCase):
    def test_chumpy_arrays_become_plain_numpy(self):
        from g1_control.tracking.setup_wilor import clean_mano
        fake = types.ModuleType("chumpy.ch")

        class Ch:
            def __init__(self, x):
                self.x = x

            def __getstate__(self):
                return {"x": self.x, "_dirty": True}
        Ch.__module__, Ch.__qualname__ = "chumpy.ch", "Ch"
        fake.Ch = Ch
        sys.modules["chumpy"], sys.modules["chumpy.ch"] = types.ModuleType("chumpy"), fake
        try:
            folder = Path(tempfile.mkdtemp())
            source = folder / "MANO_RIGHT.pkl"
            source.write_bytes(pickle.dumps({"v_template": np.zeros((778, 3)), "shapedirs": Ch(np.ones((778, 3, 10))),
                                             "f": np.zeros((1538, 3), dtype=np.uint32)}, protocol=2))
        finally:
            del sys.modules["chumpy"], sys.modules["chumpy.ch"]
        clean_mano(source, folder / "clean.pkl")
        data = pickle.loads((folder / "clean.pkl").read_bytes())
        self.assertIsInstance(data["shapedirs"], np.ndarray)
        self.assertEqual(data["shapedirs"].shape, (778, 3, 10))
        # The official MANO_RIGHT.pkl stores shapedirs as a chumpy Select of 10 out of 20 components.
        fake_reorder = types.ModuleType("chumpy.reordering")

        class Select:
            def __init__(self, a, idxs, shape):
                self.a, self.idxs, self.shape = a, idxs, shape

            def __getstate__(self):
                return {"a": self.a, "idxs": self.idxs, "preferred_shape": self.shape, "_dirty_vars": {"a"}}
        Select.__module__, Select.__qualname__ = "chumpy.reordering", "Select"
        fake_reorder.Select = Select
        full = np.arange(778 * 3 * 20, dtype=np.float64).reshape(778, 3, 20)
        idxs = np.arange(full.size).reshape(full.shape)[:, :, :10].ravel()
        sys.modules.update({"chumpy": types.ModuleType("chumpy"), "chumpy.ch": fake, "chumpy.reordering": fake_reorder})
        try:
            source.write_bytes(pickle.dumps({"v_template": np.zeros((778, 3)),
                                             "shapedirs": Select(Ch(full), idxs, (778, 3, 10))}, protocol=2))
        finally:
            for name in ("chumpy", "chumpy.ch", "chumpy.reordering"):
                del sys.modules[name]
        clean_mano(source, folder / "clean.pkl")
        data = pickle.loads((folder / "clean.pkl").read_bytes())
        np.testing.assert_array_equal(data["shapedirs"], full[:, :, :10])
        bad = folder / "evil.pkl"
        bad.write_bytes(pickle.dumps({"v_template": eval}))
        with self.assertRaises(pickle.UnpicklingError):
            clean_mano(bad, folder / "x.pkl")


class StreamingTests(unittest.TestCase):
    def setUp(self):
        self.hand = FakeHand()
        self.server = serve(self.hand)
        self.clock = [100.0]
        self.track = {"detected": True, "values": [500, 600, 700, 800, 900, 1000], "confidence": 0.9, "time": time.time()}
        self.tracker_up = True

        def tracker():
            if not self.tracker_up:
                raise OSError("tracker down")
            self.track["time"] = time.time()
            left = dict(self.track, values=[100, 200, 300, 400, 500, 600] if self.track["values"] == [500, 600, 700, 800, 900, 1000]
                        else self.track["values"])
            return {"tracking": dict(self.track), "hands": {"left": left, "right": dict(self.track)}}
        self.c = HandController(store=Path(tempfile.mkdtemp()) / "m.json", clock=lambda: self.clock[0], tracker=tracker)
        self.c.connect("sim", "127.0.0.1", self.server.server_address[1])
        self.token = self.c.enable("browser-0001")["generation"]

    def tearDown(self):
        self.c.disconnect()
        self.server.shutdown()
        self.server.server_close()

    def angle_writes(self):
        return [w[1] for w in self.hand.writes if w[0] == "ANGLE_SET"]

    def run_for(self, seconds, beat=True):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            if beat:
                self.c.stream_beat("browser-0001", self.token)
            time.sleep(0.05)

    def test_streams_tracked_values_while_held(self):
        self.c.start_stream("browser-0001", self.token)
        self.run_for(0.4)
        self.assertEqual(self.angle_writes()[-1], [500, 600, 700, 800, 900, 1000])
        self.track["values"] = [0, 0, 0, 0, 300, 0]
        self.run_for(0.3)
        self.assertEqual(self.angle_writes()[-1], [0, 0, 0, 0, 300, 0])
        self.assertEqual(self.c.snapshot()["stream"]["state"], "streaming")

    def test_no_writes_without_a_confident_fresh_hand(self):
        self.c.start_stream("browser-0001", self.token)
        for change, state in (({"detected": False}, "no hand"), ({"confidence": 0.2}, "unsure"), ({"values": None}, "no keypoints")):
            self.track.update(detected=True, confidence=0.9, values=[500] * 6)
            self.track.update(change)
            before = len(self.angle_writes())
            self.run_for(0.3)
            self.assertEqual(len(self.angle_writes()), before, state)
            self.assertIn(state, self.c.snapshot()["stream"]["state"])
        self.tracker_up = False
        before = len(self.angle_writes())
        self.run_for(0.2)
        self.assertEqual(len(self.angle_writes()), before)

    def test_releasing_the_button_stops_streaming(self):
        self.c.start_stream("browser-0001", self.token)
        self.run_for(0.2)
        self.clock[0] += STREAM_LEASE + 0.1    # no beat within the stream lease
        time.sleep(0.2)
        self.assertIsNone(self.c.snapshot()["stream"])
        with self.assertRaises(HandError):
            self.c.stream_beat("browser-0001", self.token)

    def test_live_hand_needs_confirmation_and_owner(self):
        with self.assertRaises(HandError):
            self.c.start_stream("browser-0002", self.token)
        self.c.target = "g1_right"   # pretend this connection were a live hand
        with self.assertRaisesRegex(HandError, "confirmation"):
            self.c.start_stream("browser-0001", self.token)
        self.c.start_stream("browser-0001", self.token, live_ok=True)
        self.c.hold()                  # Stop ends streaming too
        self.assertIsNone(self.c.snapshot()["stream"])

    def test_countdown_then_end_gesture(self):
        self.c.start_stream("browser-0001", self.token, countdown=2.0, end_gesture=True)
        self.run_for(0.3)
        self.assertEqual(self.angle_writes(), [])                     # counting down: nothing written
        self.assertGreater(self.c.snapshot()["stream"]["countdown"], 1.0)
        for _ in range(10):                                           # 2 s pass, beats keep renewing
            self.clock[0] += 0.2
            self.run_for(0.06)
        self.run_for(0.3)
        self.assertEqual(self.angle_writes()[-1], [500, 600, 700, 800, 900, 1000])
        writes = len(self.angle_writes())
        self.track["values"] = [100, 100, 900, 900, 0, 0]             # peace signs (both hands share the fake values)
        self.run_for(0.3)
        self.assertEqual(len(self.angle_writes()), writes)            # frozen: the robot hand does not copy the gesture
        self.assertTrue(self.c.snapshot()["stream"]["state"].startswith("ending"))
        for _ in range(6):                                            # hold it for 1.2 s
            self.clock[0] += 0.2
            try:
                self.run_for(0.1)
            except HandError:                                         # the gesture ended it: beats are refused
                break
        time.sleep(0.15)
        self.assertIsNone(self.c.snapshot()["stream"])
        self.assertIn("End gesture", self.c.snapshot()["stream_last"]["reason"])
        with self.assertRaises(HandError):
            self.c.start_stream("browser-0001", self.token, countdown=60)

    def test_freeze_on_gesture_never_writes_the_peace_sign(self):
        self.c.start_stream("browser-0001", self.token, freeze_on_gesture=True)
        self.run_for(0.3)
        writes = len(self.angle_writes())
        self.track["values"] = [100, 100, 900, 900, 0, 0]
        self.run_for(0.4)
        self.assertEqual(len(self.angle_writes()), writes)
        self.assertEqual(self.c.snapshot()["stream"]["state"], "paused")       # still running, just frozen

    def test_hand_interval_ignores_small_changes(self):
        self.c.start_stream("browser-0001", self.token, deadband=50)
        self.run_for(0.3)
        first = self.angle_writes()[-1]
        self.track["values"] = [v + 30 if v < 970 else v for v in self.track["values"]]   # within the interval
        self.run_for(0.8)                                              # longer than the 0.5 s refresh
        self.assertTrue(all(w == first for w in self.angle_writes()))  # re-sent, never nudged
        self.track["values"] = [v - 200 for v in self.track["values"]]                       # a real change
        self.run_for(0.3)
        self.assertNotEqual(self.angle_writes()[-1], first)
        self.c.set_stream_deadband(0)
        with self.assertRaises(HandError):
            self.c.start_stream("browser-0001", self.token, deadband=500)

    def test_stream_can_follow_one_of_your_hands(self):
        with self.assertRaises(HandError):
            self.c.start_stream("browser-0001", self.token, source="middle")
        self.c.start_stream("browser-0001", self.token, source="left")
        self.run_for(0.4)
        self.assertEqual(self.angle_writes()[-1], [100, 200, 300, 400, 500, 600])


class NlfBodyTests(unittest.TestCase):
    """NLF's joints in the tracker's body layout, and the edge freeze (no GPU needed)."""

    def test_joints_become_landmarks_and_border_joints_are_not_visible(self):
        from g1_control.teleop import arm_directions
        from g1_control.tracking.nlf_body import body_from_joints
        j3, j2 = np.zeros((24, 3)), np.full((24, 2), 300.0)
        j3[1], j3[2] = [100, 0, 2500], [-100, 0, 2500]           # SMPL hips, mm in the camera frame
        j3[16], j3[17] = [180, -450, 2500], [-180, -450, 2500]   # shoulders (the person's left is at +x)
        j3[18], j3[19] = [430, -450, 2500], [-430, -450, 2500]   # elbows
        j3[20], j3[21] = [680, -450, 2500], [-680, -450, 2500]   # wrists
        j2[21] = [2.0, 300.0]                                    # the right wrist at the image's border
        body = body_from_joints(j3, j2, 640, 480, 12.5)
        world, visibility = np.array(body["world"]), body["visibility"]
        self.assertEqual((world.shape, len(visibility), len(body["image"]), body["time"]), ((33, 3), 33, 33, 12.5))
        np.testing.assert_allclose(world[11], [0.18, -0.45, 0.0])          # hip-centred metres, MediaPipe's slot
        np.testing.assert_allclose(world[16], [-0.68, -0.45, 0.0])
        self.assertEqual([visibility[i] for i in (11, 12, 13, 14, 15, 16, 23, 24)], [1, 1, 1, 1, 1, 0, 1, 1])
        self.assertEqual(visibility[0], 1.0)                                # SMPL's head, in the nose's slot
        self.assertEqual(visibility[1], 0.0)                                # slots NLF does not fill
        self.assertEqual(body["size"], [640, 480])
        self.assertEqual(sorted(arm_directions(world, visibility)), ["left"])  # teleop holds the right arm

    def test_box_follows_the_joints(self):
        from g1_control.tracking.nlf_body import EDGE_MARGIN, in_picture, keypoint_box, pick
        box = keypoint_box(np.array([[100.0, 50.0], [300.0, 450.0]]), 0.9, 640, 480)
        np.testing.assert_allclose(box, [60, 0, 280, 480, 0.9], rtol=1e-6)    # padded by a fifth, clipped
        boxes = np.array([[0, 0, 100, 200, 0.9], [400, 0, 100, 200, 0.8]], np.float32)
        self.assertEqual(pick(boxes), 0)
        self.assertEqual(pick(boxes, previous_centre=np.array([450.0, 100.0])), 1)  # stays with the operator
        margin = EDGE_MARGIN * 640
        inside = in_picture(np.array([[margin + 0.5, 240], [margin - 0.5, 240], [320, 480 - margin + 0.5], [np.nan, 1]]), 640, 480)
        self.assertEqual(inside.tolist(), [True, False, False, False])


class CameraStallTests(unittest.TestCase):
    """A camera that stops delivering real frames (e.g. after the PC slept) is noticed, its frames are not used,
    and it is reopened."""

    def test_watch_rules(self):
        from g1_control.tracking.wilor_service import MAX_GAP, STALL_SECONDS, CameraWatch
        w = CameraWatch()
        w.opened(0.0)
        t = 0.0
        while t < 5.0:                                     # a healthy camera: 30 frames per second
            t += 1 / 30
            self.assertTrue(w.frame(t))
            self.assertFalse(w.stalled(t))
        t += MAX_GAP + 0.1                                 # a stale buffer, long after the last frame
        self.assertFalse(w.frame(t))
        for _ in range(3):                                 # one more each second: stalled within STALL_SECONDS
            t += 1.0
            w.frame(t)
        self.assertTrue(w.stalled(t))
        w.opened(t)                                        # reopened: not stalled before it had a chance
        self.assertFalse(w.stalled(t + STALL_SECONDS - 0.1))
        self.assertTrue(w.stalled(t + STALL_SECONDS))      # nothing at all arrived: stalled (retry the open)

    def test_camera_loop_reopens_a_stalled_camera(self):
        try:
            import cv2  # noqa: F401
        except ImportError:
            self.skipTest("needs OpenCV")
        from unittest import mock
        from g1_control.tracking import wilor_service as W
        opened = []

        class Capture:
            """Camera 0: healthy at first, then one stale frame a second (the state after sleep); reopened: healthy."""
            def __init__(self, index, api=None):
                opened.append(time.monotonic())
                self.n, self.broken_after = 0, (20 if len(opened) == 1 else None)

            def set(self, *_):
                return True

            def isOpened(self):
                return True

            def read(self):
                self.n += 1
                stale = self.broken_after is not None and self.n > self.broken_after
                time.sleep(1.0 if stale else 1 / 30)
                return True, np.full((4, 4, 3), 255 if stale else self.n % 200, np.uint8)

            def release(self):
                pass

        tracker = W.Tracker(body=None)
        with mock.patch("cv2.VideoCapture", Capture):
            import threading
            threading.Thread(target=tracker._camera_loop, daemon=True).start()
            time.sleep(0.5)
            self.assertIsNotNone(tracker.frame)                         # healthy: frames are published
            deadline = time.monotonic() + 8
            used_stale = False
            while time.monotonic() < deadline and len(opened) < 2:
                frame = tracker.frame
                used_stale |= frame is not None and int(frame[0, 0, 0]) == 255
                time.sleep(0.05)
            self.assertEqual(len(opened), 2)                            # reopened by itself
            self.assertFalse(used_stale)                                # stale frames never reached the models
            self.assertIn("stalled", tracker.status()["error"])
            time.sleep(0.6)                                             # healthy again: the error clears
            self.assertIsNone(tracker.status()["error"])
            self.assertEqual(tracker.status()["camera_reopens"], 1)
            self.assertGreater(tracker.status()["camera_fps"], 2.0)


class TrackerCalibrationTests(unittest.TestCase):
    """The tracker service's per-hand calibration (no camera or model needed)."""

    def test_calibrates_the_hands_in_view(self):
        from g1_control.tracking.wilor_service import Tracker
        t = Tracker(body=False)
        now = time.time()
        t.hands = {"left": {"detected": False}, "right": {"detected": True, "time": now}}
        for _ in range(6):
            t.recents["right"].append([0.3, 0.3, 0.3, 0.3, 0.5, 0.6])
        with self.assertRaisesRegex(ValueError, "Hold your hand"):
            t.control({"calibrate": "open", "side": "left"})
        status = t.control({"calibrate": "open", "side": "both"})        # only the right hand is in view
        self.assertTrue(status["calibrations"]["right"]["custom"]["open"])
        self.assertFalse(status["calibrations"]["left"]["custom"]["open"])
        self.assertTrue(t.control({"calibrate": "reset", "side": "both"})["calibrations"]["right"]["custom"]["open"] is False)
        for bad in ({"calibrate": "wide"}, {"calibrate": "open", "side": "middle"}):
            with self.assertRaises(ValueError):
                t.control(bad)

    def test_body_results_within_one_clock_tick(self):
        """Windows' monotonic clock ticks every ~16 ms: two body results with the same time must not
        stop body tracking (it once died with ZeroDivisionError on its second frame)."""
        from collections import deque
        from unittest import mock
        from g1_control.tracking.wilor_service import Tracker
        t = Tracker(body=False)
        times = deque(maxlen=30)
        with mock.patch("time.monotonic", return_value=100.0):
            for _ in range(3):
                t._body_done({"detected": False, "time": time.time()}, 99.99, times)
        self.assertEqual(t.body_fps, 0.0)
        with mock.patch("time.monotonic", return_value=100.1):
            t._body_done({"detected": False, "time": time.time()}, 100.05, times)
        self.assertAlmostEqual(t.body_fps, 30.0, places=3)                 # 3 intervals in 0.1 s


if __name__ == "__main__":
    unittest.main()
