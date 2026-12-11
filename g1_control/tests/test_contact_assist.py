"""Fingertip assist (tracking/contact_assist.py) on MANO hand poses (tests/data/mano_hand_poses.json),
checked in the simulator's own hand model: an OK sign or pinch makes the robot's thumb and index tips
meet, a fist and a point fold its thumb across, and open, relaxed and thumbs-up hands are left alone.
Also: fist calibration no longer narrows the thumb, the switch, and the contact table against the model."""
import json
import math
import unittest
from pathlib import Path

import numpy as np

from g1_control.tracking import contact_assist as A
from g1_control.tracking.retarget import Calibration, features

DATA = Path(__file__).with_name("data") / "mano_hand_poses.json"
POSES = {k: np.array(v) for k, v in json.loads(DATA.read_text(encoding="utf-8"))["poses"].items()}
ROOT = Path(__file__).resolve().parents[2]
HAND_MODEL = (ROOT / "xr_teleoperate" / "assets" / "inspire_hand").is_dir()


def calibrations():
    calibrated = Calibration()
    calibrated.set("open", features(POSES["open"]))
    calibrated.set("closed", features(POSES["fist"]))
    return {"default": Calibration(), "calibrated": calibrated}


class AssistTests(unittest.TestCase):
    def setUp(self):
        self.assist = A.ContactAssist()

    def run_pose(self, name, cal):
        base = cal.values(features(POSES[name]))
        out, info = self.assist(POSES[name], base)
        return base, out, info

    def test_ok_and_pinch_go_to_touching_robot_poses(self):
        table = {tuple(r[:3]): r[3] for r in json.loads(A.TABLE.read_text())["fingers"]["index"]}
        for label, cal in calibrations().items():
            for name in ("ok", "pinch"):
                base, out, info = self.run_pose(name, cal)
                self.assertEqual(info["pinch"], 1.0, (label, name, info))
                self.assertLessEqual(table[tuple(out[3:])], A.TIP_MM, (label, name, out))   # tips meet in the robot
                self.assertEqual(out[:3], base[:3])                                          # other fingers untouched

    def test_fist_and_point_fold_the_thumb_thumbs_up_does_not(self):
        for label, cal in calibrations().items():
            base, out, info = self.run_pose("fist", cal)
            self.assertEqual((out[:4], tuple(out[4:]), info["fist"]), ([0, 0, 0, 0], A.FIST_THUMB, 1.0), label)
            base, out, info = self.run_pose("point", cal)
            self.assertEqual(tuple(out[4:]), A.FIST_THUMB, label)
            self.assertGreater(out[3], 850)                                                  # the index still points
            base, out, info = self.run_pose("thumbs_up", cal)
            self.assertEqual((out, info["fist"], info["pinch"]), (base, 0.0, 0.0), label)

    def test_a_fist_with_the_thumb_near_the_index_tip_stays_a_fist(self):
        """Seen from the back, WiLoR put a fist's thumb near the index tip: the curled index must not open."""
        k = POSES["fist"].copy()
        length = np.linalg.norm(k[9] - k[0])
        k[4] = k[8] + (k[4] - k[8]) / np.linalg.norm(k[4] - k[8]) * 0.2 * length
        base = Calibration().values(features(k))
        self.assertLess(base[3], A.INDEX_REACH[1])
        out, info = self.assist(k, base)
        self.assertEqual(info["pinch"], 0.0)
        self.assertEqual(out[:4], base[:4])
        # What the tracker mapped a fist seen from the back to, end to end: index 113, thumb near its tip.
        seen = [78, 40, 98, 113, 0, 956]
        out, info = self.assist(k, seen)
        self.assertEqual(info["pinch"], 0.0)
        self.assertEqual(out[:4], seen[:4])

    def test_pinch_with_the_other_fingers_curled_or_open(self):
        """A pinch is still a pinch with the other three curled (index clearly open), and with them open even
        when the index reads low (WiLoR mapped a palm-side pinch's index to 170)."""
        k = POSES["fist"].copy()
        length = np.linalg.norm(k[9] - k[0])
        k[4] = k[8] + (k[4] - k[8]) / np.linalg.norm(k[4] - k[8]) * 0.2 * length
        out, info = self.assist(k, [80, 60, 90, 400, 300, 500])
        self.assertEqual(info["pinch"], 1.0)
        self.assertIn(tuple(out[3:]), {tuple(int(x) for x in t) for t in self.assist.targets})
        out, info = self.assist(k, [960, 950, 940, 170, 180, 815])
        self.assertEqual(info["pinch"], 1.0)
        self.assertEqual(info["fist"], 0.0)

    def test_open_and_relaxed_hands_are_left_alone(self):
        for cal in calibrations().values():
            for name in ("open", "relaxed"):
                base, out, info = self.run_pose(name, cal)
                self.assertEqual(out, base, name)

    def test_switch_off(self):
        self.assist.enabled = False
        base = Calibration().values(features(POSES["ok"]))
        self.assertEqual(self.assist(POSES["ok"], base), (base, {"pinch": 0.0, "fist": 0.0}))

    def test_position_size_and_handedness_do_not_matter(self):
        c, s = math.cos(0.9), math.sin(0.9)
        rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
        for name in ("ok", "fist", "thumbs_up"):
            base = Calibration().values(features(POSES[name]))
            expected = self.assist(POSES[name], base)[0]
            moved = 1.3 * POSES[name] @ rot.T + [0.2, -0.4, 0.9]        # turned, moved, a bigger hand
            mirrored = POSES[name] * [-1, 1, 1]                          # a left hand
            for variant in (moved, mirrored):
                self.assertEqual(self.assist(variant, Calibration().values(features(variant)))[0], expected, name)

    def test_blends_in_as_the_thumb_approaches(self):
        """Between TOUCH_FAR and TOUCH_NEAR the correction grows smoothly (no jump into the pinch)."""
        k = POSES["open"].copy()
        base = Calibration().values(features(k))
        length = np.linalg.norm(k[9] - k[0])
        weights = []
        for gap in np.linspace(0.6, 0.15, 10):
            k2 = k.copy()
            direction = (k[4] - k[8]) / np.linalg.norm(k[4] - k[8])
            k2[4] = k[8] + direction * gap * length                     # only the thumb tip moves
            weights.append(self.assist(k2, base)[1]["pinch"])
        self.assertEqual(weights[0], 0.0)
        self.assertEqual(weights[-1], 1.0)
        self.assertTrue(all(b >= a for a, b in zip(weights, weights[1:])))
        self.assertTrue(any(0 < w < 1 for w in weights))

    def test_fist_thumb_is_the_robots_fist_preset(self):
        from g1_control.hand.presets import BY_ID
        fist = BY_ID["fist"]
        self.assertEqual(tuple(fist["steps"][-1]["angles"][4:]), A.FIST_THUMB)


class CalibrationTests(unittest.TestCase):
    def test_a_fist_calibrates_the_fingers_not_the_thumb(self):
        cal = Calibration()
        thumb_closed = cal.closed[4:]
        cal.set("closed", features(POSES["fist"]))
        self.assertEqual(cal.closed[4:], thumb_closed)
        self.assertNotEqual(cal.closed[:4], Calibration().closed[:4])
        cal.set("open", features(POSES["open"]))
        ok = cal.values(features(POSES["ok"]))
        self.assertGreater(ok[4], 0)               # the OK sign's thumb bend no longer saturates


class TrackerSwitchTests(unittest.TestCase):
    def test_status_and_control(self):
        from g1_control.tracking.wilor_service import Tracker
        t = Tracker(body=False)
        self.assertTrue(t.status()["assist"])
        self.assertFalse(t.control({"assist": False})["assist"])
        self.assertTrue(t.control({"assist": True})["assist"])
        with self.assertRaises(ValueError):
            t.control({"assist": "yes"})


@unittest.skipUnless(HAND_MODEL, "needs xr_teleoperate's hand model")
class TableTests(unittest.TestCase):
    def test_table_matches_the_hand_model(self):
        from g1_control.tracking.make_contacts import GAP_MM, HandPoser, gaps
        poser = HandPoser()
        thumb, index = poser.link("thumb_distal"), poser.link("index_intermediate")
        rows = json.loads(A.TABLE.read_text())["fingers"]["index"]
        for v, bend, rot, tips in rows[:: max(1, len(rows) // 25)]:
            closest, tip_mm = gaps(poser, thumb, index, [1000, 1000, 1000, v, bend, rot])
            self.assertLess(closest, GAP_MM)
            self.assertAlmostEqual(tip_mm, tips, delta=0.2)
        # And the robot's OK preset is one of the tip-to-tip poses.
        closest, tip_mm = gaps(poser, thumb, index, [1000, 1000, 1000, 500, 550, 150])
        self.assertLess(closest, GAP_MM)
        self.assertLess(tip_mm, A.TIP_MM)


if __name__ == "__main__":
    unittest.main()
