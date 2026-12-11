"""Fingertip-aware corrections to the hand mapping (retarget.py): contact for OK signs and pinches, and the
thumb across a fist.

retarget.py maps each of your joint angles onto one robot motor. That cannot know where the fingertips end
up, and the RH56DFTP's thumb is built differently from yours. Measured with exact MANO hand poses through
the simulator's hand model (docs/hand.md, "Fingertip assist"):
* an exact human OK sign left the robot's thumb 15.7 mm from its index after calibration, and touching
  only by luck with the default ranges. The robot's thumb meets its index tip only in a small region:
  index 450-500, thumb bend 450-550, thumb rotation 0-150 for tips within 10 mm;
* a human fist's thumb, little bent and lying along the fingers, mapped to bend 603 and rotation 464.
  The robot's thumb stayed half out instead of folding across; its own fist is 300 / 0.

So after the angle mapping, and before smoothing:
* contact: as your thumb tip nears your index tip (from TOUCH_FAR to TOUCH_NEAR hand lengths), the robot's
  index, thumb bend and thumb rotation blend into the nearest of its poses where those tips meet within
  TIP_MM. The poses come from inspire_contacts.json, made by make_contacts.py from the hand model. Not in
  a fist: when your little, ring and middle fingers are curled too, only while your index is still clearly
  open (INDEX_REACH), as when picking something small up. Seen from the back, WiLoR puts a fist's thumb
  near the index tip (0.18 hand lengths), and without this rule the robot's index opened to meet it. The
  index alone cannot tell them apart: WiLoR mapped a palm-side pinch's index to 170 and a fist's to 40-113;
* fist: when your little, ring and middle fingers are curled and your thumb lies over your fingers (its
  tip near their middle joints), the thumb blends to the robot's fist thumb. A thumbs-up, with the thumb
  away from the fist, is left alone, and so are the four fingers.
Distances are in hand lengths (wrist to middle knuckle), so hand size and distance from the camera do not
matter, nor does which hand it is. The robot's thumb cannot reach its middle fingertip (19.6 mm at best in
the model), so only thumb-index contact is assisted.
"""
import json
from pathlib import Path

import numpy as np

TABLE = Path(__file__).with_name("inspire_contacts.json")
TIP_MM = 12.0                       # robot poses whose thumb and index tips are this close count as touching
TOUCH_NEAR, TOUCH_FAR = 0.25, 0.5   # your thumb tip to index tip, in hand lengths: full contact .. none
INDEX_REACH = (250, 150)            # with the other three curled, mapped index value: contact allowed .. not
CURL_FULL, CURL_NONE = 150, 400     # mean value of your little, ring and middle fingers: curled .. not
OVER_NEAR, OVER_FAR = 0.35, 0.6     # your thumb tip to the nearest middle joint of index/middle/ring, hand lengths
#                                     (MANO poses: fist 0.20, point 0.17; thumbs-up 0.69, which must stay up)
FIST_THUMB = (300, 0)               # thumb bend and rotation of the robot's own fist (hand/presets.py "fist")
INDEX, BEND, ROT = 3, 4, 5
THUMB_TIP, INDEX_TIP, PIPS = 4, 8, (6, 10, 14)  # OpenPose keypoints


def _ramp(x, full, none):
    """1 at `full`, 0 at `none`, linear in between (either order)."""
    s = (x - none) / (full - none)
    return float(min(1.0, max(0.0, s)))


class ContactAssist:
    """values = assist(keypoints, values): the corrections above; assist.last holds what it did."""

    def __init__(self, table=TABLE):
        rows = np.array(json.loads(Path(table).read_text(encoding="utf-8"))["fingers"]["index"], float)
        self.targets = rows[rows[:, 3] <= TIP_MM][:, :3]      # (index, thumb bend, thumb rotation)
        self.enabled = True

    def measure(self, points):
        """What the assist reads from your hand: thumb-index gap and thumb-over-fingers distance, in hand lengths."""
        p = np.asarray(points, float).reshape(21, 3)
        length = float(np.linalg.norm(p[9] - p[0]))
        if length < 1e-6:
            return None
        return {"gap": float(np.linalg.norm(p[THUMB_TIP] - p[INDEX_TIP])) / length,
                "over": min(float(np.linalg.norm(p[THUMB_TIP] - p[j])) for j in PIPS) / length}

    def __call__(self, points, values):
        """-> (values, info). info: how strongly each correction applied (0..1) and the measurements."""
        v = np.array(values, float)
        m = self.measure(points)
        if not self.enabled or m is None:
            return [int(round(x)) for x in v], {"pinch": 0.0, "fist": 0.0}
        curled = _ramp(float(np.mean(v[:3])), CURL_FULL, CURL_NONE)     # little, ring and middle
        reach = max(1.0 - curled, _ramp(float(v[INDEX]), *INDEX_REACH))
        pinch = _ramp(m["gap"], TOUCH_NEAR, TOUCH_FAR) * reach
        fist = curled * _ramp(m["over"], OVER_NEAR, OVER_FAR)
        v[BEND:] += fist * (np.array(FIST_THUMB, float) - v[BEND:])
        if pinch > 0:
            now = v[[INDEX, BEND, ROT]]
            target = self.targets[np.argmin(np.sum((self.targets - now) ** 2, axis=1))]
            v[[INDEX, BEND, ROT]] = now + pinch * (target - now)
        info = {"pinch": round(pinch, 2), "fist": round(fist, 2), "gap": round(m["gap"], 2), "over": round(m["over"], 2)}
        return [int(round(min(1000.0, max(0.0, x)))) for x in v], info
