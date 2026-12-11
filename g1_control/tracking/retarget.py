"""Human hand keypoints -> Inspire RH56DFTP ANGLE_SET values (0..1000 per DOF).

Input: 21 3D keypoints in OpenPose order, as WiLoR and HaMeR output them (MANO joints mapped with
mano_to_openpose): 0 wrist, 1-4 thumb (CMC, MCP, IP, tip), 5-8 index, 9-12 middle, 13-16 ring,
17-20 little (MCP, PIP, DIP, tip). Only angles and ratios are used, so the result does not depend
on where the hand is or how it faces the camera, nor on which hand it is.

Features (radians):
* finger DOFs: total flexion of the finger, the angles at MCP, PIP and DIP summed. At the MCP only
  the bend in the palm's flexion plane counts, so spreading the fingers sideways is ignored;
* thumb bend: flexion at the thumb MCP and IP;
* thumb rotation: angle between the thumb metacarpal (CMC -> MCP) and the palm's line from the
  little-finger knuckle to the index knuckle. Abducted beside the palm it is small; turned across
  the palm it is large.

Each feature maps linearly onto 0..1000 between an "open" value (1000: straight, thumb out) and a
"closed" value (0: curled, thumb across). Defaults are typical human ranges; calibrating with your
open hand replaces all six open values, and with your fist the four fingers' closed values. A fist
is not the thumb's closed extreme: its thumb is only slightly bent and lies along the fingers, and
taking the thumb's range from it squeezed thumb bend so much that any OK sign or pinch saturated it.

These angles cannot know where fingertips end up; contact_assist.py corrects for that (OK sign,
pinch, the thumb across a fist).
"""
import math

import numpy as np

DOF_CHAINS = ((17, 18, 19, 20), (13, 14, 15, 16), (9, 10, 11, 12), (5, 6, 7, 8))  # little, ring, middle, index
THUMB = (1, 2, 3, 4)
# Typical raw feature values for an open hand and a fist (radians); calibration replaces them.
DEFAULT_OPEN = (0.2, 0.2, 0.2, 0.2, 0.35, 0.75)
DEFAULT_CLOSED = (3.2, 3.2, 3.2, 3.0, 1.35, 1.65)
MIN_SPAN = 0.15  # a calibration whose open and closed values are closer than this is refused
CALIBRATED = {"open": range(6), "closed": range(4)}   # a fist calibrates the four fingers, not the thumb


def _unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else v


def _bend(a, b):
    """Angle between two bone directions: 0 when straight."""
    return math.acos(float(np.clip(np.dot(_unit(a), _unit(b)), -1.0, 1.0)))


def hand_axes(points):
    """How the hand is turned: (fingers, across), unit vectors in the keypoints' frame. fingers runs from the wrist
    to the middle knuckle (made square to across), across from the index knuckle to the little knuckle. The
    same for both hands; the console turns the robot's wrist to match them (teleop.py)."""
    p = np.asarray(points, dtype=float).reshape(21, 3)
    across = _unit(p[17] - p[5])
    fingers = p[9] - p[0]
    return _unit(fingers - np.dot(fingers, across) * across), across


def features(points):
    """Six raw features (radians) from 21 keypoints, in Inspire DOF order."""
    p = np.asarray(points, dtype=float).reshape(21, 3)
    across = _unit(p[5] - p[17])    # little knuckle -> index knuckle
    flat = lambda v: v - np.dot(v, across) * across   # drop sideways (abduction) components
    out = []
    for mcp, pip, dip, tip in DOF_CHAINS:
        bones = (p[mcp] - p[0], p[pip] - p[mcp], p[dip] - p[pip], p[tip] - p[dip])
        out.append(_bend(flat(bones[0]), flat(bones[1])) + _bend(bones[1], bones[2]) + _bend(bones[2], bones[3]))
    cmc, mcp, ip, tip = THUMB
    out.append(_bend(p[mcp] - p[cmc], p[ip] - p[mcp]) + _bend(p[ip] - p[mcp], p[tip] - p[ip]))
    out.append(_bend(p[mcp] - p[cmc], across))
    return out


def hand_size(points):
    """Wrist to middle knuckle, the scale used for sanity checks (metres for WiLoR output)."""
    p = np.asarray(points, dtype=float).reshape(21, 3)
    return float(np.linalg.norm(p[9] - p[0]))


class Calibration:
    def __init__(self, open_values=DEFAULT_OPEN, closed_values=DEFAULT_CLOSED):
        self.open, self.closed = list(open_values), list(closed_values)
        self.custom = {"open": False, "closed": False}

    def set(self, which, raw):
        if which not in ("open", "closed") or len(raw) != 6:
            raise ValueError("Calibrate 'open' or 'closed' with six features.")
        other = self.closed if which == "open" else self.open
        dofs = CALIBRATED[which]
        narrow = [i for i in dofs if abs(raw[i] - other[i]) < MIN_SPAN]
        if narrow:
            from ..hand.protocol import DOF_LABELS
            raise ValueError("Open hand and fist look too alike for: " + ", ".join(DOF_LABELS[i] for i in narrow)
                             + ". Hold the pose clearly and try again.")
        target = getattr(self, which)
        for i in dofs:
            target[i] = float(raw[i])
        self.custom[which] = True

    def reset(self):
        self.__init__()

    def values(self, raw):
        """Raw features -> 0..1000 (1000 = open)."""
        out = []
        for r, o, c in zip(raw, self.open, self.closed):
            s = (r - c) / (o - c) if abs(o - c) > 1e-6 else 1.0
            out.append(int(round(min(1.0, max(0.0, s)) * 1000)))
        return out

    def as_dict(self):
        return {"open": [round(v, 3) for v in self.open], "closed": [round(v, 3) for v in self.closed], "custom": dict(self.custom)}


class OneEuro:
    """One-Euro filter (Casiez et al. 2012) per channel: smooth when still, responsive when moving."""

    def __init__(self, channels=6, min_cutoff=1.5, beta=0.01, d_cutoff=1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x = self.dx = None
        self.t = None
        self.channels = channels

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def reset(self):
        self.x = self.dx = self.t = None

    def __call__(self, values, t):
        x = np.asarray(values, dtype=float)
        if self.x is None or t <= self.t:
            self.x, self.dx, self.t = x, np.zeros(self.channels), t
            return x
        dt = t - self.t
        dx = (x - self.x) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        self.dx = a_d * dx + (1 - a_d) * self.dx
        cutoff = self.min_cutoff + self.beta * np.abs(self.dx)
        a = np.array([self._alpha(c, dt) for c in cutoff])
        self.x = a * x + (1 - a) * self.x
        self.t = t
        return self.x
