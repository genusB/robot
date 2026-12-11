"""Walking steered by your body in front of the camera, and your torso's twist for the robot's waist
(camera teleoperation, simulator only). Works from your head and shoulders alone, as a desk webcam sees
you; your hips and knees are used when they are in the picture.

Everything is measured against where and how you were at the end of the 3-2-1 countdown, your "spot"
(the median of the last CALIBRATION_SECONDS of the countdown):
* lean or step towards the camera and stay there: the robot walks forward, faster the further you are
  from your spot (MIN_FORWARD at DEPTH_START, MAX_FORWARD at DEPTH_FULL). Lean or step back: it walks
  backward (up to MAX_BACK). Come back to your spot to stop;
* lean or step to your left or right: it sidesteps that way (up to SIDE_SPEED);
* turn your shoulders to the left or right: it turns that way, from TURN_START degrees, at MAX_TURN from
  TURN_FULL degrees. With Torso on, the robot's waist also follows your twist at once (twist());
* march on the spot, lifting your knees in turn, when the camera sees your knees: it walks forward too.
  Quicker steps walk faster (MAX_FORWARD at FULL_CADENCE steps per second); it starts after MIN_STEPS
  alternating steps and stops STEP_TIMEOUT after your last step.
With mirror on, sideways, turning and the twist are reflected, like the arms.

How far you are from the camera (depth) comes from how big you look. The tracker's 3D landmarks (MediaPipe
world landmarks or NLF, in metres, camera-aligned) of your face, shoulders and, when seen, hips are fitted to
their positions in the picture with one scale (weak perspective, least squares about their centre): metres
per pixel, which grows in proportion to your distance and does not change when you turn (3D and picture
foreshorten together). Divided by its value at your spot, it is your distance as a share of the spot's:
0.9 = 10 % closer. Measured on real video with ground truth (docs/robot-hands.md, the Panoptic benchmark
clips), this fit followed true distance changes far better than single body parts or the picture alone,
which moves with every arm raise and bend.
Sideways is your shoulders' centre in the picture, as a share of its width, corrected for distance (a
person off-centre who leans in also moves outwards in the picture).

Inputs are MediaPipe-style body landmarks from the tracker (also what tracking/nlf_body.py produces):
"image" positions in pixels, "world" positions (x right, y down, z away from the camera), "visibility",
and "size" (the picture's width and height). Without clear shoulders nothing moves.
"""
import math
from collections import deque

import numpy as np

from .tracking.retarget import OneEuro

SHOULDERS, HIPS, KNEES = (11, 12), (23, 24), (25, 26)          # MediaPipe landmarks: (left, right)
FACE = (0, 2, 5, 7, 8, 9, 10)                                   # nose, eyes, ears, mouth corners
FIT_POINTS = {"upper": FACE + SHOULDERS, "full": FACE + SHOULDERS + HIPS}   # the distance fit, without / with hips
MIN_FIT_POINTS = 3                 # NLF has no face points: its head and shoulders are three
MIN_VISIBILITY = 0.5
MIN_SHOULDERS_PX = 20.0            # a smaller person in the picture is not one we can measure
DEFAULT_SIZE = (640, 480)

CALIBRATION_SECONDS = 1.0          # the spot: the last second of the countdown
CALIBRATION_MIN = 5                # samples needed; if the countdown had fewer, the first ones after it
FILTER_SAMPLES = 5                 # median over the last few samples for distance, sideways and turn
KNEE_SAMPLES = 3                   # and a shorter one for the knees, which move fast

DEPTH_START, DEPTH_STOP, DEPTH_FULL = 0.12, 0.07, 0.25    # distance change, share of the spot's distance
DEPTH_HOLD = 0.4                                          # s past DEPTH_START before walking starts
SIDE_START, SIDE_STOP, SIDE_FULL = 0.06, 0.04, 0.14       # sideways, share of the picture's width
TURN_START, TURN_FULL = 20.0, 40.0                        # degrees of shoulder twist
MAX_FORWARD, MIN_FORWARD = 0.3, 0.1                       # m/s
MAX_BACK, MIN_BACK = 0.15, 0.08
SIDE_SPEED, MIN_SIDE = 0.15, 0.08
MAX_TURN = 0.4                                            # rad/s
MAX_LINEAR = 0.3                                          # the console's limit for forward and sideways together
TWIST_CUTOFF_HZ, TWIST_BETA = 1.0, 0.03                   # One-Euro filter on the twist for the waist

LIFT, LOWER = 0.15, 0.07           # knee height difference in torso lengths: lifted / back down
MIN_STEPS = 2                      # alternating steps before marching walks
STEP_WINDOW = 2.5                  # s of steps used for the cadence
STEP_TIMEOUT = 1.0                 # s after the last step: stop
FULL_CADENCE = 2.0                 # steps/s for full speed


def _visible(visibility, ids):
    return all(visibility[i] >= MIN_VISIBILITY for i in ids)


def _ramp(x, start, full):
    return min(1.0, max(0.0, (x - start) / (full - start)))


def _yaw(world, hips):
    """How far the person is turned to their left, in degrees: from the depth difference between the left
    and right shoulder (and hip, when seen)."""
    w = np.asarray(world, float)
    angles = []
    for left, right in (SHOULDERS, HIPS) if hips else (SHOULDERS,):
        v = w[left] - w[right]
        angles.append(math.degrees(math.atan2(v[2], v[0])))
    return float(np.mean(angles))


def fit_scale(world, image, visibility, points):
    """Metres per pixel from fitting the visible `points`' 3D landmarks (x, y) to the picture with one scale
    about their centre; None if fewer than MIN_FIT_POINTS are visible."""
    sel = [i for i in points if visibility[i] >= MIN_VISIBILITY]
    if len(sel) < MIN_FIT_POINTS:
        return None
    w, p = world[sel, :2], image[sel]
    w, p = w - w.mean(axis=0), p - p.mean(axis=0)
    across = float((w * p).sum())
    return float((w * w).sum()) / across if across > 1e-9 else None


def measure(body):
    """The numbers steering needs from one body result, or None if the shoulders are not clear."""
    if not body or not body.get("detected"):
        return None
    vis, image = body.get("visibility") or [], body.get("image") or []
    if len(vis) < 27 or len(image) < 27 or not _visible(vis, SHOULDERS):
        return None
    p = np.asarray(image, float)
    if np.linalg.norm(p[11] - p[12]) < MIN_SHOULDERS_PX:
        return None
    world = body.get("world")
    w = np.asarray(world, float) if world is not None and len(world) >= 27 else None
    width = float((body.get("size") or DEFAULT_SIZE)[0])
    hips = _visible(vis, HIPS)
    scales = {}
    if w is not None:
        for name, points in FIT_POINTS.items():
            if name == "full" and not hips:
                continue
            scale = fit_scale(w, p, vis, points)
            if scale is not None and scale > 0:
                scales[name] = scale                                  # metres per pixel: grows with distance
    out = {"scales": scales, "x": float((p[11][0] + p[12][0]) / 2 / width - 0.5),   # + = right in the picture
           "yaw": _yaw(w, hips) if w is not None else None, "knees": None}
    if hips and _visible(vis, KNEES):
        torso = float(np.linalg.norm((p[11] + p[12]) / 2 - (p[23] + p[24]) / 2))
        if torso >= MIN_SHOULDERS_PX:
            # Each knee's height below its hip, in torso lengths; a lifted knee is higher (smaller image y).
            out["knees"] = float(((p[26][1] - p[24][1]) - (p[25][1] - p[23][1])) / torso)
    return out


class LegSteering:
    """Turns body results into a walking velocity [forward m/s, left m/s, turn left rad/s] and a waist twist."""

    def __init__(self, mirror=False):
        self.mirror = mirror
        self.calibration = deque()          # (t, measurement) during the countdown
        self.spot = None
        self.recent = deque(maxlen=FILTER_SAMPLES)
        self.knees = deque(maxlen=KNEE_SAMPLES)
        self.lifted = None                  # "left", "right" or None (both down)
        self.last_side = None
        self.steps = deque()
        self.depth_sign = self.side_sign = 0
        self.depth_since = None             # when the distance last went past DEPTH_START
        self.velocity = [0.0, 0.0, 0.0]
        self.twist_filter = OneEuro(channels=1, min_cutoff=TWIST_CUTOFF_HZ, beta=TWIST_BETA)
        self.twist_deg = 0.0                # filtered shoulder twist from the spot, the robot's way round
        self.note = "stand on your spot"
        self.seen = False                   # the last result had clear shoulders
        self.view_values = {}

    # ---------------------------------------------------------------- the spot
    def observe(self, body, t):
        """A body result during the countdown: remembered for the spot."""
        m = measure(body)
        if m is not None:
            self.calibration.append((t, m))
        while self.calibration and t - self.calibration[0][0] > CALIBRATION_SECONDS:
            self.calibration.popleft()

    def _calibrate(self):
        samples = [m for _, m in self.calibration]
        if len(samples) < CALIBRATION_MIN:
            return False
        scales = {}
        for name in FIT_POINTS:             # fits made in at least half of the samples
            values = [m["scales"][name] for m in samples if name in m["scales"]]
            if len(values) * 2 >= len(samples):
                scales[name] = float(np.median(values))
        if not scales:
            return False
        yaws = [m["yaw"] for m in samples if m["yaw"] is not None]
        knees = [m["knees"] for m in samples if m["knees"] is not None]
        self.spot = {"scales": scales, "x": float(np.median([m["x"] for m in samples])),
                     "yaw": float(np.median(yaws)) if yaws else 0.0, "knees": float(np.median(knees)) if knees else 0.0}
        return True

    def distance(self, m):
        """Your distance to the camera as a share of the spot's, from one measurement (None: nothing to compare).
        With the hips both at the spot and now, the fit with them; otherwise the one without."""
        for name in ("full", "upper"):
            if name in m["scales"] and name in self.spot["scales"]:
                return m["scales"][name] / self.spot["scales"][name]
        return None

    def twist(self):
        """The robot's waist yaw for your shoulder twist, radians (+ = turn left)."""
        return math.radians(self.twist_deg)

    # ---------------------------------------------------------------- each result after the countdown
    def update(self, body, t):
        """Velocity for this body result (zero when the body is not clear enough: stand still)."""
        m = measure(body)
        self.seen = m is not None
        if self.spot is None:
            if m is not None:
                self.calibration.append((t, m))
            if not self._calibrate():
                self.note = "stand still on your spot, facing the camera"
                return self._set([0.0, 0.0, 0.0])
        if m is None:
            self.knees.clear()
            self.note = "shoulders not clear"
            return self._set([0.0, 0.0, 0.0])
        spot = self.spot
        m["distance"] = self.distance(m)
        self.recent.append(m)
        distances = [r["distance"] for r in self.recent if r["distance"] is not None]
        ratio = float(np.median(distances)) if distances else 1.0
        depth = ratio - 1.0                                             # + = further from the camera
        x = float(np.median([r["x"] for r in self.recent]))
        lateral = x * ratio - spot["x"]                                 # + = to your left (right in the picture)
        yaws = [r["yaw"] for r in self.recent if r["yaw"] is not None]
        turn = (float(np.median(yaws)) - spot["yaw"]) if yaws else 0.0
        if m["yaw"] is not None:
            raw = (m["yaw"] - spot["yaw"]) * (-1 if self.mirror else 1)
            self.twist_deg = float(self.twist_filter([raw], t)[0])

        # Marching: alternating knee lifts.
        if m["knees"] is None:
            self.knees.clear()
            self.lifted = None
        else:
            self.knees.append(m["knees"] - spot["knees"])
            k = float(np.median(self.knees))
            side = "left" if k > LIFT else "right" if k < -LIFT else None
            if side and side != self.lifted:
                if side != self.last_side:
                    self.steps.append(t)
                    self.last_side = side
                self.lifted = side
            elif abs(k) < LOWER:
                self.lifted = None
        while self.steps and t - self.steps[0] > STEP_WINDOW:
            self.steps.popleft()
        if self.steps and t - self.steps[-1] > STEP_TIMEOUT:
            self.steps.clear()
            self.last_side = None
        marching = len(self.steps) >= MIN_STEPS
        cadence = (len(self.steps) - 1) / (self.steps[-1] - self.steps[0]) if marching and self.steps[-1] > self.steps[0] else 0.0

        # Off the spot, with hysteresis: closer / further, left / right.
        sign = 1 if depth > 0 else -1
        if abs(depth) > DEPTH_START:                                    # walks once held for DEPTH_HOLD
            if self.depth_since is None or self.depth_since[1] != sign:
                self.depth_since = (t, sign)
            if t - self.depth_since[0] >= DEPTH_HOLD:
                self.depth_sign = sign
        else:
            self.depth_since = None
            if abs(depth) < DEPTH_STOP or (self.depth_sign and sign != self.depth_sign):
                self.depth_sign = 0
        if abs(lateral) > SIDE_START:
            self.side_sign = 1 if lateral > 0 else -1
        elif abs(lateral) < SIDE_STOP:
            self.side_sign = 0
        lean = _ramp(abs(depth), DEPTH_START, DEPTH_FULL)
        forward = 0.0
        if self.depth_sign < 0:
            forward = MIN_FORWARD + (MAX_FORWARD - MIN_FORWARD) * lean
        elif self.depth_sign > 0:
            forward = -(MIN_BACK + (MAX_BACK - MIN_BACK) * lean)
        if marching:
            forward = max(forward, min(MAX_FORWARD, max(MIN_FORWARD, MAX_FORWARD * cadence / FULL_CADENCE)))
        left = self.side_sign * (MIN_SIDE + (SIDE_SPEED - MIN_SIDE) * _ramp(abs(lateral), SIDE_START, SIDE_FULL)) if self.side_sign else 0.0
        amount = _ramp(abs(turn), TURN_START, TURN_FULL)
        yaw = math.copysign(MAX_TURN * amount, turn) if amount else 0.0
        if self.mirror:
            left, yaw = -left, -yaw
        linear = math.hypot(forward, left)
        if linear > MAX_LINEAR:
            forward, left = forward * MAX_LINEAR / linear, left * MAX_LINEAR / linear

        parts = []
        if marching:
            parts.append(f"marching {cadence:.1f} steps/s")
        if self.depth_sign:
            parts.append(f"{abs(depth) * 100:.0f}% {'further' if depth > 0 else 'closer'}")
        if self.side_sign:
            parts.append(f"moved to your {'left' if self.side_sign > 0 else 'right'}")
        if amount:
            parts.append(f"turned {'left' if turn > 0 else 'right'} {abs(turn):.0f}°")
        self.note = ", ".join(parts) or "on your spot"
        self.view_values = {"marching": marching, "cadence": round(cadence, 2), "depth": round(depth, 3),
                            "lateral": round(lateral, 3), "turn_deg": round(turn, 1), "twist_deg": round(self.twist_deg, 1),
                            "fit": next((n for n in ("full", "upper") if n in m["scales"] and n in spot["scales"]), None),
                            "knees_seen": m["knees"] is not None}
        return self._set([forward, left, yaw])

    def stop(self, note):
        """Body lost, the end gesture, or control ending: stand, and forget the steps."""
        self.steps.clear()
        self.knees.clear()
        self.recent.clear()
        self.lifted = self.last_side = None
        self.depth_sign = self.side_sign = 0
        self.depth_since = None
        self.note = note
        return self._set([0.0, 0.0, 0.0])

    def _set(self, velocity):
        self.velocity = [round(float(v), 3) + 0.0 for v in velocity]
        return self.velocity

    def view(self):
        return {"calibrated": self.spot is not None, "velocity": self.velocity, "note": self.note, **self.view_values}
