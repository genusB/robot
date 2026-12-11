"""Camera teleoperation of the simulated G1: your arms drive its arms (rt/arm_sdk), the way your hands are
turned its wrists, your torso's twist its waist, your hands its hands, and optionally your body steers its walking (leg_steering.py: lean or step
towards or away from the camera, or to a side, turn your shoulders to turn, or march on the spot; sent like
the drive pad's velocity, Controller.camera_walk).

Pipeline: tracking/wilor_service.py (body landmarks from NLF-L or MediaPipe, WiLoR hand values and axes) ->
ArmDepth (MediaPipe only) -> arm directions -> OneEuroArms (or the older Stabilizer) -> ArmRetargeter (this
file: arm directions -> G1 shoulder and elbow angles, hand axes -> wrist angles) -> Teleop (50 Hz stream on rt/arm_sdk with ramped weight and speed limits) ->
the motion service blends it with its own balance and walking. The hands follow through
HandController.start_stream(source=side).

Smoothing (setting arm_filter): camera pose estimates jitter, which made the robot shake.
* 1, the default: OneEuroArms, a One-Euro filter (Casiez et al. 2012) on each arm's six direction
  values, with a cutoff of cutoff_hz (0.5) when still that rises with speed (beta ONE_EURO_BETA). The
  pose benchmark (docs/pose-benchmark.md) chose it with NLF-L: at the same robot smoothness it lags
  about a third as much as the Stabilizer (100 ms instead of 311 with the whole pipeline), and the
  robot's arm error fell from 52 to 21 degrees (95th percentile). An arm out of sight feeds the filter
  its last seen directions, so the robot settles on that pose and holds it (the benchmark's edge freeze).
  A higher cutoff follows faster with more shake (2 Hz: 67 ms, still smoother than real arm motion).
* 0: the Stabilizer, the default before the benchmark. Measured on a still person (rendered, with
  webcam noise), MediaPipe's arm directions are typically 4-9 degrees off, but one frame in ten is 26-33
  degrees off and some flip by up to 80. So each arm's directions go through a median of the last
  MEDIAN_SAMPLES (drops single bad frames), a low-pass (smoothing_s), and an interval: the robot's arm
  only moves once your upper arm or forearm has turned more than interval_deg from the held pose for
  PERSIST_SAMPLES samples in a row. Then it follows you smoothly until you have been still (within half
  the interval) for SETTLE_SECONDS, and holds again; smoothing 0 turns median and low-pass off.
Settings change live from the page (Teleop.configure). Hands get an interval in hand units
(HandController's deadband).

Depth (ArmDepth, setting arm_depth, on by default; MediaPipe only, NLF's own depth is better): MediaPipe's
depth (z) is its weak axis, and it misjudges how far an elbow is bent: on Panoptic video with 3D ground
truth (2026-12-01, 640x480, 15 frames/s) its elbow bend was off by 16 degrees typically (36 at the 90th
percentile) seeing head to hips, and by 25 (44) seeing head and shoulders, as a desk webcam does. ArmDepth
rebuilds each arm segment from the picture instead: its picture positions scaled to metres (the weak
perspective fit of face and shoulders, leg_steering.fit_scale), its depth from the segment's length
(the longer of MediaPipe's own 3D length and the 95th percentile of its recent picture length, reached
when it lies flat to the camera), |dz| = sqrt(L^2 - dxy^2), with MediaPipe's sign; the segment's direction
is then the average of that and MediaPipe's. Elbow bend error 10 (28) and 15 (36) degrees, arm direction
error 11 (26) instead of 14 (29) and 17 (36) instead of 20 (40), and less jitter (scratch evaluation,
docs/robot-hands.md). DepthFix is the earlier experiment of the same idea (|dz| from the 90th percentile
of the image-plane length, MediaPipe's sign with hysteresis; Leuthold et al., arXiv 2512.06783); it only
remains for the pose benchmark (bench/), which found it no better.

Retargeting matches directions, not positions: the G1's upper arm points where your upper arm points,
its forearm where your forearm points. The robot's segments are its joint axes (the shoulder yaw axis
and the wrist roll axis); until 2026-12-01 they were lines between link origins, the upper one 14 degrees
off the arm because the shoulder pitch link sits inside the arm's line, so a straight arm could not be
matched. The elbow stops at straight (pi/2): the G1's can bend 30 degrees backwards, a person's cannot.
Your arms are read in an upright frame (upright_frame): the camera's up, and the line of your shoulders
for the turn. The robot's torso stays upright, so leaning towards the desk must not raise its arms; and
at a desk the hips that a torso frame needs are out of the picture, so MediaPipe guesses them (on the
user's webcam that tilted the frame 16-40 degrees, changing from frame to frame). A tilted camera tilts
the arms by as much. A webcam's depth is weak, so pointing straight at the camera is read less reliably
than sideways movements, but the result is always a reachable pose within the joint limits.

An arm is followed while its shoulder, elbow and wrist have visibility MIN_VISIBILITY (0.3; it was 0.5,
which at a desk held an arm still for over half the time) and its elbow and wrist are inside the
picture (EDGE_MARGIN), else it holds its pose.

Wrists (option, with the arms): WiLoR's 3D hand keypoints give how each hand is turned
(tracking/retarget.hand_axes: the line from wrist to middle knuckle, and the knuckle line). Read in the
same upright frame (mirrored with the arms), One-Euro filtered like the arms, the robot's wrist roll,
pitch and yaw are solved so that its hand (HAND_FINGERS, HAND_ACROSS in the wrist yaw link, from the
mounted Inspire hand) lines up with yours. A hand out of sight holds its wrist.

Torso (with the arms): the robot's waist yaw follows your shoulders' twist from where you were at the end
of the countdown (LegSteering.twist, One-Euro filtered), up to WAIST_MAX either way, and up to
WAIST_WALKING while your body is walking the robot: the simulator's walking policy was trained without
waist motion, and with the waist at 30 degrees a 4 s turn on the spot drifted 0.2-0.4 m (0.1-0.2 m
without it); standing, the twisted waist does not move the robot. Your arms are read in your torso's
frame, so they stay right when you twist. Waist roll and pitch stay at 0: leaning is for walking.

Safety, all enforced here (the browser only renews a lease):
* only in the simulator, only for the browser that armed the robot, only in Lock Stand or Main
  Operation Control (Controller.arm_sdk);
* Start control waits COUNTDOWN_SECONDS (3, 2, 1), then the stream lasts while the browser renews a
  0.4 s lease (every 0.1 s while control is on);
* peace signs with both hands held for a second end control (tracking/gestures.py); while they are
  held, arms and hands freeze, so the robot does not copy them. End control and Esc end it too;
* the weight ramps from 0 to 1 in RAMP_SECONDS at the start and back to 0 at the end, and target
  changes are limited to MAX_SPEED rad/s;
* an arm whose shoulder, elbow or wrist is not clearly visible (with NLF: at or beyond the image's
  border) holds its last pose; if neither arm is seen for BODY_GIVE_UP seconds, control is handed back
  to the motion service (weight ramps to 0);
* walking from your body needs Main Operation Control and is limited like the drive pad (0.3 m/s,
  0.4 rad/s); the drive pad wins while pressed. The robot stands still whenever your shoulders are not
  clear, during the end gesture, and when control ends.
"""
import math
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np

from .catalog import MOTION_MODES
from .leg_steering import CALIBRATION_SECONDS, FIT_POINTS, LegSteering, fit_scale
from .tracking.gestures import COUNTDOWN_SECONDS, EndGesture
from .tracking.retarget import OneEuro

ROOT = Path(__file__).resolve().parents[1]
G1_MODEL = ROOT / "unitree_mujoco" / "unitree_robots" / "g1" / "g1_29dof.xml"
SIDES = ("left", "right")
ARM_JOINTS = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow")
WRIST_JOINTS = ("wrist_roll", "wrist_pitch", "wrist_yaw")
# The mounted Inspire hand in the wrist yaw link's frame (both sides; sim/g1_hands.py MOUNT, measured on the
# hand model): its fingers point along x, its knuckle line (index to little finger) along -z.
HAND_FINGERS, HAND_ACROSS = np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, -1.0])
FIRST_SLOT = {"left": 15, "right": 22}            # G1 29-DoF slots of each arm's shoulder pitch
# MediaPipe Pose landmarks (the person's sides).
LANDMARK = {"left": {"shoulder": 11, "elbow": 13, "wrist": 15, "hip": 23},
            "right": {"shoulder": 12, "elbow": 14, "wrist": 16, "hip": 24}}
MIN_VISIBILITY = 0.3                              # shoulder, elbow and wrist; see the module docstring
EDGE_MARGIN = 0.01                                # elbow and wrist inside the picture by this share of its size
CAMERA_UP = np.array([0.0, -1.0, 0.0])            # the camera's up in the tracker's world coordinates (y down)
JOINT_MARGIN = 0.05                               # rad kept from each joint limit
ELBOW_STRAIGHT = math.pi / 2                      # the G1 elbow is straight here; beyond it bends backwards

RATE = 50.0
LEASE_SECONDS = 0.4
RAMP_SECONDS = 1.0
MAX_SPEED = 2.0                                   # rad/s per joint
BODY_MAX_AGE = 0.4                                # older landmarks are not used
BODY_GIVE_UP = 1.5                                # no body for this long: hand control back
TRACKER_PERIOD = 0.02                             # poll at 50 Hz: each body result (about 30/s) is used within 20 ms
WALK_PERIOD = 0.1                                 # walking velocity from the legs, sent 10 times a second
WAIST_MAX = 0.6                                   # rad, the waist's yaw from your twist (G1 limit 2.6)
WAIST_WALKING = 0.25                              # rad, at most while your body walks the robot (see the docstring)
WAIST = 0                                         # the waist yaw's slot among the 17 arm_sdk targets
SETTLE_SECONDS = 0.3                              # still this long (within half the interval): hold again
MEDIAN_SAMPLES = 7                                # about 0.3-0.45 s at the tracker's 15-25 frames/s
PERSIST_SAMPLES = 2                               # a move must show in this many samples in a row
DEFAULT_SETTINGS = {"arm_filter": 1, "cutoff_hz": 0.5, "interval_deg": 10.0, "smoothing_s": 0.25, "hand_interval": 40,
                    "arm_depth": 1}
SETTING_RANGES = {"arm_filter": (0, 1), "cutoff_hz": (0.1, 5.0), "interval_deg": (0.0, 30.0), "smoothing_s": (0.0, 1.0),
                  "hand_interval": (0, 200), "arm_depth": (0, 1)}
INTEGER_SETTINGS = ("arm_filter", "hand_interval", "arm_depth")
ONE_EURO_BETA = 0.3                               # how fast the cutoff rises with speed (benchmarked with 0.5 Hz)
ONE_EURO_D_CUTOFF = 1.0                           # Hz, the speed estimate's own low-pass
ONE_EURO_GAP = 0.3                                # s without a reading: the filter starts afresh
# DepthFix: segments rebuilt in this order (parent point first), MediaPipe landmark ids.
DEPTH_SEGMENTS = (("shoulders", 12, 11), ("left upper", 11, 13), ("left fore", 13, 15),
                  ("right upper", 12, 14), ("right fore", 14, 16))
LENGTH_SAMPLES = 150                              # each segment's recent image-plane lengths (5-10 s)
MIN_LENGTH_SAMPLES = 10
SIGN_SWITCH = 0.3                                 # MediaPipe's depth must exceed this x length to flip the sign
DEPTH_BLEND = 0.5                                 # ArmDepth: share of MediaPipe's own direction in each segment's
DEPTH_SIGN_MIN = 0.01                             # m of MediaPipe depth to take its sign (else keep the last)
HAND_MAX_AGE = 0.4                                # s; older hand axes are not used
# Gains sent with the targets (slots 12..28): waist, then each arm as the motion service uses them.
KP = [150.0, 150.0, 150.0] + [60.0, 60.0, 40.0, 40.0, 20.0, 20.0, 20.0] * 2
KD = [4.0, 4.0, 4.0] + [1.5, 1.5, 1.0, 1.0, 0.5, 0.5, 0.5] * 2


def _unit(v):
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else v


def torso_frame(world):
    """Rows: the person's forward, left and up, in MediaPipe world coordinates (x right in the image,
    y down, z away from the camera). Robot convention: x forward, y left, z up."""
    w = np.asarray(world, float)
    shoulders = w[LANDMARK["left"]["shoulder"]], w[LANDMARK["right"]["shoulder"]]
    hips = (w[LANDMARK["left"]["hip"]] + w[LANDMARK["right"]["hip"]]) / 2
    left = _unit(shoulders[0] - shoulders[1])
    up = (shoulders[0] + shoulders[1]) / 2 - hips
    up = _unit(up - np.dot(up, left) * left)
    return np.stack([np.cross(left, up), left, up])


def upright_frame(world):
    """Rows: forward, left and up for reading your arms, in the tracker's world coordinates: up is the camera's
    up, left the line of your shoulders made level (see the module docstring)."""
    w = np.asarray(world, float)
    left = w[LANDMARK["left"]["shoulder"]] - w[LANDMARK["right"]["shoulder"]]
    left = _unit(left - np.dot(left, CAMERA_UP) * CAMERA_UP)
    return np.stack([np.cross(left, CAMERA_UP), left, CAMERA_UP])


def arm_seen(ids, visibility, image=None, size=None):
    """Whether an arm (its landmark ids) is clear enough to follow: visibility, and the elbow and wrist inside
    the picture when its positions are known."""
    if min(visibility[ids["shoulder"]], visibility[ids["elbow"]], visibility[ids["wrist"]]) < MIN_VISIBILITY:
        return False
    if image is None or not size:
        return True
    width, height = size
    for key in ("elbow", "wrist"):
        x, y = image[ids[key]]
        if not (EDGE_MARGIN * width <= x <= (1 - EDGE_MARGIN) * width and EDGE_MARGIN * height <= y <= (1 - EDGE_MARGIN) * height):
            return False
    return True


def arm_directions(world, visibility, mirror=False, image=None, size=None):
    """{robot side: (upper arm direction, forearm direction)} in the upright frame, for arms clear enough to follow.
    mirror: the robot's left arm follows your right arm, reflected (it moves like your mirror image).
    image, size: the landmarks' picture positions and the picture's size, to hold arms at its edge."""
    w = np.asarray(world, float)
    frame = upright_frame(w)
    out = {}
    for side in SIDES:
        person = ("right" if side == "left" else "left") if mirror else side
        ids = LANDMARK[person]
        if not arm_seen(ids, visibility, image, size):
            continue
        upper = frame @ (w[ids["elbow"]] - w[ids["shoulder"]])
        fore = frame @ (w[ids["wrist"]] - w[ids["elbow"]])
        if mirror:
            upper, fore = upper * [1, -1, 1], fore * [1, -1, 1]
        out[side] = (_unit(upper), _unit(fore))
    return out


def hand_directions(hands, frame, mirror=False, now=None):
    """{robot side: (fingers, across)} in the upright frame, from the tracker's hands with fresh axes."""
    out = {}
    for side in SIDES:
        person = ("right" if side == "left" else "left") if mirror else side
        hand = (hands or {}).get(person) or {}
        if not hand.get("detected") or not hand.get("axes"):
            continue
        if now is not None and now - float(hand.get("time", 0)) > HAND_MAX_AGE:
            continue
        fingers, across = (frame @ np.asarray(v, float) for v in hand["axes"])
        if mirror:
            fingers, across = fingers * [1, -1, 1], across * [1, -1, 1]
        out[side] = (_unit(fingers), _unit(across))
    return out


def _skew(v):
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


class ArmRetargeter:
    """Shoulder pitch/roll/yaw and elbow angles that point the G1's arm segments along given directions, and
    wrist angles that turn its hand like yours.

    Damped least squares on the G1 model's kinematics (MuJoCo), from the previous solution, with joint
    limits; a small pull to the previous angles settles the shoulder yaw when the arm is straight. The
    segments are joint axes: the upper arm is the shoulder yaw axis (-z of its link), the forearm the wrist
    roll axis (x of its link)."""

    def __init__(self, model_path=G1_MODEL):
        import mujoco
        self.mujoco = mujoco
        self.model = m = mujoco.MjModel.from_xml_path(str(model_path))
        self.data = d = mujoco.MjData(m)
        d.qpos[3:7] = [1, 0, 0, 0]
        self.arms = {}
        for side in SIDES:
            joints = [m.joint(f"{side}_{name}_joint").id for name in ARM_JOINTS]
            lo = np.array([m.jnt_range[j][0] for j in joints]) + JOINT_MARGIN
            hi = np.array([m.jnt_range[j][1] for j in joints]) - JOINT_MARGIN
            hi[3] = min(hi[3], ELBOW_STRAIGHT)
            wrists = [m.joint(f"{side}_{name}_joint").id for name in WRIST_JOINTS]
            self.arms[side] = {"qadr": np.array([m.jnt_qposadr[j] for j in joints]), "dofs": np.array([m.jnt_dofadr[j] for j in joints]),
                               "lo": lo, "hi": hi, "shoulder": m.body(f"{side}_shoulder_pitch_link").id,
                               "humerus": m.body(f"{side}_shoulder_yaw_link").id,
                               "elbow": m.body(f"{side}_elbow_link").id, "wrist": m.body(f"{side}_wrist_roll_link").id,
                               "hand": m.body(f"{side}_wrist_yaw_link").id,
                               "wrist_qadr": np.array([m.jnt_qposadr[j] for j in wrists]),
                               "wrist_dofs": np.array([m.jnt_dofadr[j] for j in wrists]),
                               "wrist_lo": np.array([m.jnt_range[j][0] for j in wrists]) + JOINT_MARGIN,
                               "wrist_hi": np.array([m.jnt_range[j][1] for j in wrists]) - JOINT_MARGIN}
        mujoco.mj_kinematics(m, d)
        # The robot's body frame is built exactly like the person's: from its shoulders and hips.
        points = np.zeros((33, 3))
        for side in SIDES:
            points[LANDMARK[side]["shoulder"]] = d.xpos[self.arms[side]["shoulder"]]
            points[LANDMARK[side]["hip"]] = d.xpos[m.body(f"{side}_hip_pitch_link").id]
        self.torso = torso_frame(points).T            # columns: forward, left, up in the model's world
        for arm in self.arms.values():
            s, e, w = (d.xpos[arm[k]].copy() for k in ("shoulder", "elbow", "wrist"))
            arm["upper"], arm["fore"] = float(np.linalg.norm(e - s)), float(np.linalg.norm(w - e))
        self.jacp = np.zeros((3, m.nv))
        self.jacr = np.zeros((3, m.nv))

    def _axes(self, arm):
        """The upper arm's and the forearm's axes in the model's world (kinematics done)."""
        d = self.data
        return -d.xmat[arm["humerus"]].reshape(3, 3)[:, 2], d.xmat[arm["wrist"]].reshape(3, 3)[:, 0]

    def forward(self, side, q):
        """Upper arm and forearm directions (torso frame) for these four angles."""
        arm, d = self.arms[side], self.data
        d.qpos[arm["qadr"]] = q
        self.mujoco.mj_kinematics(self.model, d)
        upper, fore = self._axes(arm)
        return self.torso.T @ upper, self.torso.T @ fore

    def hand(self, side, q, wrist):
        """The hand's fingers and knuckle line (torso frame) for these arm and wrist angles."""
        arm, d = self.arms[side], self.data
        d.qpos[arm["qadr"]], d.qpos[arm["wrist_qadr"]] = q, wrist
        self.mujoco.mj_kinematics(self.model, d)
        r = d.xmat[arm["hand"]].reshape(3, 3)
        return self.torso.T @ (r @ HAND_FINGERS), self.torso.T @ (r @ HAND_ACROSS)

    def solve(self, side, upper, fore, q0, iterations=15, damping=1e-4, stay=2e-4):
        mj, m, d, arm = self.mujoco, self.model, self.data, self.arms[side]
        q = np.clip(np.asarray(q0, float), arm["lo"], arm["hi"])
        start = q.copy()
        goals = (self.torso @ _unit(np.asarray(upper, float)), self.torso @ _unit(np.asarray(fore, float)))
        for _ in range(iterations):
            d.qpos[arm["qadr"]] = q
            mj.mj_kinematics(m, d)
            mj.mj_comPos(m, d)
            # Directions, not positions: residual = segment axis - goal direction; an axis fixed in a link
            # turns with the link's angular velocity, d(axis)/dq = -skew(axis) @ (rotational Jacobian).
            residual, rows = [], []
            for key, axis, goal in zip(("humerus", "wrist"), self._axes(arm), goals):
                mj.mj_jacBody(m, d, None, self.jacr, arm[key])
                residual.append(axis - goal)
                rows.append(-_skew(axis) @ self.jacr[:, arm["dofs"]])
            residual, jac = np.concatenate(residual), np.vstack(rows)
            lhs = jac.T @ jac + (damping + stay) * np.eye(4)
            step = np.linalg.solve(lhs, -jac.T @ residual - stay * (q - start))
            q = np.clip(q + step, arm["lo"], arm["hi"])
            if np.linalg.norm(step) < 1e-4:
                break
        return q

    def wrist(self, side, q, fingers, across, q0, iterations=20, damping=1e-3):
        """Wrist roll, pitch and yaw that line the robot's hand up with `fingers` and `across` (torso frame) with
        the arm at q; from q0, and from straight if that ends worse than 10 degrees off."""
        mj, m, d, arm = self.mujoco, self.model, self.data, self.arms[side]
        goals = (self.torso @ _unit(np.asarray(fingers, float)), self.torso @ _unit(np.asarray(across, float)))
        d.qpos[arm["qadr"]] = q
        best, best_error = None, math.inf
        for start in (q0, np.zeros(3)):
            w = np.clip(np.asarray(start, float), arm["wrist_lo"], arm["wrist_hi"])
            for _ in range(iterations):
                d.qpos[arm["wrist_qadr"]] = w
                mj.mj_kinematics(m, d)
                mj.mj_comPos(m, d)
                r = d.xmat[arm["hand"]].reshape(3, 3)
                mj.mj_jacBody(m, d, None, self.jacr, arm["hand"])
                jac_r = self.jacr[:, arm["wrist_dofs"]]
                axes = (r @ HAND_FINGERS, r @ HAND_ACROSS)
                residual = np.concatenate([a - g for a, g in zip(axes, goals)])
                jac = np.vstack([-_skew(a) @ jac_r for a in axes])
                step = np.linalg.solve(jac.T @ jac + damping * np.eye(3), -jac.T @ residual)
                w = np.clip(w + step, arm["wrist_lo"], arm["wrist_hi"])
                if np.linalg.norm(step) < 1e-4:
                    break
            got = self.hand(side, q, w)
            error = max(angle_error(got[0], fingers), angle_error(got[1], across))
            if error < best_error - 0.5:
                best, best_error = w, error
            if best_error <= 10.0:
                break
        return best

    def error(self, side, q, upper, fore):
        """Worst of the two segment direction errors (degrees)."""
        u, f = self.forward(side, q)
        return max(angle_error(u, upper), angle_error(f, fore))

    def retarget(self, side, upper, fore, q0, tolerance=3.0):
        """solve() from the previous angles; if that ends in a local minimum, retry from a few typical poses."""
        best = self.solve(side, upper, fore, q0)
        best_error = self.error(side, best, upper, fore)
        if best_error <= tolerance:
            return best
        sign = 1.0 if side == "left" else -1.0
        for seed in ((0.0, 0.0, 0.0, 1.0), (-1.2, 0.3 * sign, 0.0, 0.8), (-0.6, 1.2 * sign, 0.0, 0.4),
                     (-2.2, 0.2 * sign, 0.0, 0.5), (0.5, 0.3 * sign, 1.0 * sign, 1.4), (-0.8, 0.5 * sign, -1.0 * sign, 1.4)):
            q = self.solve(side, upper, fore, np.array(seed), iterations=25)
            e = self.error(side, q, upper, fore)
            if e < best_error - 0.5:
                best, best_error = q, e
        return best


class DepthFix:
    """Rebuilds the arm and shoulder-line depths of MediaPipe world landmarks; see the module docstring."""

    def __init__(self):
        self.lengths = {name: deque(maxlen=LENGTH_SAMPLES) for name, _, _ in DEPTH_SEGMENTS}   # image-plane lengths
        self.signs = {}

    def length(self, name):
        samples = self.lengths[name]
        return float(np.percentile(samples, 90)) if len(samples) >= MIN_LENGTH_SAMPLES else None

    def correct(self, world):
        raw = np.asarray(world, float)
        out = raw.copy()
        for name, a, b in DEPTH_SEGMENTS:
            v = raw[b] - raw[a]
            planar = float(np.hypot(v[0], v[1]))
            self.lengths[name].append(planar)
            length = self.length(name)
            dz = v[2]
            if length is not None and length > 1e-6:
                length = max(length, planar)
                sign = self.signs.get(name, 1.0 if v[2] >= 0 else -1.0)
                if abs(v[2]) > SIGN_SWITCH * length:
                    sign = 1.0 if v[2] > 0 else -1.0
                self.signs[name] = sign
                rebuilt = sign * math.sqrt(max(0.0, length ** 2 - planar ** 2))
                weight = min(1.0, max(0.0, (1.0 - planar / length) / 0.3))   # 0 in the image plane, 1 when foreshortened
                dz = weight * rebuilt + (1.0 - weight) * v[2]
            if name == "shoulders":       # keep the shoulders' midpoint depth, split the difference
                middle = (raw[a][2] + raw[b][2]) / 2
                out[a][2], out[b][2] = middle - dz / 2, middle + dz / 2
            else:
                out[b] = out[a] + np.array([v[0], v[1], dz])
        return out


class ArmDepth:
    """Rebuilds MediaPipe's arm segments from the picture (see the module docstring). Keeps each segment's recent
    lengths, so one per session."""

    def __init__(self):
        self.planar, self.lengths, self.signs = {}, {}, {}

    def correct(self, world, image, visibility):
        w = np.asarray(world, float)
        image = np.asarray(image, float)
        scale = fit_scale(w, image, visibility, FIT_POINTS["upper"])     # metres per pixel at your distance
        if scale is None:
            return w
        out = w.copy()
        for side in SIDES:
            ids = LANDMARK[side]
            for a, b in ((ids["shoulder"], ids["elbow"]), (ids["elbow"], ids["wrist"])):
                segment, flat = w[b] - w[a], (image[b] - image[a]) * scale
                planar = float(np.hypot(*flat))
                key = (side, b)
                self.planar.setdefault(key, deque(maxlen=LENGTH_SAMPLES)).append(planar)
                self.lengths.setdefault(key, deque(maxlen=LENGTH_SAMPLES)).append(float(np.linalg.norm(segment)))
                length = float(np.median(self.lengths[key]))
                if len(self.planar[key]) >= MIN_LENGTH_SAMPLES:
                    length = max(length, float(np.percentile(self.planar[key], 95)))
                if abs(segment[2]) > DEPTH_SIGN_MIN:
                    self.signs[key] = 1.0 if segment[2] > 0 else -1.0
                rebuilt = np.array([flat[0], flat[1], self.signs.get(key, 1.0) * math.sqrt(max(0.0, length ** 2 - planar ** 2))])
                size = float(np.linalg.norm(rebuilt))
                if size < 1e-6 or float(np.linalg.norm(segment)) < 1e-6:
                    out[b] = out[a] + segment
                    continue
                out[b] = out[a] + _unit(DEPTH_BLEND * _unit(segment) + (1 - DEPTH_BLEND) * rebuilt / size) * size
        return out


class Stabilizer:
    """Smooths each arm's segment directions and holds them until they change by more than the interval.

    settings: a dict with interval_deg and smoothing_s, read on every update (so it can change live)."""

    def __init__(self, settings):
        self.settings = settings
        self.arms = {}
        self.updates = 0                   # pose changes passed on to the robot

    def mode(self, side):
        return self.arms.get(side, {}).get("mode")

    def update(self, side, upper, fore, t):
        """(held upper, held fore) for this sample, and whether the robot's arm should move."""
        interval, tau = float(self.settings["interval_deg"]), float(self.settings["smoothing_s"])
        u, f = _unit(np.asarray(upper, float)), _unit(np.asarray(fore, float))
        arm = self.arms.get(side)
        if arm is None:
            arm = self.arms[side] = {"smooth": (u, f), "t": t, "held": (u, f), "mode": "hold", "anchor": (u, f), "anchor_t": t,
                                     "recent": deque(maxlen=MEDIAN_SAMPLES), "over": 0}
            arm["recent"].append((u, f))
            self.updates += 1
            return (u, f), True
        arm["recent"].append((u, f))
        if tau > 0:                        # median of the recent samples (outliers), then a first-order low-pass
            # (A speed-adaptive low-pass was tried: MediaPipe's depth glitches look like fast moves, so it
            # let them through; worse on both jitter and error.)
            recent = np.array(arm["recent"])
            u, f = _unit(np.median(recent[:, 0], axis=0)), _unit(np.median(recent[:, 1], axis=0))
            alpha = 1.0 - math.exp(-max(0.0, t - arm["t"]) / tau)
            su, sf = arm["smooth"]
            u, f = _unit(su + alpha * (u - su)), _unit(sf + alpha * (f - sf))
        arm["smooth"], arm["t"] = (u, f), t
        turned = lambda ref: max(angle_error(u, ref[0]), angle_error(f, ref[1]))
        if arm["mode"] == "hold":
            if turned(arm["held"]) <= interval:
                arm["over"] = 0
                return arm["held"], False
            arm["over"] += 1
            if arm["over"] < (PERSIST_SAMPLES if tau > 0 else 1):
                return arm["held"], False
            arm["mode"], arm["anchor"], arm["anchor_t"], arm["over"] = "follow", (u, f), t, 0
        elif turned(arm["anchor"]) > interval / 2:
            arm["anchor"], arm["anchor_t"] = (u, f), t
        elif t - arm["anchor_t"] >= SETTLE_SECONDS:
            arm["mode"] = "hold"
        arm["held"] = (u, f)
        self.updates += 1
        return arm["held"], True


class OneEuroArms:
    """One-Euro filter on each arm's upper-arm and forearm directions (see the module docstring).

    settings: a dict with cutoff_hz, read on every update (so it can change live). Same interface as the
    Stabilizer, plus hold() for an arm that is out of sight."""

    def __init__(self, settings):
        self.settings = settings
        self.arms = {}
        self.updates = 0

    def mode(self, side):
        arm = self.arms.get(side)
        return None if arm is None else "hold" if arm["held"] else "follow"

    def update(self, side, upper, fore, t):
        """(filtered upper, filtered fore) for this sample, and True (the robot's arm always follows)."""
        x = np.concatenate([_unit(np.asarray(upper, float)), _unit(np.asarray(fore, float))])
        return self._step(side, x, t, held=False)

    def hold(self, side, t):
        """For an arm out of sight: the filter keeps settling on its last seen directions."""
        return self._step(side, self.arms[side]["last"], t, held=True)

    def _step(self, side, x, t, held):
        arm = self.arms.get(side)
        if arm is None:
            arm = self.arms[side] = {"filter": OneEuro(6, 0.5, ONE_EURO_BETA, ONE_EURO_D_CUTOFF), "t": t}
        f = arm["filter"]
        f.min_cutoff = float(self.settings["cutoff_hz"])
        if t - arm["t"] > ONE_EURO_GAP:
            f.reset()
        arm["t"], arm["held"] = t, held
        if not held:
            arm["last"] = x
        y = f(x, t)
        self.updates += 1
        return (_unit(y[:3]), _unit(y[3:])), True


def check_settings(values):
    """Validated teleop settings (a subset is fine)."""
    if not isinstance(values, dict) or not set(values) <= set(SETTING_RANGES):
        raise TeleopError(f"Settings are {', '.join(SETTING_RANGES)}.")
    out = {}
    for key, value in values.items():
        low, high = SETTING_RANGES[key]
        if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
            raise TeleopError(f"{key} must be between {low} and {high}.")
        out[key] = int(value) if key in INTEGER_SETTINGS else float(value)
    return out


def arm_targets(retargeter, directions, previous, hands=None):
    """New 17-slot targets for the arms in `directions`; other arms keep `previous`. hands: None keeps the wrists
    straight; else {side: (fingers, across)} turns those wrists like your hands, and the other wrists keep their
    angles. The waist's yaw is kept (the torso sets it), its roll and pitch are 0."""
    targets = np.array(previous, float)
    for side, (upper, fore) in directions.items():
        first = FIRST_SLOT[side] - 12
        targets[first:first + 4] = retargeter.retarget(side, upper, fore, targets[first:first + 4])
        if hands is None:
            targets[first + 4:first + 7] = 0.0
    for side, (fingers, across) in (hands or {}).items():
        first = FIRST_SLOT[side] - 12
        targets[first + 4:first + 7] = retargeter.wrist(side, targets[first:first + 4], fingers, across,
                                                        targets[first + 4:first + 7])
    targets[1:3] = 0.0
    return targets


class TeleopError(Exception):
    pass


class Teleop:
    """Runs one teleoperation session at a time; see the module docstring for the rules."""

    def __init__(self, controller, hands, tracker, clock=time.monotonic, retargeter=None):
        self.controller, self.hands, self.tracker, self.clock = controller, hands, tracker, clock
        self.retargeter = retargeter
        self.lock = threading.RLock()
        self.session = None
        self.last = None                   # snapshot of the last session, for the page
        self.settings = dict(DEFAULT_SETTINGS)

    def configure(self, values):
        """Change the stability settings, for the running session and the next ones."""
        values = check_settings(values)
        with self.lock:
            self.settings.update(values)
            s = self.session
        if s is not None and "hand_interval" in values:
            for side in s["hands"]:
                self.hands[side].set_stream_deadband(values["hand_interval"])
        return self.status()

    def _retargeter(self):
        if self.retargeter is None:
            self.retargeter = ArmRetargeter()
        return self.retargeter

    def start(self, owner, generation, arms=True, hands=None, mirror=False, countdown=COUNTDOWN_SECONDS, end_gesture=True,
              legs=False, torso=False, wrists=False):
        """hands: {robot side: hand control generation} for the robot hands to drive (enabled by `owner`).
        legs: your body steers the robot's walking. torso (with arms): your twist turns its waist.
        wrists (with arms): the way your hands are turned turns its wrists.
        Control begins after `countdown` seconds; with end_gesture, peace signs with both hands held
        for a second end it."""
        hands = hands or {}
        if not isinstance(hands, dict) or not set(hands) <= set(SIDES):
            raise TeleopError("Hands must map left/right to their control generation.")
        if type(countdown) not in (int, float) or not 0 <= countdown <= 10:
            raise TeleopError("The countdown must be 0 to 10 seconds.")
        c = self.controller
        with c.lock:
            if not c.armed or owner != c.owner or generation != c.generation:
                raise TeleopError("Arm the robot in this browser first.")
            if c.mode != "sim":
                raise TeleopError("Camera teleoperation is simulator-only for now.")
            if legs and c.fsm is not None and c.fsm not in MOTION_MODES:
                raise TeleopError("Walking with your body needs Main Operation Control (01).")
        if torso and not arms:
            raise TeleopError("The torso goes with the arms: tick Arms too.")
        if wrists and not arms:
            raise TeleopError("The wrists go with the arms: tick Arms too.")
        if not arms and not hands and not legs:
            raise TeleopError("Choose the arms, a hand or walking.")
        with self.lock:
            if self.session and not self.session["stop"].is_set():
                if self.session["owner"] != owner:
                    raise TeleopError("Another browser is driving the robot.")
                self.session["deadline"] = self.clock() + LEASE_SECONDS
                return self.status()
            if arms:
                self._retargeter()
            started = []
            try:
                for side, hand_generation in hands.items():
                    source = ("right" if side == "left" else "left") if mirror else side
                    self.hands[side].start_stream(owner, hand_generation, source=source, countdown=countdown,
                                                  freeze_on_gesture=end_gesture, deadband=self.settings["hand_interval"])
                    started.append(side)
            except Exception:
                for side in started:
                    self.hands[side].stop_stream()
                raise
            now = self.clock()
            session = {"owner": owner, "generation": generation, "arms": bool(arms), "hands": dict(hands), "mirror": bool(mirror),
                       "deadline": now + LEASE_SECONDS + countdown, "stop": threading.Event(), "reason": None,
                       "weight": 0.0, "state": "countdown", "seen": [], "sent": 0, "readers": False, "started": now,
                       "starts_at": now + countdown, "gesture": EndGesture(self.clock) if end_gesture else None, "paused": False,
                       "smoother": None, "smoother_kind": None, "depth": ArmDepth(), "wrists": bool(wrists),
                       "frame": None, "hand_filters": {}, "hand_times": {}, "hand_axes": {}, "wrists_seen": [],
                       "legs": LegSteering(bool(mirror)) if legs or torso else None, "walking": bool(legs),
                       "torso": bool(torso), "waist": 0.0, "waist_limited": False, "walk": [0.0, 0.0, 0.0], "walk_sent": -1e9, "walk_released": False,
                       "legs_body": None}
            self.session = session
            threading.Thread(target=self._run, args=(session,), name="teleop", daemon=True).start()
            return self.status()

    def beat(self, owner, generation):
        with self.lock:
            s = self.session
            if s is None or s["stop"].is_set() or s["owner"] != owner or s["generation"] != generation:
                raise TeleopError("Teleoperation is not running for this browser.")
            s["deadline"] = self.clock() + LEASE_SECONDS
        for side, hand_generation in s["hands"].items():
            self.hands[side].stream_beat(owner, hand_generation)
        return self.status()

    def stop(self, reason="Released"):
        with self.lock:
            s = self.session
            if s is None:
                return self.status()
            s["reason"] = s["reason"] or reason
            s["stop"].set()
        self._stop_hands(s)
        return self.status()

    def _smoother(self, s):
        """The arm filter the settings ask for (a fresh one when they change it)."""
        kind = int(self.settings.get("arm_filter", 1))
        if s["smoother"] is None or s["smoother_kind"] != kind:
            s["smoother"], s["smoother_kind"] = (OneEuroArms if kind else Stabilizer)(self.settings), kind
        return s["smoother"]

    def _stop_hands(self, s):
        for side in s["hands"]:
            self.hands[side].stop_stream(reason=f"Camera control ended: {s['reason'] or 'stopped'}")

    def _pause_hands(self, s, paused):
        if s["paused"] != paused:
            s["paused"] = paused
            for side in s["hands"]:
                self.hands[side].pause_stream(paused)

    def _walk(self, s, now, velocity):
        """Send the legs' walking velocity (every WALK_PERIOD, or at once when it becomes zero)."""
        from .controller import ControlError
        stopping = not any(velocity) and any(s["walk"])
        s["walk"] = list(velocity)
        if not stopping and now - s["walk_sent"] < WALK_PERIOD:
            return
        s["walk_sent"] = now
        try:
            self.controller.camera_walk(s["owner"], s["generation"], list(velocity))
        except ControlError as exc:
            s["reason"] = s["reason"] or str(exc)
            s["stop"].set()
            self._stop_hands(s)

    def _release_walk(self, s):
        if s["walking"] and not s["walk_released"]:
            s["walk_released"] = True
            s["walk"] = s["legs"].stop("control ended")
            self.controller.end_camera_walk()

    # ------------------------------------------------------------------ the loop
    def _run(self, s):
        from .controller import ControlError
        period = 1.0 / RATE
        retargeter = self._retargeter() if s["arms"] else None
        legs = s["legs"]
        targets = command = None
        last_fetch = last_body = -1e9
        body_seen_at = s["starts_at"]
        next_tick = time.perf_counter()
        while True:
            now = self.clock()
            releasing = s["stop"].is_set() or now > s["deadline"]
            if releasing and not s["stop"].is_set():
                s["reason"] = s["reason"] or "The browser stopped renewing control"
                s["stop"].set()
                self._stop_hands(s)
            counting = now < s["starts_at"]
            ending = False
            if releasing:
                self._release_walk(s)
            if legs is not None and not releasing and counting and s["starts_at"] - now <= CALIBRATION_SECONDS \
                    and now - last_fetch >= TRACKER_PERIOD:
                last_fetch = now                     # the last second of the countdown: where you stand is your spot
                try:
                    body = (self.tracker() or {}).get("body") or {}
                except (OSError, ValueError):
                    body = {}
                if body.get("detected") and time.time() - float(body.get("time", 0)) < BODY_MAX_AGE \
                        and body.get("time") != s["legs_body"]:
                    s["legs_body"] = body.get("time")
                    legs.observe(body, now)
            elif not releasing and not counting and now - last_fetch >= TRACKER_PERIOD:
                last_fetch = now
                try:
                    status = self.tracker() or {}
                except (OSError, ValueError):
                    status = {}
                gesture = s["gesture"]
                if gesture is not None:
                    gesture.update(status)
                    if gesture.done:
                        s["reason"] = "End gesture"
                        s["stop"].set()
                        self._stop_hands(s)
                        releasing = True
                    ending = gesture.holding
                self._pause_hands(s, ending and not releasing)
                body = status.get("body") or {}
                fresh = body.get("detected") and time.time() - float(body.get("time", 0)) < BODY_MAX_AGE
                arms_moved = False
                if retargeter is not None and fresh and body.get("time") != last_body and not ending:
                    last_body = body.get("time")
                    world = body["world"]
                    if self.settings.get("arm_depth") and status.get("body_model") == "MediaPipe" and body.get("image"):
                        world = s["depth"].correct(world, body["image"], body["visibility"])
                    s["frame"] = upright_frame(world)
                    seen = arm_directions(world, body["visibility"], s["mirror"], body.get("image"), body.get("size"))
                    smoother = self._smoother(s)
                    moved = {}
                    for side in SIDES:
                        if side in seen:
                            held, changed = smoother.update(side, *seen[side], now)
                        elif isinstance(smoother, OneEuroArms) and smoother.mode(side):
                            held, changed = smoother.hold(side, now)      # out of sight: settle and hold
                        else:
                            continue
                        if changed or targets is None:
                            moved[side] = held
                    if seen:
                        body_seen_at, s["seen"] = now, sorted(seen)
                    if moved:
                        arms_moved = True
                        targets = arm_targets(retargeter, moved, targets if targets is not None else np.zeros(17),
                                              {} if s["wrists"] else None)
                if retargeter is not None and s["wrists"] and s["frame"] is not None and targets is not None and not ending:
                    turned = self._hands_turned(s, status.get("hands"), now)
                    if turned or arms_moved:              # new hand axes, or the arm moved under the hand
                        latest = {side: (_unit(y[:3]), _unit(y[3:])) for side, (y, t) in s["hand_axes"].items()
                                  if now - t <= HAND_MAX_AGE}
                        if latest:
                            targets = arm_targets(retargeter, {}, targets, latest)
                if legs is not None and not releasing:
                    if ending:
                        if s["walking"]:
                            self._walk(s, now, legs.stop("holding the end gesture"))
                    elif not fresh:
                        if s["walking"]:
                            self._walk(s, now, legs.stop("body not in view"))
                    else:
                        if body.get("time") != s["legs_body"]:
                            s["legs_body"] = body.get("time")
                            legs.update(body, now)
                            if legs.seen and s["walking"]:
                                body_seen_at = now
                        if s["walking"]:
                            self._walk(s, now, legs.velocity)
                        if s["torso"] and targets is not None:      # the waist follows your twist
                            limit = WAIST_WALKING if s["walking"] and any(legs.velocity) else WAIST_MAX
                            targets[WAIST] = s["waist"] = float(np.clip(legs.twist(), -limit, limit))
                            s["waist_limited"] = limit < WAIST_MAX and abs(legs.twist()) > limit
                if (retargeter is not None or legs is not None) and now - body_seen_at > BODY_GIVE_UP and not releasing:
                    s["reason"] = "Body lost: control handed back to the robot"
                    s["stop"].set()
                    self._stop_hands(s)
                    releasing = True
                    self._release_walk(s)
            elif s["gesture"] is not None and not releasing and not counting:
                ending = s["gesture"].holding
            if targets is not None and not ending:
                command = targets.copy() if command is None else command + np.clip(targets - command, -MAX_SPEED * period, MAX_SPEED * period)
            step = period / RAMP_SECONDS
            weight = max(0.0, s["weight"] - step) if releasing else min(1.0, s["weight"] + step) if command is not None else 0.0
            s["state"] = ("releasing" if releasing else "countdown" if counting else "ending: keep both peace signs" if ending
                          else ("streaming" if legs is not None and legs.spot is not None else "waiting for your body" if legs is not None
                                else "hands only") if retargeter is None
                          else "waiting for your body" if command is None else "ramping in" if weight < 1 else "streaming")
            if retargeter is not None and (command is not None or releasing) and not (releasing and s["weight"] <= 0.0):
                try:
                    q = command if command is not None else np.zeros(17)
                    s["readers"] = self.controller.arm_sdk(s["owner"], s["generation"], [float(v) for v in q], weight, KP, KD,
                                                           release=releasing)
                    s["sent"] += 1
                    s["weight"] = weight
                except ControlError as exc:
                    if releasing:
                        s["reason"] = (s["reason"] or "") + f" (release not confirmed: {exc})"
                        break
                    s["reason"] = str(exc)
                    s["stop"].set()
                    self._stop_hands(s)
                    continue
            if releasing and s["weight"] <= 0.0:
                break
            next_tick += period
            time.sleep(max(0.0, next_tick - time.perf_counter()))
            if next_tick < time.perf_counter() - 0.1:
                next_tick = time.perf_counter()
        self._release_walk(s)
        with self.lock:
            self.last = self._view(s, finished=True)
            if self.session is s:
                self.session = None

    def _hands_turned(self, s, hands, now):
        """{robot side: filtered (fingers, across)} for hands with new axes since the last call."""
        fresh = hand_directions(hands, s["frame"], s["mirror"], time.time())
        out = {}
        for side, (fingers, across) in fresh.items():
            person = ("right" if side == "left" else "left") if s["mirror"] else side
            stamp = (hands.get(person) or {}).get("time")
            if stamp == s["hand_times"].get(side):
                continue
            s["hand_times"][side] = stamp
            f = s["hand_filters"].get(side)
            if f is None or now - s["hand_axes"].get(side, (None, -1e9))[1] > ONE_EURO_GAP:
                f = s["hand_filters"][side] = OneEuro(6, 0.5, ONE_EURO_BETA, ONE_EURO_D_CUTOFF)
            f.min_cutoff = float(self.settings["cutoff_hz"])
            y = f(np.concatenate([fingers, across]), now)
            s["hand_axes"][side] = (y, now)
            out[side] = (_unit(y[:3]), _unit(y[3:]))
        s["wrists_seen"] = sorted(side for side, (_, t) in s["hand_axes"].items() if now - t <= HAND_MAX_AGE)
        return out

    # ------------------------------------------------------------------ status
    def _view(self, s, finished=False):
        now, gesture, smoother = self.clock(), s["gesture"], s["smoother"]
        modes = {side: smoother.mode(side) for side in SIDES if smoother is not None and smoother.mode(side)}
        return {"state": "stopped" if finished else s["state"], "weight": round(s["weight"], 2), "arms": s["arms"],
                "hands": sorted(s["hands"]), "mirror": s["mirror"], "seen": s["seen"], "sent": s["sent"],
                "readers": s["readers"], "reason": s["reason"], "seconds": round(now - s["started"], 1),
                "countdown": 0.0 if finished else round(max(0.0, s["starts_at"] - now), 1),
                "ending": round(gesture.held, 1) if gesture is not None and gesture.holding and not finished else 0.0,
                "end_gesture": gesture is not None, "updates": smoother.updates if smoother is not None else 0,
                "arm_modes": modes, "torso": s["torso"], "walking": s["walking"],
                "wrists": s["wrists_seen"] if s["wrists"] else None,
                "waist": round(s["waist"], 3) if s["torso"] else None, "waist_limited": s["waist_limited"],
                "legs": s["legs"].view() if s["legs"] is not None else None}

    def status(self):
        with self.lock:
            if self.session is not None:
                return {"running": True, "settings": dict(self.settings), **self._view(self.session)}
            return {"running": False, "last": self.last, "settings": dict(self.settings)}


def angle_error(a, b):
    """Angle between two direction vectors, in degrees (for tests and diagnostics)."""
    return math.degrees(math.acos(float(np.clip(np.dot(_unit(np.asarray(a, float)), _unit(np.asarray(b, float))), -1, 1))))
