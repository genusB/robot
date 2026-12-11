"""Leg control for the simulated Main Operation Control: Unitree's walking policy plus a still stand.

The G1 manual describes the robot's Standing mode as: with a zero joystick command the robot stops
stepping and stands; when the command is not zero, or the robot is disturbed and finds it hard to
keep balance, it starts to take steps. This reproduces that behaviour with two controllers:

* "step": Unitree's pre-trained walking policy (policy.py). It always steps, also at zero command.
* "stand": stiff joint PD on a pose solved by inverse kinematics for the feet where they landed,
  pelvis upright at the requested height, plus an ankle strategy that keeps the centre of mass over
  the middle of the feet. The stiffness must exceed what gravity needs to tip the robot over its
  ankles (m*g*h ~ 230 N*m/rad); the walking gains (ankle kp 40) do not, and stiffness alone still
  lets arm gestures push the centre of mass past the toes.

The robot stops stepping only when both feet carry weight side by side and the body is upright and
slow. A command, a large tilt or spin, or the centre of mass leaving the feet switches back to
stepping. Arms and waist are not controlled here.
"""
import math
from collections import deque

import mujoco
import numpy as np

from . import policy as P

STAND_KP = np.array([400, 400, 400, 500, 400, 250] * 2, float)
STAND_KD = np.array([6, 6, 6, 8, 5, 4] * 2, float)
SETTLE_SECONDS = 0.8         # zero command this long before the robot may stop stepping
STAND_GRACE = 0.8            # after stopping, only a large tilt restarts stepping
POSE_SECONDS = 1.2           # blend into a new stand pose (stopping, height change)...
HEIGHT_SPEED = 0.06          # ...or longer, at this pelvis speed (m/s)
LEAN_BELOW, LEAN_PER_METRE = 0.74, 1.5   # forward pelvis pitch (rad) per metre of height below 0.74 m
MAX_STAND_TILT = math.radians(20)
MAX_STAND_SPIN = 1.0         # rad/s roll/pitch rate that counts as a disturbance
MAX_FOOT_OFFSET = 0.07       # m, feet must be this close to side by side to stop stepping
MIN_STANCE_WIDTH = 0.18      # m between the ankles, or the still stand (no sideways balance) tips over
REST_SPEED, REST_TURN = 0.05, 0.1   # m/s, rad/s over the last gait period: at rest, not drifting sideways
# Ankle strategy. The sole's contact points run from 5 cm behind to 12 cm ahead of the ankle, so
# the centre of the support area is 3.5 cm ahead. Ankle pitch target offset (rad) per metre of
# centre-of-mass error, per m/s of its rate, and per metre-second of its integral; plus damping of
# the body's pitch rate.
FOOT_CENTER = 0.035
COM_KP, COM_KD, COM_KI, PITCH_KD = 3.0, 0.5, 2.0, 0.08
MAX_LEAN = 0.25
MAX_COM_ERROR = 0.08         # beyond this the stand cannot hold: take steps
# The policy was trained on a 12-DoF model whose upper body has no joints. With the arms at
# motions.ARMS_REST the 29-DoF model's upper-body centre of mass matches it (14 mm ahead of the
# pelvis); measured with that arm pose, the policy idles in place and tracks 0.3 m/s forward as
# 0.34 m/s. What remains is a yaw drift of -0.075 rad/s, cancelled by this offset (the remote's
# "offset compensation" serves the same purpose on the robot).
COMMAND_OFFSET = np.array([0.0, 0.0, 0.085])
# Velocity tracking. The policy follows a command only roughly, and how roughly depends on the
# command, the arm pose and the hands. With the hands' arm pose (tests/walk_tracking_check.py):
# 0.1 m/s backward came out at 0.25 m/s (it runs away: 0.15 m/s reached 0.3 m/s within 4 s);
# 0.15 m/s sideways at 0.09 m/s with 0.09 m/s backward drift; a stop from 0.3 m/s backward slid
# 0.44 m. With the arms hanging down over rt/arm_sdk the errors differ. So VelocityTracker corrects
# the command fed to the policy from the pelvis velocity measured over a gait period (TRACK_WINDOW
# policy ticks, which cancels the sway of each step):
# * an integral, remembered per kind of command (normalised LMS on _features: constant, forward,
#   backward, sideways, turning) and learnt only once a command has been steady for TRACK_SETTLE,
#   so a stop falls back to the correction for standing still and a command met before starts
#   from what was learnt;
# * a proportional term;
# * at zero command, a pull back towards where the stop was commanded (the policy brakes slowly).
# It adapts only while the feet carry the weight (not hanging in the band, not fallen).
TRACK_WINDOW = int(round(P.PERIOD / P.CONTROL_DT))
TRACK_KP, TRACK_KI = 0.8, 1.5
TRACK_LIMIT = np.array([0.3, 0.3, 0.6])      # largest correction (m/s, m/s, rad/s)
TRACK_UNIT = np.array([0.3, 0.3, 0.4])       # command scale of the remembered corrections
TRACK_CONSTANT = 0.2                         # weight of the constant feature
TRACK_STEADY = np.array([0.05, 0.05, 0.1])   # command steady within this for TRACK_SETTLE ticks: learn
TRACK_SETTLE = 2 * TRACK_WINDOW              # the measurement window plus the policy's response to a change
TRACK_MIN_LOAD = 0.7                         # share of the weight on the feet needed to adapt
TRACK_HOLD, TRACK_HOLD_LIMIT = 1.0, 0.15     # at zero command: m/s per metre back towards where it was told to stop


def _features(command):
    vx, vy, wz = np.asarray(command, float) / TRACK_UNIT
    return np.array([TRACK_CONSTANT, max(vx, 0.0), min(vx, 0.0), vy, abs(vy), wz, abs(wz)])


def _yaw(quat):
    w, x, y, z = quat
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def _min_jerk(s):
    s = min(max(s, 0.0), 1.0)
    return s * s * s * (10 + s * (-15 + 6 * s))


class VelocityTracker:
    """Corrects the command fed to the walking policy so the pelvis moves at the commanded velocity
    (forward m/s, left m/s, yaw rad/s, in the heading frame). Call at the policy's rate."""

    def __init__(self, data):
        self.data = data
        self.forget()

    def forget(self):
        """Drop what was learned (power-on, reset)."""
        self.weights = np.zeros((3, len(_features(np.zeros(3)))))
        self.restart()

    def restart(self):
        """Stepping (re)starts: measure afresh, keep what was learned."""
        self.poses = deque(maxlen=TRACK_WINDOW + 1)
        self.commands = deque(maxlen=TRACK_SETTLE)
        self.velocity = None              # last measurement, for status and tests
        self.hold = None                  # (x, y) where a zero command found the pelvis

    def _over(self, ticks):
        (x0, y0, a0), (x1, y1, a1) = self.poses[-1 - ticks], self.poses[-1]
        turn = math.atan2(math.sin(a1 - a0), math.cos(a1 - a0))
        heading = a0 + 0.5 * turn
        c, s = math.cos(heading), math.sin(heading)
        dx, dy = x1 - x0, y1 - y0
        return np.array([c * dx + s * dy, -s * dx + c * dy, turn]) / (ticks * P.CONTROL_DT)

    def measure(self):
        """Mean velocity in the heading frame over the last gait period, or None before one has passed.
        Forward speed over half a period: its sway repeats with every step, so it measures sooner."""
        if len(self.poses) <= TRACK_WINDOW:
            return None
        velocity = self._over(TRACK_WINDOW)
        velocity[0] = self._over(TRACK_WINDOW // 2)[0]
        return velocity

    def __call__(self, command, adapt=True):
        d = self.data
        command = np.asarray(command, float)
        x, y, yaw = float(d.qpos[0]), float(d.qpos[1]), _yaw(d.qpos[3:7])
        self.poses.append((x, y, yaw))
        if command.any():
            self.hold = None
        elif self.hold is None:
            self.hold = (x, y)
        self.commands.append(command)
        features = _features(command)
        correction = self.weights @ features
        self.velocity = self.measure()
        if adapt and self.velocity is not None:
            error = command - self.velocity
            steady = (len(self.commands) == TRACK_SETTLE
                      and np.all(np.abs(np.array(self.commands) - command) <= TRACK_STEADY))
            if steady:   # one command for a while: what the policy makes of it
                self.weights += TRACK_KI * P.CONTROL_DT * np.outer(error, features) / (features @ features)
                learned = self.weights @ features
                limited = np.clip(learned, -TRACK_LIMIT, TRACK_LIMIT)   # no wind-up past the limit
                self.weights += np.outer(limited - learned, features) / (features @ features)
            # Proportional term against the command itself, which brakes a stop sooner; for turning
            # against the command averaged like the measurement, so a stop does not also kick the turn
            # rate the other way (stopping a sideways turn with every axis kicked ended in a fall).
            recent = np.mean(list(self.commands)[-TRACK_WINDOW:], axis=0)
            reference = np.array([command[0], command[1], recent[2]])
            correction = self.weights @ features + TRACK_KP * (reference - self.velocity)
            if self.hold is not None:   # stopping: the policy brakes slowly, so also steer back to the spot
                dx, dy, c, s = self.hold[0] - x, self.hold[1] - y, math.cos(yaw), math.sin(yaw)
                correction[:2] += np.clip(TRACK_HOLD * np.array([c * dx + s * dy, -s * dx + c * dy]),
                                          -TRACK_HOLD_LIMIT, TRACK_HOLD_LIMIT)
        return command + np.clip(correction, -TRACK_LIMIT, TRACK_LIMIT)


class StanceIK:
    """Leg joint angles for a given pelvis pose with both feet kept where they are."""

    def __init__(self, model, feet):
        self.model, self.data, self.feet = model, mujoco.MjData(model), feet
        joints = [model.body_jntadr[foot] for foot in feet]  # ankle roll joints
        self.dofs = [list(range(model.jnt_dofadr[j] - 5, model.jnt_dofadr[j] + 1)) for j in joints]
        self.qpos = [list(range(model.jnt_qposadr[j] - 5, model.jnt_qposadr[j] + 1)) for j in joints]
        self.lo = [model.jnt_range[j - 5:j + 1, 0] for j in joints]
        self.hi = [model.jnt_range[j - 5:j + 1, 1] for j in joints]
        self.jacp, self.jacr = np.zeros((3, model.nv)), np.zeros((3, model.nv))

    def solve(self, source, pelvis_pos, pelvis_yaw, pelvis_pitch=0.0, iterations=40):
        m, d = self.model, self.data
        d.qpos[:] = source.qpos
        targets = []
        for foot in self.feet:  # current foot position; sole flat, keeping its heading
            yaw = math.atan2(source.xmat[foot][3], source.xmat[foot][0])
            rot = np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]])
            targets.append((source.xpos[foot].copy(), rot))
        d.qpos[:3] = pelvis_pos
        cy, sy, cp, sp = math.cos(pelvis_yaw / 2), math.sin(pelvis_yaw / 2), math.cos(pelvis_pitch / 2), math.sin(pelvis_pitch / 2)
        d.qpos[3:7] = [cy * cp, -sy * sp, cy * sp, sy * cp]  # yaw, then pitch about the pelvis y axis
        for _ in range(iterations):
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            worst = 0.0
            for foot, (pos, rot), dofs, qadr, lo, hi in zip(self.feet, targets, self.dofs, self.qpos, self.lo, self.hi):
                current = d.xmat[foot].reshape(3, 3)
                error = np.concatenate([pos - d.xpos[foot], 0.5 * sum(np.cross(current[:, i], rot[:, i]) for i in range(3))])
                worst = max(worst, float(np.abs(error).max()))
                mujoco.mj_jacBody(m, d, self.jacp, self.jacr, foot)
                jac = np.vstack([self.jacp[:, dofs], self.jacr[:, dofs]])
                step = jac.T @ np.linalg.solve(jac @ jac.T + 1e-4 * np.eye(6), error)
                d.qpos[qadr] = np.clip(d.qpos[qadr] + step, lo, hi)
            if worst < 1e-4:
                break
        return d.qpos[7:19].copy()


class Balance:
    def __init__(self, model, data, walking_policy=None, policy_path=P.DEFAULT_POLICY):
        self.model, self.data = model, data
        self.policy = walking_policy or P.WalkingPolicy(policy_path)
        self.pelvis = model.body("pelvis").id
        self.feet = [model.body("left_ankle_roll_link").id, model.body("right_ankle_roll_link").id]
        self.weight = float(model.body_subtreemass[self.pelvis]) * 9.81
        self.ik = StanceIK(model, self.feet)
        self._force = np.zeros(6)
        self.tracker = VelocityTracker(data)
        self.reset("step")

    def reset(self, mode="step", forget=False):
        """Switch controller; forget=True also drops the learned walking corrections (power-on)."""
        self.policy.reset()
        if forget:
            self.tracker.forget()
        self.tracker.restart()
        self.mode, self.target = mode, P.DEFAULT_ANGLES.copy()
        self.decimation_left = self.idle_for = self.stood_for = 0.0
        self.com_error = self.com_integral = 0.0
        self.com_previous = None
        self.height = None                       # pelvis height of the current stand pose
        q = self.data.qpos[7:19].copy()
        self.pose = (q, q, 0.0, POSE_SECONDS)    # (from, to, elapsed, duration): blend between stand poses
        self.lean = (0.0, 0.0)                   # intended forward pelvis pitch: (from, to)

    # ------------------------------------------------------------------ sensing
    def foot_loads(self):
        loads = [0.0, 0.0]
        d, m = self.data, self.model
        for i in range(d.ncon):
            contact = d.contact[i]
            for geom in (contact.geom1, contact.geom2):
                body = m.geom_bodyid[geom]
                if body in self.feet:
                    mujoco.mj_contactForce(m, d, i, self._force)
                    loads[self.feet.index(body)] += abs(self._force[0])
        return loads

    def tilt(self):
        w, x, y, z = self.data.qpos[3:7]
        gz = 1 - 2 * (w * w + z * z)        # projected gravity z, -1 when upright
        return math.acos(min(1.0, max(-1.0, -gz)))

    def _heading(self):
        yaw = _yaw(self.data.qpos[3:7])
        return np.array([math.cos(yaw), math.sin(yaw)])

    def feet_offset(self):
        """Fore-aft distance between the feet along the pelvis heading."""
        delta = self.data.xpos[self.feet[0]][:2] - self.data.xpos[self.feet[1]][:2]
        return abs(float(self._heading() @ delta))

    def stance_width(self):
        """Sideways distance from the right to the left foot, across the pelvis heading."""
        (c, s), delta = self._heading(), self.data.xpos[self.feet[0]][:2] - self.data.xpos[self.feet[1]][:2]
        return float(-s * delta[0] + c * delta[1])

    def com_ahead(self):
        """Centre of mass ahead of the middle of the support area, along the heading (m)."""
        middle = 0.5 * (self.data.xpos[self.feet[0]][:2] + self.data.xpos[self.feet[1]][:2])
        return float(self._heading() @ (self.data.subtree_com[self.pelvis][:2] - middle)) - FOOT_CENTER

    def disturbed(self):
        if self.stood_for < STAND_GRACE:
            return self.tilt() > 1.5 * MAX_STAND_TILT
        # While blending into a new pose the body moves on purpose: judge balance by the centre of mass.
        spinning = not self.blending() and float(np.hypot(*self.data.qvel[3:5])) > MAX_STAND_SPIN
        start, goal = self.lean
        intended = start + (goal - start) * _min_jerk(self.pose[2] / self.pose[3])
        return self.tilt() - intended > MAX_STAND_TILT or spinning or abs(self.com_error) > MAX_COM_ERROR

    def can_stop(self):
        """Both feet down and loaded, side by side and apart, body upright and slow, at rest over the
        last gait period (the still stand cannot absorb sideways drift): a moment to stop stepping."""
        left, right = self.foot_loads()
        resting = self.tracker.velocity
        return (left > 0.3 * self.weight and right > 0.3 * self.weight
                and float(np.hypot(*self.data.qvel[:2])) < 0.2
                and resting is not None and float(np.hypot(*resting[:2])) < REST_SPEED and abs(resting[2]) < REST_TURN
                and self.tilt() < math.radians(5) and self.feet_offset() < MAX_FOOT_OFFSET
                and self.stance_width() > MIN_STANCE_WIDTH)

    # ------------------------------------------------------------------ control
    def _new_pose(self, height):
        """Blend from the present target to the stand pose at this pelvis height. Low poses lean the
        pelvis forward, as people do when squatting, so the ankles keep room to balance."""
        d = self.data
        current = self._blended()
        lean = LEAN_PER_METRE * max(0.0, LEAN_BELOW - height)
        # Centre the pelvis sideways between the feet; keep its fore-aft place (the ankles balance that).
        heading = self._heading()
        middle = 0.5 * (d.xpos[self.feet[0]][:2] + d.xpos[self.feet[1]][:2])
        pelvis = middle + heading * float(heading @ (d.qpos[:2] - middle))
        goal = self.ik.solve(d, np.array([pelvis[0], pelvis[1], height]), _yaw(d.qpos[3:7]), lean)
        duration = max(POSE_SECONDS, abs(height - float(d.qpos[2])) / HEIGHT_SPEED)
        self.pose, self.height, self.lean = (current, goal, 0.0, duration), height, (self.lean[1], lean)

    def _blended(self):
        start, goal, elapsed, duration = self.pose
        return start + (goal - start) * _min_jerk(elapsed / duration)

    def update(self, dt, command, keep_stepping=False, height=None):
        """Advance by dt and return (targets, kp, kd) for the 12 leg motors. height: pelvis height
        for the still stand in metres (None keeps the height the robot stopped at)."""
        d = self.data
        command = np.asarray(command, float)
        moving = bool(np.any(np.abs(command) > 1e-3))
        self.idle_for = 0.0 if moving or keep_stepping else self.idle_for + dt
        if self.mode == "stand" and (moving or keep_stepping or self.disturbed()):
            self.reset("step")
        elif self.mode == "step" and self.idle_for >= SETTLE_SECONDS and self.can_stop():
            self.reset("stand")
        q, dq = d.qpos[7:19], d.qvel[6:18]
        if self.mode == "step":
            self.decimation_left -= dt
            if self.decimation_left <= 1e-9:
                self.decimation_left += P.CONTROL_DT
                loaded = sum(self.foot_loads()) > TRACK_MIN_LOAD * self.weight and self.tilt() < MAX_STAND_TILT
                fed = self.tracker(command, adapt=loaded) + COMMAND_OFFSET
                self.target = self.policy.step(d.qpos[3:7], d.qvel[3:6], q, dq, fed)
            return self.target, P.KP, P.KD
        # Upright pelvis over the feet where they are; re-solved when the height changes.
        wanted = float(d.qpos[2]) if self.height is None and height is None else (height or self.height)
        if self.height is None or abs(wanted - self.height) > 0.005:
            self._new_pose(wanted)
        self.stood_for += dt
        start, goal, elapsed, duration = self.pose
        self.pose = (start, goal, elapsed + dt, duration)
        target = self._blended()
        # Ankle strategy: a positive ankle pitch offset turns the body back over the feet.
        self.com_error = error = self.com_ahead()
        rate = 0.0 if self.com_previous is None else (error - self.com_previous) / dt
        self.com_previous = error
        self.com_integral = float(np.clip(self.com_integral + error * dt, -0.05, 0.05))
        lean = COM_KP * error + COM_KD * rate + COM_KI * self.com_integral + PITCH_KD * d.qvel[4]
        target[[4, 10]] += float(np.clip(lean, -MAX_LEAN, MAX_LEAN))
        return target, STAND_KP, STAND_KD

    def blending(self):
        return self.mode == "stand" and self.pose[2] < self.pose[3]
