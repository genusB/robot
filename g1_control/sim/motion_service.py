"""Simulated stand-in for the G1's built-in motion services, served over DDS RPC.

Implements the request/response API of the robot's "sport" (LocoClient) and "arm"
(G1ArmActionClient) services, so a client cannot tell from the protocol that it is talking to the
simulator. Modes follow the G1 Remote Control User Manual: the robot powers on in Zero Torque Mode,
then Damping Mode -> Lock Stand -> Main Operation Control; other switches are refused (3205) as
documented in catalog.ENTRY.

Behaviour is not Unitree's firmware:
* Position modes (Lock Stand, Squat, Seated) move the joints to a pose with stiff PD and no balance.
* Main Operation Control runs balance.Balance: Unitree's pre-trained walking policy from
  unitree_rl_gym for stepping, and a still stand with an ankle strategy, switching as the manual's
  Standing mode describes. It balances without the support band.
* Gestures are scripted arm trajectories (motions.py); they start once the robot stands still.
* Lying And Standing, and Squat Switch from Damping Mode, are not simulated (refused).

Low-level rt/lowcmd takes over the motors for 0.25 s after each message, like user control.

rt/arm_sdk is emulated as in Unitree's g1_arm7_sdk_dds_example: a LowCmd whose motor_cmd[12..28]
(waist and arms) carry targets and gains, and whose unused slot motor_cmd[29].q is a weight from 0
(motion service only) to 1 (arm_sdk only); targets and gains are blended by it while the service
keeps balancing and walking. It acts in Lock Stand and the Main Operation Control modes. If messages
stop for ARM_SDK_STALE seconds, the weight decays back to 0 at ARM_SDK_DECAY per second. What the
real firmware does when arm_sdk messages stop is not documented; clients should ramp the weight out.
"""
import json
import math
import threading

import numpy as np

from ..catalog import ENTRY, MOTION_MODES, POSITION_MODES, fsm_name
from ..connectors.lowlevel import NUM_MOTORS
from . import motions as M

HIGH_STAND_SENTINEL = 4294967295
LOWCMD_HOLD = 0.25
POSITION_SECONDS = 4.0       # manual: "slowly ... within 5 seconds"
STAND_HEIGHT = {"normal": 0.765, "high": 0.785, "low": 0.69}   # pelvis height (m) when standing still
SQUAT_HEIGHT = 0.66
GESTURE_WAIT = 4.0           # seconds a gesture may wait for the robot to stand still
TURN_RATE = 0.8              # rad/s commanded for Turn Around And Waves Hand

# PD gains per slot. Position modes hold the legs stiffly enough to stand without balance control.
LEG_KP = np.array([400, 400, 400, 500, 400, 250] * 2, float)
LEG_KD = np.array([6, 6, 6, 8, 5, 4] * 2, float)
WAIST_KP, WAIST_KD = np.array([200, 200, 200], float), np.array([4, 4, 4], float)
ARM_KP = np.array([60, 60, 40, 40, 20, 20, 20] * 2, float)
ARM_KD = np.array([1.5, 1.5, 1, 1, 0.5, 0.5, 0.5] * 2, float)
DAMPING_KD = 2.0

RPC_OK, RPC_PARAM, RPC_REJECTED = 0, 3204, 3205
ARM_SDK_TOPIC = "rt/arm_sdk"
ARM_SDK = slice(12, 29)       # waist + arms
ARM_SDK_WEIGHT_SLOT = 29      # Unitree's kNotUsedJoint: its q carries the weight
ARM_SDK_STALE = 0.25          # s without a message before the weight starts to decay
ARM_SDK_DECAY = 1.0           # weight per second
ARM_SDK_MODES = MOTION_MODES | {4}
ARM_SDK_MAX_KP, ARM_SDK_MAX_KD = 150.0, 5.0
ARMS_REST = np.array(M.STAND)[15:29]


def smooth(s):
    s = min(max(s, 0.0), 1.0)
    return s * s * s * (10 + s * (-15 + 6 * s))  # minimum-jerk profile


def _yaw(quat):
    w, x, y, z = quat
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


class Trajectory:
    """Joint-space keyframes: [(duration, target_vector)], optional oscillation, then hold or return."""

    def __init__(self, start, frames, oscillate=None, hold=True, back=None, now=0.0):
        self.points, t = [(now, np.array(start, float))], now
        for duration, target in frames:
            t += duration
            self.points.append((t, np.array(target, float)))
        self.oscillate = oscillate  # (slot, amplitude, hz, seconds)
        self.osc_end = t + (oscillate[3] if oscillate else 0.0)
        self.back = None if hold or back is None else np.array(back, float)
        self.end = self.osc_end + (1.0 if self.back is not None else 0.0)

    def sample(self, now):
        if now >= self.osc_end:
            last = self.points[-1][1]
            if self.back is None:
                return last
            return last + (self.back - last) * smooth((now - self.osc_end) / 1.0)
        for (t0, q0), (t1, q1) in zip(self.points, self.points[1:]):
            if now < t1:
                return q0 + (q1 - q0) * smooth((now - t0) / max(t1 - t0, 1e-6))
        q = self.points[-1][1].copy()
        if self.oscillate:
            slot, amplitude, hz, _ = self.oscillate
            q[slot] += amplitude * math.sin(2 * math.pi * hz * (now - self.points[-1][0]))
        return q

    def done(self, now):
        return now >= self.end


class SimMotionService:
    def __init__(self, model, data, band, clock=None, balance=None, arms_rest=None, physics_lock=None):
        self.model, self.data, self.band = model, data, band
        # The simulator's physics lock, for reading contacts from an RPC thread. Lock order: physics, then self.lock.
        self.physics_lock = physics_lock or threading.Lock()
        # Arm pose while standing and walking; heavier hands need their own (g1_hands.ARMS_REST).
        self.arms_rest = ARMS_REST if arms_rest is None else np.asarray(arms_rest, dtype=float)
        self.clock = clock or (lambda: float(data.time))  # simulated time: motions keep pace with physics
        self.lock = threading.Lock()
        self.qadr = np.array([model.jnt_qposadr[model.actuator_trnid[i, 0]] for i in range(model.nu)])
        self.dadr = np.array([model.jnt_dofadr[model.actuator_trnid[i, 0]] for i in range(model.nu)])
        self.lo = np.array([model.jnt_range[model.actuator_trnid[i, 0]][0] for i in range(model.nu)])
        self.hi = np.array([model.jnt_range[model.actuator_trnid[i, 0]][1] for i in range(model.nu)])
        self.balance, self.balance_error = balance, None
        if self.balance is None:
            try:
                from .balance import Balance
                self.balance = Balance(model, data)
            except (OSError, ValueError) as exc:  # policy archive missing or unreadable
                self.balance_error = str(exc)
        self.servers = []
        self.reset()

    def reset(self):
        """Power-on state: Zero Torque Mode, nothing scheduled."""
        with self.lock:
            self.fsm, self.motion_fsm = 0, 500
            self.body = None                 # Trajectory for legs + waist in position modes
            self.arms = None                 # Trajectory for arms
            self.gesture, self.pending = None, None
            self.velocity, self.velocity_until = np.zeros(3), 0.0
            self.turn = None                 # {"left": radians, "yaw": last yaw}
            self.balance_mode, self.stand, self.squatting = 0, "normal", False
            self.lowcmd_at = -1.0
            self.target = None
            self.arm_sdk, self.arm_sdk_weight = None, 0.0
            self.event = "Powered on in Zero Torque Mode. Start-up: Damping Mode, then Lock Stand."
        if self.balance is not None:
            self.balance.reset("step", forget=True)

    # ------------------------------------------------------------------ RPC side
    def start_servers(self):
        from unitree_sdk2py.g1.arm import g1_arm_action_api as arm_api
        from unitree_sdk2py.g1.loco import g1_loco_api as loco
        from unitree_sdk2py.rpc.server import Server

        class _Server(Server):
            def __init__(self, name, version, handlers):
                super().__init__(name)
                self._version, self._handlers = version, handlers

            def Init(self):
                self._SetApiVersion(self._version)
                for api_id, handler in self._handlers.items():
                    self._RegistHandler(api_id, handler, False)

        sport = {loco.ROBOT_API_ID_LOCO_GET_FSM_ID: self.get_fsm_id,
                 loco.ROBOT_API_ID_LOCO_GET_FSM_MODE: self.get_fsm_mode,
                 loco.ROBOT_API_ID_LOCO_SET_FSM_ID: self.set_fsm_id,
                 loco.ROBOT_API_ID_LOCO_SET_BALANCE_MODE: self.set_balance_mode,
                 loco.ROBOT_API_ID_LOCO_SET_STAND_HEIGHT: self.set_stand_height,
                 loco.ROBOT_API_ID_LOCO_SET_VELOCITY: self.set_velocity,
                 loco.ROBOT_API_ID_LOCO_SET_ARM_TASK: self.set_task}
        arm = {arm_api.ROBOT_API_ID_ARM_ACTION_EXECUTE_ACTION: self.execute_action,
               arm_api.ROBOT_API_ID_ARM_ACTION_GET_ACTION_LIST: self.get_action_list}
        for name, version, handlers in ((loco.LOCO_SERVICE_NAME, loco.LOCO_API_VERSION, sport),
                                        (arm_api.ARM_ACTION_SERVICE_NAME, arm_api.ARM_ACTION_API_VERSION, arm)):
            server = _Server(name, version, handlers)
            server.Init()
            server.Start(False)
            self.servers.append(server)

    @staticmethod
    def _param(parameter, key="data"):
        return json.loads(parameter or "{}").get(key)

    def _refuse(self, message, code=RPC_REJECTED):
        self.event = message
        return code, ""

    def get_fsm_id(self, _parameter):
        return RPC_OK, json.dumps({"data": self.fsm})

    def get_fsm_mode(self, _parameter):
        stepping = self.fsm in MOTION_MODES and self.balance is not None and self.balance.mode == "step"
        return RPC_OK, json.dumps({"data": int(stepping)})

    def set_fsm_id(self, parameter):
        fsm = self._param(parameter)
        if type(fsm) is not int or fsm not in ENTRY:
            return self._refuse(f"SetFsmId({fsm}) is not simulated.", RPC_PARAM)
        allowed = ENTRY[fsm]
        if allowed is not None and self.fsm not in allowed:
            return self._refuse(f"{fsm_name(fsm)} cannot be entered from {fsm_name(self.fsm)} "
                                f"(allowed from: {', '.join(fsm_name(f) for f in sorted(allowed))}).")
        if fsm == 702:
            return self._refuse("Lying And Standing is not simulated. Use Reset robot in the simulator view.")
        if fsm == 706 and self.fsm == 1:
            return self._refuse("Squat Switch from Damping Mode (squatting boot) is not simulated.")
        if (fsm in MOTION_MODES or fsm == 706) and self.balance is None:
            return self._refuse(f"{fsm_name(fsm)} needs Unitree's walking policy: {self.balance_error}")
        loads = None
        if fsm in MOTION_MODES:
            with self.physics_lock:  # contacts change while mj_step runs; this is an RPC thread
                loads = self.balance.foot_loads()
        with self.lock:
            now = self.clock()
            if fsm in (0, 1):
                self.body = self.arms = self.pending = self.gesture = self.turn = None
                self.velocity_until, self.balance_mode, self.squatting = 0.0, 0, False
                label = fsm_name(fsm)
            elif fsm in POSITION_MODES:
                pose = {2: M.SQUAT, 3: M.SIT, 4: M.STAND}[fsm]
                start = self.body.sample(now) if self.body else self._current()[:15]
                self.body = Trajectory(start, [(POSITION_SECONDS, np.array(pose)[:15])], now=now)
                self.arms = Trajectory(self._current_arms(now), [(POSITION_SECONDS, self.arms_rest)], now=now)
                self.pending = self.gesture = self.turn = None
                self.squatting, self.stand = False, "normal"
                label = fsm_name(fsm) + " (moving into position, no balance control)"
            elif fsm == 706:
                if self.fsm == 706:
                    self.squatting = not self.squatting
                else:
                    self.squatting, self.motion_fsm = True, self.fsm
                self.velocity_until, self.balance_mode = 0.0, 0
                label = "Squat Switch: " + ("squatting down" if self.squatting else "standing up")
            else:  # Main Operation Control, from Lock Stand or another motion mode
                if self.fsm == 4:
                    left, right = loads
                    on_ground = min(left, right) > 0.15 * self.balance.weight
                    self.balance.reset("stand" if on_ground else "step")
                    self.body = None
                    label = fsm_name(fsm) + (": balancing" if on_ground else
                                             ": feet are not on the ground, so it steps in the air")
                else:
                    label = fsm_name(fsm)
                self.motion_fsm = fsm
            self.fsm = fsm
            self.event = label + "."
        return RPC_OK, ""

    def set_balance_mode(self, parameter):
        mode = self._param(parameter)
        if mode not in (0, 1):
            return RPC_PARAM, ""
        if self.fsm not in MOTION_MODES:
            return self._refuse(f"SetBalanceMode needs Main Operation Control (now {fsm_name(self.fsm)}).")
        self.balance_mode = mode
        self.event = "Keep Stepping." if mode else "Standing: stands still at zero command."
        return RPC_OK, ""

    def set_stand_height(self, parameter):
        value = self._param(parameter)
        if value not in (0, HIGH_STAND_SENTINEL):
            return RPC_PARAM, ""
        if self.fsm not in MOTION_MODES:
            return self._refuse(f"SetStandHeight needs Main Operation Control (now {fsm_name(self.fsm)}).")
        self.stand = "high" if value else "low"
        self.event = f"{self.stand.capitalize()} Stand (applies while standing still)."
        return RPC_OK, ""

    def set_velocity(self, parameter):
        request = json.loads(parameter or "{}")
        velocity, duration = request.get("velocity"), request.get("duration", 1.0)
        if (not isinstance(velocity, list) or len(velocity) != 3
                or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in velocity + [duration])):
            return RPC_PARAM, ""
        if self.fsm not in MOTION_MODES:
            if any(velocity):
                self.event = f"Velocity ignored in {fsm_name(self.fsm)}. Walking needs Main Operation Control."
            return RPC_OK, ""
        self.velocity = np.clip(np.array(velocity, float), [-0.6, -0.5, -1.0], [1.0, 0.5, 1.0])
        self.velocity_until = self.clock() + max(0.0, min(float(duration), 2.0))
        return RPC_OK, ""

    def set_task(self, parameter):
        task = self._param(parameter)
        if task not in (0, 1, 2, 3):
            return RPC_PARAM, ""
        labels = ["Wave Hand", "Turn Around And Waves Hand", "Handshake", "End Handshake"]
        return self._gesture(f"task_{int(task)}", labels[int(task)])

    def execute_action(self, parameter):
        action = self._param(parameter)
        if action not in M.ARM_ACTIONS:
            return RPC_PARAM, ""
        if action == 99:
            if self.fsm not in MOTION_MODES:
                return self._refuse(f"Release arm needs Main Operation Control (now {fsm_name(self.fsm)}).")
            with self.lock:
                now = self.clock()
                self.arms = Trajectory(self._current_arms(now), [(1.0, self.arms_rest)], now=now)
                self.gesture, self.pending, self.event = None, None, "Arms released to rest."
            return RPC_OK, ""
        return self._gesture(action, M.ARM_ACTIONS[action].capitalize())

    def get_action_list(self, _parameter):
        return RPC_OK, json.dumps([{"id": k, "name": v} for k, v in M.ARM_ACTIONS.items()])

    # ------------------------------------------------------------------ motion
    def _current(self):
        return self.data.qpos[self.qadr].copy()

    def _current_arms(self, now):
        return self.arms.sample(now) if self.arms else self._current()[15:29]

    def _gesture(self, key, label):
        if self.fsm not in MOTION_MODES:
            return self._refuse(f"{label} needs Main Operation Control (now {fsm_name(self.fsm)}).")
        if self.balance_mode == 1:
            return self._refuse(f"{label} plays while Standing. Switch Keep Stepping off first (START).")
        with self.lock:
            self.velocity_until = 0.0
            self.pending = (key, label, self.clock())
            self.event = f"{label}: waiting for the robot to stand still." if self.balance.mode == "step" else label + "."
        return RPC_OK, ""

    def _start_gesture(self, key, label, now):
        spec = M.GESTURES[key]
        frames = [(seconds, np.array(M.pose(M.STAND, **arms))[15:29]) for seconds, arms in spec["frames"]]
        oscillate = None
        if "wave" in spec:
            joint, amplitude, hz, duration = spec["wave"]
            oscillate = (getattr(M.J, joint) - 15, amplitude, hz, duration)
        self.arms = Trajectory(self._current_arms(now), frames, oscillate, hold=spec.get("hold", False),
                               back=self.arms_rest, now=now)
        self.turn = {"left": spec["turn"], "yaw": _yaw(self.data.qpos[3:7])} if spec.get("turn") else None
        self.gesture = label
        self.event = label + (" (held; Release arm returns)." if spec.get("hold") else ".")

    def note_lowcmd(self):
        self.lowcmd_at = self.clock()

    def feet_load(self):
        """Share of the robot's weight carried by its feet (0 hanging, about 1 standing).
        Call with the physics lock held (contacts change while mj_step runs)."""
        if self.balance is None:
            return None
        return round(sum(self.balance.foot_loads()) / self.balance.weight, 2)

    def note_arm_sdk(self, msg):
        """rt/arm_sdk subscriber (DDS thread)."""
        cmd = msg.motor_cmd
        weight = float(cmd[ARM_SDK_WEIGHT_SLOT].q)
        values = [[float(getattr(cmd[i], field)) for i in range(ARM_SDK.start, ARM_SDK.stop)] for field in ("q", "kp", "kd")]
        if not math.isfinite(weight) or not all(math.isfinite(v) for row in values for v in row):
            return
        with self.lock:
            self.arm_sdk = {"q": np.array(values[0]), "kp": np.clip(values[1], 0, ARM_SDK_MAX_KP),
                            "kd": np.clip(values[2], 0, ARM_SDK_MAX_KD), "weight": min(max(weight, 0.0), 1.0), "at": self.clock()}

    def _blend_arm_sdk(self, target, kp, kd, now):
        sdk, weight = self.arm_sdk, 0.0
        if sdk is not None and self.fsm in ARM_SDK_MODES:
            age = now - sdk["at"]
            weight = sdk["weight"] if age <= ARM_SDK_STALE else max(0.0, sdk["weight"] - ARM_SDK_DECAY * (age - ARM_SDK_STALE))
        if weight > 0:
            q = np.clip(sdk["q"], self.lo[ARM_SDK], self.hi[ARM_SDK])
            target[ARM_SDK] = (1 - weight) * target[ARM_SDK] + weight * q
            kp[ARM_SDK] = (1 - weight) * kp[ARM_SDK] + weight * sdk["kp"]
            kd[ARM_SDK] = (1 - weight) * kd[ARM_SDK] + weight * sdk["kd"]
        self.arm_sdk_weight = weight

    def step(self, dt):
        """Call from the physics loop while holding the physics lock, before mj_step."""
        now = self.clock()
        d = self.data
        if now - self.lowcmd_at < LOWCMD_HOLD:
            return
        q, dq = d.qpos[self.qadr], d.qvel[self.dadr]
        if self.fsm == 0:
            d.ctrl[:NUM_MOTORS] = 0.0
            return
        if self.fsm == 1:
            d.ctrl[:NUM_MOTORS] = -DAMPING_KD * dq
            return
        with self.lock:
            target, kp, kd = np.empty(NUM_MOTORS), np.empty(NUM_MOTORS), np.empty(NUM_MOTORS)
            kp[12:15], kd[12:15], kp[15:], kd[15:] = WAIST_KP, WAIST_KD, ARM_KP, ARM_KD
            if self.fsm in POSITION_MODES:
                target[:15] = self.body.sample(now) if self.body else q[:15]
                kp[:12], kd[:12] = LEG_KP, LEG_KD
            else:
                target[:12], kp[:12], kd[:12] = self._legs(dt, now)
                target[12:15] = 0.0
            if self.pending and (self.balance.mode == "stand" or now - self.pending[2] > GESTURE_WAIT):
                key, label, _ = self.pending
                self.pending = None
                if self.balance.mode == "stand":
                    self._start_gesture(key, label, now)
                else:
                    self.event = f"{label} cancelled: the robot did not come to a stand."
            target[15:] = self.arms.sample(now) if self.arms else self.arms_rest
            if self.arms and self.arms.done(now) and self.gesture and self.arms.back is not None:
                self.gesture = None
            self._blend_arm_sdk(target, kp, kd, now)
        target = np.clip(target, self.lo, self.hi)
        d.ctrl[:NUM_MOTORS] = kp * (target - q) - kd * dq
        self.target = target

    def _legs(self, dt, now):
        command = self.velocity.copy() if now < self.velocity_until and not self.squatting else np.zeros(3)
        if self.turn:
            yaw = _yaw(self.data.qpos[3:7])
            turned = math.atan2(math.sin(yaw - self.turn["yaw"]), math.cos(yaw - self.turn["yaw"]))
            self.turn["left"] -= turned
            self.turn["yaw"] = yaw
            command[2] = TURN_RATE if self.turn["left"] > 0 else 0.0
            if self.turn["left"] <= 0:
                self.turn = None
        height = SQUAT_HEIGHT if self.squatting else STAND_HEIGHT[self.stand]
        legs = self.balance.update(dt, command, keep_stepping=self.balance_mode == 1, height=height)
        if (self.fsm == 706 and not self.squatting and self.balance.mode == "stand"
                and not self.balance.blending() and abs(self.balance.height - height) < 0.01):
            self.fsm = self.motion_fsm
            self.event = f"Stood up: {fsm_name(self.fsm)}."
        return legs

    def status(self):
        now = self.clock()
        balance = self.balance.mode if self.balance is not None and self.fsm in MOTION_MODES | {706} else None
        return {"fsm": self.fsm, "fsm_name": fsm_name(self.fsm), "balance": balance,
                "walking": balance == "step", "gesture": self.gesture or (self.pending[1] if self.pending else None),
                "stand": self.stand, "balance_mode": self.balance_mode, "squatting": self.squatting,
                "feet_load": self.feet_load(), "policy": self.balance_error is None,
                "lowcmd_override": now - self.lowcmd_at < LOWCMD_HOLD, "arm_sdk": round(self.arm_sdk_weight, 2),
                "arms_q": [round(float(v), 3) for v in self.data.qpos[self.qadr[15:29]]],
                "event": self.event}
