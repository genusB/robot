"""Low-level G1 connector: rt/lowstate in, rt/lowcmd out (unitree_hg IDL, 29 body joints).

This is the interface of Unitree's "Basic Motion Routine" (g1_ankle_swing_example) and the one every
public G1 simulator implements. Joint order follows the official G1 29-DoF table (see G1Joint).

Safety behaviour:
* Nothing is published until the first command; connecting only listens.
* After a command, the writer republishes it at a fixed rate. If the caller stops refreshing it for
  ``command_timeout`` seconds, motors switch to damping (kp=0, kd>0), Unitree's standard safe state.
* close() sends damping for a short time before stopping, because motors may hold the last command.
* A robot profile requires allow_robot=True and a released built-in motion service (debug mode).
  Otherwise the built-in controller and these commands would fight over the motors.
"""
import math
import threading
import time
from dataclasses import dataclass, field

from . import dds
from .crc import lowcmd_crc, lowstate_crc
from .timing import high_resolution_timer

LOWCMD_TOPIC = "rt/lowcmd"
LOWSTATE_TOPIC = "rt/lowstate"
NUM_MOTORS = 29
MODE_PR, MODE_AB = 0, 1

# Conservative application limits, not hardware ratings. Official examples use kp 40-100, kd 1-2.
MAX_KP = 200.0
MAX_KD = 10.0
MAX_TAU = 40.0
DAMPING_KD = 2.0


class G1Joint:
    LeftHipPitch, LeftHipRoll, LeftHipYaw, LeftKnee, LeftAnklePitch, LeftAnkleRoll = range(0, 6)
    RightHipPitch, RightHipRoll, RightHipYaw, RightKnee, RightAnklePitch, RightAnkleRoll = range(6, 12)
    WaistYaw, WaistRoll, WaistPitch = 12, 13, 14  # Roll/pitch invalid on waist-locked 23/29-DoF units
    LeftShoulderPitch, LeftShoulderRoll, LeftShoulderYaw, LeftElbow = range(15, 19)
    LeftWristRoll, LeftWristPitch, LeftWristYaw = 19, 20, 21  # Pitch/yaw invalid on 23-DoF
    RightShoulderPitch, RightShoulderRoll, RightShoulderYaw, RightElbow = range(22, 26)
    RightWristRoll, RightWristPitch, RightWristYaw = 26, 27, 28
    # Parallel-mechanism motors addressed in MODE_AB (same slots as pitch/roll in MODE_PR).
    LeftAnkleB, LeftAnkleA, RightAnkleB, RightAnkleA = 4, 5, 10, 11
    WaistA, WaistB = 13, 14


@dataclass(frozen=True)
class JointCommand:
    q: tuple
    dq: tuple
    kp: tuple
    kd: tuple
    tau: tuple
    mode_pr: int = MODE_PR

    @classmethod
    def damping(cls, kd=DAMPING_KD):
        zero = (0.,) * NUM_MOTORS
        return cls(zero, zero, zero, (float(kd),) * NUM_MOTORS, zero)


def make_command(q, dq=None, kp=None, kd=None, tau=None, mode_pr=MODE_PR):
    """Validate a 29-joint command. Rejects instead of clamping so mistakes are visible."""
    def vector(name, values, default, limit=None, nonnegative=False):
        values = default if values is None else values
        if len(values) != NUM_MOTORS:
            raise ValueError(f"{name} needs {NUM_MOTORS} values, got {len(values)}.")
        out = tuple(float(v) for v in values)
        for i, v in enumerate(out):
            if not math.isfinite(v):
                raise ValueError(f"{name}[{i}] is not finite.")
            if nonnegative and v < 0:
                raise ValueError(f"{name}[{i}] must be >= 0.")
            if limit is not None and abs(v) > limit:
                raise ValueError(f"{name}[{i}]={v} exceeds the connector limit {limit}.")
        return out

    if mode_pr not in (MODE_PR, MODE_AB):
        raise ValueError("mode_pr must be MODE_PR (0) or MODE_AB (1).")
    zero = (0.,) * NUM_MOTORS
    return JointCommand(vector("q", q, None), vector("dq", dq, zero),
                        vector("kp", kp, None, MAX_KP, True), vector("kd", kd, None, MAX_KD, True),
                        vector("tau", tau, zero, MAX_TAU), mode_pr)


class CommandGate:
    """Chooses what to publish each tick; stale commands become damping. Pure logic for tests."""

    def __init__(self, timeout, clock=time.monotonic):
        self.timeout = timeout
        self.clock = clock
        self.command = None
        self.stamp = None

    def set(self, command):
        self.command, self.stamp = command, self.clock()

    @property
    def started(self):
        return self.command is not None

    def output(self):
        """(command, stale) or (None, False) before the first command."""
        if self.command is None:
            return None, False
        if self.clock() - self.stamp > self.timeout:
            return JointCommand.damping(), True
        return self.command, False


@dataclass
class LowState:
    tick: int
    mode_machine: int
    mode_pr: int
    q: tuple
    dq: tuple
    tau: tuple
    rpy: tuple
    gyro: tuple
    quaternion: tuple
    max_temperature: int
    motor_errors: dict
    crc_ok: bool
    received: float = field(default_factory=time.monotonic)

    @property
    def age(self):
        return time.monotonic() - self.received


def imu_rpy(imu_state):
    """Roll, pitch, yaw in radians. unitree_mujoco's Python bridge fills only the quaternion
    (w, x, y, z), so derive rpy from it when the rpy field is all zeros."""
    rpy = tuple(imu_state.rpy)
    w, x, y, z = imu_state.quaternion
    if any(rpy) or not any((w, x, y, z)):
        return rpy
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return roll, pitch, yaw


class LowLevelConnector:
    def __init__(self, profile, rate_hz=500.0, command_timeout=0.1, verify_state_crc=None):
        if not 1 <= rate_hz <= 1000:
            raise ValueError("rate_hz must be between 1 and 1000.")
        self.profile = profile
        self.period = 1.0 / rate_hz
        self.gate = CommandGate(command_timeout)
        # unitree_mujoco does not fill LowState_.crc, so only the robot profile enforces it.
        self.verify_state_crc = profile.kind == "robot" if verify_state_crc is None else verify_state_crc
        self._lock = threading.Lock()
        self._state = None
        self._state_event = threading.Event()
        self._stop = threading.Event()
        self._thread = None
        self._writer = self._subscriber = self._restore_timer = None
        self.stats = {"published": 0, "stale_ticks": 0, "crc_rejected": 0, "publish_hz": 0.0}

    # Lifecycle -------------------------------------------------------------
    def start(self, allow_robot=False):
        if self.profile.kind == "robot" and not allow_robot:
            raise PermissionError("Low-level control of the real robot needs allow_robot=True, a suspended robot and debug mode.")
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
        dds.initialize(self.profile)
        if self.profile.kind == "robot":
            require_motion_service_released()
        self._writer = dds.Writer(LOWCMD_TOPIC, LowCmd_)
        self._subscriber = dds.subscribe(LOWSTATE_TOPIC, LowState_, self._on_state, 1)
        self._restore_timer = high_resolution_timer()
        self._thread = threading.Thread(target=self._run, name="g1-lowcmd", daemon=True)
        self._thread.start()
        return self

    def close(self, damp_seconds=0.5):
        if self._thread is None:
            return
        if self.gate.started:
            self.gate.set(JointCommand.damping())  # Stale damping is still damping.
            time.sleep(damp_seconds)
        self._stop.set()
        self._thread.join(1)
        self._thread = None
        if self._subscriber:
            self._subscriber.Close()
        self._restore_timer()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    # Inputs and outputs ----------------------------------------------------
    def wait_for_state(self, timeout=3.0):
        if not self._state_event.wait(timeout):
            raise TimeoutError(f"No rt/lowstate on {self.profile.describe()} within {timeout:.1f} s. Is the robot or simulator running?")
        return self.state()

    def state(self):
        with self._lock:
            return self._state

    @property
    def subscribers(self):
        """Readers matched on rt/lowcmd (the robot or simulator listening)."""
        return 0 if self._writer is None else self._writer.matched

    def command(self, q, dq=None, kp=None, kd=None, tau=None, mode_pr=MODE_PR):
        """Set the target; call again faster than command_timeout or the motors fall back to damping."""
        if self._thread is None:
            raise RuntimeError("start() the connector first.")
        if self.state() is None:
            raise RuntimeError("No low state yet; commands need mode_machine from rt/lowstate.")
        self.gate.set(make_command(q, dq, kp, kd, tau, mode_pr))

    def damp(self, kd=DAMPING_KD):
        self.gate.set(JointCommand.damping(kd))

    # Internals -------------------------------------------------------------
    def _on_state(self, msg):
        crc_ok = lowstate_crc(msg) == msg.crc
        if self.verify_state_crc and not crc_ok:
            self.stats["crc_rejected"] += 1
            return
        motors = msg.motor_state[:NUM_MOTORS]
        sample = LowState(
            tick=msg.tick, mode_machine=msg.mode_machine, mode_pr=msg.mode_pr,
            q=tuple(m.q for m in motors), dq=tuple(m.dq for m in motors), tau=tuple(m.tau_est for m in motors),
            rpy=imu_rpy(msg.imu_state), gyro=tuple(msg.imu_state.gyroscope), quaternion=tuple(msg.imu_state.quaternion),
            max_temperature=max(t for m in motors for t in m.temperature),
            motor_errors={i: m.motorstate for i, m in enumerate(motors) if m.motorstate},
            crc_ok=crc_ok)
        with self._lock:
            self._state = sample
        self._state_event.set()

    def _run(self):
        from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
        msg = unitree_hg_msg_dds__LowCmd_()
        next_tick = time.perf_counter()
        window_start, window_count = next_tick, 0
        while not self._stop.is_set():
            command, stale = self.gate.output()
            state = self.state()
            if command is not None and state is not None:
                self._fill(msg, command, state.mode_machine)
                self._writer.write(msg)
                self.stats["published"] += 1
                self.stats["stale_ticks"] += stale
                window_count += 1
            now = time.perf_counter()
            if now - window_start >= 1.0:
                self.stats["publish_hz"] = round(window_count / (now - window_start), 1)
                window_start, window_count = now, 0
            next_tick += self.period
            if next_tick < now:  # Fell behind: do not burst to catch up.
                next_tick = now + self.period
            time.sleep(max(0.0, next_tick - time.perf_counter()))

    @staticmethod
    def _fill(msg, command, mode_machine):
        msg.mode_pr = command.mode_pr
        msg.mode_machine = mode_machine
        for i, motor in enumerate(msg.motor_cmd):
            if i < NUM_MOTORS:
                motor.mode = 1
                motor.q, motor.dq, motor.tau = command.q[i], command.dq[i], command.tau[i]
                motor.kp, motor.kd = command.kp[i], command.kd[i]
            else:
                motor.mode, motor.q, motor.dq, motor.tau, motor.kp, motor.kd = 0, 0., 0., 0., 0., 0.
        msg.crc = 0
        msg.crc = lowcmd_crc(msg)


def require_motion_service_released(timeout=2.0):
    """Refuse low-level control while the built-in motion service owns the motors.

    Deliberately does not call ReleaseMode(): leaving the built-in controller is a physical
    procedure (suspend the robot, enter debug mode with the remote) the operator must perform.
    """
    from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient
    client = MotionSwitcherClient()
    client.SetTimeout(timeout)
    client.Init()
    code, result = client.CheckMode()
    if code != 0 or not isinstance(result, dict):
        raise RuntimeError(f"Could not confirm the motion service is released (MotionSwitcher CheckMode returned {code}).")
    if result.get("name"):
        raise RuntimeError(f"Built-in motion mode '{result['name']}' is active. Suspend the robot and enter debug mode first.")
