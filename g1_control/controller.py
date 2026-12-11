"""Serialized control, browser ownership, finite velocity leases, and checked RPC results."""
import math
import threading
import time
import uuid
from collections import deque

from .catalog import ACTIONS, FSM_NAMES, MOTION_MODES, fsm_name
from .connectors.profiles import SIM_DOMAIN, sim_profile
from .transport import RPC_ERRORS, RobotSDK, SimulatorSDK, parse_action_ids

ARM_SDK_MODES = MOTION_MODES | {4}   # rt/arm_sdk needs a standing robot: Lock Stand or Main Operation Control

LEASE_SECONDS = 0.65
DRIVE_SECONDS = 0.35
MAX_LINEAR = 0.3
MAX_YAW = 0.4
CAMERA_WALK_FRESH = 0.35   # s: camera teleoperation sends its walking velocity every 0.1 s; older is dropped
CAMERA_WALK_RESEND = 0.15  # s: an unchanged camera velocity is re-sent at most this often
# The service answered and said no: the link is fine, so control stays as it was.
REFUSALS = frozenset({3203, 3204, 3205})


class ControlError(Exception):
    pass


class Controller:
    def __init__(self, allow_robot=False, clock=time.monotonic, sim_domain=SIM_DOMAIN):
        self.allow_robot = allow_robot
        self.sim_domain = sim_domain
        self.clock = clock
        self.lock = threading.RLock()
        self.sdk = None
        self.mode = None
        self.address = ""
        self.connected = False
        self.armed = False
        self.owner = None
        self.generation = None
        self.last_sequence = -1
        self.deadline = 0
        self.last_poll = 0
        self.last_reply = None
        self.fsm = None
        self.arm_ids = set()
        self.arm_message = "Not queried"
        self.velocity = [0., 0., 0.]      # what the robot was last told
        self.manual = [0., 0., 0.]        # the drive pad's velocity (browser heartbeat)
        self.camera_velocity = None       # walking from camera teleoperation (legs), with its time
        self.camera_at = 0.0
        self.velocity_sent_at = 0.0
        self.arm_weight = 0.0     # last rt/arm_sdk weight sent (camera teleoperation)
        self.events = deque(maxlen=80)
        self.event("Console ready. Choose the simulator or the robot connection.")

    def event(self, message, level="info"):
        self.events.appendleft({"time": time.strftime("%H:%M:%S"), "message": message, "level": level})

    def _call(self, method, args=()):
        if self.sdk is None:
            raise ControlError("Connect first.")
        try:
            result = self.sdk.call(method, args)
        except Exception as exc:
            self._lost(str(exc))
            raise ControlError(str(exc)) from exc
        code = result[0] if isinstance(result, (list, tuple)) else result
        # Upstream convenience methods often discard return codes; only use checked primitives.
        if type(code) is not int or code != 0:
            meaning = f" ({RPC_ERRORS[code]})" if code in RPC_ERRORS else ""
            message = f"{method}: returned {code!r}{meaning}. No action completion is assumed."
            if code in REFUSALS:
                self.last_reply = self.clock()
                self.event(message, "error")
                raise ControlError(message)
            self._lost(message)
            raise ControlError(message)
        self.last_reply = self.clock()
        return result

    def _lost(self, message):
        self.armed = False
        self.generation = None
        self.owner = None
        self.velocity = [0., 0., 0.]
        self.manual, self.camera_velocity = [0., 0., 0.], None
        self.connected = False
        self.event(message, "error")

    def connect(self, mode, address=""):
        with self.lock:
            if self.armed:
                raise ControlError("Disarm before changing the connection.")
            if mode not in ("sim", "robot"):
                raise ControlError("Choose the simulator or the robot.")
            if mode == "robot" and not self.allow_robot:
                raise ControlError("Live control is disabled. Restart using start-control.ps1 -Robot after reviewing the setup guide.")
            self.disconnect()
            try:
                if mode == "robot":
                    self.sdk = RobotSDK(address)
                else:
                    self.sdk = SimulatorSDK(sim_profile(address or "127.0.0.1", self.sim_domain))
                self.mode, self.address = mode, address
                self._poll()
                if "GetActionList" in self.sdk.methods:
                    self._discover_arm_actions()
                else:
                    self.arm_message = "Simulator: gestures and the arm library need the robot's built-in services"
                self._poll()
                self.connected = True
                label = {"sim": "SIMULATOR", "robot": "ROBOT"}[mode]
                where = f" on {self.sdk.profile.describe()}" if self.sdk.profile else ""
                if getattr(self.sdk, "backend", None) == "service":
                    where += " with the simulated motion service"
                status = fsm_name(self.fsm) if self.fsm is not None else "Receiving rt/lowstate"
                self.event(f"{label} connected{where}. {status}. Control is disarmed.")
            except Exception:
                self.disconnect()
                raise
            return self.snapshot()

    def _discover_arm_actions(self):
        try:
            result = self.sdk.call("GetActionList", ())
            if isinstance(result, (list, tuple)) and result[0] == 0:
                self.arm_ids = parse_action_ids(result[1])
                self.arm_message = f"{len(self.arm_ids)} explicit action IDs received"
            else:
                self.arm_message = "Arm service did not return a supported list; arm library disabled"
        except Exception as exc:
            self.arm_message = f"Arm discovery unavailable: {exc}"

    def _poll(self):
        if "GetFsmId" not in self.sdk.methods:
            self._call("Ping")  # Simulators have no FSM service; require fresh rt/lowstate instead.
            self.fsm = None
            self.last_poll = self.clock()
            return
        result = self._call("GetFsmId")
        if not isinstance(result, (list, tuple)) or len(result) != 2 or type(result[1]) is not int:
            raise ControlError("Invalid FSM response from the robot.")
        self.fsm = result[1]
        self.last_poll = self.clock()

    def disconnect(self):
        with self.lock:
            if self.armed:
                self.stop("Disconnected", disarm=True)
            if self.sdk and hasattr(self.sdk, "close"):
                self.sdk.close()
            self.sdk = None
            self.mode = None
            self.connected = False
            self.armed = False
            self.owner = self.generation = None
            self.fsm = None
            self.last_reply = None
            self.arm_ids = set()
            self.velocity = [0., 0., 0.]
            self.manual, self.camera_velocity = [0., 0., 0.], None

    def arm(self, owner, checks):
        with self.lock:
            if self.armed:
                raise ControlError("A browser already owns control. Disarm it before arming again.")
            if not self.connected:
                raise ControlError("Connect and verify the motion service first.")
            if not isinstance(owner, str) or not 8 <= len(owner) <= 100:
                raise ControlError("Missing browser session.")
            physical = self.mode != "sim"  # The checks describe a physical robot.
            if physical and (not isinstance(checks, dict) or any(checks.get(k) is not True for k in ("clear", "support", "normal"))):
                raise ControlError("Complete the three physical setup checks before arming.")
            self._poll()
            self.owner = owner
            self.generation = uuid.uuid4().hex
            self.last_sequence = -1
            self.deadline = self.clock() + LEASE_SECONDS
            self.armed = True
            self.event("Control armed. Browser must remain focused and keep renewing its lease.")
            return {"generation": self.generation}

    def _authorize(self, owner, generation):
        if not self.armed or owner != self.owner or generation != self.generation:
            raise ControlError("Control is disarmed or belongs to another browser. Arm this session again.")
        if self.clock() > self.deadline:
            self.stop("Browser lease expired", disarm=True)
            raise ControlError("Browser lease expired. Arm again.")

    def drive(self, owner, generation, sequence, velocity):
        with self.lock:
            self._authorize(owner, generation)
            if type(sequence) is not int or sequence <= self.last_sequence:
                raise ControlError("Stale drive request ignored.")
            if not isinstance(velocity, list) or len(velocity) != 3:
                raise ControlError("Velocity must contain forward, lateral, and yaw values.")
            if any(type(value) not in (int, float) or not math.isfinite(value) for value in velocity):
                raise ControlError("Velocity values must be finite numbers.")
            self._check_velocity(velocity)
            self.last_sequence = sequence
            self.deadline = self.clock() + LEASE_SECONDS
            self.manual = [float(v) for v in velocity]
            self._send_velocity()
            return {"accepted": True}

    def _check_velocity(self, velocity):
        vx, vy, yaw = velocity
        if math.hypot(vx, vy) > MAX_LINEAR + 1e-9 or abs(yaw) > MAX_YAW + 1e-9:
            raise ControlError("Velocity exceeds the console's 0.3 m/s or 0.4 rad/s limit.")
        if any(velocity) and self.fsm is not None and self.fsm not in MOTION_MODES:
            raise ControlError(f"Walking needs Main Operation Control; the robot is in {fsm_name(self.fsm)}.")

    def _send_velocity(self, resend=0.0):
        """Send the velocity the robot should walk at: the drive pad while it is pressed, else a fresh
        camera velocity, else zero. Repeated zeros only renew the lease, without RPCs; an unchanged
        velocity is re-sent at most every `resend` seconds."""
        camera = self.camera_velocity if self.camera_velocity is not None and self.clock() - self.camera_at <= CAMERA_WALK_FRESH else None
        velocity = self.manual if any(self.manual) else camera if camera is not None else [0., 0., 0.]
        now = self.clock()
        if velocity == self.velocity and now - self.velocity_sent_at < resend:
            return
        if any(velocity) or any(self.velocity):
            self._call("SetVelocity", (*velocity, DRIVE_SECONDS))
            self.velocity_sent_at = now
        self.velocity = list(velocity)

    def camera_walk(self, owner, generation, velocity):
        """Walking velocity [forward, left, turn] from camera teleoperation (your legs). Simulator only.
        The drive pad wins while it is pressed. It does not renew the browser's lease: a browser that
        stops its heartbeat still stops the robot."""
        with self.lock:
            self._authorize(owner, generation)
            if self.mode != "sim":
                raise ControlError("Walking from the camera is simulator-only for now.")
            if not isinstance(velocity, (list, tuple)) or len(velocity) != 3 or any(
                    type(v) not in (int, float) or not math.isfinite(v) for v in velocity):
                raise ControlError("Velocity must be three finite numbers.")
            self._check_velocity(velocity)
            self.camera_velocity, self.camera_at = [float(v) for v in velocity], self.clock()
            self._send_velocity(resend=CAMERA_WALK_RESEND)
            return self.velocity

    def end_camera_walk(self):
        """Camera teleoperation ended: forget its velocity and stop unless the drive pad is pressed."""
        with self.lock:
            if self.camera_velocity is None:
                return
            self.camera_velocity = None
            if self.sdk is not None and self.connected:
                try:
                    self._send_velocity()
                except ControlError:
                    pass

    def action(self, owner, generation, action_id, confirmed=False):
        with self.lock:
            self._authorize(owner, generation)
            action = ACTIONS.get(action_id)
            if action is None:
                raise ControlError("Unknown action.")
            if action.method not in self.sdk.methods:
                raise ControlError(f"{action.label} needs a motion service. This simulator drives velocity only; "
                                   "the unitree_mujoco launcher provides a simulated one.")
            if self.fsm is not None and "GetFsmId" in self.sdk.methods:
                self._poll()
                if not action.allowed(self.fsm):
                    raise ControlError(self.not_allowed(action))
            if action.caution and confirmed is not True:
                raise ControlError(action.caution)
            if action.method == "ExecuteAction" and action.args[0] not in self.arm_ids:
                raise ControlError("This action was not advertised by the robot's arm service.")
            if any(self.velocity):
                self._call("SetVelocity", (0., 0., 0., DRIVE_SECONDS))
                self.velocity = [0., 0., 0.]
            self.manual = [0., 0., 0.]
            self._call(action.method, action.args)
            self.deadline = self.clock() + LEASE_SECONDS
            self.event(f"{action.label}: RPC acknowledged. Check the robot for completion.")
            if action.method == "SetFsmId":
                self._poll()
            return {"acknowledged": True, "label": action.label, "fsm": self.fsm}

    def arm_sdk(self, owner, generation, q, weight, kp, kd, release=False):
        """Upper-body targets on rt/arm_sdk (17 values for slots 12..28), blended with the motion service
        by weight 0..1. Simulator only for now. release=True (used to ramp out after control ended)
        skips the ownership check but may only lower the weight. Returns True if a reader got it."""
        with self.lock:
            if not release:
                self._authorize(owner, generation)
            if self.sdk is None or not self.connected:
                raise ControlError("Connect first.")
            if self.mode != "sim":
                raise ControlError("Camera arm control is simulator-only for now.")
            if "ArmSdk" not in self.sdk.methods:
                raise ControlError("This simulator takes no rt/arm_sdk; use g1_control.sim.mujoco_g1.")
            vectors = (q, kp, kd)
            if not all(isinstance(v, (list, tuple)) and len(v) == 17 for v in vectors) or type(weight) not in (int, float):
                raise ControlError("arm_sdk needs 17 targets, gains and a weight.")
            values = [float(x) for v in vectors for x in v] + [float(weight)]
            if not all(math.isfinite(x) for x in values) or not 0 <= weight <= 1                     or any(not 0 <= x <= 150 for x in kp) or any(not 0 <= x <= 5 for x in kd) or any(abs(x) > 3.2 for x in q):
                raise ControlError("arm_sdk values out of range.")
            if release and weight > self.arm_weight + 1e-9:
                raise ControlError("Releasing may only lower the arm weight.")
            if not release and weight > 0 and self.fsm not in ARM_SDK_MODES:
                raise ControlError(f"Arm control needs Lock Stand or Main Operation Control; the robot is in {fsm_name(self.fsm)}.")
            try:
                result = self.sdk.call("ArmSdk", (list(q), float(weight), list(kp), list(kd)))
            except Exception as exc:
                self._lost(str(exc))
                raise ControlError(str(exc)) from exc
            self.arm_weight = float(weight)
            return result == 0

    def not_allowed(self, action):
        if set(action.allowed_from) <= MOTION_MODES:
            return f"{action.label} needs Main Operation Control; the robot is in {fsm_name(self.fsm)}."
        sources = sorted({fsm_name(f) for f in action.allowed_from})
        return (f"{action.label} is entered from {', '.join(sources)} (Unitree's mode diagram); "
                f"the robot is in {fsm_name(self.fsm)}.")

    def stop(self, reason="Operator stop", disarm=True):
        with self.lock:
            was_active = self.armed or any(self.velocity)
            self.velocity = [0., 0., 0.]
            self.manual, self.camera_velocity = [0., 0., 0.], None
            if disarm:
                self.armed = False
                self.owner = self.generation = None
            error = None
            if self.sdk and (self.connected or was_active):
                try:
                    self._call("SetVelocity", (0., 0., 0., DRIVE_SECONDS))
                except ControlError as exc:
                    error = str(exc)
            self.event(f"{reason}. " + ("Stop unconfirmed: " + error if error else "Zero velocity requested; control disarmed."),
                       "error" if error else "info")
            return {"stop_acknowledged": error is None and self.sdk is not None, "error": error}

    def tick(self):
        with self.lock:
            now = self.clock()
            if self.armed and now > self.deadline:
                self.stop("Browser heartbeat lost", disarm=True)
            if self.sdk and self.connected and now - self.last_poll >= 1:
                try:
                    self._poll()
                except ControlError:
                    self.stop("Robot response lost", disarm=True)

    def snapshot(self):
        with self.lock:
            telemetry = dict(getattr(self.sdk, "telemetry", {}))
            if telemetry and "age" in telemetry:
                telemetry["age"] += time.monotonic() - self.sdk.telemetry_at
            return {
                "mode": self.mode, "connected": self.connected, "armed": self.armed,
                "owner": self.owner, "fsm": self.fsm,
                "fsm_name": FSM_NAMES.get(self.fsm) if self.fsm is not None else None,
                "address": self.address,
                "reply_age": None if self.last_reply is None else round(self.clock() - self.last_reply, 2),
                "velocity": self.velocity[:], "camera_walk": self.camera_velocity is not None, "arm_ids": sorted(self.arm_ids), "arm_message": self.arm_message,
                "capabilities": sorted(self.sdk.methods) if self.sdk else [],
                "profile": self.sdk.profile.describe() if self.sdk and self.sdk.profile else None,
                "sim_domain": self.sim_domain, "sim_backend": getattr(self.sdk, "backend", None),
                "telemetry": telemetry,
                "events": list(self.events), "allow_robot": self.allow_robot,
            }
