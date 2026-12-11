"""SDK runs in a disposable process: DDS interface selection is a process singleton."""
import ipaddress
import json
import multiprocessing as mp
import os
import subprocess
import time

from .connectors.profiles import ROBOT_DOMAIN, robot_profile

LOCO_METHODS = frozenset({"GetFsmId", "SetFsmId", "SetVelocity", "SetStandHeight", "SetBalanceMode", "SetTaskId"})
ARM_METHODS = frozenset({"GetActionList", "ExecuteAction"})
HIGH_LEVEL_METHODS = LOCO_METHODS | ARM_METHODS
# Public simulators have no built-in motion service: they bridge the low-level topics, and
# unitree_sim_isaaclab Wholebody tasks also take velocity on rt/run_command/cmd.
SIMULATOR_METHODS = frozenset({"Ping", "SetVelocity"})

# unitree_sdk2 RPC error codes, from Unitree's G1 "DDS Services Interface" page.
RPC_ERRORS = {
    3001: "unknown error", 3102: "request not sent: no matching service or reader on DDS",
    3103: "API not registered", 3104: "request timeout", 3105: "request and response do not match",
    3106: "invalid response data", 3107: "invalid lease", 3202: "internal server error",
    3203: "API not implemented by the service", 3204: "API parameter error", 3205: "request rejected",
    3206: "invalid lease", 3207: "lease already exists",
}


def interfaces():
    if os.name != "nt":
        return []
    script = """
    [Console]::OutputEncoding = [System.Text.Encoding]::UTF8
    $ErrorActionPreference = 'Stop'
    $items = @(Get-NetAdapter -Physical | ForEach-Object {
        $a = $_
        $ips = @(Get-NetIPAddress -InterfaceIndex $a.ifIndex -AddressFamily IPv4 -ErrorAction SilentlyContinue |
          ForEach-Object { @{address=$_.IPAddress; prefix=$_.PrefixLength} })
        @{name=$a.Name; description=$a.InterfaceDescription; status=[string]$a.Status;
          index=$a.ifIndex; addresses=$ips}
    })
    ConvertTo-Json -InputObject $items -Depth 5 -Compress
    """
    result = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
                            capture_output=True, timeout=12, creationflags=0x08000000)
    if result.returncode:
        raise RuntimeError("Windows could not read network adapters. Run the panel from your normal Windows account.")
    raw = result.stdout.decode("utf-8-sig", errors="replace").strip()
    return json.loads(raw or "[]")


def validate_interface(address):
    parsed = ipaddress.IPv4Address(address)
    if parsed not in ipaddress.IPv4Network("192.168.123.0/24") or parsed.packed[-1] in (0, 161, 164, 255):
        raise ValueError("Use this PC's Ethernet IPv4 address in 192.168.123.0/24, for example 192.168.123.222; not a robot address.")
    for adapter in interfaces():
        for item in adapter["addresses"]:
            if item["address"] == address:
                if adapter["status"] != "Up":
                    raise ValueError("The selected adapter is disconnected. Check the Ethernet cable and robot power.")
                if item["prefix"] != 24:
                    raise ValueError("Set the robot Ethernet adapter's subnet mask to 255.255.255.0 (/24).")
                return
    raise ValueError("That IPv4 address is not assigned to this PC. Configure the robot Ethernet adapter first.")


def parse_action_ids(data):
    """Accept explicit numeric IDs only. Unknown response schemas fail closed."""
    if isinstance(data, dict):
        for key in ("actions", "action_list", "data"):
            if key in data:
                return parse_action_ids(data[key])
        ids = set()
        for key in ("id", "action_id"):
            if key in data and type(data[key]) is int:
                ids.add(data[key])
        for key, value in data.items():
            if str(key).isdigit() and isinstance(value, (dict, str)):
                ids.add(int(key))
        return ids
    if isinstance(data, list):
        ids = set()
        for item in data:
            if type(item) is int:
                ids.add(item)
            elif isinstance(item, dict):
                ids.update(parse_action_ids(item))
        return ids
    return set()


def _lowstate_telemetry(msg):
    from .connectors.lowlevel import imu_rpy
    return dict(received=time.monotonic(), tick=msg.tick, rpy=list(imu_rpy(msg.imu_state)),
                max_temperature=max(t for motor in msg.motor_state for t in motor.temperature))


def _snapshot(telemetry):
    snapshot = dict(telemetry)
    if snapshot:
        snapshot["age"] = time.monotonic() - snapshot.pop("received")
    return snapshot


ARM_SDK_TOPIC = "rt/arm_sdk"
ARM_SDK_FIRST, ARM_SDK_WEIGHT_SLOT = 12, 29   # waist + arm slots 12..28; slot 29 (unused joint) carries the weight


def fill_arm_sdk(msg, q, weight, kp, kd):
    """Unitree's rt/arm_sdk LowCmd (g1_arm7_sdk_dds_example): targets for slots 12..28, weight in
    motor_cmd[29].q (0 = motion service, 1 = these targets), CRC as on rt/lowcmd."""
    from .connectors.crc import lowcmd_crc
    for i, motor in enumerate(msg.motor_cmd):
        motor.dq, motor.tau = 0.0, 0.0
        if ARM_SDK_FIRST <= i < ARM_SDK_FIRST + len(q):
            k = i - ARM_SDK_FIRST
            motor.mode, motor.q, motor.kp, motor.kd = 1, float(q[k]), float(kp[k]), float(kd[k])
        else:
            motor.mode, motor.q, motor.kp, motor.kd = 0, 0.0, 0.0, 0.0
    msg.motor_cmd[ARM_SDK_WEIGHT_SLOT].q = float(weight)
    msg.crc = 0
    msg.crc = lowcmd_crc(msg)


def sdk_process(pipe, address, domain_id=ROBOT_DOMAIN):
    """Only explicit app commands write motion RPCs. Connection itself only reads."""
    loco = arm = subscriber = None
    sent_motion = False
    last_drive = None
    telemetry = {}
    try:
        from unitree_sdk2py.g1.loco.g1_loco_client import LocoClient
        from unitree_sdk2py.g1.arm.g1_arm_action_client import G1ArmActionClient
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_
        from .connectors import dds
        from .connectors.profiles import DdsProfile

        dds.initialize(DdsProfile("robot", domain_id, address))
        loco = LocoClient()
        loco.SetTimeout(0.25)
        loco.Init()
        arm = G1ArmActionClient()
        arm.SetTimeout(0.25)
        arm.Init()
        subscriber = dds.subscribe("rt/lowstate", LowState_, lambda msg: telemetry.update(_lowstate_telemetry(msg)), 1)
        pipe.send({"ok": True})
        while True:
            if last_drive is not None and time.monotonic() - last_drive > 0.4:
                loco.SetVelocity(0., 0., 0., 0.35)
                last_drive = None
            if not pipe.poll(0.025):
                continue
            request = pipe.recv()
            if request["method"] == "close":
                break
            method, args = request["method"], request.get("args", [])
            target = arm if method in ("ExecuteAction", "GetActionList") else loco
            result = getattr(target, method)(*args)
            if method == "SetVelocity":
                last_drive = time.monotonic() if any(args[:3]) else None
                sent_motion = True
            elif method not in ("GetFsmId", "GetActionList"):
                sent_motion = True
            pipe.send({"ok": True, "result": result, "telemetry": _snapshot(telemetry)})
    except (EOFError, BrokenPipeError):
        pass
    except Exception as exc:
        try:
            pipe.send({"ok": False, "error": str(exc)})
        except (BrokenPipeError, EOFError, OSError):
            pass
    finally:
        if loco is not None and sent_motion:
            try:
                loco.SetVelocity(0., 0., 0., 0.35)
            except Exception:
                pass
        if subscriber:
            subscriber.Close()
        pipe.close()


def simulator_process(pipe, profile):
    """Simulator bridge with two backends, chosen on connect:

    * "service": a simulated motion service answers the robot's LocoClient / arm RPCs (our
      unitree_mujoco launcher). Requests take exactly the robot's code path.
    * "run_command": no service; velocity goes to rt/run_command/cmd (unitree_sim_isaaclab
      Wholebody tasks). Success then means a simulator reader is matched on DDS.
    Either way success is an acknowledgement, not proof that the simulated robot moved.
    """
    writer = subscriber = loco = arm = arm_writer = arm_msg = None
    command, until, zero_frames = (0., 0., 0.), 0., 0
    last_drive, sent_motion = None, False
    telemetry = {}
    try:
        from unitree_sdk2py.g1.arm.g1_arm_action_client import G1ArmActionClient
        from unitree_sdk2py.g1.loco.g1_loco_client import LocoClient
        from unitree_sdk2py.idl.std_msgs.msg.dds_ import String_
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_
        from .connectors import dds, isaaclab
        from .connectors.profiles import DdsProfile

        profile = DdsProfile(**profile)
        dds.initialize(profile)
        subscriber = dds.subscribe("rt/lowstate", LowState_, lambda msg: telemetry.update(_lowstate_telemetry(msg)), 1)
        deadline = time.monotonic() + 3.0  # Allow for DDS discovery before declaring no simulator.
        while not telemetry and time.monotonic() < deadline:
            time.sleep(0.05)
        if not telemetry:
            raise RuntimeError(f"No rt/lowstate on {profile.describe()} within 3 s. Start the simulator first and match its DDS domain and interface.")
        loco = LocoClient()
        loco.SetTimeout(0.25)
        loco.Init()
        backend, deadline = "run_command", time.monotonic() + 2.0
        while time.monotonic() < deadline:  # Read-only probe for a motion service.
            if loco.GetFsmId()[0] == 0:
                backend = "service"
                break
            time.sleep(0.1)
        if backend == "service":
            arm = G1ArmActionClient()
            arm.SetTimeout(0.25)
            arm.Init()
            methods = HIGH_LEVEL_METHODS | {"Ping", "ArmSdk"}
        else:
            loco = None
            writer = dds.Writer(isaaclab.RUN_COMMAND_TOPIC, String_)
            methods = SIMULATOR_METHODS
        pipe.send({"ok": True, "backend": backend, "methods": sorted(methods)})
        next_publish = 0.
        while True:
            now = time.monotonic()
            if loco is not None:
                if last_drive is not None and now - last_drive > 0.4:  # Same drive watchdog as the robot path.
                    loco.SetVelocity(0., 0., 0., 0.35)
                    last_drive = None
            elif now >= next_publish:  # 50 Hz while a command is live, then a burst of zeros.
                next_publish = now + 0.02
                if now < until:
                    writer.write(isaaclab.message(*command))
                elif zero_frames:
                    writer.write(isaaclab.message(0., 0., 0.))
                    zero_frames -= 1
            if not pipe.poll(0.01):
                continue
            request = pipe.recv()
            if request["method"] == "close":
                break
            method, args = request["method"], request.get("args", [])
            if method == "Ping":
                fresh = telemetry and time.monotonic() - telemetry["received"] < 1.0
                result = 0 if fresh else 3104
            elif method == "ArmSdk" and loco is not None:
                if arm_writer is None:
                    from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
                    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_
                    arm_writer, arm_msg = dds.Writer(ARM_SDK_TOPIC, LowCmd_), unitree_hg_msg_dds__LowCmd_()
                fill_arm_sdk(arm_msg, *args)
                arm_writer.write(arm_msg)
                result = 0 if arm_writer.matched else 3102
            elif loco is not None:
                target = arm if method in ("ExecuteAction", "GetActionList") else loco
                result = getattr(target, method)(*args)
                if method == "SetVelocity":
                    last_drive = time.monotonic() if any(args[:3]) else None
                if method not in ("GetFsmId", "GetActionList"):
                    sent_motion = True
            elif method == "SetVelocity":
                if writer.matched == 0:
                    result = 3102
                else:
                    command, until, zero_frames = tuple(args[:3]), time.monotonic() + args[3], 10
                    writer.write(isaaclab.message(*command))
                    next_publish = time.monotonic() + 0.02
                    result = 0
            else:
                result = 3203
            snapshot = _snapshot(telemetry)
            if writer is not None:
                snapshot["command_readers"] = writer.matched
            pipe.send({"ok": True, "result": result, "telemetry": snapshot})
    except (EOFError, BrokenPipeError):
        pass
    except Exception as exc:
        try:
            pipe.send({"ok": False, "error": str(exc)})
        except (BrokenPipeError, EOFError, OSError):
            pass
    finally:
        if loco is not None and sent_motion:
            try:
                loco.SetVelocity(0., 0., 0., 0.35)
            except Exception:
                pass
        if writer is not None and (any(command) or zero_frames):
            for _ in range(5):
                try:
                    writer.write(isaaclab.message(0., 0., 0.))
                except Exception:
                    break
                time.sleep(0.02)
        if subscriber:
            subscriber.Close()
        pipe.close()


class _WorkerSDK:
    """Parent side of a disposable DDS worker process."""
    timeout_hint = "SDK worker timed out."
    startup_timeout = 8

    def __init__(self, target, args):
        context = mp.get_context("spawn")
        self.pipe, child = context.Pipe()
        self.process = context.Process(target=target, args=(child, *args), daemon=True)
        self.telemetry = {}
        self.telemetry_at = time.monotonic()
        self.process.start()
        child.close()
        try:
            self.startup = self._receive(self.startup_timeout)
        except Exception:
            self.close()
            raise

    def _receive(self, timeout):
        if not self.pipe.poll(timeout):
            raise RuntimeError(self.timeout_hint)
        response = self.pipe.recv()
        if not response["ok"]:
            raise RuntimeError(response["error"])
        return response

    def call(self, method, args):
        if method not in self.methods:
            raise RuntimeError(f"{method} is not supported by this connection.")
        self.pipe.send({"method": method, "args": args})
        try:
            response = self._receive(1.5)
        except Exception:
            self.close()
            raise
        self.telemetry = response.get("telemetry", {})
        self.telemetry_at = time.monotonic()
        return response.get("result")

    def close(self):
        try:
            self.pipe.send({"method": "close"})
        except (BrokenPipeError, EOFError, OSError):
            pass
        if self.process.is_alive():
            self.process.join(0.7)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(1)
        self.pipe.close()


class RobotSDK(_WorkerSDK):
    """Real G1: high-level RPC to the built-in motion service on DDS domain 0."""
    methods = HIGH_LEVEL_METHODS
    timeout_hint = "SDK worker timed out. Check Ethernet, firewall, and the robot motion service."

    def __init__(self, address):
        self.profile = robot_profile(address)
        super().__init__(sdk_process, (address, ROBOT_DOMAIN))


class SimulatorSDK(_WorkerSDK):
    """Simulator on loopback or a non-robot network; never domain 0 over a network adapter."""
    methods = SIMULATOR_METHODS
    timeout_hint = "Simulator worker timed out. Check the DDS address and that Python may use UDP."
    startup_timeout = 12  # rt/lowstate wait (3 s) + motion service probe (2 s) + client setup

    def __init__(self, profile):
        self.profile = profile
        super().__init__(simulator_process, (profile.as_dict(),))
        self.backend = self.startup.get("backend", "run_command")
        self.methods = frozenset(self.startup.get("methods", SIMULATOR_METHODS))
