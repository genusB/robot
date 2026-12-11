"""Simulated Inspire RH56DFTP hand: MuJoCo model plus the hand's own Modbus TCP interface.

    .venv\\Scripts\\python.exe -m g1_control.sim.inspire_hand                 # right hand, 127.0.0.1:6000
    .venv\\Scripts\\python.exe -m g1_control.sim.inspire_hand --side left --port 6001 --view-port 8768

The model is Unitree's Inspire hand URDF from xr_teleoperate (Apache-2.0), fetched once with:
    git clone --depth 1 --filter=blob:none --sparse https://github.com/unitreerobotics/xr_teleoperate
    git -C xr_teleoperate sparse-checkout set assets/inspire_hand
Its six coupled joints become MuJoCo joint equalities. The hand's six motors drive the independent
ones as position servos (kp 3, kv 0.08, torque capped by the force limit), applied as joint torques
rather than MuJoCo actuators, so the same emulator also drives the hands mounted on the simulated
G1 (g1_hands.py) without adding motors to the robot's 29. Register values map to joints as in
Unitree's teleoperation code (fingers 0..1.7 rad, thumb bend 0..0.5 rad, thumb rotation
-0.1..1.3 rad; 1000 = open).

The emulated registers follow the RH56DFTP manual (section 2.6): ANGLE_SET / SPEED_SET /
FORCE_SET / POS_SET drive the fingers (speed 1000 = full stroke in 0.6 s, a finger stops when its
force reaches FORCE_SET), and ANGLE_ACT / POS_ACT / FORCE_ACT / CURRENT / STATUS / ERROR / TEMP and
the 17 tactile pads read back. Forces and tactile values come from contacts with an optional fixed
object (ball or bar) and are approximate; current and temperature are placeholders. Out-of-range
writes get Modbus exception 3 here; what the real hand does with them is not documented.
Like the real firmware, replies carry transaction id + 1 (--exact-txid turns that off).
"""
import argparse
import math
import os
import socket
import socketserver
import struct
import threading
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from ..hand import protocol as H
from . import windows_compat

PROJECT = Path(__file__).resolve().parents[2]
ASSETS = PROJECT / "xr_teleoperate" / "assets" / "inspire_hand"
VIEW_PORT = 8767
DT = 0.002
FULL_STROKE_SECONDS = 0.6          # manual: speed 1000 moves a finger over its range in 600 ms
FINGERS = ("pinky", "ring", "middle", "index")
LEVER = (0.06, 0.06, 0.065, 0.06, 0.05, 0.03)   # m, fingertip force arm per DOF for the force limit
NEWTON_TO_G = 1000 / 9.81
HEADROOM = 3.0                     # motor torque cap vs the force limit, so contacts can reach the limit
SERVO_KP, SERVO_KV = 3.0, 0.08     # N·m/rad, N·m·s/rad: position servo of each finger motor
JOINT_DAMPING, JOINT_ARMATURE = 0.02, 0.0005
# Rubber finger pads: with 1.0 a can held in the robot's hand slipped out when it started walking.
FRICTION = 1.5
# Palm collision box in the hand base frame (palm faces -x, fingers along -y): half sizes, centre.
PALM_BOX = ([0.0143, 0.0475, 0.038], [0.0008, -0.0825, 0.0015])


def hand_urdf(side, assets=ASSETS):
    urdf = Path(assets) / f"inspire_hand_{side}.urdf"
    if not urdf.is_file():
        raise SystemExit(f"Hand model not found: {urdf}. Fetch it with:\n"
                         "  git clone --depth 1 --filter=blob:none --sparse https://github.com/unitreerobotics/xr_teleoperate\n"
                         "  git -C xr_teleoperate sparse-checkout set assets/inspire_hand")
    return urdf


def load_hand_spec(side, assets=ASSETS, contype=2):
    """The hand URDF as an MjSpec: meshes only (no marker geoms), mimic joints as equalities.

    Returns (spec, driver joint names). Hand geoms get contype 2 and conaffinity 0, so they touch
    whatever has bit 2 in its conaffinity (props, objects, floor) but never the hand itself."""
    import mujoco
    p = side[0].upper()
    urdf = hand_urdf(side, assets)
    spec = mujoco.MjSpec.from_file(str(urdf))
    spec.meshdir = str(urdf.parent.resolve()) + "/"
    spec.compiler.fusestatic = False
    for body in spec.bodies:
        seen = set()
        for geom in list(body.geoms):
            # Drop the URDF's axis markers and tip dots, and the second copy of each mesh (the URDF
            # lists every mesh as both visual and collision geometry).
            if geom.type in (mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_SPHERE) or geom.meshname in seen:
                spec.delete(geom)
            else:
                seen.add(geom.meshname)
    for geom in spec.geoms:
        geom.contype, geom.conaffinity = contype, 0
        geom.rgba = [0.86, 0.87, 0.9, 1]
        geom.friction = [FRICTION, 0.02, 0.002]
    # The palm mesh's convex hull (palm, thumb motor and wrist flange in one blob) is slanted and
    # pushes held objects sideways. Collide with a flat box at the palm surface instead; the mesh
    # stays as the visual. Palm surface: 13.5 mm in front of the knuckle axes (measured on the mesh).
    palm = spec.body(f"{p}_hand_base_link")
    for geom in palm.geoms:
        geom.contype = geom.conaffinity = 0
    palm.add_geom(name=f"{p}_palm_collision", type=mujoco.mjtGeom.mjGEOM_BOX, size=PALM_BOX[0],
                  pos=[PALM_BOX[1][0], PALM_BOX[1][1], PALM_BOX[1][2] * (1 if p == "R" else -1)],
                  contype=contype, conaffinity=0, group=3, rgba=[0.9, 0.4, 0.4, 0.0], friction=[FRICTION, 0.02, 0.002])
    for joint in ET.parse(urdf).getroot().iter("joint"):
        mimic = joint.find("mimic")
        if mimic is not None:
            eq = spec.add_equality()
            eq.type = mujoco.mjtEq.mjEQ_JOINT
            eq.name1, eq.name2 = joint.get("name"), mimic.get("joint")
            eq.data[:5] = [float(mimic.get("offset", 0)), float(mimic.get("multiplier", 1)), 0, 0, 0]
            eq.solref = [0.004, 1]
    drivers = [f"{p}_{f}_proximal_joint" for f in FINGERS] + [f"{p}_thumb_proximal_pitch_joint", f"{p}_thumb_proximal_yaw_joint"]
    return spec, drivers


def hand_dofs(model, side):
    """DOF addresses of one hand's joints (all named L_... or R_...)."""
    p = side[0].upper() + "_"
    return [model.jnt_dofadr[j] for j in range(model.njnt) if model.joint(j).name.startswith(p)]


def set_hand_dynamics(model, side):
    for dof in hand_dofs(model, side):
        model.dof_damping[dof], model.dof_armature[dof] = JOINT_DAMPING, JOINT_ARMATURE


def joint_of(value, dof):
    """ANGLE register value (0..1000) -> driving joint angle (rad), Unitree's mapping."""
    s = min(max(value, 0.0), 1000.0) / 1000.0
    if dof < 4:
        return 1.7 * (1 - s)
    if dof == 4:
        return 0.5 * (1 - s)
    return 1.3 - 1.4 * s


def value_of(q, dof):
    if dof < 4:
        s = 1 - q / 1.7
    elif dof == 4:
        s = 1 - q / 0.5
    else:
        s = (1.3 - q) / 1.4
    return min(max(s * 1000.0, 0.0), 1000.0)


def build_model(side="right", assets=ASSETS):
    """MuJoCo model of the hand on a stand, fingers up, palm towards -x, plus two optional props."""
    import mujoco
    p = side[0].upper()
    spec, drivers = load_hand_spec(side, assets)
    spec.option.timestep = DT
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 960, 540
    base = spec.body(f"{p}_hand_base_link")
    base.pos, base.quat = [0, 0, 0.30], [math.cos(-math.pi / 4), math.sin(-math.pi / 4), 0, 0]
    world = spec.worldbody
    world.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[2, 2, 0.05], rgba=[0.22, 0.3, 0.4, 1], contype=0, conaffinity=0)
    world.add_geom(name="stand", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.022, 0.14, 0], pos=[0.005, -0.005, 0.14],
                   rgba=[0.25, 0.27, 0.31, 1], contype=0, conaffinity=0)
    world.add_geom(name="prop_ball", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.032, 0, 0], pos=[-0.062, -0.006, 0.44],
                   rgba=[0.9, 0.45, 0.2, 0], contype=0, conaffinity=0)
    world.add_geom(name="prop_bar", type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[0.017, 0.07, 0], pos=[-0.045, -0.006, 0.42],
                   quat=[math.cos(math.pi / 4), math.sin(math.pi / 4), 0, 0], rgba=[0.3, 0.6, 0.9, 0], contype=0, conaffinity=0)
    world.add_light(pos=[-0.8, -0.6, 1.4], dir=[0.5, 0.4, -1], diffuse=[0.7, 0.7, 0.7])
    world.add_light(pos=[0.6, 0.5, 1.0], dir=[-0.4, -0.3, -1], diffuse=[0.3, 0.3, 0.3])
    model = spec.compile()
    set_hand_dynamics(model, side)
    return model, drivers


class HandEmulator:
    """Register image and finger dynamics of one RH56DFTP hand."""

    PROPS = ("none", "ball", "bar")

    def __init__(self, model, data, drivers, side="right", clock=None):
        import mujoco
        self.mujoco, self.model, self.data, self.side = mujoco, model, data, side
        self.clock = clock or (lambda: float(data.time))
        self.lock = threading.Lock()
        self.qadr = [model.jnt_qposadr[model.joint(name).id] for name in drivers]
        self.dadr = np.array([model.jnt_dofadr[model.joint(name).id] for name in drivers])
        p = side[0].upper()
        own = [j for j in range(model.njnt) if model.joint(j).name.startswith(p + "_")]
        self.own_qpos = [model.jnt_qposadr[j] for j in own]   # every joint of this hand, mimics included
        self.own_dofs = [model.jnt_dofadr[j] for j in own]
        self.goal = np.zeros(6)        # servo set-point of each motor (rad)
        self.limit = np.full(6, 0.05)  # servo torque cap (N·m)
        self.torque = np.zeros(6)
        finger_bodies = {d: [model.body(f"{p}_{f}_proximal").id, model.body(f"{p}_{f}_intermediate").id]
                         for d, f in enumerate(FINGERS)}
        thumb = [model.body(f"{p}_thumb_{part}").id for part in ("proximal", "intermediate", "distal")]
        finger_bodies[4] = thumb
        self.body_dof = {b: d for d, bodies in finger_bodies.items() for b in bodies}
        self.regions = {}  # body -> tactile regions it feeds
        for d, f in enumerate(FINGERS):
            name = ("little", "ring", "middle", "index")[d]
            self.regions[finger_bodies[d][1]] = (f"{name}_tip", f"{name}_nail")
            self.regions[finger_bodies[d][0]] = (f"{name}_pad",)
        self.regions[thumb[2]] = ("thumb_tip", "thumb_nail")
        self.regions[thumb[1]] = ("thumb_middle",)
        self.regions[thumb[0]] = ("thumb_pad",)
        self.regions[model.body(f"{p}_hand_base_link").id] = ("palm",)
        # Fixed props exist only in the stand-alone hand model; on the G1 objects are free bodies.
        self.props = {name: model.geom(f"prop_{name}").id for name in ("ball", "bar")
                      if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"prop_{name}") >= 0}
        self.PROPS = ("none",) + tuple(self.props)
        self._force = np.zeros(6)
        self.exact_txid = False
        self.reset()

    def reset(self):
        with self.lock:
            self.config = {H.HAND_ID: 1, H.REDU_RATIO: 0, H.CLEAR_ERROR: 0, H.SAVE: 0, H.RESET_PARA: 0,
                           H.GESTURE_FORCE_CLB: 0, H.IP_PART1: 192, H.IP_PART1 + 1: 168, H.IP_PART1 + 2: 11,
                           H.IP_PART1 + 3: 210}
            self.values = {"ANGLE_SET": [1000] * 6, "FORCE_SET": [1000] * 6, "SPEED_SET": [1000] * 6,
                           "POS_SET": [0] * 6, "DEFAULT_SPEED_SET": [1000] * 6, "DEFAULT_FORCE_SET": [1000] * 6}
            self.target = np.full(6, 1000.0)
            self.command = np.full(6, 1000.0)
            self.force_stop = [False] * 6
            self.forces = np.zeros(6)
            self.tactile = {name: [0] * (rows * cols) for name, _, rows, cols in H.TACTILE}
            self.writes, self.rejected = 0, 0
            self.event = "Powered on: hand open, speed 1000, force limit 1000 g."
            self.prop = "none"
        self.data.qpos[self.own_qpos] = 0.0
        self.data.qvel[self.own_dofs] = 0.0
        for dof, adr in enumerate(self.qadr):
            self.data.qpos[adr] = self.goal[dof] = joint_of(1000, dof)
        self.torque[:] = 0.0
        self.data.qfrc_applied[self.dadr] = 0.0
        self.set_prop("none")

    def set_prop(self, name):
        if name not in self.PROPS:
            raise ValueError(f"Object must be one of {', '.join(self.PROPS)}.")
        if not self.props:
            return
        for prop, geom in self.props.items():
            on = prop == name
            self.model.geom_conaffinity[geom] = 2 if on else 0
            self.model.geom_rgba[geom, 3] = 1.0 if on else 0.0
        # The broad phase also filters on per-body masks, computed at compile time from the geoms.
        self.model.body_conaffinity[0] = 0 if name == "none" else 2
        self.prop = name
        self.event = "Object removed." if name == "none" else f"Fixed {name} placed in front of the palm."

    # ------------------------------------------------------------------ registers
    def actual(self):
        return [round(value_of(self.data.qpos[adr], dof)) for dof, adr in enumerate(self.qadr)]

    def readback(self):
        """Values of the read-only groups."""
        angles = self.actual()
        moving = np.abs(self.command - self.target) > 0.5
        status = []
        for d in range(6):
            if self.force_stop[d]:
                status.append(3)
            elif not moving[d] and abs(angles[d] - self.target[d]) < 20:
                status.append(2)
            else:
                status.append(0 if self.target[d] > angles[d] else 1)
        torque, limit = np.abs(self.torque), np.maximum(self.limit, 1e-6)
        current = [int(60 + 700 * min(1.0, t / l) + (150 if m else 0)) for t, l, m in zip(torque, limit, moving)]
        return {"ANGLE_ACT": angles, "POS_ACT": [int(2000 - 2 * a) for a in angles],
                "FORCE_ACT": [int(np.clip(f, -4000, 4000)) for f in self.forces], "CURRENT": current,
                "ERROR": [0] * 6, "STATUS": status, "TEMP": [33] * 6}

    def register_image(self, start, count):
        """Register values for a read: one register per 2-byte step, as on the hand."""
        values = dict(self.values, **self.readback())
        image = {}
        for name, group in H.GROUPS.items():
            data = values[name]
            if group.byte_values:
                for i, word in enumerate(H.pack_bytes(data)):
                    image[group.address + 2 * i] = word
            else:
                for i, value in enumerate(H.to_unsigned(data)):
                    image[group.address + 2 * i] = value
        for address, value in self.config.items():
            image[address] = value
        for name, address, rows, cols in H.TACTILE:
            for i, value in enumerate(self.tactile[name]):
                image[address + 2 * i] = value
        return [image.get(start + 2 * i, 0) for i in range(count)]

    def write(self, start, words):
        """Apply a register write. Raises ValueError (data) or KeyError (address) for Modbus exceptions."""
        signed = H.to_signed(words)
        with self.lock:
            group = next((g for g in H.GROUPS.values() if g.address <= start < g.address + 2 * g.registers), None)
            if group is not None:
                if not group.writable:
                    raise KeyError(f"{group.name} is read-only.")
                offset = start - group.address
                if offset % 2 or offset // 2 + len(signed) > group.count:
                    raise KeyError(f"Write runs past {group.name}.")
                current = list(self.values[group.name])
                current[offset // 2: offset // 2 + len(signed)] = signed
                checked = group.check(current)  # ValueError -> exception 3
                self.values[group.name] = checked
                self._apply(group.name, offset // 2, len(signed))
            elif start in self.config and len(words) == 1:
                self._config(start, words[0])
            else:
                raise KeyError(f"Address {start} is not writable.")
            self.writes += 1

    def _apply(self, name, first, count):
        dofs = range(first, first + count)
        if name in ("ANGLE_SET", "POS_SET"):
            for d in dofs:
                v = self.values[name][d]
                if v == -1:
                    continue
                self.target[d] = v if name == "ANGLE_SET" else 1000 - v / 2.0
                self.force_stop[d] = False
            self.event = f"{name} {self.values[name]}"
        elif name == "FORCE_SET":
            self.event = f"Force limit {self.values[name]} g"
        elif name == "SPEED_SET":
            self.event = f"Speed {self.values[name]}"

    def _config(self, address, value):
        limits = {H.HAND_ID: (1, 254), H.REDU_RATIO: (0, 3), H.CLEAR_ERROR: (0, 1), H.SAVE: (0, 1),
                  H.RESET_PARA: (0, 1), H.GESTURE_FORCE_CLB: (0, 1)}
        low, high = limits.get(address, (0, 255))
        if not low <= value <= high:
            raise ValueError(f"Register {address}: {value} outside {low}..{high}.")
        if address == H.CLEAR_ERROR and value:
            self.event = "Errors cleared (none were set)."
        elif address == H.SAVE and value:
            self.event = "Parameters saved to flash (simulated)."
        elif address == H.RESET_PARA and value:
            self.values["DEFAULT_SPEED_SET"], self.values["DEFAULT_FORCE_SET"] = [1000] * 6, [1000] * 6
            self.event = "Factory defaults restored (simulated)."
        elif address == H.GESTURE_FORCE_CLB and value:
            opened = min(self.actual()) > 950 and self.prop == "none"
            self.event = ("Force sensors calibrated (simulated)." if opened else
                          "Calibration needs the hand open and touching nothing (manual 2.6.6).")
        else:
            self.config[address] = value
            self.event = f"Register {address} = {value}"

    # ------------------------------------------------------------------ physics
    def step(self, dt):
        """Call from the physics loop, holding the physics lock, before mj_step."""
        self._contacts()
        with self.lock:
            angles = self.actual()
            for d in range(6):
                rate = max(self.values["SPEED_SET"][d], 1) / 1000.0 * 1000.0 / FULL_STROKE_SECONDS
                closing = self.target[d] < angles[d] - 5  # the finger still wants to bend further
                if closing and self.forces[d] >= self.values["FORCE_SET"][d] and not self.force_stop[d]:
                    self.force_stop[d] = True  # hold here, pressing slightly so the grip keeps its force
                    self.target[d] = self.command[d] = max(0.0, angles[d] - 15.0)
                    self.event = f"{H.DOF_LABELS[d]} stopped at its force limit ({self.values['FORCE_SET'][d]} g)."
                step = np.clip(self.target[d] - self.command[d], -rate * dt, rate * dt)
                self.command[d] += step
                newtons = self.values["FORCE_SET"][d] / NEWTON_TO_G
                self.limit[d] = max(0.05, newtons * LEVER[d] * HEADROOM)
                self.goal[d] = joint_of(self.command[d], d)
        self.apply_servos()

    def apply_servos(self):
        """The six motors' torques for the coming physics step (PD on the driving joints, capped)."""
        q, qd = self.data.qpos[self.qadr], self.data.qvel[self.dadr]
        self.torque = np.clip(SERVO_KP * (self.goal - q) - SERVO_KV * qd, -self.limit, self.limit)
        self.data.qfrc_applied[self.dadr] = self.torque

    def _contacts(self):
        mujoco, m, d = self.mujoco, self.model, self.data
        forces = np.zeros(6)
        pads = {}
        for i in range(d.ncon):
            contact = d.contact[i]
            body = next((m.geom_bodyid[g] for g in (contact.geom1, contact.geom2) if m.geom_bodyid[g] in self.regions), None)
            if body is None:
                continue
            mujoco.mj_contactForce(m, d, i, self._force)
            newtons = abs(self._force[0])
            dof = self.body_dof.get(body)
            if dof is not None:
                forces[dof] += newtons
            for region in self.regions[body]:
                pads[region] = pads.get(region, 0.0) + newtons
        forces[5] = 0.3 * forces[4]  # rotation actuator feels part of the thumb's load
        self.forces = forces * NEWTON_TO_G
        for name, _, rows, cols in H.TACTILE:
            newtons = pads.get(name, 0.0)
            if newtons <= 0:
                self.tactile[name] = [0] * (rows * cols)
                continue
            r, c = np.meshgrid(np.linspace(-1, 1, rows), np.linspace(-1, 1, cols), indexing="ij")
            blob = np.exp(-2.0 * (r ** 2 + c ** 2)).ravel()
            self.tactile[name] = [int(v) for v in np.clip(blob * newtons * 250, 0, H.TACTILE_MAX)]

    def status(self):
        values = self.readback()
        return {"side": self.side, "angle_set": list(self.values["ANGLE_SET"]), "angle_act": values["ANGLE_ACT"],
                "force_act": values["FORCE_ACT"], "status": values["STATUS"], "object": self.prop,
                "objects": list(self.PROPS), "writes": self.writes, "rejected": self.rejected, "event": self.event,
                "port": getattr(self, "port", None)}      # its Modbus port, so the console page can connect to it


# ---------------------------------------------------------------------- Modbus TCP server
def modbus_reply(emulator, pdu):
    function = pdu[0]
    try:
        if function == 3:
            address, count = struct.unpack(">HH", pdu[1:5])
            if not 1 <= count <= 125:
                return bytes([0x83, 3])
            words = emulator.register_image(address, count)
            return struct.pack(f">BB{count}H", 3, 2 * count, *words)
        if function == 6:
            address, value = struct.unpack(">HH", pdu[1:5])
            emulator.write(address, [value])
            return pdu[:5]
        if function == 16:
            address, count, size = struct.unpack(">HHB", pdu[1:6])
            if not 1 <= count <= 123 or size != 2 * count or len(pdu) != 6 + size:
                return bytes([0x90, 3])
            emulator.write(address, list(struct.unpack(f">{count}H", pdu[6:6 + size])))
            return pdu[:5]
        return bytes([function | 0x80, 1])
    except KeyError as exc:
        emulator.rejected += 1
        emulator.event = f"Rejected: {exc.args[0]}"
        return bytes([function | 0x80, 2])
    except ValueError as exc:
        emulator.rejected += 1
        emulator.event = f"Rejected: {exc}"
        return bytes([function | 0x80, 3])


def serve_modbus(emulator, host, port):
    class Handler(socketserver.BaseRequestHandler):
        def handle(self):
            sock = self.request
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            buffer = b""
            while True:
                try:
                    chunk = sock.recv(4096)
                except OSError:
                    return
                if not chunk:
                    return
                buffer += chunk
                while len(buffer) >= 7:
                    tid, protocol, length, unit = struct.unpack(">HHHB", buffer[:7])
                    if len(buffer) < 6 + length:
                        break
                    pdu, buffer = buffer[7:6 + length], buffer[6 + length:]
                    reply = modbus_reply(emulator, pdu)
                    echo = tid if emulator.exact_txid else (tid + 1) & 0xFFFF  # firmware quirk
                    sock.sendall(struct.pack(">HHHB", echo, protocol, len(reply) + 1, unit) + reply)

    class Server(socketserver.ThreadingTCPServer):
        allow_reuse_address = os.name != "nt"
        daemon_threads = True

    server = Server((host, port), Handler)
    threading.Thread(target=server.serve_forever, name="hand-modbus", daemon=True).start()
    return server


def main(argv=None):
    parser = argparse.ArgumentParser(description="Simulated Inspire RH56DFTP hand with Modbus TCP")
    parser.add_argument("--side", choices=("right", "left"), default="right")
    parser.add_argument("--host", default="127.0.0.1", help="Modbus TCP bind address")
    parser.add_argument("--port", type=int, default=H.PORT, help="Modbus TCP port (the hand uses 6000)")
    parser.add_argument("--view-port", type=int, default=VIEW_PORT, help="Live view port on 127.0.0.1")
    parser.add_argument("--no-view", action="store_true")
    parser.add_argument("--window", action="store_true", help="Also open MuJoCo's own window")
    parser.add_argument("--exact-txid", action="store_true", help="Echo transaction ids correctly (real firmware adds 1)")
    parser.add_argument("--seconds", type=float, default=0)
    parser.add_argument("--assets", type=Path, default=ASSETS)
    args = parser.parse_args(argv)

    windows_compat.raise_timer_resolution()
    import mujoco
    model, drivers = build_model(args.side, args.assets)
    data = mujoco.MjData(model)
    emulator = HandEmulator(model, data, drivers, args.side)
    emulator.exact_txid = args.exact_txid
    emulator.port = args.port
    lock = threading.Lock()
    mujoco.mj_forward(model, data)
    serve_modbus(emulator, args.host, args.port)

    def reset():
        with lock:
            mujoco.mj_resetData(model, data)
            emulator.reset()
            mujoco.mj_forward(model, data)

    def place(name):
        with lock:
            emulator.set_prop(name)

    view = None
    if not args.no_view:
        from .view_server import Camera, SimView
        view = SimView(model, data, lock, service=emulator, reset=reset, track_body=f"{args.side[0].upper()}_middle_proximal",
                       camera=Camera(azimuth=-25, elevation=-10, distance=0.36, distance_range=(0.15, 2.0)),
                       min_lookat_z=0.0, controls={"object": place})
        view.serve(args.view_port)
    viewer = None
    if args.window:
        import mujoco.viewer
        viewer = mujoco.viewer.launch_passive(model, data)
    print(f"Inspire RH56DFTP simulator ({args.side} hand): Modbus TCP {args.host}:{args.port}"
          + (f" · view http://127.0.0.1:{args.view_port}" if view else "")
          + ("" if args.exact_txid else " · transaction id + 1 like the firmware"), flush=True)
    start = last_report = time.perf_counter()
    next_step, last_time = start, 0.0
    try:
        while viewer is None or viewer.is_running():
            now = time.perf_counter()
            if args.seconds and now - start >= args.seconds:
                break
            for _ in range(min(20, max(1, int((now - next_step) / DT) + 1))):
                with lock:
                    emulator.step(DT)
                    mujoco.mj_step(model, data)
                next_step += DT
            if now - next_step > 0.1:
                next_step = now
            if viewer is not None:
                with lock:
                    viewer.sync()
            if data.time < last_time:  # Reset hand restarted the clock
                last_time = data.time
            if now - last_report >= 2.0:
                realtime = (data.time - last_time) / (now - last_report)
                if view is not None:
                    view.realtime = realtime
                last_report, last_time = now, data.time
            time.sleep(max(0.0, next_step - time.perf_counter()))
    except KeyboardInterrupt:
        pass
    finally:
        print(f"Hand simulator stopped after {data.time:.1f} s; {emulator.writes} register writes.", flush=True)
        os._exit(0)


if __name__ == "__main__":
    main()
