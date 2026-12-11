"""Objects for the G1 + hands simulator: a table and free bodies the robot can push, carry and grasp.

All objects are compiled into the model once (the DDS bridge keeps the model, so it cannot be
rebuilt while running). An object that is not in use is parked: hidden, far away, without contacts
and floating (gravity compensation), so it costs nothing. Placing one moves it into the scene.

Contact bits: robot links have contype 1, the hands contype 2 (they never touch the robot or each
other), so objects, the table and the floor accept both (conaffinity 3).

Objects are made of simple MuJoCo shapes. The tray has a rim and a handle at each end, for two hands;
the cup is hollow (something small fits inside) with a handle; the grab handle is a bar on two posts,
raised so the fingers can close under it.

Requests from the console's Robot + hands page:
* scene: the table 0.4 m in front of the robot with the tray, cup and grab handle on it, everything else
  removed ("Reset scene");
* add: the table, or an object at its place on the table (the table comes too if it is not there yet).
  Adding something already in the scene puts it back at its place; adding the table again moves it in
  front of the robot, with what stands on it. An object whose place is under the tray's floor or the
  box's top goes on it (the cube's place, at the near edge in front of the robot, is where both of them
  go); a tray set down over the cube lifts it. The tray and the box are big: whatever stands where they
  go moves back, with what stands on it, and is put away if the table is not deep enough;
* drop: an object on the floor in front of the robot, to push or kick while walking;
* hand: an object in a hand's palm, floating for HOLD_SECONDS so the hand can close on it;
* remove: one object or the table; clear: everything ("Remove all").
The robot's palm reaches about 0.42 m ahead of its pelvis at table height with the arm straight, so the
tray, cup, handle, cube and box stand near the table's edge. The edge is 0.4 m away (it was 0.3 until
2026-12-01, when the user asked for the table further away), so the robot steps about 0.1-0.15 m closer
to reach them; its feet fit under the table. See docs/robot-hands.md.
"""
import math

import numpy as np

ROBOT, HAND = 1, 2
_C = math.sqrt(0.5)
ALONG_X, ALONG_Y = (_C, 0.0, _C, 0.0), (_C, -_C, 0.0, 0.0)   # turn a capsule or cylinder (along z) onto x / y


def _yaw_quat(angle):
    return (math.cos(angle / 2), 0.0, 0.0, math.sin(angle / 2))


def _part(kind, size, pos=(0.0, 0.0, 0.0), quat=(1.0, 0.0, 0.0, 0.0)):
    return {"kind": kind, "size": list(size), "pos": list(pos), "quat": list(quat)}


TRAY_HALF = (0.12, 0.17)    # m, half depth and half width of the tray
TRAY_BASE, TRAY_WALL, TRAY_RIM = 0.003, 0.003, 0.025   # half thicknesses of its base and walls, rim height


def _tray():
    (depth, width), base, rim, wall = TRAY_HALF, TRAY_BASE, TRAY_RIM, TRAY_WALL
    top = -base + rim                                                  # the rim's top, above the base's middle
    parts = [_part("box", [depth, width, base])]
    for sy in (1, -1):
        parts.append(_part("box", [depth, wall, rim / 2], [0, sy * (width - wall), -base + rim / 2]))
    for sx in (1, -1):
        parts.append(_part("box", [wall, width - 2 * wall, rim / 2], [sx * (depth - wall), 0, -base + rim / 2]))
    for sy in (1, -1):                                                 # a handle at each end: bar and two arms
        parts.append(_part("capsule", [0.008, 0.05], [0, sy * (width + 0.027), top - 0.003], ALONG_X))
        for sx in (1, -1):
            parts.append(_part("capsule", [0.006, 0.0135], [sx * 0.045, sy * (width + 0.0135), top - 0.003], ALONG_Y))
    return parts


def _cup(radius=0.04, height=0.10, wall=0.004, base=0.006, sides=16):
    parts = [_part("cylinder", [radius, base / 2], [0, 0, -height / 2 + base / 2])]
    half_side = (radius - wall / 2) * math.tan(math.pi / sides) + 0.0008      # a little overlap: no gaps
    for k in range(sides):
        a = 2 * math.pi * k / sides
        r = radius - wall / 2
        parts.append(_part("box", [wall / 2, half_side, (height - base) / 2],
                           [r * math.cos(a), r * math.sin(a), base / 2], _yaw_quat(a)))
    reach, span = 0.028, 0.026                                               # the handle, on the +x side
    for z in (span, -span):
        parts.append(_part("capsule", [0.005, reach / 2], [radius + reach / 2 - 0.002, 0, z], ALONG_X))
    parts.append(_part("capsule", [0.005, span], [radius + reach - 0.002, 0, 0]))
    return parts


def _grab_handle(half_length=0.07, height=0.05, radius=0.012):
    parts = [_part("capsule", [radius, half_length], [0, 0, height], ALONG_Y)]   # the bar, across
    for sy in (1, -1):
        parts.append(_part("box", [0.008, 0.008, (height - 0.006) / 2], [0, sy * half_length, 0.006 + (height - 0.006) / 2]))
        parts.append(_part("box", [0.022, 0.016, 0.003], [0, sy * half_length, 0.003]))   # foot
    return parts


OBJECTS = {
    # name: label, mass kg, rgba, parts (MuJoCo shapes in the object's frame), resting orientation
    "tray": {"label": "Tray, 24 x 34 cm", "mass": 0.4, "rgba": [0.33, 0.45, 0.58, 1], "parts": _tray()},
    "cup": {"label": "Cup, 8 x 10 cm", "mass": 0.15, "rgba": [0.93, 0.92, 0.87, 1], "parts": _cup()},
    "handle": {"label": "Grab handle, 14 cm", "mass": 0.25, "rgba": [0.27, 0.28, 0.32, 1], "parts": _grab_handle()},
    "cube": {"label": "5 cm cube", "mass": 0.10, "rgba": [0.86, 0.27, 0.22, 1], "parts": [_part("box", [0.025] * 3)]},
    "can": {"label": "Can, 6 x 9 cm", "mass": 0.2, "rgba": [0.22, 0.5, 0.86, 1], "parts": [_part("cylinder", [0.03, 0.045])]},
    "ball": {"label": "Ball, 7 cm", "mass": 0.06, "rgba": [0.96, 0.76, 0.2, 1], "parts": [_part("sphere", [0.035])]},
    "bar": {"label": "Bar, 3.2 x 12 cm", "mass": 0.1, "rgba": [0.3, 0.75, 0.45, 1], "parts": [_part("capsule", [0.016, 0.045])],
            "rest": ALONG_Y},
    "crate": {"label": "Box, 30 cm, 2 kg", "mass": 2.0, "rgba": [0.62, 0.47, 0.32, 1], "parts": [_part("box", [0.15] * 3)]},
}
TABLE_TOP = 0.74            # m, height of the table surface
TABLE_HALF = (0.3, 0.4)     # half depth (along the robot's heading) and half width: deep enough for the tray behind the box
TABLE_GAP = 0.40            # m from the pelvis to the near edge of the table
# Places on the table: from the near edge, to the robot's left (+), and turn (the cup's handle faces the robot).
# The cube is at the near edge in front of the robot (on the tray or the box when one is there); the box
# ("crate") stands there too, for both hands.
ON_TABLE = {"tray": (0.14, 0.0, 0.0), "cup": (0.09, 0.30, math.pi), "handle": (0.07, -0.30, 0.0),
            "cube": (0.08, 0.0, 0.0), "can": (0.38, 0.0, 0.0), "ball": (0.36, -0.24, 0.0), "crate": (0.17, 0.0, 0.0)}
SUPPORTS = ("tray", "crate")  # flat tops that what is placed over them stands on
BIG = ("tray", "crate")       # placing these moves what stands in their way to the back
CLEARANCE = 0.01            # m between an object moved out of the way and the one that moved it
SCENE = ("tray", "cup", "handle")
# Objects a hand can hold when they are handed to it: with the Wrap grip they stay in hand while the
# robot walks at 0.3 and 0.45 m/s. The 5 cm cube slips out once walking starts, the 7 cm ball rolls
# out of a palm grip, and the box (crate) is too big: those are for the table and the floor.
HANDHELD = ("can", "bar")
HOLD_SECONDS = 4.0          # an object handed over floats this long, then gravity takes over
GRASP_BACK = 0.02           # m from the knuckle line towards the wrist: where a handed-over object sits
GRASP_LIFT = 0.012          # m between the finger joints' line and the object's surface
GRIP_GRAMS, GRIP_SECONDS = 150, 0.3   # two digits pressing this hard for this long = gripped
HAND_OVER_W = 20.0          # rad/s, natural frequency of the hand-over spring
HAND_OVER_MAX_G = 3.0       # the hand-over spring pushes with at most 3 x the object's weight
PARK = np.array([40.0, 40.0, -5.0])


def _quat_mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def _volume(part):
    k, s = part["kind"], part["size"]
    return {"box": lambda: 8 * s[0] * s[1] * s[2], "sphere": lambda: 4 / 3 * math.pi * s[0] ** 3,
            "cylinder": lambda: 2 * math.pi * s[0] ** 2 * s[1],
            "capsule": lambda: 2 * math.pi * s[0] ** 2 * s[1] + 4 / 3 * math.pi * s[0] ** 3}[k]()


def _half(part):
    """Half extents of a part along its own axes."""
    k, s = part["kind"], part["size"]
    return np.array(s[:3] if k == "box" else [s[0]] * 3 if k == "sphere" else [s[0], s[0], s[1]] if k == "cylinder"
                    else [s[0], s[0], s[1] + s[0]])


def resting_height(name):
    """Height of an object's origin above the surface it stands on, in its resting orientation."""
    spec = OBJECTS[name]
    rest = _quat_mat(spec.get("rest", (1, 0, 0, 0)))
    low = math.inf
    for part in spec["parts"]:
        rot = rest @ _quat_mat(part["quat"])
        low = min(low, float((rest @ part["pos"])[2] - np.abs(rot[2]) @ _half(part)))
    return -low


def footprint(name):
    """Half extents (x, y) of an object's outline seen from above, resting, not turned."""
    spec = OBJECTS[name]
    rest = _quat_mat(spec.get("rest", (1, 0, 0, 0)))
    hx = hy = 0.0
    for part in spec["parts"]:
        centre, extent = rest @ part["pos"], np.abs(rest @ _quat_mat(part["quat"])) @ _half(part)
        hx, hy = max(hx, abs(centre[0]) + extent[0]), max(hy, abs(centre[1]) + extent[1])
    return hx, hy


def _yaw(quat):
    w, x, y, z = quat
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def add_to_spec(spec):
    """Add the table (a mocap body) and the parked free objects to a G1 scene spec."""
    import mujoco
    kinds = {"box": mujoco.mjtGeom.mjGEOM_BOX, "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER,
             "sphere": mujoco.mjtGeom.mjGEOM_SPHERE, "capsule": mujoco.mjtGeom.mjGEOM_CAPSULE}
    world = spec.worldbody
    for geom in world.geoms:  # the floor also carries the hands
        if geom.type == mujoco.mjtGeom.mjGEOM_PLANE:
            geom.conaffinity |= HAND
    table = world.add_body(name="table", mocap=True, pos=PARK.tolist())
    depth, width = TABLE_HALF
    table.add_geom(name="table_top", type=mujoco.mjtGeom.mjGEOM_BOX, size=[depth, width, 0.015],
                   pos=[0, 0, TABLE_TOP - 0.015], rgba=[0.55, 0.42, 0.3, 1], contype=ROBOT, conaffinity=ROBOT | HAND,
                   friction=[0.8, 0.01, 0.001])
    for i, (sx, sy) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1))):
        table.add_geom(name=f"table_leg{i}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.02, 0.02, (TABLE_TOP - 0.03) / 2],
                       pos=[sx * (depth - 0.03), sy * (width - 0.03), (TABLE_TOP - 0.03) / 2],
                       rgba=[0.4, 0.3, 0.22, 1], contype=ROBOT, conaffinity=ROBOT | HAND)
    for i, (name, obj) in enumerate(OBJECTS.items()):
        body = world.add_body(name=f"obj_{name}", pos=(PARK + [2.0 * i, 0, 0]).tolist(), gravcomp=1.0)
        body.add_freejoint(name=f"obj_{name}")
        parts = obj["parts"]
        total = sum(_volume(p) for p in parts)
        for j, part in enumerate(parts):
            body.add_geom(name=f"obj_{name}" if len(parts) == 1 else f"obj_{name}_{j}", type=kinds[part["kind"]],
                          size=part["size"] + [0] * (3 - len(part["size"])), pos=part["pos"], quat=part["quat"],
                          mass=obj["mass"] * _volume(part) / total, rgba=obj["rgba"],
                          contype=ROBOT, conaffinity=ROBOT | HAND, condim=4, friction=[1.0, 0.01, 0.001])


class Objects:
    """Runtime placement of the table and objects. Call methods with the physics lock held."""

    def __init__(self, model, data, hands=(), grips=None):
        """hands: the sides that have a hand; grips: {side: callable returning the six finger forces
        in grams} (HandEmulator.forces), used to let go of a handed-over object once it is gripped."""
        import mujoco
        self.mujoco, self.model, self.data = mujoco, model, data
        self.hands = tuple(hands)
        self.grips = grips or {}
        self.bodies = {name: model.body(f"obj_{name}").id for name in OBJECTS}
        self.geoms = {name: [g for g in range(model.ngeom) if model.geom_bodyid[g] == body]
                      for name, body in self.bodies.items()}
        joints = {name: model.joint(f"obj_{name}").id for name in OBJECTS}
        self.qadr = {name: model.jnt_qposadr[j] for name, j in joints.items()}
        self.dadr = {name: model.jnt_dofadr[j] for name, j in joints.items()}
        self.rgba = {g: model.geom_rgba[g].copy() for geoms in self.geoms.values() for g in geoms}
        self.height = {name: resting_height(name) for name in OBJECTS}
        self.half = {name: footprint(name) for name in OBJECTS}
        self.table_body = model.body("table").id
        self.table_mocap = model.body_mocapid[self.table_body]
        self.table_geoms = [g for g in range(model.ngeom) if model.geom_bodyid[g] == self.table_body]
        self.table_rgba = {g: model.geom_rgba[g].copy() for g in self.table_geoms}
        self.hand_bodies = {side: {b for b in range(model.nbody) if model.body(b).name.startswith(side[0].upper() + "_")}
                            for side in self.hands}
        self.reset()

    # -------------------------------------------------------------- placement
    def reset(self):
        self.placed, self.holds, self.held_in = set(), {}, {}
        self.table_on = False
        for i, name in enumerate(OBJECTS):
            self._park(name, i)
        self._show_table(False)
        self.event = "All objects removed."

    def _park(self, name, index=None):
        index = list(OBJECTS).index(name) if index is None else index
        q, v = self.qadr[name], self.dadr[name]
        self.data.qpos[q:q + 3] = PARK + [2.0 * index, 0, 0]
        self.data.qpos[q + 3:q + 7] = [1, 0, 0, 0]
        self.data.qvel[v:v + 6] = 0.0
        self.data.xfrc_applied[self.bodies[name]] = 0.0
        self.model.body_gravcomp[self.bodies[name]] = 1.0
        self._contacts(name, "none")
        for g in self.geoms[name]:
            self.model.geom_rgba[g, 3] = 0.0
        self.placed.discard(name)
        self.holds.pop(name, None)
        self.held_in.pop(name, None)

    def _contacts(self, name, which):
        """'all' (robot, hands, floor, table, objects), 'hand' (hands only) or 'none'."""
        for g in self.geoms[name]:
            self.model.geom_contype[g] = ROBOT if which == "all" else 0
            self.model.geom_conaffinity[g] = {"all": ROBOT | HAND, "hand": HAND, "none": 0}[which]

    def place(self, name, pos, quat=(1, 0, 0, 0)):
        if name not in OBJECTS:
            raise ValueError(f"Object must be one of {', '.join(OBJECTS)}.")
        q, v = self.qadr[name], self.dadr[name]
        self.data.qpos[q:q + 3], self.data.qpos[q + 3:q + 7] = pos, quat
        self.data.qvel[v:v + 6] = 0.0
        self.data.xfrc_applied[self.bodies[name]] = 0.0
        self._contacts(name, "all")
        for g in self.geoms[name]:
            self.model.geom_rgba[g] = self.rgba[g]
        self.model.body_gravcomp[self.bodies[name]] = 0.0
        self.holds.pop(name, None)
        self.held_in.pop(name, None)
        self.placed.add(name)

    def _show_table(self, on, pos=None, yaw=0.0):
        self.table_on = on
        self.data.mocap_pos[self.table_mocap] = pos if on else PARK
        self.data.mocap_quat[self.table_mocap] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
        for g in self.table_geoms:
            self.model.geom_contype[g] = ROBOT if on else 0
            self.model.geom_conaffinity[g] = (ROBOT | HAND) if on else 0
            self.model.geom_rgba[g, 3] = self.table_rgba[g][3] if on else 0.0

    def robot_frame(self):
        """Pelvis position on the floor and heading (yaw)."""
        return np.array([self.data.qpos[0], self.data.qpos[1], 0.0]), _yaw(self.data.qpos[3:7])

    def ahead(self, forward, left=0.0, z=0.0):
        base, yaw = self.robot_frame()
        c, s = math.cos(yaw), math.sin(yaw)
        return base + np.array([c * forward - s * left, s * forward + c * left, z]), yaw

    def _resting(self, name, yaw):
        """An object's resting orientation, turned by yaw."""
        quat = np.zeros(4)
        self.mujoco.mju_mulQuat(quat, np.array(_yaw_quat(yaw)), np.array(OBJECTS[name].get("rest", (1, 0, 0, 0)), float))
        return quat

    def _table_frame(self):
        """The table's centre on the floor and its heading."""
        return np.array(self.data.mocap_pos[self.table_mocap]), _yaw(self.data.mocap_quat[self.table_mocap])

    def _standing_on_table(self, touched=False):
        """Placed objects resting on the table now (not handed over; with touched, also those a hand touches)."""
        centre, yaw = self._table_frame()
        c, s = math.cos(yaw), math.sin(yaw)
        depth, width = TABLE_HALF
        in_hand = {} if touched else self.touching()
        found = []
        for name in self.placed:
            if name in self.holds or name in in_hand:
                continue
            q = self.qadr[name]
            dx, dy = self.data.qpos[q:q + 2] - centre[:2]
            x, y = c * dx + s * dy, -s * dx + c * dy
            if abs(x) < depth + 0.03 and abs(y) < width + 0.05 and TABLE_TOP - 0.03 < self.data.qpos[q + 2] < TABLE_TOP + 0.4:
                found.append(name)
        return found

    def set_table(self):
        """The table in front of the robot. If it was already in the scene, what stands on it moves along."""
        carried = self._standing_on_table() if self.table_on else []
        old_centre, old_yaw = self._table_frame()
        depth, _ = TABLE_HALF
        centre, yaw = self.ahead(TABLE_GAP + depth)
        self._show_table(True, centre, yaw)
        turn = yaw - old_yaw
        c, s = math.cos(turn), math.sin(turn)
        for name in carried:
            q, v = self.qadr[name], self.dadr[name]
            dx, dy = self.data.qpos[q:q + 2] - old_centre[:2]
            self.data.qpos[q:q + 2] = centre[:2] + [c * dx - s * dy, s * dx + c * dy]
            quat = np.zeros(4)
            self.mujoco.mju_mulQuat(quat, np.array(_yaw_quat(turn)), self.data.qpos[q + 3:q + 7].copy())
            self.data.qpos[q + 3:q + 7] = quat
            self.data.qvel[v:v + 6] = 0.0
        return carried

    def _support(self, xy, only=SUPPORTS):
        """Height of the highest flat top under the point xy, if the tray's floor or the box's top is there and
        stands flat on the table; else None."""
        best = None
        for name in only:
            if name not in self.placed or name in self.holds:
                continue
            q = self.qadr[name]
            rot = _quat_mat(self.data.qpos[q + 3:q + 7])
            if rot[2, 2] < 0.98 or abs(self.data.qpos[q + 2] - TABLE_TOP - self.height[name]) > 0.01:
                continue
            x, y, _ = rot.T @ np.append(np.asarray(xy) - self.data.qpos[q:q + 2], 0.0)
            if name == "tray":
                inside = abs(x) < TRAY_HALF[0] - 2 * TRAY_WALL and abs(y) < TRAY_HALF[1] - 2 * TRAY_WALL
                top = float(self.data.qpos[q + 2]) + TRAY_BASE
            else:
                hx, hy = self.half[name]
                inside = abs(x) < hx - CLEARANCE and abs(y) < hy - CLEARANCE
                top = float(self.data.qpos[q + 2]) + self.height[name]
            if inside and (best is None or top > best):
                best = top
        return best

    def _local(self, xy):
        """A point on the floor in the table's frame: (back from its centre, to the robot's left)."""
        centre, yaw = self._table_frame()
        c, s = math.cos(yaw), math.sin(yaw)
        dx, dy = np.asarray(xy, float) - centre[:2]
        return np.array([c * dx + s * dy, -s * dx + c * dy])

    def _outline(self, name):
        """(centre in the table's frame, half extents along the table) of a placed object."""
        q = self.qadr[name]
        hx, hy = self.half[name]
        turn = _yaw(self.data.qpos[q + 3:q + 7]) - self._table_frame()[1]
        if abs(math.sin(turn)) > 0.7:
            hx, hy = hy, hx
        return self._local(self.data.qpos[q:q + 2]), (hx, hy)

    def _bottom(self, name):
        return float(self.data.qpos[self.qadr[name] + 2]) - self.height[name]

    def _riders(self, name):
        """Objects standing on top of a placed object (on the tray, on the box)."""
        (x, y), (hx, hy) = self._outline(name)
        found = []
        for other in self._standing_on_table(touched=True):
            if other != name and self._bottom(other) > self._bottom(name) + 0.004:
                ox, oy = self._local(self.data.qpos[self.qadr[other]:self.qadr[other] + 2])
                if abs(ox - x) < hx and abs(oy - y) < hy:
                    found.append(other)
        return found

    def _make_room(self, name, at, half, skip, moved, away):
        """Move objects standing on the table where `name` goes (centre `at`, half extents `half`, table frame)
        straight back, with what stands on them, making room behind them in turn; put away what no longer fits."""
        _, yaw = self._table_frame()
        c, s = math.cos(yaw), math.sin(yaw)
        for other in self._standing_on_table(touched=True):
            if other == name or other in skip or self._bottom(other) > TABLE_TOP + 0.004:
                continue
            (ox, oy), (hx, hy) = self._outline(other)
            if abs(ox - at[0]) >= half[0] + hx + CLEARANCE / 2 or abs(oy - at[1]) >= half[1] + hy + CLEARANCE / 2:
                continue
            riders = self._riders(other)
            new_x = at[0] + half[0] + hx + CLEARANCE
            if new_x + hx > TABLE_HALF[0] - 0.005:
                for gone in [other] + riders:
                    self._park(gone)
                    away.append(gone)
                continue
            self._make_room(other, (new_x, oy), (hx, hy), skip | {name, other} | set(riders), moved, away)
            for thing in [other] + riders:
                q, v = self.qadr[thing], self.dadr[thing]
                self.data.qpos[q:q + 2] += [c * (new_x - ox), s * (new_x - ox)]
                self.data.qvel[v:v + 6] = 0.0
                moved.append(thing)

    def _to_table(self, name):
        """Put an object at its place on the table (ON_TABLE), on the tray's floor or the box's top if one of them
        is there. The tray and the box first make room (see the module docstring); a tray put down lifts what
        stands on the table where its floor goes. Returns (moved back, put away)."""
        from_edge, left, turn = ON_TABLE[name]
        centre, yaw = self._table_frame()
        forward = from_edge - TABLE_HALF[0]
        c, s = math.cos(yaw), math.sin(yaw)
        pos = centre + np.array([c * forward - s * left, s * forward + c * left, 0.0])
        moved, away, lifted = [], [], []
        if name in BIG:
            if name == "tray":                   # what fits on the tray's floor where it goes is lifted, not moved
                floor = TRAY_HALF[0] - 2 * TRAY_WALL, TRAY_HALF[1] - 2 * TRAY_WALL
                for other in self._standing_on_table(touched=True):
                    (ox, oy), (hx, hy) = self._outline(other)
                    if other != name and abs(ox - forward) + hx <= floor[0] and abs(oy - left) + hy <= floor[1] \
                            and self._bottom(other) <= TABLE_TOP + 0.004:
                        lifted.append(other)
            self._make_room(name, (forward, left), self.half[name], set(lifted) | set(self._riders(name) if name in self.placed else ()),
                            moved, away)
            support = None
        else:
            support = self._support(pos[:2], [n for n in SUPPORTS if n != name])
        pos[2] = (TABLE_TOP if support is None else support) + self.height[name] + 0.002
        riders = self._riders(name) if name in self.placed and name in BIG else []
        if riders:                               # re-placing the tray or box: what stands on it comes along
            q = self.qadr[name]
            shift = pos[:2] - self.data.qpos[q:q + 2]
        self.place(name, pos, self._resting(name, yaw + turn))
        for other in riders:
            q, v = self.qadr[other], self.dadr[other]
            self.data.qpos[q:q + 2] += shift
            self.data.qvel[v:v + 6] = 0.0
        for other in lifted:                     # onto the tray's floor
            q = self.qadr[other]
            self.data.qpos[q + 2] = self._support(self.data.qpos[q:q + 2], ("tray",)) + self.height[other] + 0.002
            self.data.qvel[self.dadr[other]:self.dadr[other] + 6] = 0.0
        return moved, away

    def add(self, name):
        """The table, or an object at its place on the table (setting the table first if needed)."""
        if name == "table":
            moved = self.table_on
            carried = self.set_table()
            things = ", ".join(OBJECTS[n]["label"].split(",")[0].lower() for n in carried)
            self.event = ("Table moved in front of the robot" + (f" with the {things}" if things else "") + "."
                          if moved else f"Table set {TABLE_GAP:.1f} m in front of the robot.")
            return
        if name not in ON_TABLE:
            raise ValueError(f"The {name} goes on the floor or in a hand, not on the table.")
        new_table = not self.table_on
        if new_table:
            self.set_table()
        moved, away = self._to_table(name)
        names = lambda found: ", ".join(dict.fromkeys(OBJECTS[n]["label"].split(",")[0].lower() for n in found))
        self.event = (f"{OBJECTS[name]['label']} on the table" + (", set in front of the robot" if new_table else "")
                      + (f"; moved back to make room: {names(moved)}" if moved else "")
                      + (f"; no room left, put away: {names(away)}" if away else "") + ".")

    def set_scene(self):
        """Reset scene: everything removed, then the table in front of the robot with the tray, cup and handle."""
        self.reset()
        self.set_table()
        for name in SCENE:
            self._to_table(name)
        self.event = f"Scene reset: the table {TABLE_GAP:.1f} m in front of the robot with the tray, cup and grab handle."

    def drop(self, name, distance=0.8):
        pos, yaw = self.ahead(distance, 0.0, self.height[name] + 0.01)
        self.place(name, pos, self._resting(name, yaw))
        self.event = f"{OBJECTS[name]['label']} on the floor {distance:.1f} m in front of the robot."

    def palm(self, side):
        """Palm frame of a hand in the world: grasp point, palm normal, finger direction, knuckle line
        (index to little finger)."""
        m, d = self.model, self.data
        p = side[0].upper()
        xpos = lambda body: d.xpos[m.body(f"{p}_{body}").id]
        wrist = xpos("hand_base_link")
        knuckles = np.mean([xpos(f"{f}_proximal") for f in ("index", "middle", "ring", "pinky")], axis=0)
        across = xpos("pinky_proximal") - xpos("index_proximal")
        across /= np.linalg.norm(across)
        fingers = knuckles - wrist
        fingers -= np.dot(fingers, across) * across
        fingers /= np.linalg.norm(fingers)
        # The palm faces where the fingertips go when the middle finger bends (positive rotation).
        axis = d.xaxis[m.joint(f"{p}_middle_proximal_joint").id]
        normal = np.cross(axis, fingers)
        normal -= np.dot(normal, fingers) * fingers
        normal /= np.linalg.norm(normal)
        return knuckles - GRASP_BACK * fingers, normal, fingers, across

    def to_hand(self, name, side):
        """Put an object against a palm and pin it there (touching only that hand) until the hand
        grips it or HOLD_SECONDS pass; then it is a free body again and stays only if the grip holds."""
        if side not in self.hands:
            raise ValueError("This simulator has no such hand.")
        if name not in HANDHELD:
            raise ValueError(f"The {name} does not fit a palm grip; put it on the table or the floor.")
        part = OBJECTS[name]["parts"][0]
        kind, size = part["kind"], part["size"]
        self.mujoco.mj_kinematics(self.model, self.data)   # body poses may be stale, e.g. right after a reset
        centre, normal, fingers, across = self.palm(side)
        radius = size[0]
        long = kind in ("cylinder", "capsule")   # these lie along the knuckle line, for a power grasp
        pos = centre + normal * (radius + GRASP_LIFT)
        z = across if long else normal
        x = fingers - np.dot(fingers, z) * z
        x /= np.linalg.norm(x)
        quat = np.zeros(4)
        self.mujoco.mju_mat2Quat(quat, np.column_stack([x, np.cross(z, x), z]).ravel())
        self.place(name, pos, quat)
        self._contacts(name, "hand")
        self._clear_of_hand(name, normal)
        anchor = self.model.body(f"{side[0].upper()}_hand_base_link").id
        q = self.qadr[name]
        rot = self.data.xmat[anchor].reshape(3, 3)
        rel_quat, inverse = np.zeros(4), np.zeros(4)
        self.mujoco.mju_negQuat(inverse, self.data.xquat[anchor])
        self.mujoco.mju_mulQuat(rel_quat, inverse, self.data.qpos[q + 3:q + 7])
        self.holds[name] = {"until": float(self.data.time) + HOLD_SECONDS, "anchor": anchor, "gripped": 0,
                            "pos": rot.T @ (self.data.qpos[q:q + 3] - self.data.xpos[anchor]), "quat": rel_quat}
        self.model.body_gravcomp[self.bodies[name]] = 1.0
        self.held_in[name] = side
        self.event = f"{OBJECTS[name]['label']} held against the {side} palm: close the hand within {HOLD_SECONDS:.0f} s."

    def _clear_of_hand(self, name, direction, step=0.002, tries=20):
        """Move a just-placed object out along `direction` until it no longer overlaps the hand."""
        q, body = self.qadr[name], self.bodies[name]
        for _ in range(tries):
            self.mujoco.mj_forward(self.model, self.data)
            overlap = any(c.dist < -0.0005 and body in (self.model.geom_bodyid[c.geom1], self.model.geom_bodyid[c.geom2])
                          for c in self.data.contact[:self.data.ncon])
            if not overlap:
                return
            self.data.qpos[q:q + 3] += direction * step

    def _release(self, name, why):
        self.holds.pop(name, None)
        self.model.body_gravcomp[self.bodies[name]] = 0.0
        self.data.xfrc_applied[self.bodies[name]] = 0.0
        self._contacts(name, "all")
        self.event = f"{OBJECTS[name]['label']} released: {why}."

    # -------------------------------------------------------------- loop, control, status
    def step(self):
        """Before each physics step: a soft spring (like a person handing it over) keeps each
        handed-over object against its palm, weightless, until the hand grips it or time runs out."""
        now = float(self.data.time)
        for name, hold in list(self.holds.items()):
            grip = self.grips.get(self.held_in.get(name))
            forces = grip() if grip else None
            if forces is not None and sum(1 for f in forces[:5] if f >= GRIP_GRAMS) >= 2:
                hold["gripped"] += 1
            else:
                hold["gripped"] = 0
            if hold["gripped"] * self.model.opt.timestep >= GRIP_SECONDS:
                self._release(name, "the hand grips it")
                continue
            if now >= hold["until"]:
                self._release(name, "no grip within the hold time")
                continue
            body, v, anchor = self.bodies[name], self.dadr[name], hold["anchor"]
            rot = self.data.xmat[anchor].reshape(3, 3)
            target_pos = self.data.xpos[anchor] + rot @ hold["pos"]
            target_quat, error = np.zeros(4), np.zeros(3)
            self.mujoco.mju_mulQuat(target_quat, self.data.xquat[anchor], hold["quat"])
            self.mujoco.mju_subQuat(error, target_quat, self.data.xquat[body])   # in the object's frame
            mass = self.model.body_mass[body]
            inertia = float(self.model.body_inertia[body].max())
            body_rot = self.data.xmat[body].reshape(3, 3)
            force = mass * (HAND_OVER_W ** 2 * (target_pos - self.data.xpos[body]) - 2 * HAND_OVER_W * self.data.qvel[v:v + 3])
            limit = HAND_OVER_MAX_G * mass * 9.81
            norm = np.linalg.norm(force)
            if norm > limit:
                force *= limit / norm
            torque = inertia * body_rot @ (HAND_OVER_W ** 2 * error - 2 * HAND_OVER_W * self.data.qvel[v + 3:v + 6])
            self.data.xfrc_applied[body, :3], self.data.xfrc_applied[body, 3:] = force, torque
        for name in list(self.placed):  # fell off the world, or far away: put it away
            q = self.qadr[name]
            if self.data.qpos[q + 2] < -1.0 or np.linalg.norm(self.data.qpos[q:q + 2] - self.data.qpos[0:2]) > 30:
                self._park(name)

    def control(self, request):
        if not isinstance(request, dict):
            raise ValueError("Expected an objects request.")
        action, name, side = request.get("action"), request.get("object"), request.get("side")
        if name is not None and name not in OBJECTS and not (name == "table" and action in ("add", "remove")):
            raise ValueError(f"Object must be one of {', '.join(OBJECTS)}.")
        if action == "scene":
            self.set_scene()
        elif action == "add":
            if name is None:
                raise ValueError("Say which object to add.")
            self.add(name)
        elif action == "drop":
            self.drop(name or "ball")
        elif action == "hand":
            self.to_hand(name or "can", side)
        elif action == "remove":
            if name is None:
                raise ValueError("Say which object to remove.")
            if name == "table":
                self._show_table(False)
                self.event = "Table removed."
            else:
                self._park(name)
                self.event = f"{OBJECTS[name]['label']} removed."
        elif action == "clear":
            self.reset()
        else:
            raise ValueError("Objects action must be scene, add, drop, hand, remove or clear.")

    def touching(self):
        """{object: side} for objects in contact with a hand right now."""
        m, d = self.model, self.data
        owner = {body: name for name, body in self.bodies.items()}
        found = {}
        for c in d.contact[:d.ncon]:
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            for obj, other in ((b1, b2), (b2, b1)):
                if obj in owner:
                    side = next((s for s, bodies in self.hand_bodies.items() if other in bodies), None)
                    if side:
                        found[owner[obj]] = side
        return found

    def status(self):
        objects, touching = {}, self.touching()
        for name in OBJECTS:
            q = self.qadr[name]
            entry = {"label": OBJECTS[name]["label"], "placed": name in self.placed}
            if name in self.placed:
                entry["pos"] = [round(float(v), 3) for v in self.data.qpos[q:q + 3]]
                entry["floating"] = name in self.holds
                entry["touching"] = touching.get(name)
            objects[name] = entry
        return {"table": self.table_on, "objects": objects, "event": self.event, "hold_seconds": HOLD_SECONDS}
