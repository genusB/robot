"""Where the RH56DFTP's thumb touches its index and middle fingers: the table contact_assist.py uses.

    .venv\\Scripts\\python.exe -m g1_control.tracking.make_contacts      (needs MuJoCo and xr_teleoperate's hand model)

Poses the simulator's hand model (sim/inspire_hand.py: Unitree's URDF and register-to-joint mapping) over a
grid of finger value x thumb bend x thumb rotation (ANGLE_SET units, every GRID_STEP), the other fingers
open, and keeps the poses where the thumb's last link comes within GAP_MM of that finger's last link. For
each it stores the distance between the two fingertips (the point of each last link farthest from its
joint), so the assist can prefer tip-to-tip contact, as in an OK sign or a precision pinch.

The table is about the robot hand's own geometry, not the person's, so it is made once and committed as
inspire_contacts.json; the tracker (which has no MuJoCo) only reads it.
"""
import json
import time
from pathlib import Path

import numpy as np

OUT = Path(__file__).with_name("inspire_contacts.json")
GRID_STEP = 50
GAP_MM = 2.0
FINGERS = {"index": 3, "middle": 2}          # name: DOF
LINK = {"index": "index_intermediate", "middle": "middle_intermediate"}


class HandPoser:
    """The simulator's right hand posed kinematically from six register values (mimic joints included)."""

    def __init__(self):
        import mujoco
        from ..sim.inspire_hand import build_model, joint_of
        self.mujoco, self.joint_of = mujoco, joint_of
        self.model, drivers = build_model("right")
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.drivers = [m.jnt_qposadr[m.joint(n).id] for n in drivers]
        self.mimic = [(m.jnt_qposadr[m.eq_obj1id[e]], m.jnt_qposadr[m.eq_obj2id[e]], m.eq_data[e, :5].copy())
                      for e in range(m.neq) if m.eq_type[e] == mujoco.mjtEq.mjEQ_JOINT]

    def pose(self, values):
        d = self.data
        d.qpos[:] = 0
        for dof, adr in enumerate(self.drivers):
            d.qpos[adr] = self.joint_of(values[dof], dof)
        for a1, a2, c in self.mimic:
            q2 = d.qpos[a2]
            d.qpos[a1] = sum(c[k] * q2 ** k for k in range(5))
        self.mujoco.mj_kinematics(self.model, d)

    def link(self, name, max_points=400):
        """Mesh vertices of a link (local, per geom) and the index of its tip vertex."""
        m = self.model
        body = m.body(f"R_{name}").id
        parts = []
        for g in range(m.ngeom):
            if m.geom_bodyid[g] == body and m.geom_type[g] == self.mujoco.mjtGeom.mjGEOM_MESH:
                mid = m.geom_dataid[g]
                v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
                parts.append((g, v[:: max(1, len(v) // max_points)]))
        return body, parts

    def world(self, link):
        body, parts = link
        d = self.data
        pts = np.vstack([v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g] for g, v in parts])
        tip = pts[np.argmax(np.linalg.norm(pts - d.xpos[body], axis=1))]
        return pts, tip


def gaps(poser, thumb, finger, values):
    """(closest distance between the two links, distance between their tips), in mm."""
    poser.pose(values)
    a, ta = poser.world(thumb)
    b, tb = poser.world(finger)
    closest = np.min(np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2))
    return 1000 * float(closest), 1000 * float(np.linalg.norm(ta - tb))


def main():
    poser = HandPoser()
    thumb = poser.link("thumb_distal")
    grid = range(0, 1001, GRID_STEP)
    table = {"made": time.strftime("%Y-%m-%d"), "grid_step": GRID_STEP, "gap_mm": GAP_MM,
             "about": "RH56DFTP (xr_teleoperate model): poses where the thumb's last link touches the finger's last link. "
                      "Rows: finger value, thumb bend, thumb rotation, tip-to-tip distance (mm).", "fingers": {}}
    for name, dof in FINGERS.items():
        finger = poser.link(LINK[name])
        rows = []
        for v in grid:
            for bend in grid:
                for rot in grid:
                    values = [1000] * 6
                    values[dof], values[4], values[5] = v, bend, rot
                    closest, tips = gaps(poser, thumb, finger, values)
                    if closest < GAP_MM:
                        rows.append([v, bend, rot, round(tips, 1)])
        table["fingers"][name] = rows
        tips = np.array([r[3] for r in rows])
        print(f"{name}: {len(rows)} touching poses of {len(grid) ** 3}; tip-to-tip {tips.min():.1f}..{tips.max():.1f} mm")
    OUT.write_text(json.dumps(table, separators=(",", ":")), encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
