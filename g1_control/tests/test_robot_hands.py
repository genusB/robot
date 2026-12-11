"""The simulated G1 with two Inspire hands and objects (sim/g1_hands.py, sim/objects.py), its camera
presets, and the console's per-hand routing. Needs unitree_mujoco and xr_teleoperate's hand assets."""
import json
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SCENE = ROOT / "unitree_mujoco" / "unitree_robots" / "g1" / "scene_29dof.xml"
HAND_ASSETS = ROOT / "xr_teleoperate" / "assets" / "inspire_hand" / "inspire_hand_right.urdf"
AVAILABLE = SCENE.is_file() and HAND_ASSETS.is_file()


@unittest.skipUnless(AVAILABLE, "needs unitree_mujoco and xr_teleoperate/assets/inspire_hand")
class RobotHandsModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import mujoco
        from g1_control.sim import g1_hands
        cls.mujoco, cls.g1_hands = mujoco, g1_hands
        cls.stock = mujoco.MjModel.from_xml_path(str(SCENE))
        cls.model, cls.drivers = g1_hands.build(SCENE)

    def test_robot_interface_unchanged_for_the_dds_bridge(self):
        m, stock = self.model, self.stock
        self.assertEqual(m.nu, 29)                                   # the bridge maps ctrl[0:nu] to motors
        self.assertEqual(m.nsensor, stock.nsensor)                   # and reads sensors by position
        np.testing.assert_array_equal(m.sensor_adr, stock.sensor_adr)
        self.assertEqual([m.joint(j).name for j in range(1, 13)], [stock.joint(j).name for j in range(1, 13)])  # legs at qpos 7..19
        self.assertGreater(m.opt.noslip_iterations, 0)

    def test_hands_mounted_with_their_mass(self):
        m, d = self.model, self.mujoco.MjData(self.model)
        self.mujoco.mj_forward(m, d)
        for side in ("left", "right"):
            p = side[0].upper()
            palm = m.body(f"{p}_hand_base_link").id
            self.assertAlmostEqual(m.body_subtreemass[palm], self.g1_hands.HAND_MASS, places=3)
            self.assertEqual(m.body(m.body_parentid[palm]).name, f"{side}_wrist_yaw_link")
            gap = np.linalg.norm(d.xpos[palm] - d.xpos[m.body(f"{side}_wrist_yaw_link").id])
            self.assertAlmostEqual(gap, 0.0615, delta=0.002)
            self.assertEqual(len(self.drivers[side]), 6)
        self.assertNotIn("right_rubber_hand", [m.geom(g).name for g in range(m.ngeom)])

    def test_arm_rest_pose_matches_the_trained_upper_body(self):
        from g1_control.sim import motions as M

        def upper_com(model, arms):
            d = self.mujoco.MjData(model)
            qadr = [model.jnt_qposadr[model.actuator_trnid[i, 0]] for i in range(model.nu)]
            target = np.array(M.STAND, dtype=float)
            target[15:29] = arms
            d.qpos[qadr], d.qpos[2] = target, 0.78
            self.mujoco.mj_kinematics(model, d)
            self.mujoco.mj_comPos(model, d)
            return d.subtree_com[model.body("torso_link").id][0] - d.xpos[model.body("pelvis").id][0]
        stock = upper_com(self.stock, np.array(M.STAND)[15:29])
        self.assertLess(abs(upper_com(self.model, self.g1_hands.arms_rest()) - stock), 0.001)


@unittest.skipUnless(AVAILABLE, "needs unitree_mujoco and xr_teleoperate/assets/inspire_hand")
class GripTests(unittest.TestCase):
    """The robot floats (gravity compensated) with its pelvis on a spring, like on a stand; objects have weight."""

    @classmethod
    def setUpClass(cls):
        import mujoco
        from g1_control.hand import protocol as H
        from g1_control.sim import g1_hands, objects
        from g1_control.sim.inspire_hand import HandEmulator
        cls.mujoco, cls.H, cls.objects = mujoco, H, objects
        m, drivers = g1_hands.build(SCENE)
        m.opt.timestep = 0.005
        robot = [b for b in range(1, m.nbody) if not m.body(b).name.startswith(("obj_", "table"))]
        m.body_gravcomp[robot] = 1.0
        cls.model, cls.drivers = m, drivers
        cls.HandEmulator = HandEmulator

    def setUp(self):
        m = self.model
        self.data = d = self.mujoco.MjData(m)
        d.qpos[2] = 0.8
        self.q0 = d.qpos.copy()
        self.qadr = np.array([m.jnt_qposadr[m.actuator_trnid[i, 0]] for i in range(m.nu)])
        self.dadr = np.array([m.jnt_dofadr[m.actuator_trnid[i, 0]] for i in range(m.nu)])
        self.target = d.qpos[self.qadr].copy()
        for i in range(m.nu):   # arms a little forward, palms facing each other
            name = m.joint(m.actuator_trnid[i, 0]).name
            self.target[i] = {"shoulder_pitch": -0.5, "elbow": 0.9}.get(name.split("_", 1)[1].rsplit("_", 1)[0], self.target[i])
        self.hands = {s: self.HandEmulator(m, d, self.drivers[s], s) for s in ("left", "right")}
        self.objs = self.objects.Objects(m, d, hands=("left", "right"), grips={s: (lambda h=h: h.forces) for s, h in self.hands.items()})

    def run_for(self, seconds):
        m, d, mj = self.model, self.data, self.mujoco
        err = np.zeros(3)
        for _ in range(int(seconds / m.opt.timestep)):
            d.xfrc_applied[1, :3] = 3000 * (self.q0[:3] - d.qpos[:3]) - 250 * d.qvel[:3]
            mj.mju_subQuat(err, self.q0[3:7], d.qpos[3:7])
            d.xfrc_applied[1, 3:] = d.xmat[1].reshape(3, 3) @ (300 * err - 20 * d.qvel[3:6])
            d.ctrl[:] = 150 * (self.target - d.qpos[self.qadr]) - 4 * d.qvel[self.dadr]
            for hand in self.hands.values():
                hand.step(m.opt.timestep)
            self.objs.step()
            mj.mj_step(m, d)

    def test_handed_over_objects_are_gripped_and_kept(self):
        self.run_for(0.5)
        for obj, side in (("can", "right"), ("bar", "left")):
            self.objs.control({"action": "hand", "object": obj, "side": side})
            self.assertTrue(self.objs.status()["objects"][obj]["floating"])
            self.run_for(0.25)
            self.hands[side].write(self.H.GROUPS["ANGLE_SET"].address, [0, 0, 0, 0, 1000, 1000])   # Wrap grip
            self.run_for(1.5)
            self.assertFalse(self.objs.status()["objects"][obj]["floating"], f"{obj}: no grip detected")
        self.run_for(3.0)                                        # gravity on: the grips must hold
        status = self.objs.status()["objects"]
        self.assertEqual(status["can"]["touching"], "right")
        self.assertEqual(status["bar"]["touching"], "left")
        self.hands["right"].write(self.H.GROUPS["ANGLE_SET"].address, [1000] * 6)
        self.run_for(2.0)
        self.assertLess(self.objs.status()["objects"]["can"]["pos"][2], 0.1)   # opened: it falls

    def test_without_a_grip_the_object_drops_after_the_hold(self):
        self.objs.control({"action": "hand", "object": "can", "side": "left"})
        self.run_for(self.objects.HOLD_SECONDS + 1.5)
        self.assertLess(self.objs.status()["objects"]["can"]["pos"][2], 0.1)

    def placed(self):
        return {n for n, o in self.objs.status()["objects"].items() if o["placed"]}

    def pos(self, name):
        return np.array(self.objs.status()["objects"][name]["pos"])

    def upright(self, name):
        """Angle (degrees) between the object's up and the world's, in its resting orientation."""
        q = self.objs.qadr[name]
        rest = self.objects._quat_mat(self.objects.OBJECTS[name].get("rest", (1, 0, 0, 0)))
        up = self.objects._quat_mat(self.data.qpos[q + 3:q + 7]) @ rest.T @ [0, 0, 1]
        return float(np.degrees(np.arccos(np.clip(up[2], -1, 1))))

    def test_scene_add_remove_and_requests_checked(self):
        O = self.objects
        self.objs.control({"action": "scene"})
        self.run_for(1.5)
        self.assertTrue(self.objs.status()["table"])
        self.assertEqual(self.placed(), set(O.SCENE))
        for name in O.SCENE:   # standing still and upright on the table
            self.assertAlmostEqual(self.pos(name)[2], O.TABLE_TOP + O.resting_height(name), delta=0.004, msg=name)
            self.assertLess(self.upright(name), 2.0, name)
        for name in ("cube", "can", "ball"):
            self.objs.control({"action": "add", "object": name})
        self.objs.control({"action": "drop", "object": "crate"})
        self.run_for(1.0)
        for name in ("cube", "can", "ball"):   # the cube on the tray's floor
            floor = 2 * O.TRAY_BASE if name == "cube" else 0.0
            self.assertAlmostEqual(self.pos(name)[2], O.TABLE_TOP + floor + O.resting_height(name), delta=0.004, msg=name)
        self.assertLess(abs(self.pos("crate")[2] - 0.15), 0.02)
        self.objs.control({"action": "remove", "object": "cup"})
        self.assertNotIn("cup", self.placed())
        self.objs.control({"action": "remove", "object": "table"})
        self.run_for(1.5)
        self.assertFalse(self.objs.status()["table"])
        self.assertLess(self.pos("tray")[2], 0.1)                         # it fell with the table gone
        for bad in ({"action": "hand", "object": "crate", "side": "right"}, {"action": "hand", "object": "cube", "side": "left"},
                    {"action": "hand", "object": "can", "side": "middle"}, {"action": "fly"}, {"action": "drop", "object": "piano"},
                    {"action": "add", "object": "bar"}, {"action": "add"}, {"action": "remove"}, {"action": "table"},
                    {"action": "drop", "object": "table"}, {"action": "hand", "object": "table", "side": "left"}):
            with self.assertRaises(ValueError, msg=bad):
                self.objs.control(bad)
        self.objs.control({"action": "clear"})
        self.assertFalse(self.objs.status()["table"])
        self.assertEqual(self.placed(), set())

    def test_adding_an_object_sets_the_table_and_puts_it_back_in_place(self):
        self.objs.control({"action": "add", "object": "cup"})
        self.assertTrue(self.objs.status()["table"])
        self.run_for(0.5)
        home = self.pos("cup")
        q = self.objs.qadr["cup"]
        self.data.qpos[q:q + 3] += [0.1, -0.05, 0.0]                       # pushed aside
        self.run_for(0.5)
        self.objs.control({"action": "add", "object": "cup"})
        self.run_for(0.5)
        self.assertLess(np.linalg.norm(self.pos("cup") - home), 0.004)

    def test_the_cube_is_within_reach_at_the_near_edge(self):
        O = self.objects
        on_tray = O.TABLE_TOP + 2 * O.TRAY_BASE + O.resting_height("cube")
        self.objs.control({"action": "add", "object": "cube"})                 # a bare table: on the table
        self.run_for(1.0)
        cube = self.pos("cube")
        self.assertLess(cube[0] - self.q0[0] - O.TABLE_GAP, 0.1)               # within 10 cm of the near edge
        self.assertLess(abs(cube[1] - self.q0[1]), 0.01)                         # in front of the robot
        self.assertAlmostEqual(cube[2], O.TABLE_TOP + O.resting_height("cube"), delta=0.004)
        self.objs.control({"action": "add", "object": "tray"})                 # a tray set down over it lifts it
        self.run_for(1.0)
        self.assertAlmostEqual(self.pos("cube")[2], on_tray, delta=0.004)
        self.assertLess(np.linalg.norm(self.pos("cube")[:2] - cube[:2]), 0.005)
        self.assertLess(self.upright("tray"), 2.0)
        self.objs.control({"action": "scene"})                                 # the scene, then the cube: on the tray
        self.run_for(0.5)
        before = {n: self.pos(n) for n in O.SCENE}
        self.objs.control({"action": "add", "object": "cube"})
        self.run_for(1.0)
        self.assertAlmostEqual(self.pos("cube")[2], on_tray, delta=0.004)
        self.assertLess(self.upright("cube"), 2.0)
        for name in O.SCENE:
            self.assertLess(np.linalg.norm(self.pos(name) - before[name]), 0.003, name)

    def test_the_box_goes_on_the_table_and_makes_room(self):
        O = self.objects
        for i in range(self.model.nu):                                       # arms down, clear of the box
            name = self.model.joint(self.model.actuator_trnid[i, 0]).name
            self.target[i] = 1.4 if name.endswith("elbow_joint") else 0.0 if "shoulder_pitch" in name else self.target[i]
        self.run_for(0.5)
        self.objs.control({"action": "scene"})
        self.objs.control({"action": "add", "object": "cube"})                 # on the tray
        self.run_for(0.5)
        before = {n: self.pos(n) for n in ("cup", "handle")}
        self.objs.control({"action": "add", "object": "crate"})
        self.assertIn("moved back to make room: tray, 5 cm cube", self.objs.status()["event"])
        self.run_for(1.5)
        box, tray = self.pos("crate"), self.pos("tray")
        self.assertAlmostEqual(box[0] - self.q0[0] - O.TABLE_GAP, 0.17, delta=0.01)   # at the near edge, in front
        self.assertLess(abs(box[1] - self.q0[1]), 0.01)
        self.assertAlmostEqual(box[2], O.TABLE_TOP + 0.15, delta=0.004)
        self.assertGreater(tray[0] - O.TRAY_HALF[0], box[0] + 0.15)             # the tray behind the box...
        self.assertLess(tray[0] + O.TRAY_HALF[0], self.q0[0] + O.TABLE_GAP + 2 * O.TABLE_HALF[0])   # ...still on the table
        self.assertAlmostEqual(tray[2], O.TABLE_TOP + O.resting_height("tray"), delta=0.004)
        self.assertAlmostEqual(self.pos("cube")[2], O.TABLE_TOP + 2 * O.TRAY_BASE + 0.025, delta=0.004)   # still on it
        for name in ("cup", "handle"):
            self.assertLess(np.linalg.norm(self.pos(name) - before[name]), 0.003, name)
        self.objs.control({"action": "add", "object": "cube"})                 # its place is now on the box
        self.run_for(1.0)
        self.assertAlmostEqual(self.pos("cube")[2], O.TABLE_TOP + 0.3 + 0.025, delta=0.004)
        self.objs.control({"action": "add", "object": "tray"})                 # the tray back in front: the box moves back
        self.run_for(1.5)
        self.assertAlmostEqual(self.pos("tray")[0] - self.q0[0] - O.TABLE_GAP, O.ON_TABLE["tray"][0], delta=0.005)
        self.assertGreater(self.pos("crate")[0] - 0.15, self.pos("tray")[0] + O.TRAY_HALF[0])
        self.assertAlmostEqual(self.pos("cube")[2], O.TABLE_TOP + 0.3 + 0.025, delta=0.004)   # rode along on the box
        for name in ("tray", "crate", "cube"):
            self.assertLess(self.upright(name), 2.0, name)
        self.objs.control({"action": "scene"})                                 # no room left behind: put away
        for name in ("can", "ball"):
            self.objs.control({"action": "add", "object": name})
        self.objs.control({"action": "add", "object": "crate"})
        self.assertIn("no room left, put away:", self.objs.status()["event"])
        self.assertEqual(self.placed(), {"tray", "cup", "handle", "crate"})

    def test_the_cup_is_hollow(self):
        self.objs.control({"action": "scene"})
        self.run_for(0.5)
        cup = self.pos("cup")
        self.objs.place("cube", cup + [0, 0, 0.12])
        self.run_for(1.5)
        cube = self.pos("cube")
        self.assertLess(np.linalg.norm(cube[:2] - cup[:2]), 0.012)        # inside the cup
        self.assertLess(cube[2] - 0.025, cup[2] - 0.05 + 0.01)             # resting on its base
        self.assertLess(self.upright("cup"), 2.0)

    def test_the_table_moves_with_what_stands_on_it(self):
        O = self.objects
        self.objs.control({"action": "scene"})
        self.run_for(0.5)

        def in_table_frame(name):
            centre, yaw = self.objs._table_frame()
            d = self.pos(name)[:2] - centre[:2]
            return np.array([np.cos(yaw) * d[0] + np.sin(yaw) * d[1], -np.sin(yaw) * d[0] + np.cos(yaw) * d[1]])
        before = {n: in_table_frame(n) for n in O.SCENE}
        yaw = 0.7                                                          # the robot walked and turned
        self.q0[:2] += [0.6, -0.4]
        self.q0[3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        self.data.qpos[:7] = self.q0[:7]
        self.mujoco.mj_forward(self.model, self.data)
        self.objs.control({"action": "add", "object": "table"})
        self.assertIn("Table moved", self.objs.status()["event"])
        self.run_for(1.0)
        centre, table_yaw = self.objs._table_frame()
        self.assertAlmostEqual(table_yaw, yaw, places=3)
        ahead = np.array([np.cos(yaw), np.sin(yaw)]) @ (centre[:2] - self.q0[:2])
        self.assertAlmostEqual(ahead, O.TABLE_GAP + O.TABLE_HALF[0], places=3)
        for name in O.SCENE:
            self.assertLess(np.linalg.norm(in_table_frame(name) - before[name]), 0.005, name)
            self.assertAlmostEqual(self.pos(name)[2], O.TABLE_TOP + O.resting_height(name), delta=0.004, msg=name)

    def test_resting_heights(self):
        O = self.objects
        self.assertAlmostEqual(O.resting_height("cube"), 0.025)
        self.assertAlmostEqual(O.resting_height("bar"), 0.016)            # lies down
        self.assertAlmostEqual(O.resting_height("cup"), 0.05)
        self.assertAlmostEqual(O.resting_height("handle"), 0.0)
        self.assertAlmostEqual(O.resting_height("tray"), 0.003)


@unittest.skipUnless(AVAILABLE, "needs unitree_mujoco")
class ViewPresetTests(unittest.TestCase):
    def test_presets_switch_camera_and_target(self):
        import mujoco
        from g1_control.sim.mujoco_g1 import VIEWS
        from g1_control.sim.view_server import SimView
        model = mujoco.MjModel.from_xml_path(str(SCENE))
        view = SimView(model, mujoco.MjData(model), threading.Lock(), presets={k: v for k, v in VIEWS.items() if k != "table"})
        status = view.control({"view": {"preset": "hands"}})
        self.assertEqual((view.track_body, status["view"], status["camera"]["distance"]), ("torso_link", "hands", VIEWS["hands"]["distance"]))
        for bad in ({"view": {"preset": "ceiling"}}, {"view": "hands"}):
            with self.assertRaises(ValueError):
                view.control(bad)


class HandRoutingTests(unittest.TestCase):
    """/api/hand/* goes to the right hand by default and to the left one with side=left."""

    class Stub:
        def __init__(self, name):
            self.name, self.calls = name, []

        def snapshot(self):
            return {"connected": False, "name": self.name}

        def hold(self, *args):
            self.calls.append("hold")
            return {"ok": True}

    def test_side_selects_the_controller(self):
        from g1_control.controller import Controller
        from g1_control.server import make_handler
        right, left = self.Stub("right"), self.Stub("left")
        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(Controller(), "tok", 0, hand=right, left_hand=left))
        port = server.server_port
        server.RequestHandlerClass = make_handler(Controller(), "tok", port, hand=right, left_hand=left)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{port}"
        try:
            get = lambda path: json.load(urllib.request.urlopen(base + path, timeout=3))
            self.assertEqual(get("/api/hand/status")["name"], "right")
            self.assertEqual(get("/api/hand/status?side=left")["name"], "left")
            with self.assertRaises(urllib.error.HTTPError) as error:
                urllib.request.urlopen(base + "/api/hand/status?side=middle", timeout=3)
            self.assertEqual(error.exception.code, 400)
            request = urllib.request.Request(base + "/api/hand/stop", data=json.dumps({"side": "left"}).encode(),
                                             headers={"Content-Type": "application/json", "X-Control-Token": "tok"})
            urllib.request.urlopen(request, timeout=3).close()
            self.assertEqual((left.calls, right.calls), (["hold"], []))
            with urllib.request.urlopen(base + "/full.js", timeout=3) as response:
                self.assertIn(b"Robot + hands", response.read())
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
