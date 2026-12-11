"""Simulated motion service on Unitree's G1 MuJoCo model, in-process (no DDS), a few seconds.

Skipped unless `mujoco`, the unitree_mujoco checkout and unitree_rl_gym's G1 policy are installed.
"""
import json
import math
import unittest

import numpy as np

from g1_control.tests.test_mujoco_sim import AVAILABLE, REPO

try:
    from g1_control.sim.policy import DEFAULT_POLICY
    POLICY = DEFAULT_POLICY.is_file()
except ImportError:
    POLICY = False


class Band:
    """Same spring-damper as unitree_mujoco's ElasticBand."""
    def __init__(self, length):
        self.point, self.length, self.enable = np.array([0.0, 0.0, 3.0]), length, True

    def Advance(self, x, dx):
        delta = self.point - x
        distance = np.linalg.norm(delta)
        direction = delta / distance
        return (200 * (distance - self.length) - 100 * np.dot(dx, direction)) * direction


def rpc(handler, data):
    return handler(json.dumps(data))[0]


@unittest.skipUnless(AVAILABLE and POLICY, "mujoco, unitree_mujoco or unitree_rl_gym's G1 policy not installed")
class SimMotionServiceTests(unittest.TestCase):
    def setUp(self):
        import mujoco
        from g1_control.sim.motion_service import SimMotionService
        from g1_control.sim.mujoco_g1 import HOVER_BAND
        self.mujoco = mujoco
        self.model = mujoco.MjModel.from_xml_path(str(REPO / "unitree_robots" / "g1" / "scene_29dof.xml"))
        self.model.opt.timestep = 0.005
        self.data = mujoco.MjData(self.model)
        self.band = Band(HOVER_BAND)
        self.torso = self.model.body("torso_link").id
        self.service = SimMotionService(self.model, self.data, self.band)
        self.lowest = 1.0

    def run_for(self, seconds, every=None):
        from g1_control.sim.mujoco_g1 import physics_step
        for i in range(int(round(seconds / 0.005))):
            if every and i % 20 == 0:
                every()
            physics_step(self.mujoco, self.model, self.data, self.band, self.torso, self.service, 0.005)
            self.lowest = min(self.lowest, float(self.data.qpos[2]))

    def start_up(self):
        """The manual's sequence, with the band as the gantry."""
        from g1_control.sim.mujoco_g1 import FLOOR_BAND
        self.assertEqual(rpc(self.service.set_fsm_id, {"data": 1}), 0)
        self.run_for(0.5)
        self.assertEqual(rpc(self.service.set_fsm_id, {"data": 4}), 0)
        self.run_for(4.5)
        self.band.length = FLOOR_BAND
        self.run_for(1.5)
        self.assertGreater(self.service.feet_load(), 0.3)
        self.assertEqual(rpc(self.service.set_fsm_id, {"data": 500}), 0)
        self.run_for(0.5)
        self.band.enable = False
        self.run_for(2.5)

    def test_powers_on_in_zero_torque_and_refuses_out_of_order(self):
        s = self.service
        self.assertEqual(s.get_fsm_id(""), (0, json.dumps({"data": 0})))
        self.assertEqual(rpc(s.execute_action, {"data": 15}), 3205)
        self.assertEqual(rpc(s.set_task, {"data": 0}), 3205)
        self.assertEqual(rpc(s.set_fsm_id, {"data": 500}), 3205)   # Main Operation Control needs Lock Stand
        self.assertEqual(rpc(s.set_fsm_id, {"data": 4}), 3205)     # Lock Stand needs Damping
        self.assertIn("cannot be entered from Zero Torque Mode", s.status()["event"])
        self.assertEqual(rpc(s.set_fsm_id, {"data": 1}), 0)
        self.assertEqual(rpc(s.set_fsm_id, {"data": 702}), 3205)   # not simulated

    def test_invalid_parameters(self):
        for handler, payload in ((self.service.set_fsm_id, {"data": 12345}), (self.service.execute_action, {"data": 14}),
                                 (self.service.set_velocity, {"velocity": [0, 0], "duration": 1}),
                                 (self.service.set_stand_height, {"data": 0.5}), (self.service.set_task, {"data": 9})):
            self.assertEqual(rpc(handler, payload), 3204, payload)

    def test_stands_without_the_band_walks_and_stops(self):
        self.start_up()
        status = self.service.status()
        self.assertEqual((status["fsm"], status["balance"]), (500, "stand"))
        self.assertGreater(self.data.qpos[2], 0.72)
        x0, y0 = self.data.qpos[0], self.data.qpos[1]
        forward = json.dumps({"velocity": [0.3, 0.0, 0.0], "duration": 0.35})
        self.run_for(3.0, every=lambda: self.service.set_velocity(forward))
        self.assertTrue(self.service.status()["walking"])
        self.assertGreater(math.hypot(self.data.qpos[0] - x0, self.data.qpos[1] - y0), 0.6)
        self.run_for(3.0)
        self.assertEqual(self.service.status()["balance"], "stand")   # Standing: stops stepping at zero command
        self.assertGreater(self.lowest, 0.6, "the robot fell")

    def test_gestures_wait_for_a_still_stand(self):
        from g1_control.sim import motions as M
        self.start_up()
        self.assertEqual(rpc(self.service.execute_action, {"data": 15}), 0)   # hands up
        self.run_for(2.5)
        self.assertAlmostEqual(self.data.qpos[self.service.qadr][M.J.RightShoulderPitch], -2.5, delta=0.3)
        self.assertEqual(self.service.status()["gesture"], "Hands up")
        self.assertEqual(rpc(self.service.set_fsm_id, {"data": 706}), 0)     # Squat Switch down and up
        self.run_for(4.0)
        self.assertLess(self.data.qpos[2], 0.68)
        self.assertEqual(rpc(self.service.set_fsm_id, {"data": 706}), 0)
        self.run_for(4.0)
        self.assertEqual(self.service.fsm, 500)
        self.assertGreater(self.lowest, 0.6, "the robot fell")

    def test_velocity_ignored_outside_main_operation_control(self):
        self.assertEqual(rpc(self.service.set_velocity, {"velocity": [0.3, 0, 0], "duration": 1}), 0)
        self.run_for(0.5)
        self.assertIn("ignored", self.service.status()["event"])

    def test_damping_on_the_floor_collapses(self):
        self.start_up()
        self.assertEqual(rpc(self.service.set_fsm_id, {"data": 1}), 0)
        self.run_for(2.0)
        self.assertLess(self.data.qpos[2], 0.4)

    def test_lowcmd_takes_over_the_motors(self):
        self.run_for(0.5)
        self.data.ctrl[:] = 7.0
        self.service.note_lowcmd()
        self.service.step(0.005)
        self.assertTrue(np.all(self.data.ctrl[:29] == 7.0))
        self.assertTrue(self.service.status()["lowcmd_override"])


@unittest.skipUnless(AVAILABLE and POLICY, "mujoco, unitree_mujoco or unitree_rl_gym's G1 policy not installed")
class PhysicsLockTests(unittest.TestCase):
    """Contacts are rewritten while mj_step runs; reading them from another thread crashed the simulator
    (segmentation fault after IndexErrors in balance.foot_loads). Readers must wait for the physics lock."""

    def setUp(self):
        import threading
        import mujoco
        from g1_control.sim.motion_service import SimMotionService
        self.model = mujoco.MjModel.from_xml_path(str(REPO / "unitree_robots" / "g1" / "scene_29dof.xml"))
        self.data = mujoco.MjData(self.model)
        self.lock = threading.Lock()
        self.service = SimMotionService(self.model, self.data, Band(1.0), physics_lock=self.lock)

    def waits_for_lock(self, call):
        import threading
        results = []
        with self.lock:
            worker = threading.Thread(target=lambda: results.append(call()), daemon=True)
            worker.start()
            worker.join(0.3)
            self.assertTrue(worker.is_alive(), "read the simulation without the physics lock")
        worker.join(5.0)
        self.assertFalse(worker.is_alive())
        return results[0]

    def test_view_status_waits_for_physics(self):
        from g1_control.sim.view_server import SimView
        view = SimView(self.model, self.data, self.lock, service=self.service)
        status = self.waits_for_lock(view.status)
        self.assertIn("feet_load", status["service"])

    def test_main_operation_control_reads_contacts_under_the_lock(self):
        self.assertEqual(rpc(self.service.set_fsm_id, {"data": 1}), 0)
        self.assertEqual(rpc(self.service.set_fsm_id, {"data": 4}), 0)
        self.assertEqual(self.waits_for_lock(lambda: rpc(self.service.set_fsm_id, {"data": 500})), 0)


class VelocityTrackerTests(unittest.TestCase):
    """balance.VelocityTracker on a toy robot that walks at half the velocity it is fed, with a sideways
    sway like stepping's (the full simulation: tests/walk_tracking_check.py)."""

    def setUp(self):
        try:
            from g1_control.sim import balance
        except ImportError:
            self.skipTest("mujoco not installed")
        self.B = balance

        class Data:
            qpos = np.array([0.0, 0.0, 0.78, 1.0, 0.0, 0.0, 0.0])
        self.data = Data()
        self.tracker = balance.VelocityTracker(self.data)
        self.time, self.heading = 0.0, 0.7

    def walk(self, command, seconds):
        from g1_control.sim.policy import CONTROL_DT, PERIOD
        fed = None
        for _ in range(int(round(seconds / CONTROL_DT))):
            fed = self.tracker(command)
            vx, vy, wz = 0.5 * fed
            vy += 0.1 * math.cos(2 * math.pi * self.time / PERIOD)       # sway, cancelled by the window
            c, s = math.cos(self.heading), math.sin(self.heading)
            self.data.qpos[:2] += CONTROL_DT * np.array([c * vx - s * vy, s * vx + c * vy])
            self.heading += CONTROL_DT * wz
            self.data.qpos[3:7] = [math.cos(self.heading / 2), 0, 0, math.sin(self.heading / 2)]
            self.time += CONTROL_DT
        return fed

    def test_tracks_the_command_and_forgets_it_when_stopping(self):
        for command in ([0.2, 0.0, 0.0], [0.0, -0.15, 0.3]):
            self.walk(command, 8.0)
            np.testing.assert_allclose(self.tracker.velocity, command, atol=0.01)
        start = self.data.qpos[:2].copy()
        fed = self.walk([0.0, 0.0, 0.0], 0.04)
        self.assertLess(np.abs(fed[1:]).max(), 0.2)   # the sideways turn's correction is not carried into the stop
        self.walk([0.0, 0.0, 0.0], 6.0)
        self.assertLess(np.linalg.norm(self.data.qpos[:2] - start), 0.1)
        self.assertLess(np.abs(self.tracker.velocity).max(), 0.01)
        self.tracker.restart()                                      # stepping again after a still stand
        fed = self.walk([0.2, 0.0, 0.0], 0.02)                      # met before: starts from what was learnt
        self.assertAlmostEqual(fed[0], 0.4, delta=0.03)

    def test_does_not_adapt_without_weight_on_the_feet(self):
        for _ in range(200):
            fed = self.tracker([0.3, 0.0, 0.0], adapt=False)
        np.testing.assert_allclose(fed, [0.3, 0.0, 0.0])


class PolicyArchiveTests(unittest.TestCase):
    def test_loader_refuses_code(self):
        import io
        import pickle
        import zipfile
        from g1_control.sim.policy import load_weights
        payload = pickle.dumps(eval)  # a global outside the whitelist
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("p/data.pkl", payload)
            archive.writestr("p/byteorder", "little")
        buffer.seek(0)
        with self.assertRaises(pickle.UnpicklingError):
            load_weights(buffer)

    @unittest.skipUnless(POLICY, "unitree_rl_gym's G1 policy not installed")
    def test_policy_shapes_and_output(self):
        from g1_control.sim.policy import DEFAULT_ANGLES, WalkingPolicy
        policy = WalkingPolicy()
        target = policy.step([1, 0, 0, 0], [0, 0, 0], DEFAULT_ANGLES, np.zeros(12), [0, 0, 0])
        self.assertEqual(target.shape, (12,))
        self.assertTrue(np.all(np.abs(target - DEFAULT_ANGLES) < 1.0))


if __name__ == "__main__":
    unittest.main()
