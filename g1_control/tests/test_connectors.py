import math
import random
import unittest
from unittest.mock import patch

from g1_control.connectors import isaaclab
from g1_control.connectors.crc import lowcmd_crc, lowstate_crc
from g1_control.connectors.lowlevel import (DAMPING_KD, MAX_KP, NUM_MOTORS, CommandGate, JointCommand,
                                            make_command)
from g1_control.connectors.profiles import robot_profile, sim_profile
from g1_control.controller import Controller, ControlError
from g1_control.lowlevel_routine import KD, KP, targets
from g1_control.transport import SIMULATOR_METHODS

UP = [{"status": "Up", "addresses": [{"address": "10.0.0.5", "prefix": 24}]}]


class Clock:
    value = 100.
    def __call__(self): return self.value


class CrcTests(unittest.TestCase):
    def test_matches_sdk_on_random_messages(self):
        from unitree_sdk2py.utils.crc import CRC
        from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_, unitree_hg_msg_dds__LowState_
        sdk, rng = CRC(), random.Random(7)
        for _ in range(10):
            cmd = unitree_hg_msg_dds__LowCmd_()
            cmd.mode_pr, cmd.mode_machine = 1, rng.randint(0, 255)
            for m in cmd.motor_cmd:
                m.mode, m.q, m.kp, m.kd, m.tau = 1, rng.uniform(-3, 3), rng.uniform(0, 100), rng.uniform(0, 3), rng.uniform(-5, 5)
            self.assertEqual(lowcmd_crc(cmd), sdk.Crc(cmd))
            state = unitree_hg_msg_dds__LowState_()
            state.tick, state.imu_state.temperature = rng.randint(0, 2**32 - 1), -4
            state.imu_state.rpy = [rng.uniform(-1, 1) for _ in range(3)]
            for m in state.motor_state:
                m.q, m.temperature, m.motorstate = rng.uniform(-3, 3), [rng.randint(-40, 90), 3], rng.randint(0, 9)
            state.wireless_remote = [rng.randint(0, 255) for _ in range(40)]
            self.assertEqual(lowstate_crc(state), sdk.Crc(state))


class ProfileTests(unittest.TestCase):
    def test_loopback_is_isolated_on_any_domain(self):
        self.assertEqual(sim_profile().domain_id, 1)
        self.assertEqual(sim_profile("127.0.0.1", 0).domain_id, 0)  # unitree_rl_lab / LeRobot sim2sim

    def test_sim_refuses_robot_subnet_and_domain_zero_on_network(self):
        with self.assertRaisesRegex(ValueError, "robot subnet"): sim_profile("192.168.123.200", 1)
        with self.assertRaisesRegex(ValueError, "domain 0"): sim_profile("10.0.0.5", 0)

    def test_sim_network_address_must_be_local_and_up(self):
        with patch("g1_control.transport.interfaces", return_value=UP):
            self.assertEqual(sim_profile("10.0.0.5", 1).address, "10.0.0.5")
            with self.assertRaisesRegex(ValueError, "not assigned"): sim_profile("10.0.0.6", 1)

    def test_invalid_domain_and_address(self):
        for domain in (-1, 233, "1", 1.0):
            with self.assertRaises(ValueError): sim_profile("127.0.0.1", domain)
        with self.assertRaises(ValueError): sim_profile("not-an-ip")

    def test_robot_profile_rejects_robot_addresses(self):
        with self.assertRaises(ValueError): robot_profile("192.168.123.164")


class LowLevelLogicTests(unittest.TestCase):
    def test_command_validation(self):
        good = make_command([0.] * NUM_MOTORS, kp=[10.] * NUM_MOTORS, kd=[1.] * NUM_MOTORS)
        self.assertEqual(len(good.q), NUM_MOTORS)
        bad = [dict(q=[0.] * 28), dict(q=[math.nan] + [0.] * 28), dict(kp=[MAX_KP + 1] * NUM_MOTORS),
               dict(kd=[-1.] * NUM_MOTORS), dict(tau=[100.] * NUM_MOTORS), dict(mode_pr=2)]
        for override in bad:
            args = dict(q=[0.] * NUM_MOTORS, kp=[10.] * NUM_MOTORS, kd=[1.] * NUM_MOTORS, **{})
            args.update(override)
            with self.assertRaises(ValueError, msg=override): make_command(**args)

    def test_gate_silent_before_first_command_then_damps_when_stale(self):
        clock = Clock(); gate = CommandGate(0.1, clock)
        self.assertEqual(gate.output(), (None, False))
        command = make_command([0.2] * NUM_MOTORS, kp=[30.] * NUM_MOTORS, kd=[1.] * NUM_MOTORS)
        gate.set(command)
        self.assertEqual(gate.output(), (command, False))
        clock.value += 0.11
        damped, stale = gate.output()
        self.assertTrue(stale)
        self.assertEqual(damped, JointCommand.damping())
        self.assertTrue(all(k == 0 for k in damped.kp) and all(d == DAMPING_KD for d in damped.kd))

    def test_routine_targets_are_valid_commands(self):
        start = [0.3] * NUM_MOTORS
        q0, _ = targets(0.0, start)
        self.assertEqual(q0, start)
        q3, _ = targets(3.0, start)
        self.assertTrue(all(abs(v) < 0.6 for v in q3))
        for t in (0.0, 1.5, 3.2, 4.4, 6.5, 9.0):
            q, mode = targets(t, start)
            make_command(q, kp=KP, kd=KD, mode_pr=mode)


class ImuAndShimTests(unittest.TestCase):
    def test_rpy_from_quaternion_when_simulator_leaves_rpy_empty(self):
        from types import SimpleNamespace
        from g1_control.connectors.lowlevel import imu_rpy
        half = math.radians(10) / 2
        pitched = SimpleNamespace(rpy=[0., 0., 0.], quaternion=[math.cos(half), 0., math.sin(half), 0.])
        roll, pitch, yaw = imu_rpy(pitched)
        self.assertAlmostEqual(pitch, math.radians(10), places=6)
        self.assertAlmostEqual(roll, 0., places=6); self.assertAlmostEqual(yaw, 0., places=6)
        robot = SimpleNamespace(rpy=[0.1, 0.2, 0.3], quaternion=[1., 0., 0., 0.])
        self.assertEqual(imu_rpy(robot), (0.1, 0.2, 0.3))

    def test_recurrent_thread_stand_in_runs_and_stops(self):
        import time
        from g1_control.sim.windows_compat import RecurrentThread
        calls = []
        thread = RecurrentThread(interval=0.01, target=lambda: calls.append(1))
        thread.Start(); time.sleep(0.2); thread.Wait(1)
        count = len(calls); time.sleep(0.05)
        self.assertGreater(count, 5)
        self.assertEqual(len(calls), count)


class IsaacLabTests(unittest.TestCase):
    def test_encoding_matches_simulator_format(self):
        self.assertEqual(isaaclab.encode(0.2, -0.1, 0.3), "[0.2, -0.1, 0.3, 0.8]")
        self.assertEqual(isaaclab.encode(0, 0, 0, 0.5), "[0.0, 0.0, 0.0, 0.5]")
        for args in ((math.nan, 0, 0), (0, 0, 0, 0.9), (0, 0, 0, 0.2)):
            with self.assertRaises(ValueError): isaaclab.encode(*args)


class FakeSimulator:
    """Controller-side stand-in for SimulatorSDK (no DDS)."""
    methods = SIMULATOR_METHODS

    def __init__(self, profile):
        self.profile, self.calls, self.telemetry, self.telemetry_at = profile, [], {}, 0
        self.ping_result = 0

    def call(self, method, args):
        self.calls.append((method, args))
        return self.ping_result if method == "Ping" else 0

    def close(self):
        pass


class SimulatorModeTests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.c = Controller(clock=self.clock)
        with patch("g1_control.controller.SimulatorSDK", side_effect=lambda p: FakeSimulator(p)):
            self.c.connect("sim", "127.0.0.1")
        self.sdk = self.c.sdk

    def test_sim_allowed_without_robot_flag_and_reports_profile(self):
        snapshot = self.c.snapshot()
        self.assertTrue(snapshot["connected"])
        self.assertEqual(snapshot["profile"], "sim · DDS domain 1 · loopback")
        self.assertEqual(snapshot["capabilities"], ["Ping", "SetVelocity"])
        self.assertIsNone(snapshot["fsm"])

    def test_sim_arms_without_physical_checks_and_drives(self):
        token = self.c.arm("browser-one", None)["generation"]
        self.c.drive("browser-one", token, 1, [0.1, 0, 0])
        self.assertEqual(self.sdk.calls[-1][0], "SetVelocity")

    def test_robot_only_actions_are_rejected(self):
        token = self.c.arm("browser-one", None)["generation"]
        before = len(self.sdk.calls)
        with self.assertRaisesRegex(ControlError, "needs a motion service"):
            self.c.action("browser-one", token, "wave", True)
        self.assertEqual(len(self.sdk.calls), before)

    def test_lost_lowstate_disconnects(self):
        self.c.arm("browser-one", None)
        self.sdk.ping_result = 3104
        self.clock.value += 1.01
        self.c.tick()
        self.assertFalse(self.c.connected)
        self.assertFalse(self.c.armed)
        self.assertIn("request timeout", self.c.events[1]["message"] + self.c.events[0]["message"])

    def test_sim_refuses_robot_subnet(self):
        c = Controller()
        with self.assertRaisesRegex(ValueError, "robot subnet"):
            c.connect("sim", "192.168.123.222")


if __name__ == "__main__":
    unittest.main()
