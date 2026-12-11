"""Real Cyclone DDS traffic between processes on loopback; no robot or network adapter involved.

A fake simulator peer (fake_sim_peer.py) publishes rt/lowstate on domain 1 and records what it
receives. Takes ~15 s. Set G1_SKIP_DDS=1 to skip.
"""
import multiprocessing as mp
import os
import time
import unittest

from g1_control.connectors.profiles import sim_profile
from g1_control.tests.fake_sim_peer import MODE_MACHINE, run_peer
from g1_control.transport import SimulatorSDK

CTX = mp.get_context("spawn")
# Off domain 1 so a simulator you have running does not interfere.
TEST_DOMAIN, EMPTY_DOMAIN = 11, 12


def lowlevel_client(pipe, profile):
    from g1_control.connectors.lowlevel import LowLevelConnector, NUM_MOTORS
    from g1_control.connectors.profiles import DdsProfile
    connector = LowLevelConnector(DdsProfile(**profile), rate_hz=200, command_timeout=0.1).start()
    try:
        state = connector.wait_for_state(5)
        deadline = time.monotonic() + 3
        while connector.subscribers == 0 and time.monotonic() < deadline:
            time.sleep(0.05)
        end = time.monotonic() + 1.2
        while time.monotonic() < end:  # Refresh a command for 1.2 s ...
            connector.command([0.1] * NUM_MOTORS, kp=[20.] * NUM_MOTORS, kd=[1.] * NUM_MOTORS)
            time.sleep(0.02)
        time.sleep(0.5)  # ... then stop refreshing: the gate must switch to damping.
        pipe.send({"mode_machine": state.mode_machine, "crc_ok": state.crc_ok, "q3": state.q[3],
                   "stats": dict(connector.stats), "readers": connector.subscribers})
    finally:
        connector.close(damp_seconds=0.2)
        pipe.close()


@unittest.skipIf(os.environ.get("G1_SKIP_DDS") == "1", "G1_SKIP_DDS=1")
class DdsIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.pipe, child = CTX.Pipe()
        self.peer = CTX.Process(target=run_peer, args=(child, sim_profile("127.0.0.1", TEST_DOMAIN).as_dict()), daemon=True)
        self.peer.start()
        child.close()
        self.assertTrue(self.pipe.poll(15), "fake simulator did not start")
        self.assertEqual(self.pipe.recv(), "ready")

    def tearDown(self):
        try:
            self.pipe.send("stop")
        except (BrokenPipeError, OSError):
            pass
        self.peer.join(5)
        if self.peer.is_alive():
            self.peer.terminate()
        self.pipe.close()

    def summary(self):
        self.pipe.send("summary")
        self.assertTrue(self.pipe.poll(5))
        return self.pipe.recv()

    def test_simulator_backend_reads_state_and_publishes_velocity(self):
        sdk = SimulatorSDK(sim_profile("127.0.0.1", TEST_DOMAIN))
        try:
            self.assertEqual(sdk.call("Ping", ()), 0)
            self.assertGreater(sdk.telemetry["tick"], 0)
            deadline = time.monotonic() + 5
            while sdk.telemetry.get("command_readers", 0) == 0 and time.monotonic() < deadline:
                sdk.call("Ping", ())
                time.sleep(0.1)
            self.assertEqual(sdk.call("SetVelocity", (0.2, 0.0, 0.1, 0.35)), 0)
            time.sleep(1.0)
        finally:
            sdk.close()
        commands = self.summary()["run_commands"]
        self.assertIn("[0.2, 0.0, 0.1, 0.8]", commands)
        self.assertEqual(commands[-1], "[0.0, 0.0, 0.0, 0.8]", "velocity must return to zero after the duration")

    def test_simulator_on_other_domain_is_not_found(self):
        with self.assertRaisesRegex(RuntimeError, "No rt/lowstate"):
            SimulatorSDK(sim_profile("127.0.0.1", EMPTY_DOMAIN))

    def test_lowlevel_connector_round_trip_and_damping_fallback(self):
        pipe, child = CTX.Pipe()
        client = CTX.Process(target=lowlevel_client, args=(child, sim_profile("127.0.0.1", TEST_DOMAIN).as_dict()), daemon=True)
        client.start()
        child.close()
        self.assertTrue(pipe.poll(20), "low-level client did not finish")
        result = pipe.recv()
        client.join(5)
        peer = self.summary()
        self.assertEqual(result["mode_machine"], MODE_MACHINE)
        self.assertTrue(result["crc_ok"])
        self.assertAlmostEqual(result["q3"], 0.03, places=5)
        self.assertGreater(result["stats"]["publish_hz"], 120, result["stats"])
        self.assertGreater(peer["lowcmd_count"], 100)
        self.assertEqual(peer["lowcmd_bad_crc"], 0)
        self.assertEqual(peer["mode_machines"], [MODE_MACHINE])
        self.assertEqual(peer["first_kp"], [20.0] * 29)
        self.assertEqual(peer["last_kp"], [0.0] * 29, "stale command must end in damping")
        self.assertEqual(peer["last_kd"], [2.0] * 29)


if __name__ == "__main__":
    unittest.main()
