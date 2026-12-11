"""End-to-end against Unitree's real unitree_mujoco G1 model, ~45 s.

Needs `pip install mujoco` and a unitree_mujoco checkout next to g1_control. Skipped otherwise,
or with G1_SKIP_DDS=1. Uses DDS domain 13 and view port 8796 so a simulator you have running on
the defaults (domain 1, port 8766) does not interfere.
"""
import importlib.util
import json
import math
import os
import subprocess
import sys
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

from g1_control.connectors import sim_profile
from g1_control.lowlevel_routine import KD, KP
from g1_control.sim.mujoco_g1 import PROJECT

REPO = PROJECT / "unitree_mujoco"
AVAILABLE = importlib.util.find_spec("mujoco") is not None and (REPO / "unitree_robots" / "g1" / "scene_29dof.xml").is_file()
DOMAIN, VIEW_PORT = 13, 8796
LOCAL = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def start_simulator(seconds, *extra):
    return subprocess.Popen([sys.executable, "-m", "g1_control.sim.mujoco_g1", "--domain", str(DOMAIN),
                             "--seconds", str(seconds), *extra],
                            cwd=PROJECT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def client(pipe, profile):
    from g1_control.connectors.lowlevel import G1Joint, LowLevelConnector, NUM_MOTORS
    from g1_control.connectors.profiles import DdsProfile
    connector = LowLevelConnector(DdsProfile(**profile), rate_hz=500).start()
    try:
        connector.wait_for_state(20)
        target = [0.0] * NUM_MOTORS
        target[G1Joint.LeftKnee] = 0.8
        end = time.monotonic() + 3.0
        while time.monotonic() < end:
            connector.command(target, kp=KP, kd=KD)
            time.sleep(0.01)
        held = connector.state().q
        time.sleep(1.5)  # Stop refreshing: damping takes over and the leg swings back down.
        pipe.send({"knee_held": held[G1Joint.LeftKnee], "legs_err": max(abs(held[i] - target[i]) for i in range(12)),
                   "knee_after": connector.state().q[G1Joint.LeftKnee], "hz": connector.stats["publish_hz"]})
    finally:
        connector.close(damp_seconds=0.1)
        pipe.close()


@unittest.skipUnless(AVAILABLE, "mujoco or unitree_mujoco checkout not installed")
@unittest.skipIf(os.environ.get("G1_SKIP_DDS") == "1", "G1_SKIP_DDS=1")
class MujocoSimTests(unittest.TestCase):
    def test_lowlevel_commands_move_the_simulated_g1(self):
        import multiprocessing as mp
        sim = start_simulator(14, "--no-view")
        ctx = mp.get_context("spawn")
        pipe, child = ctx.Pipe()
        process = ctx.Process(target=client, args=(child, sim_profile("127.0.0.1", DOMAIN).as_dict()), daemon=True)
        process.start()
        child.close()
        try:
            self.assertTrue(pipe.poll(30), "client did not finish")
            result = pipe.recv()
        finally:
            process.join(5)
            out, _ = sim.communicate(timeout=30)
        self.assertIn("G1 MuJoCo simulator on sim", out)
        self.assertAlmostEqual(result["knee_held"], 0.8, delta=0.05, msg=result)
        self.assertLess(result["legs_err"], 0.05, result)
        self.assertLess(result["knee_after"], 0.4, f"damping should release the knee: {result}")
        self.assertGreater(result["hz"], 300, result)
        self.assertFalse(math.isnan(result["knee_after"]))

    def test_console_drives_simulated_service_and_relays_the_view(self):
        from g1_control.controller import Controller
        from g1_control.server import make_handler
        sim = start_simulator(70, "--view-port", str(VIEW_PORT))
        controller = Controller(sim_domain=DOMAIN)
        server = None
        stop_heartbeat = threading.Event()
        try:
            for _ in range(40):  # Wait for the simulator's view server.
                try:
                    LOCAL.open(f"http://127.0.0.1:{VIEW_PORT}/status", timeout=1).close()
                    break
                except OSError:
                    time.sleep(0.25)

            def view(body=None):
                if body is None:
                    return json.load(LOCAL.open(f"http://127.0.0.1:{VIEW_PORT}/status", timeout=2))
                request = urllib.request.Request(f"http://127.0.0.1:{VIEW_PORT}/control", data=json.dumps(body).encode(),
                                                 headers={"Content-Type": "application/json", "X-G1-Sim": "1"})
                return json.load(LOCAL.open(request, timeout=2))

            snapshot = controller.connect("sim", "127.0.0.1")
            self.assertEqual(snapshot["sim_backend"], "service")
            self.assertEqual(snapshot["fsm_name"], "Zero Torque Mode")
            self.assertIn("SetFsmId", snapshot["capabilities"])
            self.assertEqual(len(snapshot["arm_ids"]), 16)
            token = controller.arm("test-browser", None)["generation"]
            velocity = [0.0, 0.0, 0.0]
            sequence = iter(range(1, 10 ** 6))

            def heartbeat():  # The browser renews its lease every 110 ms.
                while not stop_heartbeat.wait(0.1):
                    controller.drive("test-browser", token, next(sequence), list(velocity))
            threading.Thread(target=heartbeat, daemon=True).start()

            with self.assertRaisesRegex(Exception, "entered from Lock Stand"):
                controller.action("test-browser", token, "start", True)
            # Start-up as in the G1 manual, with the support band as the gantry.
            self.assertEqual(controller.action("test-browser", token, "damp", True)["fsm"], 1)
            self.assertEqual(controller.action("test-browser", token, "lock_stand", True)["fsm"], 4)
            time.sleep(4.5)
            view({"band": {"floor": True}})
            time.sleep(1.5)
            self.assertGreater(view()["service"]["feet_load"], 0.3)
            self.assertEqual(controller.action("test-browser", token, "start", True)["fsm"], 500)
            view({"band": {"enable": False}})
            time.sleep(2.0)
            controller.action("test-browser", token, "arm_15")        # Hands up through G1ArmActionClient
            time.sleep(2.5)
            self.assertEqual(view()["service"]["gesture"], "Hands up")
            controller.action("test-browser", token, "arm_99")        # Release arm
            velocity[0] = 0.2
            time.sleep(3.0)
            velocity[0] = 0.0
            moved = view()
            self.assertEqual(moved["service"]["balance"], "step")
            self.assertGreater(moved["pelvis_z"], 0.65, "the robot fell")
            self.assertTrue(controller.armed)
            stop_heartbeat.set()

            server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(controller, "tok", 0, VIEW_PORT))
            port = server.server_port
            server.RequestHandlerClass = make_handler(controller, "tok", port, VIEW_PORT)
            threading.Thread(target=server.serve_forever, daemon=True).start()
            base = f"http://127.0.0.1:{port}"
            self.assertTrue(json.load(LOCAL.open(base + "/api/sim/status", timeout=3))["running"])
            with LOCAL.open(base + "/sim/stream.mjpg", timeout=5) as stream:
                chunk = b""
                while b"\xff\xd9" not in chunk and len(chunk) < 400000:
                    chunk += stream.read1(65536)
            self.assertIn(b"--g1frame", chunk)
            self.assertIn(b"\xff\xd8", chunk)  # JPEG start-of-image

            def post(body):
                request = urllib.request.Request(base + "/api/sim/control", data=json.dumps(body).encode(),
                                                 headers={"Content-Type": "application/json", "X-Control-Token": "tok"})
                return json.load(LOCAL.open(request, timeout=3))
            self.assertEqual(post({"camera": {"azimuth": 30}})["camera"]["azimuth"], 180.0)
            self.assertEqual(post({"band": {"enable": True}})["band"]["enabled"], True)
            self.assertTrue(post({"robot": {"reset": True}})["service"]["fsm"] == 0)
            with self.assertRaises(urllib.error.HTTPError) as error:
                post({"evil": {}})
            self.assertEqual(error.exception.code, 409)
            direct = urllib.request.Request(f"http://127.0.0.1:{VIEW_PORT}/control", data=b'{"band":{"enable":true}}',
                                            headers={"Content-Type": "application/json"})
            with self.assertRaises(urllib.error.HTTPError) as error:  # No X-G1-Sim header: refused.
                LOCAL.open(direct, timeout=3)
            self.assertEqual(error.exception.code, 403)
        finally:
            stop_heartbeat.set()
            controller.disconnect()
            if server:
                server.shutdown()
                server.server_close()
            sim.kill()
            sim.communicate(timeout=10)


if __name__ == "__main__":
    unittest.main()
