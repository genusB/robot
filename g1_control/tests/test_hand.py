"""Inspire RH56DFTP hand: protocol, Modbus client, controller, presets and the MuJoCo simulator."""
import importlib.util
import socketserver
import struct
import tempfile
import threading
import time
import unittest
from pathlib import Path

from g1_control.hand import protocol as H
from g1_control.hand.controller import TACTILE_BATCHES, HandController, HandError
from g1_control.hand.modbus import ModbusError, ModbusTCP
from g1_control.hand.presets import BUILTIN, KEEP, check_movement

ASSETS = Path(__file__).resolve().parents[2] / "xr_teleoperate" / "assets" / "inspire_hand"
SIM = importlib.util.find_spec("mujoco") is not None and (ASSETS / "inspire_hand_right.urdf").is_file()


class FakeHand:
    """Register image of a hand that reaches any target at once: enough for the controller logic."""

    def __init__(self):
        self.values = {name: [1000] * 6 if name.startswith(("ANGLE", "SPEED", "FORCE_SET", "DEFAULT")) else [0] * 6
                       for name in H.GROUPS}
        self.values["STATUS"] = [2] * 6
        self.writes, self.rejected, self.event = [], 0, ""

    def register_image(self, start, count):
        image = {}
        for name, group in H.GROUPS.items():
            words = H.pack_bytes(self.values[name]) if group.byte_values else H.to_unsigned(self.values[name])
            for i, word in enumerate(words):
                image[group.address + 2 * i] = word
        return [image.get(start + 2 * i, 0) for i in range(count)]

    def write(self, start, words):
        group = next((g for g in H.GROUPS.values() if g.address == start), None)
        if start == H.CLEAR_ERROR and words == [1]:
            self.writes.append(("CLEAR_ERROR", 1))
            return
        if group is None or not group.writable or len(words) != group.count:
            raise KeyError("bad address")
        values = group.check(H.to_signed(words))
        self.writes.append((group.name, values))
        self.values[group.name] = values
        if group.name == "ANGLE_SET":
            self.values["ANGLE_ACT"] = [a if v == KEEP else v for v, a in zip(values, self.values["ANGLE_ACT"])]


def serve(hand, exact_txid=False):
    from g1_control.sim.inspire_hand import modbus_reply

    class Handler(socketserver.BaseRequestHandler):
        def handle(self):
            buffer = b""
            while chunk := self.request.recv(4096):
                buffer += chunk
                while len(buffer) >= 7:
                    tid, proto, length, unit = struct.unpack(">HHHB", buffer[:7])
                    if len(buffer) < 6 + length:
                        break
                    pdu, buffer = buffer[7:6 + length], buffer[6 + length:]
                    reply = modbus_reply(hand, pdu)
                    echo = tid if exact_txid else (tid + 1) & 0xFFFF
                    self.request.sendall(struct.pack(">HHHB", echo, proto, len(reply) + 1, unit) + reply)

    server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


class ProtocolTests(unittest.TestCase):
    def test_ranges_follow_the_manual(self):
        angle, force, speed = H.GROUPS["ANGLE_SET"], H.GROUPS["FORCE_SET"], H.GROUPS["SPEED_SET"]
        self.assertEqual(angle.check([-1, 0, 500, 1000, 0, 1000]), [-1, 0, 500, 1000, 0, 1000])
        for bad in ([1001, 0, 0, 0, 0, 0], [-2, 0, 0, 0, 0, 0], [0.5, 0, 0, 0, 0, 0], [0] * 5, [True, 0, 0, 0, 0, 0]):
            with self.assertRaises(ValueError):
                angle.check(bad)
        self.assertEqual(force.check([3000] * 6), [3000] * 6)
        with self.assertRaisesRegex(ValueError, "0..3000"):
            force.check([3001] + [0] * 5)
        with self.assertRaises(ValueError):
            speed.check([-1] * 6)  # -1 means "no action" only for angles and positions
        self.assertEqual((angle.address, force.address, speed.address, H.ANGLE_ACT, H.FORCE_ACT), (1486, 1498, 1522, 1546, 1582))

    def test_value_conversions(self):
        self.assertEqual(H.unpack_bytes(H.pack_bytes([1, 2, 3, 4, 5, 6]), 6), [1, 2, 3, 4, 5, 6])
        self.assertEqual(H.to_signed(H.to_unsigned([-1, -4000, 4000])), [-1, -4000, 4000])
        self.assertEqual(H.errors_text(0b00110), ["over temperature", "overcurrent"])
        self.assertEqual(H.to_degrees(0, 1000), 176)
        self.assertEqual(H.to_degrees(5, 0), 90)

    def test_tactile_reads_fit_modbus_limits(self):
        covered = [pad for batch in TACTILE_BATCHES for pad in batch]
        self.assertEqual(len(covered), 17)
        self.assertEqual(sum(r * c for _, _, r, c in H.TACTILE), (5124 - 3000) // 2)  # manual: 3000..5123
        for batch in TACTILE_BATCHES:
            self.assertLessEqual(sum(r * c for _, _, r, c in batch), 125)


class PresetTests(unittest.TestCase):
    def test_builtins_are_valid_and_staged(self):
        self.assertGreaterEqual(len(BUILTIN), 15)
        for movement in BUILTIN:
            check_movement(movement["steps"])
            if movement["group"] in ("Poses", "Grasps") and movement["id"] != "open":
                self.assertEqual(movement["steps"][0]["angles"], [KEEP] * 4 + [1000, 1000], movement["id"])

    def test_bad_steps_are_refused(self):
        good = {"angles": [1000] * 6, "hold": 0, "timeout": 3}
        for bad in ([], [dict(good, angles=[2000] * 6)], [dict(good, hold=31)], [dict(good, timeout=0)],
                    [dict(good, force=[3500] * 6)], ["step"], [good] * 61):
            with self.assertRaises(ValueError):
                check_movement(bad)


class ModbusClientTests(unittest.TestCase):
    def setUp(self):
        self.hand = FakeHand()
        self.server = serve(self.hand)
        self.link = ModbusTCP("127.0.0.1", self.server.server_address[1])

    def tearDown(self):
        self.link.close()
        self.server.shutdown()
        self.server.server_close()

    def test_reads_and_writes_despite_the_transaction_id_quirk(self):
        for _ in range(5):  # replies carry tid + 1, like the RH56DFTP firmware
            self.assertEqual(self.link.read_holding(H.ANGLE_ACT, 6), [1000] * 6)
        self.link.write_registers(H.ANGLE_SET, H.to_unsigned([500, -1, 500, 500, 500, 500]))
        self.assertEqual(self.hand.writes[-1], ("ANGLE_SET", [500, -1, 500, 500, 500, 500]))
        self.assertEqual(self.link.read_holding(H.ANGLE_ACT, 6), [500, 1000, 500, 500, 500, 500])

    def test_exceptions_are_reported_and_link_survives(self):
        with self.assertRaisesRegex(ModbusError, "illegal data value"):
            self.link.write_registers(H.FORCE_SET, [5000] * 6)
        with self.assertRaisesRegex(ModbusError, "illegal data address"):
            self.link.write_registers(H.ANGLE_ACT, [0] * 6)
        self.assertEqual(len(self.link.read_holding(H.FORCE_ACT, 21)), 21)


class ControllerTests(unittest.TestCase):
    def setUp(self):
        self.hand = FakeHand()
        self.server = serve(self.hand)
        self.port = self.server.server_address[1]
        self.store = Path(tempfile.mkdtemp()) / "moves.json"
        self.clock = [100.0]
        self.c = HandController(store=self.store, clock=lambda: self.clock[0])
        self.c.connect("sim", "127.0.0.1", self.port)
        self.token = self.c.enable("browser-0001")["generation"]

    def tearDown(self):
        self.c.disconnect()
        self.server.shutdown()
        self.server.server_close()

    def test_live_hands_need_the_robot_flag_and_a_local_address(self):
        c = HandController(store=self.store)
        with self.assertRaisesRegex(HandError, "disabled"):
            c.connect("g1_right")
        c = HandController(store=self.store, allow_robot=True)
        with self.assertRaisesRegex(HandError, "local network"):
            c.connect("custom", "8.8.8.8")
        with self.assertRaisesRegex(HandError, "IPv4"):
            c.connect("custom", "hand.example")

    def test_commands_are_range_checked_before_sending(self):
        before = len(self.hand.writes)
        with self.assertRaises(ValueError):
            self.c.command("browser-0001", self.token, angles=[1000] * 5 + [1200])
        with self.assertRaises(ValueError):
            self.c.command("browser-0001", self.token, force=[4000] * 6, angles=[0] * 6)
        self.assertEqual(len(self.hand.writes), before)
        self.c.command("browser-0001", self.token, angles=[0] * 6, speed=[300] * 6, force=[500] * 6)
        self.assertEqual([w[0] for w in self.hand.writes[-3:]], ["SPEED_SET", "FORCE_SET", "ANGLE_SET"])

    def test_only_the_owner_commands_and_the_lease_expires(self):
        with self.assertRaisesRegex(HandError, "not enabled"):
            self.c.command("browser-0002", self.token, angles=[0] * 6)
        with self.assertRaisesRegex(HandError, "Another browser"):
            self.c.enable("browser-0002")
        self.clock[0] += 2.0
        with self.assertRaisesRegex(HandError, "expired"):
            self.c.command("browser-0001", self.token, angles=[0] * 6)
        self.assertIsNone(self.c.owner)

    def test_stop_holds_the_measured_position(self):
        self.hand.values["ANGLE_ACT"] = [10, 20, 30, 40, 50, 60]
        self.c.hold()
        self.assertEqual(self.hand.writes[-1], ("ANGLE_SET", [10, 20, 30, 40, 50, 60]))

    def test_save_play_and_delete_a_custom_movement(self):
        steps = [{"angles": [0, 0, 0, 0, -1, -1], "speed": [500] * 6, "force": [400] * 6, "hold": 0, "timeout": 1},
                 {"angles": [1000] * 6, "speed": None, "force": None, "hold": 0, "timeout": 1}]
        saved = self.c.save_movement("Test move", steps)
        self.assertIn(saved["id"], [m["id"] for m in self.c.movements()])
        with self.assertRaises(HandError):
            self.c.save_movement("Bad", [{"angles": [1001] * 6}])
        self.c.play("browser-0001", self.token, saved["id"])
        for _ in range(100):
            if self.c.player is None:
                break
            self.clock[0] += 0.01  # keep the lease alive while the real-time player runs
            time.sleep(0.02)
        self.assertIsNone(self.c.player)
        forces = [w[1] for w in self.hand.writes if w[0] == "FORCE_SET"]
        self.assertEqual(forces[-2:], [[400] * 6, [400] * 6])  # the second step keeps the first step's force
        self.c.delete_movement(saved["id"])
        self.assertNotIn(saved["id"], [m["id"] for m in self.c.movements()])


@unittest.skipUnless(SIM, "mujoco or the xr_teleoperate hand model is not installed")
class HandSimulatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import mujoco
        from g1_control.sim.inspire_hand import build_model
        cls.mujoco = mujoco
        cls.model, cls.drivers = build_model("right")

    def setUp(self):
        from g1_control.sim.inspire_hand import HandEmulator
        self.data = self.mujoco.MjData(self.model)
        self.em = HandEmulator(self.model, self.data, self.drivers)

    def run_for(self, seconds):
        from g1_control.sim.inspire_hand import DT
        for _ in range(int(seconds / DT)):
            self.em.step(DT)
            self.mujoco.mj_step(self.model, self.data)

    def test_speed_follows_the_manual(self):
        self.em.write(H.ANGLE_SET, [0] * 6)
        self.run_for(0.3)  # speed 1000: full stroke in 0.6 s, so about half way
        self.assertTrue(all(350 <= a <= 650 for a in self.em.actual()), self.em.actual())
        self.run_for(0.5)
        self.assertTrue(all(a <= 30 for a in self.em.actual()), self.em.actual())

    def test_force_limit_stops_fingers_on_an_object(self):
        self.em.set_prop("bar")
        self.em.write(H.SPEED_SET, [600] * 6)
        self.em.write(H.FORCE_SET, [400] * 6)
        self.em.write(H.ANGLE_SET, H.to_unsigned([0, 0, 0, 0, -1, -1]))
        self.run_for(2.0)
        back = self.em.readback()
        self.assertEqual(back["STATUS"][:4], [3, 3, 3, 3])
        self.assertTrue(all(300 <= a <= 500 for a in back["ANGLE_ACT"][:4]), back["ANGLE_ACT"])
        self.assertTrue(all(f > 50 for f in back["FORCE_ACT"][:4]))
        self.assertGreater(max(self.em.tactile["index_tip"]), 0)
        with self.assertRaises(ValueError):
            self.em.write(H.FORCE_SET, [3001] * 6)

    def test_builtin_movements_keep_the_thumb_clear_of_the_fingers(self):
        """Sweep every step along the hand's rate-limited path (all DOFs at one speed)."""
        from g1_control.sim.inspire_hand import joint_of
        m, d = self.model, self.data
        eqs = [(m.eq_obj1id[i], m.eq_obj2id[i], m.eq_data[i, 1]) for i in range(m.neq)]
        thumb = [g for g in range(m.ngeom) if "thumb" in m.body(m.geom_bodyid[g]).name]
        fingers = [g for g in range(m.ngeom) if any(f in m.body(m.geom_bodyid[g]).name for f in ("index", "middle", "ring", "pinky"))]

        def clearance(values):
            for dof, joint in enumerate(self.drivers):
                d.qpos[m.jnt_qposadr[m.joint(joint).id]] = joint_of(values[dof], dof)
            for child, parent, mult in eqs:
                d.qpos[m.jnt_qposadr[child]] = mult * d.qpos[m.jnt_qposadr[parent]]
            self.mujoco.mj_kinematics(m, d)
            return min(self.mujoco.mj_geomDistance(m, d, a, b, 0.02, None) for a in thumb for b in fingers)

        for movement in BUILTIN:
            pose = [1000.0] * 6
            for step in movement["steps"]:
                goal = [p if v == KEEP else v for p, v in zip(pose, step["angles"])]
                longest = max(abs(g - p) for g, p in zip(goal, pose))
                for k in range(1, 11):
                    reach = longest * k / 10
                    sample = [p + max(-reach, min(reach, g - p)) for p, g in zip(pose, goal)]
                    self.assertGreaterEqual(clearance(sample), -0.0002, f"{movement['id']} at {sample}")
                pose = goal

    def test_console_drives_the_simulator_over_modbus(self):
        from g1_control.sim.inspire_hand import DT, serve_modbus
        server = serve_modbus(self.em, "127.0.0.1", 0)
        port = server.server_address[1]
        stop = threading.Event()

        def physics():
            while not stop.is_set():
                for _ in range(5):
                    self.em.step(DT)
                    self.mujoco.mj_step(self.model, self.data)
                time.sleep(5 * DT)
        threading.Thread(target=physics, daemon=True).start()
        c = HandController(store=Path(tempfile.mkdtemp()) / "m.json")
        try:
            c.connect("sim", "127.0.0.1", port)
            token = c.enable("browser-0001")["generation"]
            c.play("browser-0001", token, "fist")
            deadline = time.monotonic() + 8
            while c.player and time.monotonic() < deadline:
                c.heartbeat("browser-0001", token)
                time.sleep(0.1)
            time.sleep(0.3)
            state = c.snapshot()["state"]
            self.assertEqual(state["angle_act"][:4], [0, 0, 0, 0])
            self.assertLess(state["angle_act"][5], 40)  # thumb across the palm
            self.assertEqual(state["status_text"][0], "at position")
        finally:
            stop.set()
            c.disconnect()
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
