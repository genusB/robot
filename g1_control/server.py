r"""Run from the workspace: .venv\Scripts\python.exe -m g1_control.server"""
import argparse
import hmac
import json
import math
import secrets
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from .catalog import FSM_NAMES, MOTION_MODES, UNAVAILABLE, catalog
from .connectors.profiles import SIM_DOMAIN
from .controller import ControlError, Controller
from .hand.controller import HandController, HandError, fetch_tracker
from .teleop import Teleop, TeleopError
from .tracking.gestures import COUNTDOWN_SECONDS
from .transport import interfaces

ROOT = Path(__file__).resolve().parent
SIM_VIEW_PORT = 8766
HAND_VIEW_PORT = 8767
TRACKER_PORT = 8769
STATIC = ("/", "/index.html", "/app.js", "/hand.js", "/full.js", "/styles.css")
SIDES = ("right", "left")
RELEASE_WAIT = 1.2
# Talk to the local simulator directly, never through an HTTP proxy from the environment.
LOCAL = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _finite(value):
    """Relayed simulator/tracker JSON with NaN or infinity replaced by null (this server's JSON is strict)."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _finite(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_finite(v) for v in value]
    return value


def make_handler(controller, token, port, sim_view_port=SIM_VIEW_PORT, hand=None, hand_view_port=HAND_VIEW_PORT, left_hand=None,
                 teleop=None, tracker_port=TRACKER_PORT):
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
    sim_url = f"http://127.0.0.1:{sim_view_port}"
    hand_url = f"http://127.0.0.1:{hand_view_port}"
    hand = hand or HandController(allow_robot=controller.allow_robot)
    # One controller per physical hand. "right" is also the Dexterous hand page's hand; the Robot + hands
    # page drives both (the simulated G1 serves them on 127.0.0.1:6000 and :6001).
    hands = {"right": hand, "left": left_hand or HandController(allow_robot=controller.allow_robot)}

    teleop = teleop or Teleop(controller, hands, fetch_tracker)

    def pick(side):
        if side is None:
            return hand
        if side not in hands:
            raise ValueError("Hand side must be right or left.")
        return hands[side]
    views = {"g1": (sim_url, {"camera", "band", "robot", "objects", "view"}, "python -m g1_control.sim.mujoco_g1"),
             "hand": (hand_url, {"camera", "object", "robot"}, "python -m g1_control.sim.inspire_hand"),
             "tracker": (f"http://127.0.0.1:{tracker_port}", {"camera", "hand", "calibrate", "side", "mirror", "assist"},
                         ".venv-tracker\\Scripts\\python.exe -m g1_control.tracking.wilor_service")}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def send(self, data, status=200, kind="application/json; charset=utf-8"):
            body = json.dumps(data, allow_nan=False).encode() if isinstance(data, (dict, list)) else data
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'")
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
                pass  # Browsers can cancel a poll on navigation or focus loss.

        def valid_host(self):
            if self.headers.get("Host") not in hosts:
                self.send({"error": "Invalid host"}, 403)
                return False
            return True

        def sim_status(self, which="g1"):
            url = views[which][0]
            try:
                with LOCAL.open(url + "/status", timeout=1) as response:
                    return _finite(json.load(response))
            except (OSError, ValueError):
                return {"running": False}

        def sim_control(self, data, which="g1"):
            url, keys, command = views[which]
            if not set(data) <= keys:
                raise ValueError(f"Simulator control accepts {', '.join(sorted(keys))} only.")
            scalars = {"object": (str,), "camera": (dict, int), "hand": (str,), "calibrate": (str,), "side": (str,), "mirror": (bool,), "assist": (bool,)}
            if not all(isinstance(v, scalars.get(k, (dict,)) if which == "tracker" or k == "object" else dict)
                       for k, v in data.items()):
                raise ValueError("Malformed simulator control request.")
            request = urllib.request.Request(url + "/control", data=json.dumps(data).encode(),
                                             headers={"Content-Type": "application/json", "X-G1-Sim": "1"})
            try:
                with LOCAL.open(request, timeout=2) as response:
                    return _finite(json.load(response))
            except urllib.error.HTTPError as exc:
                raise ValueError(json.load(exc).get("error", "Simulator rejected the request")) from None
            except OSError:
                raise ControlError(f"The simulator view is not running. Start it with: {command}") from None

        def sim_stream(self, which="g1"):
            """Relay a simulator's MJPEG stream under this origin."""
            try:
                upstream = LOCAL.open(views[which][0] + "/stream.mjpg", timeout=5)
            except OSError:
                self.send({"error": "Simulator view is not running"}, 503)
                return
            with upstream:
                self.send_response(200)
                self.send_header("Content-Type", upstream.headers.get("Content-Type", "multipart/x-mixed-replace"))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.end_headers()
                try:
                    while chunk := upstream.read1(65536):
                        self.wfile.write(chunk)
                except OSError:
                    pass  # Browser closed the view, or the simulator stopped.

        def do_GET(self):
            if not self.valid_host():
                return
            path = urlsplit(self.path).path
            if path == "/api/status":
                self.send(controller.snapshot())
            elif path == "/api/config":
                self.send({"token": token, "actions": catalog(), "unavailable": UNAVAILABLE,
                           "fsm_names": FSM_NAMES, "motion_modes": sorted(MOTION_MODES)})
            elif path == "/api/sim/status":
                self.send(self.sim_status())
            elif path == "/sim/stream.mjpg":
                self.sim_stream()
            elif path == "/api/teleop/status":
                self.send(teleop.status())
            elif path == "/api/hand/status":
                side = parse_qs(urlsplit(self.path).query).get("side", [None])[0]
                try:
                    self.send(dict(pick(side).snapshot(), side=side or "right"))
                except ValueError as exc:
                    self.send({"error": str(exc)}, 400)
            elif path == "/api/hand/config":
                self.send(dict(hand.config(), movements=hand.movements()))
            elif path == "/api/hand/sim/status":
                self.send(self.sim_status("hand"))
            elif path == "/hand/sim/stream.mjpg":
                self.sim_stream("hand")
            elif path == "/api/hand/tracker/status":
                self.send(self.sim_status("tracker"))
            elif path == "/hand/tracker/stream.mjpg":
                self.sim_stream("tracker")
            elif path == "/api/network":
                try:
                    self.send({"interfaces": interfaces()})
                except Exception as exc:
                    self.send({"error": str(exc)}, 503)
            elif path in STATIC:
                name = "index.html" if path == "/" else path[1:]
                kinds = {"html": "text/html", "js": "text/javascript", "css": "text/css"}
                self.send((ROOT / "static" / name).read_bytes(), kind=kinds[name.rsplit(".", 1)[1]] + "; charset=utf-8")
            else:
                self.send({"error": "Not found"}, 404)

        def do_POST(self):
            if not self.valid_host():
                return
            origin = self.headers.get("Origin")
            if origin and origin != "http://" + self.headers.get("Host", ""):
                self.send({"error": "Cross-origin request rejected"}, 403)
                return
            if not hmac.compare_digest(self.headers.get("X-Control-Token", ""), token):
                self.send({"error": "Invalid control token"}, 403)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 65536:
                    raise ValueError("Invalid request size")
                if self.headers.get("Content-Type", "").split(";")[0] != "application/json":
                    raise ValueError("Expected JSON")
                data = json.loads(self.rfile.read(length))
                if not isinstance(data, dict):
                    raise ValueError("Expected an object")
                path = urlsplit(self.path).path
                if path == "/api/connect":
                    result = controller.connect(data.get("mode"), data.get("address", ""))
                elif path == "/api/disconnect":
                    controller.disconnect()
                    result = {"disconnected": True}
                elif path == "/api/arm":
                    result = controller.arm(data.get("owner"), data.get("checks"))
                elif path == "/api/drive":
                    result = controller.drive(data.get("owner"), data.get("generation"), data.get("sequence"), data.get("velocity"))
                elif path == "/api/action":
                    result = controller.action(data.get("owner"), data.get("generation"), data.get("action"), data.get("confirmed", False))
                elif path == "/api/stop":
                    result = controller.stop()
                elif path == "/api/sim/control":
                    result = self.sim_control(data)
                elif path.startswith("/api/hand/"):
                    result = self.hand_post(path[len("/api/hand/"):], data)
                elif path == "/api/teleop/start":
                    result = teleop.start(data.get("owner"), data.get("generation"), data.get("arms") is True,
                                          data.get("hands") or {}, data.get("mirror") is True,
                                          countdown=data.get("countdown", COUNTDOWN_SECONDS), end_gesture=data.get("end_gesture", True) is True,
                                          legs=data.get("legs") is True, torso=data.get("torso") is True,
                                          wrists=data.get("wrists") is True)
                elif path == "/api/teleop/beat":
                    result = teleop.beat(data.get("owner"), data.get("generation"))
                elif path == "/api/teleop/settings":
                    result = teleop.configure(data)
                elif path == "/api/teleop/stop":
                    result = teleop.stop(data.get("reason") if isinstance(data.get("reason"), str) else "Released")
                else:
                    self.send({"error": "Not found"}, 404)
                    return
                self.send(result)
            except (ControlError, HandError, TeleopError, ValueError, TypeError) as exc:
                self.send({"error": str(exc)}, 409)
            except Exception as exc:
                self.send({"error": str(exc)}, 503)

        def hand_post(self, action, data):
            hand = pick(data.get("side"))
            who = (data.get("owner"), data.get("generation"))
            if action == "connect":
                return hand.connect(data.get("target"), data.get("address"), data.get("port", 6000))
            if action == "disconnect":
                hand.disconnect()
                return {"ok": True}
            if action == "enable":
                return hand.enable(data.get("owner"))
            if action == "disable":
                return hand.disable(data.get("owner"))
            if action == "heartbeat":
                return hand.heartbeat(*who)
            if action == "command":
                return hand.command(*who, data.get("angles"), data.get("speed"), data.get("force"))
            if action == "stop":
                return hand.hold()
            if action == "clear_errors":
                return hand.clear_errors(*who)
            if action == "play":
                return hand.play(*who, data.get("id"), data.get("steps"), data.get("loop", False), data.get("label"))
            if action == "save":
                return hand.save_movement(data.get("label"), data.get("steps"), data.get("note", ""))
            if action == "delete":
                return hand.delete_movement(data.get("id"))
            if action == "sim":
                return self.sim_control(data.get("control", {}), "hand")
            if action == "tracker":
                return self.sim_control(data.get("control", {}), "tracker")
            if action == "stream/start":
                return hand.start_stream(*who, data.get("live_ok", False), countdown=data.get("countdown", 0.0),
                                         end_gesture=data.get("end_gesture") is True)
            if action == "stream/beat":
                return hand.stream_beat(*who)
            if action == "stream/stop":
                reason = data.get("reason")
                return hand.stop_stream(reason=f"Camera control ended: {reason}" if isinstance(reason, str) and len(reason) < 80
                                        else "Camera streaming stopped; the hand holds its last target")
            raise ValueError("Unknown hand request.")

    return Handler


def main():
    parser = argparse.ArgumentParser(description="Local G1 EDU console; simulator by default, robot connections only with --enable-robot")
    parser.add_argument("--enable-robot", action="store_true", help="Allow explicit live connections from the UI")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true", help="Open the local panel in your browser")
    parser.add_argument("--sim-domain", type=int, default=SIM_DOMAIN,
                        help="DDS domain of the simulator (unitree_mujoco / unitree_sim_isaaclab default 1)")
    parser.add_argument("--sim-view-port", type=int, default=SIM_VIEW_PORT,
                        help="Port of the simulator's live view on 127.0.0.1 (g1_control.sim.mujoco_g1 --view-port)")
    parser.add_argument("--hand-view-port", type=int, default=HAND_VIEW_PORT,
                        help="Port of the hand simulator's live view (g1_control.sim.inspire_hand --view-port)")
    parser.add_argument("--tracker-port", type=int, default=TRACKER_PORT,
                        help="Port of the camera tracker on 127.0.0.1 (tests run a fake one on another port)")
    args = parser.parse_args()
    controller = Controller(allow_robot=args.enable_robot, sim_domain=args.sim_domain)
    tracker_url = f"http://127.0.0.1:{args.tracker_port}"
    tracker = lambda: fetch_tracker(tracker_url)  # noqa: E731
    hand = HandController(allow_robot=args.enable_robot, tracker=tracker)
    left = HandController(allow_robot=args.enable_robot, tracker=tracker)
    teleop = Teleop(controller, {"right": hand, "left": left}, tracker)
    server = ThreadingHTTPServer(("127.0.0.1", args.port),
                                 make_handler(controller, secrets.token_hex(32), args.port, args.sim_view_port,
                                              hand, args.hand_view_port, left, teleop, args.tracker_port))
    server.daemon_threads = True
    server.timeout = 0.25
    stopping = threading.Event()

    def watchdog():
        while not stopping.wait(0.05):
            controller.tick()

    threading.Thread(target=watchdog, daemon=True).start()
    url = f"http://127.0.0.1:{args.port}"
    print(f"G1 EDU console: {url}\nLive robot connections: {'enabled (disarmed)' if args.enable_robot else 'disabled'}"
          f"\nSimulator connections: DDS domain {args.sim_domain}", flush=True)
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        pass
    finally:
        stopping.set()
        teleop.stop("Console closing")
        time.sleep(RELEASE_WAIT)   # let the arm stream ramp its weight back to 0 while still connected
        controller.disconnect()
        for each in (hand, left):
            each.hold("Console closing: holding the hand's position")
            each.disconnect()
        server.server_close()


if __name__ == "__main__":
    main()
