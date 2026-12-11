"""Live view of a simulator for the browser console: MJPEG frames plus camera, band and other controls.

Used by the G1 launcher (support band, Reset robot) and the Inspire hand simulator (objects, reset).

Serves on 127.0.0.1 only. The console proxies it under its own origin (/sim/stream.mjpg,
/api/sim/status, /api/sim/control), so the page keeps its strict Content-Security-Policy.
POST /control requires the header "X-G1-Sim: 1": a custom header forces a CORS preflight, which
this server never approves, so other web pages cannot drive it. Host is checked against DNS rebinding.
"""
import json
import math
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

BOUNDARY = b"g1frame"
BAND_LENGTH = (-0.5, 2.2)   # 2.2 m: slack, the band no longer carries the standing robot


def _number(value, default):
    value = default if value is None else value
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("Expected a finite number.")
    return float(value)


class Camera:
    def __init__(self, azimuth=150.0, elevation=-10.0, distance=2.6, distance_range=(1.0, 10.0)):
        self.defaults = (azimuth, elevation, distance)
        self.distance_range = distance_range
        self.reset()

    def reset(self):
        (self.azimuth, self.elevation, self.distance), self.track = self.defaults, True
        self.lookat = None

    def apply(self, change):
        if change.get("reset"):
            self.reset()
        self.azimuth = (self.azimuth + _number(change.get("azimuth"), 0)) % 360
        self.elevation = min(5.0, max(-80.0, self.elevation + _number(change.get("elevation"), 0)))
        low, high = self.distance_range
        self.distance = min(high, max(low, self.distance * _number(change.get("zoom"), 1.0)))
        if "track" in change:
            self.track = bool(change["track"])

    def as_dict(self):
        return {"azimuth": round(self.azimuth, 1), "elevation": round(self.elevation, 1),
                "distance": round(self.distance, 2), "track": self.track}


class SimView:
    def __init__(self, model, data, physics_lock, band=None, service=None, width=960, height=540, fps=20,
                 reset=None, floor_band=None, track_body="pelvis", camera=None, min_lookat_z=0.5, controls=None,
                 presets=None, extra_status=None):
        self.model, self.data, self.lock, self.band, self.service = model, data, physics_lock, band, service
        self.reset, self.floor_band = reset, floor_band
        self.track_body, self.min_lookat_z = track_body, min_lookat_z
        self.controls = controls or {}  # extra request keys -> callback(value)
        names = [model.joint(j).name for j in range(model.njnt)]
        self.waist_qadr = model.jnt_qposadr[names.index("waist_yaw_joint")] if "waist_yaw_joint" in names else None
        # Camera presets: name -> {"body", "azimuth", "elevation", "distance", "min_z"}; "view" requests pick one.
        self.presets = presets or {}
        self.preset = next(iter(self.presets), None)
        self.extra_status = extra_status  # callable -> dict merged into status()
        self.width, self.height, self.period = width, height, 1.0 / fps
        # The default offscreen framebuffer is 640x480; the renderer refuses larger images.
        model.vis.global_.offwidth = max(model.vis.global_.offwidth, width)
        model.vis.global_.offheight = max(model.vis.global_.offheight, height)
        self.camera = camera or Camera()
        self.frame, self.frame_id = None, 0
        self.ready = threading.Condition()
        self.viewers, self.last_request = 0, 0.0
        self.realtime = 0.0
        self.stats = {}

    # Rendering -------------------------------------------------------------
    def run_renderer(self):
        """Owns the OpenGL context, so it must run in its own thread for its whole life."""
        import cv2
        import mujoco
        renderer = mujoco.Renderer(self.model, self.height, self.width)
        cam = mujoco.MjvCamera()
        while True:
            started = time.perf_counter()
            if self.viewers == 0 and started - self.last_request > 2.0:
                time.sleep(0.1)
                continue
            tracked = self.model.body(self.track_body).id
            with self.lock:
                base = self.data.xpos[tracked].copy()
                c = self.camera
                if c.lookat is None or not c.track:
                    c.lookat = base if c.lookat is None else c.lookat
                else:
                    c.lookat = c.lookat + 0.15 * (base - c.lookat)
                cam.lookat[:] = (c.lookat[0], c.lookat[1], max(self.min_lookat_z, c.lookat[2]))
                cam.azimuth, cam.elevation, cam.distance = c.azimuth, c.elevation, c.distance
                renderer.update_scene(self.data, cam)
            rgb = renderer.render()
            ok, jpeg = cv2.imencode(".jpg", rgb[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ok:
                with self.ready:
                    self.frame, self.frame_id = jpeg.tobytes(), self.frame_id + 1
                    self.ready.notify_all()
            time.sleep(max(0.0, self.period - (time.perf_counter() - started)))

    def next_frame(self, after_id, timeout=2.0):
        self.last_request = time.perf_counter()
        with self.ready:
            self.ready.wait_for(lambda: self.frame is not None and self.frame_id != after_id, timeout)
            return self.frame_id, self.frame

    # Control and status ----------------------------------------------------
    def use_preset(self, name):
        if name not in self.presets:
            raise ValueError(f"View must be one of {', '.join(self.presets) or 'none'}.")
        p = self.presets[name]
        self.camera.defaults = (p["azimuth"], p["elevation"], p["distance"])
        self.camera.reset()
        self.track_body, self.min_lookat_z, self.preset = p["body"], p.get("min_z", 0.0), name

    def control(self, request):
        view = request.get("view")
        if view is not None:
            if not isinstance(view, dict) or not isinstance(view.get("preset"), str):
                raise ValueError("A view request is {\"preset\": name}.")
            self.use_preset(view["preset"])
        if "camera" in request:
            self.camera.apply(request["camera"])
        robot = request.get("robot")
        if robot and robot.get("reset"):
            if self.reset is None:
                raise ValueError("Reset is not available.")
            self.reset()
            self.camera.lookat = None
        for key, callback in self.controls.items():
            if key in request:
                callback(request[key])
        band = request.get("band")
        if band and self.band is None:
            raise ValueError("This simulator has no support band.")
        if band:
            length = self.band.length
            if band.get("floor") and self.floor_band is not None:
                length = self.floor_band
            if "length" in band:
                length = _number(band["length"], length)
            length += _number(band.get("delta"), 0.0)
            self.band.length = min(BAND_LENGTH[1], max(BAND_LENGTH[0], length))
            if "enable" in band:
                enable = bool(band["enable"])
                if enable and not self.band.enable:  # hang it from above where the robot is now
                    with self.lock:
                        self.band.point = [float(self.data.qpos[0]), float(self.data.qpos[1]), float(self.band.point[2])]
                self.band.enable = enable
        return self.status()

    def status(self):
        # Read the simulation only under the physics lock: mj_step rewrites data.contact (and its count)
        # while it runs, and reading it from this HTTP thread meanwhile crashed the simulator.
        with self.lock:
            status = {"running": True, "sim_time": round(float(self.data.time), 2),
                      "realtime": round(self.realtime, 2), "can_reset": self.reset is not None,
                      "camera": self.camera.as_dict(), **self.stats}
            if self.band is not None:
                status["band"] = {"enabled": bool(self.band.enable), "length": round(float(self.band.length), 2),
                                  "floor": self.floor_band}
                status["pelvis_z"] = round(float(self.data.qpos[2]), 3)
                w, x, y, z = (float(v) for v in self.data.qpos[3:7])        # where it stands and faces (tests)
                status["pelvis"] = {"x": round(float(self.data.qpos[0]), 3), "y": round(float(self.data.qpos[1]), 3),
                                    "yaw": round(math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))), 1)}
                if self.waist_qadr is not None:
                    status["waist_yaw"] = round(math.degrees(float(self.data.qpos[self.waist_qadr])), 1)
            if self.service is not None:
                status["service"] = self.service.status()
        if self.presets:
            status["views"], status["view"] = list(self.presets), self.preset
        if self.extra_status is not None:
            status.update(self.extra_status())  # takes the physics lock itself
        return status

    # HTTP ------------------------------------------------------------------
    def serve(self, port):
        view = self
        hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def _json(self, data, status=200):
                body = json.dumps(data).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.headers.get("Host") not in hosts:
                    return self._json({"error": "Invalid host"}, 403)
                if self.path == "/status":
                    return self._json(view.status())
                if self.path == "/frame.jpg":
                    _, frame = view.next_frame(view.frame_id)  # a frame rendered after this request
                    if frame is None:
                        return self._json({"error": "No frame yet"}, 503)
                    self.send_response(200)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Content-Length", str(len(frame)))
                    self.end_headers()
                    self.wfile.write(frame)
                    return
                if self.path != "/stream.mjpg":
                    return self._json({"error": "Not found"}, 404)
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=" + BOUNDARY.decode())
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                view.viewers += 1
                frame_id = -1
                try:
                    while True:
                        frame_id, frame = view.next_frame(frame_id)
                        if frame is None:
                            continue
                        self.wfile.write(b"--" + BOUNDARY + b"\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                         + str(len(frame)).encode() + b"\r\n\r\n" + frame + b"\r\n")
                except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError, OSError):
                    pass
                finally:
                    view.viewers -= 1

            def do_POST(self):
                if self.headers.get("Host") not in hosts or self.headers.get("X-G1-Sim") != "1":
                    return self._json({"error": "Forbidden"}, 403)
                if self.path != "/control":
                    return self._json({"error": "Not found"}, 404)
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    if not 0 < length <= 4096:
                        raise ValueError("Invalid request size")
                    request = json.loads(self.rfile.read(length))
                    if not isinstance(request, dict):
                        raise ValueError("Expected an object")
                    self._json(view.control(request))
                except (ValueError, TypeError) as exc:
                    self._json({"error": str(exc)}, 400)

        server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, name="sim-view-http", daemon=True).start()
        threading.Thread(target=self.run_renderer, name="sim-view-render", daemon=True).start()
        return server
