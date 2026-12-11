"""Stand-in for tracking/wilor_service.py, for testing the console's camera flows without a GPU or MANO.

Serves the same endpoints on 127.0.0.1:8769 with a scripted person:
* both hands slowly close and open (4 s per cycle), or make peace signs on request
  (POST /control {"pose": "peace"}; {"pose": "normal"} goes back), to test the end gesture;
* {"pose": "noisy"}: the person stands still, but the body landmarks jitter like MediaPipe's on a
  webcam (6 mm noise, about 7 degrees typical on the arm directions, and one frame in five with an arm
  point 8 cm off), to test the stabilisation;
* the arms move through known G1 arm angles (8 s per cycle), published as MediaPipe-style world
  landmarks made with the G1 model's own kinematics, and the wrists through known wrist angles, published
  as each hand's axes (as retarget.hand_axes gives them). status()["truth"] holds those angles (arm and
  wrist, per side), so a test can compare them with the simulated robot's joints;
* body steering: {"pose": "stand"} is a whole person 2.5 m from the camera (arms down), with image
  positions; "march" lifts the knees in turn (about 1.8 steps/s), "back" stands 0.6 m further away,
  "closer" 0.5 m closer, "left" 0.35 m to the person's left, "turn" turned 30 degrees to the left.
Test tooling only; it never opens a camera. --port picks another port.

    .venv\\Scripts\\python.exe -m g1_control.tests.fake_tracker
"""
import json
import math
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

PORT = 8769
SIDES = ("left", "right")
LEG_POSES = ("stand", "march", "back", "closer", "left", "turn")
FOCAL, CENTRE = 500.0, (320.0, 240.0)    # a 640x480 webcam at hip height
STEP_CYCLE = 1.1                          # s for a left and a right step


def person(pose, t):
    """A whole person facing the camera as MediaPipe-style landmarks: {"world", "image", "visibility"}.
    pose: one of LEG_POSES. Camera frame: x right, y down, z away from the camera."""
    depth = 2.5 + (0.6 if pose == "back" else -0.5 if pose == "closer" else 0.0)
    across = 0.35 if pose == "left" else 0.0                 # the person's left is the image's right
    psi = math.radians(30.0 if pose == "turn" else 0.0)      # turned to their left: left shoulder further away
    left = np.array([math.cos(psi), 0.0, math.sin(psi)])
    forward = np.array([math.sin(psi), 0.0, -math.cos(psi)])
    down = np.array([0.0, 1.0, 0.0])
    hip = np.array([across, 0.0, depth])
    p = np.zeros((33, 3))
    chest = hip - 0.5 * down
    p[0] = chest - 0.22 * down + 0.08 * forward               # nose
    for i in range(1, 11):                                   # eyes, ears, mouth around the nose
        p[i] = p[0] + (0.03 * (1 if i in (1, 2, 3, 7, 9) else -1)) * left
    phase = 2 * math.pi * (t % STEP_CYCLE) / STEP_CYCLE
    lifts = ({"left": max(0.0, math.sin(phase)), "right": max(0.0, -math.sin(phase))} if pose == "march"
             else {"left": 0.0, "right": 0.0})
    for side, sign, sh, el, wr, hp, kn, an, he, ft in (("left", 1, 11, 13, 15, 23, 25, 27, 29, 31),
                                                       ("right", -1, 12, 14, 16, 24, 26, 28, 30, 32)):
        p[sh] = chest + sign * 0.19 * left
        p[el] = p[sh] + 0.28 * down + sign * 0.03 * left
        p[wr] = p[el] + 0.25 * down + 0.05 * forward
        p[wr + 2] = p[wr + 4] = p[wr + 6] = p[wr] + 0.06 * down   # pinky, index, thumb
        p[hp] = hip + sign * 0.1 * left
        theta = math.radians(55.0) * lifts[side]
        p[kn] = p[hp] + 0.45 * (math.cos(theta) * down + math.sin(theta) * forward)
        p[an] = p[kn] + 0.42 * down
        p[he], p[ft] = p[an] + 0.05 * down - 0.04 * forward, p[an] + 0.06 * down + 0.12 * forward
    image = np.stack([FOCAL * p[:, 0] / p[:, 2] + CENTRE[0], FOCAL * p[:, 1] / p[:, 2] + CENTRE[1]], axis=1)
    return {"world": np.round(p - hip, 4).tolist(), "image": np.round(image, 1).tolist(), "visibility": [0.99] * 33,
            "size": [640, 480]}


def wrist_angles(t):
    """Wrist roll, pitch and yaw per side, in step with arm_angles."""
    s = 0.5 - 0.5 * math.cos(t * 2 * math.pi / 8.0)
    return {"right": [-0.4 + 0.9 * s, 0.3 * s, -0.25 * s], "left": [0.5 - 0.8 * s, -0.2 * s, 0.3 * s]}


def arm_angles(t):
    """Scripted (shoulder pitch, roll, yaw, elbow) per side; slow enough for the teleop speed limit."""
    s = 0.5 - 0.5 * math.cos(t * 2 * math.pi / 8.0)
    return {"right": [-1.3 * s, -0.25 - 0.3 * s, 0.2 * s, 0.4 + 0.6 * s],
            "left": [-0.2 * s, 0.3 + 0.9 * s, -0.1 * s, 0.5 + 0.4 * s]}


class BodyModel:
    """G1 arm kinematics -> MediaPipe-style landmarks (x right in the image, y down, z away from the camera)."""

    def __init__(self):
        import mujoco
        from g1_control import teleop
        self.mujoco, self.teleop = mujoco, teleop
        self.r = teleop.ArmRetargeter()
        self.m, self.d = self.r.model, mujoco.MjData(self.r.model)

    def landmarks(self, angles):
        m, d, r = self.m, self.d, self.r
        d.qpos[:] = 0
        d.qpos[3] = 1
        for side, q in angles.items():
            d.qpos[r.arms[side]["qadr"]] = q
        self.mujoco.mj_kinematics(m, d)
        origin = d.xpos[m.body("torso_link").id].copy()

        def mp(p):
            forward, left, up = r.torso.T @ (p - origin)
            return [float(left), float(-up), float(-forward)]
        world = [[0.0, 0.0, 0.0] for _ in range(33)]
        for side in SIDES:     # a person's joint centres lie on their bones: shoulder, elbow, wrist along the arm's axes
            ids, arm = self.teleop.LANDMARK[side], r.arms[side]
            elbow = d.xpos[arm["elbow"]]
            upper, fore = -d.xmat[arm["humerus"]].reshape(3, 3)[:, 2], d.xmat[arm["wrist"]].reshape(3, 3)[:, 0]
            world[ids["shoulder"]], world[ids["elbow"]] = mp(elbow - 0.19 * upper), mp(elbow)
            world[ids["wrist"]], world[ids["hip"]] = mp(elbow + 0.2 * fore), mp(d.xpos[m.body(f"{side}_hip_pitch_link").id])
        return world

    def hand_axes(self, angles, wrists):
        """{side: [fingers, across]} in camera coordinates for the robot's hands at these angles."""
        camera = lambda v: [round(float(v[1]), 4), round(float(-v[2]), 4), round(float(-v[0]), 4)]
        return {side: [camera(v) for v in self.r.hand(side, np.asarray(angles[side], float), np.asarray(wrists[side], float))]
                for side in SIDES}


class FakeTracker:
    def __init__(self):
        self.camera, self.hand, self.mirror = 0, "right", True
        self.custom = {"open": False, "closed": False}
        self.pose = "normal"
        self.assist = True
        self.start = time.time()
        self.body_model = BodyModel()

    def values(self):
        if self.pose == "peace":
            return [80, 120, 950, 980, 400, 300]
        s = 0.5 + 0.5 * math.cos((time.time() - self.start) * 2 * math.pi / 4.0)   # 4 s per close/open
        v = int(round(s * 1000))
        return [v, v, v, v, max(300, v), max(0, v)]

    def status(self):
        now = time.time()
        t = 2.0 if self.pose == "noisy" else now - self.start
        angles, wrists = arm_angles(t), wrist_angles(t)
        hand = {"detected": True, "confidence": 0.95, "values": self.values(), "time": now}
        truth = {side: list(angles[side]) + list(wrists[side]) for side in SIDES}
        if self.pose not in LEG_POSES:
            axes = self.body_model.hand_axes(angles, wrists)
            hand = {side: dict(hand, axes=axes[side]) for side in SIDES}
        if self.pose in LEG_POSES:
            body = dict(person(self.pose, now - self.start), detected=True, time=now)
            return self._status(now, hand, body, truth)
        world = self.body_model.landmarks(angles)
        if self.pose == "noisy":
            rng = np.random.default_rng()
            world = (np.array(world) + rng.normal(0, 0.006, (33, 3))).tolist()
            if rng.random() < 0.2:
                k = int(rng.choice([13, 14, 15, 16]))
                world[k] = (np.array(world[k]) + rng.normal(0, 0.08, 3)).tolist()
        body = {"detected": True, "time": now, "world": world, "visibility": [0.99] * 33, "image": [[320.0, 240.0]] * 33}
        return self._status(now, hand, body, truth)

    def _status(self, now, hand, body, angles):
        return {"running": True, "model": "fake", "device": "FAKE TRACKER (test)", "ready": True, "mano": True, "error": None,
                "camera": self.camera, "hand": self.hand, "mirror": self.mirror, "fps": 30.0, "latency_ms": 1,
                "calibration": {"custom": dict(self.custom)}, "calibrations": {s: {"custom": dict(self.custom)} for s in SIDES},
                "now": now, "tracking": dict(hand.get("right", hand), side="right"),
                "hands": {s: dict(hand.get(s, hand), side=s) for s in SIDES},
                "body": body, "body_ready": True, "body_error": None, "body_fps": 30.0, "truth": angles,
                "assist": self.assist, "assist_error": None}

    def control(self, request):
        if "camera" in request:
            self.camera = int(request["camera"])
        if "hand" in request:
            self.hand = request["hand"]
        if "mirror" in request:
            self.mirror = bool(request["mirror"])
        if "assist" in request:
            self.assist = bool(request["assist"])
        if request.get("calibrate") in ("open", "closed"):
            self.custom[request["calibrate"]] = True
        if request.get("calibrate") == "reset":
            self.custom = {"open": False, "closed": False}
        if request.get("pose") in ("peace", "normal", "noisy") + LEG_POSES:
            self.pose = request["pose"]
        return self.status()

    def frame(self):
        image = np.full((480, 640, 3), (43, 26, 15), np.uint8)
        v = self.values()[3]
        cv2.putText(image, "FAKE TRACKER", (190, 220), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (230, 235, 245), 2)
        cv2.rectangle(image, (170, 260), (170 + int(v * 0.3), 290), (80, 160, 233), -1)
        return cv2.imencode(".jpg", image)[1].tobytes()


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Fake camera tracker for tests")
    parser.add_argument("--port", type=int, default=PORT)
    args = parser.parse_args()
    tracker = FakeTracker()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def _json(self, data, status=200):
            body = json.dumps(data).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/status":
                return self._json(tracker.status())
            if self.path != "/stream.mjpg":
                return self._json({"error": "Not found"}, 404)
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            try:
                while True:
                    jpeg = tracker.frame()
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
                    time.sleep(0.1)
            except OSError:
                pass

        def do_POST(self):
            if self.headers.get("X-G1-Sim") != "1":
                return self._json({"error": "Forbidden"}, 403)
            length = int(self.headers.get("Content-Length", "0"))
            self._json(tracker.control(json.loads(self.rfile.read(length))))

    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    server.daemon_threads = True
    print(f"Fake tracker on http://127.0.0.1:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
