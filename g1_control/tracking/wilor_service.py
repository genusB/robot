"""Camera tracking for the console: both hands with WiLoR on the GPU, the body with NLF-L (GPU) or MediaPipe Pose.

    .venv-tracker\\Scripts\\python.exe -m g1_control.tracking.wilor_service            # camera 0
    .venv-tracker\\Scripts\\python.exe -m g1_control.tracking.wilor_service --camera 1 # e.g. a USB webcam
    .venv-tracker\\Scripts\\python.exe -m g1_control.tracking.wilor_service --body mediapipe

Pipeline per frame: camera -> WiLoR's YOLO hand detector -> for each side, the largest hand ->
256x256 crop -> WiLoR (ViT + refinement, fp16) -> 21 3D keypoints -> retarget.features -> that
side's calibration -> One-Euro filter -> six Inspire values. In parallel, the body model gives arm and
hip landmarks in metres, which the console's teleop.py turns into G1 arm angles:
* NLF-L (default; nlf_body.py): the pose benchmark's choice (docs/pose-benchmark.md), its 24 joints only,
  detector once a second, joints at the image border marked not visible (edge freeze). Its weights are
  for non-commercial research only. If it cannot load (no CUDA, no model file), MediaPipe takes over.
* MediaPipe Pose Landmarker (CPU, models/mediapipe/pose_landmarker_full.task): 33 landmarks.
--video plays a recorded clip in a loop instead of the camera (for testing without a person).

A stalled camera (CameraWatch) is reopened by itself: after the PC sleeps, OpenCV's DirectShow reader can keep
reporting success while it hands back a stale buffer about once a second, and the tracker then sees its own old
preview images instead of you. Such frames are not used, the preview says so, and the camera is reopened.
Nothing here commands a hand: the console reads /status and decides, under its own safety rules,
whether to stream the values (it does so only while you hold the stream button).

Serves on 127.0.0.1 only (port 8769): GET /status, GET /stream.mjpg (preview with the tracked
skeleton), POST /control with header "X-G1-Sim: 1" (camera, hand, calibrate [+ side], mirror).

Model files: see setup_wilor.py. Without MANO_RIGHT_numpy.pkl it runs the detector only, so you can
check the camera and GPU while waiting for the MANO download.
"""
import argparse
import json
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from .nlf_body import body_from_joints
from .contact_assist import ContactAssist
from .retarget import Calibration, OneEuro, features, hand_axes, hand_size

MODELS = Path(__file__).resolve().parents[2] / "models" / "wilor"
PORT = 8769
BOUNDARY = b"wilorframe"
SKELETON = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (0, 9), (9, 10), (10, 11), (11, 12),
            (0, 13), (13, 14), (14, 15), (15, 16), (0, 17), (17, 18), (18, 19), (19, 20), (5, 9), (9, 13), (13, 17)]
DOF_SHORT = ("L", "R", "M", "I", "TB", "TR")
SIDES = ("left", "right")
POSE_MODEL = Path(__file__).resolve().parents[2] / "models" / "mediapipe" / "pose_landmarker_full.task"
POSE_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/"
                  "pose_landmarker_full.task")
POSE_MODEL_SHA256 = "4eaa5eb7a98365221087693fcc286334cf0858e2eb6e15b506aa4a7ecdcec4ad"  # as downloaded 2026-11-08
# MediaPipe Pose: 11/12 shoulders, 13/14 elbows, 15/16 wrists, 23/24 hips (the person's left/right).
BODY_SKELETON = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24),
                 (23, 25), (25, 27), (24, 26), (26, 28)]              # legs: for leg steering (march, step, turn)
BODY_POINTS = (11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28)


STALL_SECONDS = 2.5      # a camera under STALL_FPS frames per second for this long is reopened
STALL_FPS = 2.0
MAX_GAP = 0.5            # s: a frame arriving this long after the previous one is not used (under 2 frames/s)
REOPEN_WAIT = 1.0        # s before each reopen attempt
HEALTHY_FRAMES = 5       # usable frames after (re)opening before a camera error is cleared


class CameraWatch:
    """Notices a camera that has stopped delivering real frames (see the module docstring). Times are passed in,
    so it can be tested without a camera."""

    def __init__(self):
        self.arrivals = deque(maxlen=128)
        self.opened_at = None
        self.good = 0                  # usable frames since the camera was (re)opened
        self.reopens = 0

    def opened(self, now):
        self.opened_at, self.good = now, 0
        self.arrivals.clear()

    def frame(self, now):
        """A frame was read at `now`: may it be used? Not if it came more than MAX_GAP after the previous one."""
        usable = not self.arrivals or now - self.arrivals[-1] <= MAX_GAP
        self.arrivals.append(now)
        self.good += usable
        return usable

    def rate(self, now):
        """Frames per second over the last STALL_SECONDS."""
        return sum(1 for t in self.arrivals if now - t <= STALL_SECONDS) / STALL_SECONDS

    def stalled(self, now):
        """Open for at least STALL_SECONDS, with fewer than STALL_FPS frames per second in that time."""
        return self.opened_at is not None and now - self.opened_at >= STALL_SECONDS and self.rate(now) < STALL_FPS


def verify_pose_model():
    """The MediaPipe pose model, checked against the hash it had when this was written."""
    import hashlib
    if not POSE_MODEL.is_file():
        raise FileNotFoundError(f"{POSE_MODEL} is missing. Download it from {POSE_MODEL_URL}")
    digest = hashlib.sha256(POSE_MODEL.read_bytes()).hexdigest()
    if digest != POSE_MODEL_SHA256:
        raise ValueError(f"{POSE_MODEL.name} has SHA-256 {digest}, expected {POSE_MODEL_SHA256}. "
                         "Google may have updated 'latest'; check it before trusting it.")
    return POSE_MODEL


class WilorModel:
    """WiLoR (via the wilor_mini model code) with weights from wilor_final.safetensors."""

    def __init__(self, device, dtype):
        import torch
        from safetensors.torch import load_file
        from ultralytics import YOLO
        from .setup_wilor import verify
        self.torch, self.device, self.dtype = torch, device, dtype
        self.detector = YOLO(str(verify("detector.pt")))
        self.detector.to(device)
        self.mano_ready = (MODELS / "MANO_RIGHT_numpy.pkl").is_file()
        self.model = None
        if self.mano_ready:
            from wilor_mini.models.wilor import WiLor
            self.model = WiLor(mano_model_path=str(MODELS / "MANO_RIGHT_numpy.pkl"),
                               mano_mean_path=str(MODELS / "mano_mean_params.npz"), focal_length=5000, image_size=256)
            weights = MODELS / "wilor_final.safetensors"
            if not weights.is_file():
                raise RuntimeError("Run: .venv-tracker\\Scripts\\python.exe -m g1_control.tracking.setup_wilor")
            missing, _ = self.model.load_state_dict(load_file(str(weights)), strict=False)
            if [k for k in missing if not k.startswith("mano.")]:
                raise RuntimeError(f"WiLoR weights incomplete: {len(missing)} missing tensors")
            self.model.eval().to(device, dtype=dtype)

    def detect(self, image_rgb, confidence):
        result = self.detector(image_rgb, conf=confidence, verbose=False)[0]
        hands = []
        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            hands.append({"box": [x1, y1, x2, y2], "right": bool(int(box.cls[0].item())), "confidence": float(box.conf[0].item())})
        return hands

    def keypoints(self, image_rgb, hand):
        """3D keypoints (21x3, camera frame, metres) and 2D image keypoints for one detected hand."""
        import cv2
        from skimage.filters import gaussian
        from wilor_mini.utils import utils
        torch = self.torch
        box = np.array(hand["box"], dtype=float)
        center = (box[2:4] + box[0:2]) / 2.0
        size = 2.5 * float((box[2:4] - box[0:2]).max())
        flip = not hand["right"]
        image = image_rgb
        downsample = size / 256 / 2.0
        if downsample > 1.1:
            image = gaussian(image, sigma=(downsample - 1) / 2, channel_axis=2, preserve_range=True)
        patch, _ = utils.generate_image_patch_cv2(image, center[0], center[1], size, size, 256, 256, flip, 1.0, 0,
                                                  border_mode=cv2.BORDER_CONSTANT)
        with torch.no_grad():
            batch = torch.from_numpy(np.ascontiguousarray(patch[None])).to(self.device, dtype=self.dtype)
            out = {k: v.float().cpu().numpy() for k, v in self.model(batch).items()}
        points = out["pred_keypoints_3d"][0]
        cam = out["pred_cam"][0].copy()
        if flip:
            points[:, 0] = -points[:, 0]
            cam[1] = -cam[1]
        height, width = image_rgb.shape[:2]
        focal = 5000 / 256 * max(width, height)
        bs = size * cam[0] + 1e-9
        t = np.array([2 * (center[0] - width / 2) / bs + cam[1], 2 * (center[1] - height / 2) / bs + cam[2],
                      2 * focal / bs])
        projected = (points + t)
        image_points = projected[:, :2] / projected[:, 2:3] * focal + np.array([width / 2, height / 2])
        return points, image_points


class Tracker:
    """Camera -> both hands (WiLoR, GPU) and the body (NLF-L on the GPU, or MediaPipe Pose on the CPU), in two threads.

    status()["hands"]["left"/"right"] holds each hand's six calibrated values and its axes (retarget.hand_axes:
    fingers and knuckle line, camera frame, for the robot's wrist); status()["tracking"] is the
    hand chosen with --hand / the "hand" control (the Dexterous hand page's flow); status()["body"]
    holds 33 world landmarks in MediaPipe's layout (metres, hip-centred; x to the image's right, y down,
    z away from the camera; NLF fills the arm and hip slots) for the console's arm retargeting.

    body: "nlf", "mediapipe" or None (True means "nlf"); video: a clip to play instead of the camera."""

    def __init__(self, camera=0, hand="right", device=None, confidence=0.5, body="nlf", video=None):
        self.camera_index, self.hand_pref, self.confidence = camera, hand, confidence
        self.video = video
        self.mirror = True
        self.lock = threading.Lock()
        self.frame = None              # latest camera frame (BGR)
        self.frame_time = 0.0
        self.preview, self.preview_id = None, 0
        self.ready_event = threading.Condition()
        self.calibrations = {side: Calibration() for side in SIDES}
        self.filters = {side: OneEuro() for side in SIDES}
        try:                                     # fingertip assist (contact_assist.py); the hands work without it
            self.assist, self.assist_error = ContactAssist(), None
        except (OSError, ValueError, KeyError) as exc:
            self.assist, self.assist_error = None, f"Fingertip assist unavailable: {exc}"
        self.recents = {side: deque(maxlen=20) for side in SIDES}  # recent raw features, for calibration
        self.hands = {side: {"detected": False} for side in SIDES}
        self.state = {"detected": False}
        self.overlay = {}              # side -> (box, image points) of the last frame
        self.body_kind = "nlf" if body is True else body or None
        if self.body_kind not in (None, "nlf", "mediapipe"):
            raise ValueError("Body must be nlf, mediapipe or None.")
        self.body_enabled = self.body_kind is not None
        self.body = {"detected": False}
        self.body_error, self.body_ready, self.body_fps = None, False, 0.0
        self.body_model, self.body_latency = None, 0.0
        self.error, self.model, self.device_name = None, None, "cpu"
        self.fps = self.latency = 0.0
        self.capture = None
        self.reopen = True
        self.watch = CameraWatch()
        self.device_request = device

    @property
    def calibration(self):
        return self.calibrations[self._pref_side()]

    def _pref_side(self):
        if self.hand_pref in SIDES:
            return self.hand_pref
        seen = [s for s in SIDES if self.hands[s].get("detected")]
        return max(seen, key=lambda s: self.hands[s].get("area", 0)) if seen else "right"

    # ------------------------------------------------------------------ threads
    def start(self):
        threading.Thread(target=self._camera_loop, name="camera", daemon=True).start()
        threading.Thread(target=self._infer_loop, name="wilor", daemon=True).start()
        if self.body_enabled:
            threading.Thread(target=self._body_loop, name="body", daemon=True).start()

    def _camera_loop(self):
        import cv2
        due, period = 0.0, 1 / 30
        while True:
            if self.reopen:
                if self.capture is not None:
                    self.capture.release()
                if self.video:
                    self.capture = cv2.VideoCapture(str(self.video))
                    period = 1.0 / (self.capture.get(cv2.CAP_PROP_FPS) or 30.0)
                else:
                    self.capture = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
                    self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                    self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                    self.capture.set(cv2.CAP_PROP_FPS, 30)
                self.reopen = False
                self.watch.opened(time.monotonic())
                if not self.capture.isOpened():
                    self.error = (f"Video {self.video}" if self.video else f"Camera {self.camera_index}") + " could not be opened."
            ok, frame = self.capture.read() if self.capture.isOpened() else (False, None)
            if not ok and self.video and self.capture.isOpened() and self.capture.get(cv2.CAP_PROP_POS_FRAMES) > 0:
                self.capture.set(cv2.CAP_PROP_POS_FRAMES, 0)      # a clip plays in a loop
                continue
            now = time.monotonic()
            if not self.video:
                usable = ok and self.watch.frame(now)
                if self.watch.stalled(now):                       # also retries a camera that would not open
                    if self.capture.isOpened():
                        self.error = (f"Camera {self.camera_index} stalled ({self.watch.rate(now):.1f} frames/s, "
                                      "e.g. after the PC slept); reopening it.")
                    with self.lock:
                        self.frame = None                         # the models get nothing rather than stale frames
                    self._show_message(self.error or "Camera stalled; reopening it.")
                    self.watch.reopens += 1
                    self.reopen = True
                    time.sleep(REOPEN_WAIT)
                    continue
                if not usable:
                    if not ok:
                        time.sleep(0.2)
                    continue
                if self.error and self.error.startswith("Camera") and self.watch.good >= HEALTHY_FRAMES:
                    self.error = None
            elif not ok:
                time.sleep(0.2)
                continue
            else:                                                 # a clip plays at its own frame rate, like a camera
                due = max(due + period, now - period)
                time.sleep(max(0.0, due - now))
                if self.error and self.error.startswith("Video"):
                    self.error = None
            with self.lock:
                self.frame, self.frame_time = frame, time.monotonic()

    def _show_message(self, text):
        """A dark preview with a message, for when there is no camera picture to show."""
        import cv2
        image = np.full((480, 640, 3), (43, 26, 20), np.uint8)
        for i, line in enumerate((text[k:k + 60] for k in range(0, len(text), 60))):
            cv2.putText(image, line, (20, 220 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 235, 245), 1, cv2.LINE_AA)
        ok, jpeg = cv2.imencode(".jpg", image)
        if ok:
            with self.ready_event:
                self.preview, self.preview_id = jpeg.tobytes(), self.preview_id + 1
                self.ready_event.notify_all()

    def _load_model(self):
        import torch
        if self.device_request:
            device = torch.device(self.device_request)
        else:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if device.type == "cuda" else torch.float32
        self.device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU (slow)"
        self.model = WilorModel(device, dtype)
        if not self.model.mano_ready:
            self.error = ("Detector only: MANO_RIGHT.pkl is missing. Download it from https://mano.is.tue.mpg.de "
                          "(free account), put it in models/wilor/ and run setup_wilor.")

    def _infer_loop(self):
        import cv2
        try:
            self._load_model()
        except Exception as exc:  # report in /status rather than dying silently
            self.error = f"Model failed to load: {exc}"
            return
        last_id, times = None, deque(maxlen=30)
        while True:
            with self.lock:
                frame, stamp = self.frame, self.frame_time
            if frame is None or stamp == last_id:
                time.sleep(0.003)
                continue
            last_id = stamp
            started = time.perf_counter()
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            found = self.model.detect(rgb, self.confidence)
            area = lambda h: (h["box"][2] - h["box"][0]) * (h["box"][3] - h["box"][1])
            best = {}
            for h in found:  # the largest hand of each side (WiLoR's detector tells right from left)
                side = "right" if h["right"] else "left"
                if side not in best or area(h) > area(best[side]):
                    best[side] = h
            now, hands, overlay = time.time(), {}, {}
            for side in SIDES:
                hand, state = best.get(side), {"detected": side in best, "time": now}
                if hand is None:
                    self.filters[side].reset()
                    hands[side] = state
                    continue
                state.update(side=side, confidence=round(hand["confidence"], 3), box=[round(v) for v in hand["box"]],
                             area=round(area(hand)))
                image_points = None
                if self.model.model is not None:
                    points, image_points = self.model.keypoints(rgb, hand)
                    raw = features(points)
                    self.recents[side].append(raw)
                    values = self.calibrations[side].values(raw)
                    if self.assist is not None:          # fingertip contact and the thumb across a fist
                        values, state["assist"] = self.assist(points, values)
                    values = self.filters[side](values, time.monotonic())
                    fingers, across = hand_axes(points)          # how the hand is turned, for the robot's wrist
                    state.update(raw=[round(v, 3) for v in raw], values=[int(round(v)) for v in values],
                                 hand_size_m=round(hand_size(points), 3),
                                 axes=[[round(float(v), 4) for v in fingers], [round(float(v), 4) for v in across]])
                hands[side], overlay[side] = state, (hand["box"], image_points)
            self.hands, self.overlay = hands, overlay
            self.state = dict(hands[self._pref_side()], hands_seen=len(found))
            elapsed = time.perf_counter() - started
            times.append(time.monotonic())
            self.latency = 0.8 * self.latency + 0.2 * elapsed * 1000 if self.latency else elapsed * 1000
            if len(times) > 1 and times[-1] > times[0]:   # Windows' monotonic clock ticks every ~16 ms
                self.fps = (len(times) - 1) / (times[-1] - times[0])
            self._draw(frame)

    def _body_loop(self):
        """The body model on the newest camera frame: NLF-L if asked for and it loads, else MediaPipe."""
        if self.body_kind == "nlf":
            try:
                from .nlf_body import NlfBody
                model = NlfBody()
            except Exception as exc:  # no CUDA or no model file: MediaPipe takes over
                self.body_error = f"NLF unavailable ({exc}); using MediaPipe"
            else:
                return self._nlf_loop(model)
        self._mediapipe_loop()

    def _newest_frame(self, last_id):
        """Wait for a camera frame newer than last_id: (frame, its arrival time)."""
        while True:
            with self.lock:
                frame, stamp = self.frame, self.frame_time
            if frame is not None and stamp != last_id:
                return frame, stamp
            time.sleep(0.003)

    def _body_done(self, body, stamp, times):
        self.body = body
        times.append(time.monotonic())
        latency = (times[-1] - stamp) * 1000              # from the frame's arrival to its result
        self.body_latency = 0.8 * self.body_latency + 0.2 * latency if self.body_latency else latency
        if len(times) > 1 and times[-1] > times[0]:       # two results can share a ~16 ms clock tick on Windows
            self.body_fps = (len(times) - 1) / (times[-1] - times[0])

    def _nlf_loop(self, model):
        """NLF-L (nlf_body.py): 24 joints, detector once a second, edge freeze through visibility."""
        import cv2
        self.body_model, self.body_ready = "NLF-L", True
        last_id, times = None, deque(maxlen=30)
        while True:
            frame, last_id = self._newest_frame(last_id)
            height, width = frame.shape[:2]
            try:
                result = model(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), last_id)
            except Exception as exc:  # report it and keep trying (e.g. a GPU hiccup)
                self.body_error = f"NLF failed: {exc}"
                model.reset()
                self.body = {"detected": False, "time": time.time()}
                time.sleep(0.5)
                continue
            body = ({"detected": False, "time": time.time()} if result is None
                    else body_from_joints(*result, width, height, time.time()))
            self._body_done(body, last_id, times)

    def _mediapipe_loop(self):
        """MediaPipe Pose Landmarker (VIDEO mode: tracks between frames) on the newest camera frame."""
        import cv2
        try:
            import mediapipe as mp
            from mediapipe.tasks import python as mp_tasks
            from mediapipe.tasks.python import vision
            options = vision.PoseLandmarkerOptions(
                base_options=mp_tasks.BaseOptions(model_asset_path=str(verify_pose_model())),
                running_mode=vision.RunningMode.VIDEO, num_poses=1, min_pose_detection_confidence=0.5,
                min_pose_presence_confidence=0.5, min_tracking_confidence=0.5)
            landmarker = vision.PoseLandmarker.create_from_options(options)
        except Exception as exc:  # mediapipe or the model missing: the hands keep working
            self.body_error = f"Body tracking unavailable: {exc}"
            return
        self.body_model, self.body_ready = "MediaPipe", True
        last_id, last_ms, times = None, -1, deque(maxlen=30)
        while True:
            frame, stamp = self._newest_frame(last_id)
            last_id = stamp
            last_ms = stamp_ms = max(last_ms + 1, int(stamp * 1000))
            height, width = frame.shape[:2]
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            result = landmarker.detect_for_video(image, stamp_ms)
            body = {"detected": bool(result.pose_world_landmarks), "time": time.time()}
            if body["detected"]:
                world, points = result.pose_world_landmarks[0], result.pose_landmarks[0]
                body.update(world=[[round(p.x, 4), round(p.y, 4), round(p.z, 4)] for p in world],
                            visibility=[round(p.visibility, 2) for p in points],
                            image=[[round(p.x * width, 1), round(p.y * height, 1)] for p in points], size=[width, height])
            self._body_done(body, stamp, times)

    def _draw(self, frame):
        import cv2
        image = frame.copy()
        body = self.body
        if body.get("detected") and time.time() - body["time"] < 0.5:
            pts = [(int(x), int(y)) for x, y in body["image"]]
            vis = body["visibility"]
            for a, b in BODY_SKELETON:
                if vis[a] > 0.5 and vis[b] > 0.5:
                    cv2.line(image, pts[a], pts[b], (240, 170, 60), 3)
            for i in BODY_POINTS:
                if vis[i] > 0.5:
                    cv2.circle(image, pts[i], 5, (255, 255, 255), -1)
        for box, image_points in self.overlay.values():
            x1, y1, x2, y2 = (int(v) for v in box)
            cv2.rectangle(image, (x1, y1), (x2, y2), (80, 200, 255), 2)
            if image_points is not None:
                pts = [tuple(int(v) for v in p) for p in image_points]
                for a, b in SKELETON:
                    cv2.line(image, pts[a], pts[b], (60, 220, 120), 2)
                for p in pts:
                    cv2.circle(image, p, 3, (255, 255, 255), -1)
        if self.mirror:
            image = cv2.flip(image, 1)
        label = f"WiLoR | {self.fps:4.1f} fps | {self.latency:3.0f} ms"   # the console shows the GPU name
        if self.body_ready:
            label += f" | {self.body_model} {self.body_fps:4.1f} fps"
        (text_width, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(image, (0, 0), (image.shape[1], 24), (20, 26, 43), -1)
        cv2.putText(image, label, (image.shape[1] - text_width - 8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (230, 235, 245), 1, cv2.LINE_AA)   # right-aligned: the console's tag sits top-left
        # Value bars: your right hand's on the right of the mirrored preview, your left hand's on the left.
        for side in SIDES:
            values = self.hands[side].get("values")
            if not values:
                continue
            x = 8 if (side == "left") == self.mirror else image.shape[1] - 160
            for i, (name, v) in enumerate(zip(DOF_SHORT, values)):
                y = 40 + i * 18
                cv2.rectangle(image, (x, y), (x + 100, y + 10), (60, 70, 90), -1)
                cv2.rectangle(image, (x, y), (x + int(v / 10), y + 10), (233, 160, 80), -1)
                cv2.putText(image, f"{side[0].upper()}{name} {v}", (x + 104, y + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                            (230, 235, 245), 1, cv2.LINE_AA)
        ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if ok:
            with self.ready_event:
                self.preview, self.preview_id = jpeg.tobytes(), self.preview_id + 1
                self.ready_event.notify_all()

    # ------------------------------------------------------------------ API
    def status(self):
        return {"running": True, "model": "WiLoR", "device": self.device_name, "ready": self.model is not None,
                "mano": bool(self.model and self.model.mano_ready), "error": self.error, "camera": self.camera_index,
                "hand": self.hand_pref, "mirror": self.mirror, "fps": round(self.fps, 1), "latency_ms": round(self.latency),
                "calibration": self.calibrations[self._pref_side()].as_dict(),
                "calibrations": {side: self.calibrations[side].as_dict() for side in SIDES},
                "assist": self.assist is not None and self.assist.enabled, "assist_error": self.assist_error,
                "tracking": self.state, "hands": self.hands, "body": self.body, "body_ready": self.body_ready,
                "body_error": self.body_error, "body_fps": round(self.body_fps, 1), "body_model": self.body_model,
                "body_latency_ms": round(self.body_latency), "video": bool(self.video),
                "camera_fps": round(self.watch.rate(time.monotonic()), 1), "camera_reopens": self.watch.reopens,
                "now": time.time()}

    def control(self, request):
        if "camera" in request:
            index = request["camera"]
            if type(index) is not int or not 0 <= index <= 9:
                raise ValueError("Camera index must be 0..9.")
            self.camera_index, self.video, self.reopen = index, None, True
        if "hand" in request:
            if request["hand"] not in ("right", "left", "any"):
                raise ValueError("Hand must be right, left or any.")
            self.hand_pref = request["hand"]
        if "mirror" in request:
            self.mirror = bool(request["mirror"])
        if "assist" in request:
            if type(request["assist"]) is not bool:
                raise ValueError("Assist must be true or false.")
            if self.assist is None:
                raise ValueError(self.assist_error or "Fingertip assist is unavailable.")
            self.assist.enabled = request["assist"]
        if "calibrate" in request:
            which, side = request["calibrate"], request.get("side")
            if which not in ("open", "closed", "reset"):
                raise ValueError("Calibrate open, closed or reset.")
            if side not in (None, "left", "right", "both"):
                raise ValueError("Calibration side must be left, right or both.")
            sides = [self._pref_side()] if side is None else list(SIDES) if side == "both" else [side]
            if which == "reset":
                for s in sides:
                    self.calibrations[s].reset()
            else:
                fresh = [s for s in sides if len(self.recents[s]) >= 5 and self.hands[s].get("detected")
                         and time.time() - self.hands[s].get("time", 0) < 0.5]
                if not fresh:
                    raise ValueError("Hold your hand in view of the camera, then calibrate." if len(sides) == 1
                                     else "Hold both hands in view of the camera, then calibrate.")
                for s in fresh:
                    self.calibrations[s].set(which, list(np.mean(np.array(self.recents[s])[-10:], axis=0)))
            for s in sides:
                self.filters[s].reset()
        return self.status()

    def next_frame(self, after, timeout=2.0):
        with self.ready_event:
            self.ready_event.wait_for(lambda: self.preview is not None and self.preview_id != after, timeout)
            return self.preview_id, self.preview


def serve(tracker, port):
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
                return self._json(tracker.status())
            if self.path != "/stream.mjpg":
                return self._json({"error": "Not found"}, 404)
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=" + BOUNDARY.decode())
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            frame_id = -1
            try:
                while True:
                    frame_id, frame = tracker.next_frame(frame_id)
                    if frame is not None:
                        self.wfile.write(b"--" + BOUNDARY + b"\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                         + str(len(frame)).encode() + b"\r\n\r\n" + frame + b"\r\n")
            except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError, OSError):
                pass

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
                self._json(tracker.control(request))
            except (ValueError, TypeError) as exc:
                self._json({"error": str(exc)}, 400)

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, name="tracker-http", daemon=True).start()
    return server


def main(argv=None):
    parser = argparse.ArgumentParser(description="WiLoR camera hand tracker for the G1 console")
    parser.add_argument("--camera", type=int, default=0, help="Camera index (0 = first camera)")
    parser.add_argument("--hand", choices=("right", "left", "any"), default="right", help="Which of your hands to track")
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--device", default=None, help="cuda, cuda:0 or cpu (default: cuda if available)")
    parser.add_argument("--confidence", type=float, default=0.5, help="Hand detector confidence threshold")
    parser.add_argument("--body", choices=("nlf", "mediapipe"), default="nlf",
                        help="Body model: nlf (NLF-L on the GPU, default; non-commercial weights) or mediapipe (CPU)")
    parser.add_argument("--no-body", action="store_true", help="Hands only: no body tracking")
    parser.add_argument("--video", default=None, help="Testing: play this video file in a loop instead of a camera")
    args = parser.parse_args(argv)
    from ..connectors.timing import high_resolution_timer
    high_resolution_timer()
    tracker = Tracker(args.camera, args.hand, args.device, args.confidence, body=None if args.no_body else args.body,
                      video=args.video)
    tracker.start()
    serve(tracker, args.port)
    source = f"video {args.video}" if args.video else f"camera {args.camera}"
    print(f"WiLoR hand tracker: {source}, tracking your {args.hand} hand · http://127.0.0.1:{args.port}", flush=True)
    try:
        while True:
            time.sleep(5)
            s = tracker.status()
            hands = "+".join(side for side in SIDES if s["hands"][side].get("detected")) or "none"
            body = (s["body_model"] or "") + (" yes" if s["body"].get("detected") else " no" if s["body_ready"] else "off")
            print(f"{s['device']} · {s['fps']} fps · {s['latency_ms']} ms · hands {hands} · body {body}"
                  + (f" · {s['error']}" if s["error"] else "") + (f" · {s['body_error']}" if s["body_error"] else ""), flush=True)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
