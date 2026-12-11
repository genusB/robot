"""Video frames for the benchmark: undistorted HD frames, framed like our webcam, with exact intrinsics.

Framings (output 1280x720, 16:9):
  full  - the whole HD frame, downscaled (the person is seen head to feet, about 69 deg horizontal field of view).
  waist - a fixed crop from above the head to just below the hips, like a webcam framing a person at the waist
          (about 30 deg field of view; the crop is fixed for the whole clip, so bending or reaching can leave it).
"""
from dataclasses import dataclass

import cv2
import numpy as np

from . import panoptic as P

OUT_W, OUT_H = 1280, 720
# Clips longer than about 5 minutes are cut so each sequence weighs about the same.
CLIP_STOP = {"161021_hands2": 9300}


@dataclass
class View:
    seq: str
    cam: str
    framing: str
    K: np.ndarray            # 3x3 intrinsics of the output image
    window: tuple            # (x0, y0, w, h) in the undistorted HD frame
    cam_params: dict

    def gt_camera(self, joints_world_cm):
        """Ground-truth joints in this camera's frame, metres."""
        return P.to_camera(joints_world_cm, self.cam_params)

    def project(self, points_cam):
        p = np.asarray(points_cam, float)
        uv = p[..., :2] / p[..., 2:3]
        return uv @ self.K[:2, :2].T + self.K[:2, 2]


def make_view(seq, cam_name, framing, gt=None):
    cam = P.cameras(seq)[cam_name]
    W, H = cam["size"]
    if framing == "full":
        window = (0, 0, W, H)
    elif framing == "waist":
        gt = gt or P.gt_cache(seq)
        ok = (gt["people"] == 1) & (gt["conf"][:, [0, 1, 3, 9, 6, 12]].min(1) > 0.1)
        C = P.to_camera(gt["joints"][ok], cam)
        uv = P.project(C, cam, distort=False)
        J = P.J
        neck, nose = uv[:, J["neck"]], uv[:, J["nose"]]
        hip = (uv[:, J["l_hip"]] + uv[:, J["r_hip"]]) / 2
        head_top = nose[:, 1] - 1.2 * np.abs(neck[:, 1] - nose[:, 1])
        if P.gt_name(seq) == "hdPose3d_stage1":   # 15-joint format: index 1 is the head top already
            head_top = nose[:, 1]
        top, bottom = np.median(head_top), np.median(hip[:, 1])
        h = (bottom - top) * 1.15
        y0 = top - 0.08 * h
        w = h * OUT_W / OUT_H
        x0 = np.median(neck[:, 0]) - w / 2
        x0, y0 = float(np.clip(x0, 0, W - w)), float(np.clip(y0, 0, H - h))
        window = (x0, y0, float(w), float(h))
    else:
        raise ValueError(framing)
    x0, y0, w, h = window
    s = OUT_W / w
    K = cam["K"].copy()
    K[0, 2] -= x0
    K[1, 2] -= y0
    K[:2] *= s
    return View(seq, cam_name, framing, K, window, cam)


def iter_frames(view, start=0, stop=None, step=1):
    """(hd frame index, RGB image) for the view, in order. Frame i of the video is ground-truth frame i."""
    if stop is None:
        stop = CLIP_STOP.get(view.seq)
    path = P.DATA / view.seq / "hdVideos" / f"hd_{view.cam}.mp4"
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(path)
    cam = view.cam_params
    W, H = cam["size"]
    x0, y0, w, h = view.window
    s = OUT_W / w
    # one remap: output pixel -> undistorted HD pixel (crop + scale) -> distorted HD pixel
    xs, ys = np.meshgrid(np.arange(OUT_W, dtype=np.float32), np.arange(OUT_H, dtype=np.float32))
    ux, uy = x0 + (xs + 0.5) / s - 0.5, y0 + (ys + 0.5) / s - 0.5
    K = cam["K"]
    xn, yn = (ux - K[0, 2]) / K[0, 0], (uy - K[1, 2]) / K[1, 1]
    k1, k2, p1, p2, k3 = cam["dist"][:5]
    r2 = xn * xn + yn * yn
    radial = 1 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3
    xd = xn * radial + 2 * p1 * xn * yn + p2 * (r2 + 2 * xn * xn)
    yd = yn * radial + p1 * (r2 + 2 * yn * yn) + 2 * p2 * xn * yn
    map_x = (xd * K[0, 0] + K[0, 2]).astype(np.float32)
    map_y = (yd * K[1, 1] + K[1, 2]).astype(np.float32)
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
    i = 0
    while True:
        if stop is not None and i >= stop:
            break
        ok = cap.grab()
        if not ok:
            break
        if i >= start and (i - start) % step == 0:
            ok, bgr = cap.retrieve()
            if not ok:
                break
            if s < 1:     # downscale: blur first so remap does not alias
                bgr = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
                out = cv2.remap(bgr, map_x * s, map_y * s, cv2.INTER_LINEAR)
            else:
                out = cv2.remap(bgr, map_x, map_y, cv2.INTER_LINEAR)
            yield i, cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
        i += 1
    cap.release()


def frame_count(view):
    cap = cv2.VideoCapture(str(P.DATA / view.seq / "hdVideos" / f"hd_{view.cam}.mp4"))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return min(n, CLIP_STOP.get(view.seq, n))
