"""Body tracking with NLF-L for camera teleoperation: the pipeline the pose benchmark chose (docs/pose-benchmark.md).

NLF (Neural Localizer Fields, Sarandi & Pons-Moll, NeurIPS 2024; models/nlf/nlf_l_multi_0.3.2.patch6.torchscript)
estimates 3D body points in the camera frame from one image. Two changes make it fast enough for a live camera
(25 ms per frame on the RTX 5080 Laptop instead of 47) without losing accuracy:
* it is asked for the 24 SMPL joints only (the last 24 of its SMPL query points), which skips its 1048-point
  body-model fit and gives the same joints within 1.2 mm;
* its person detector runs once a second, or when the person is lost; in between, the person's box is the previous
  frame's 2D joints, padded by a fifth of their extent on each side.

Edge freeze: once an arm leaves the picture NLF guesses where it is, and on unseen video it guesses badly. A joint
whose 2D position is within EDGE_MARGIN of the image border (or outside it) gets visibility 0, so teleop.py holds
that arm, as it holds an arm MediaPipe cannot see.

Output: the same "body" dict as the MediaPipe loop, with NLF's arm and leg joints in MediaPipe's landmark slots
(11-16 shoulders, elbows, wrists; 23-28 hips, knees, ankles; 31-32 feet, for leg steering), hip-centred, in metres,
x to the image's right, y down, z away from the camera. The other slots are zero with visibility 0.

Licence: NLF's weights are for non-commercial research only; MediaPipe (wilor_service --body mediapipe) is the
commercially usable option.
"""
import math
from pathlib import Path

import numpy as np

NLF_MODEL = Path(__file__).resolve().parents[2] / "models" / "nlf" / "nlf_l_multi_0.3.2.patch6.torchscript"
SLOTS = {11: 16, 12: 17, 13: 18, 14: 19, 15: 20, 16: 21, 23: 1, 24: 2,   # MediaPipe landmark: SMPL joint
         25: 4, 26: 5, 27: 7, 28: 8, 31: 10, 32: 11,                        # knees, ankles, feet
         0: 15}                                                              # SMPL's head joint in the nose's slot
LANDMARKS = 33
DETECT_SECONDS = 1.0          # the person detector's period while the person is tracked
BOX_PAD = 0.2                 # box margin around the 2D joints' extent, per side, as a share of the extent
EDGE_MARGIN = 8 / 1280        # share of the image width (8 px at 1280, as benchmarked)
FOV_DEGREES = 55.0            # NLF's default; in the benchmark a 28 % focal-length error changed nothing measurable


def keypoint_box(joints2d, score, width, height):
    """x, y, w, h, score box around a person's 2D joints, padded and clipped to the image."""
    lo, hi = joints2d.min(0), joints2d.max(0)
    size = hi - lo
    lo = np.maximum(lo - BOX_PAD * size, 0)
    hi = np.minimum(hi + BOX_PAD * size, [width, height])
    return np.r_[lo, hi - lo, score].astype(np.float32)


def pick(boxes, previous_centre=None):
    """The operator among detected people: the most confident large box, preferring the one nearest the last."""
    score = boxes[:, 4] * np.sqrt(boxes[:, 2] * boxes[:, 3])
    if previous_centre is not None:
        centre = boxes[:, :2] + boxes[:, 2:4] / 2
        score = score / (1 + np.linalg.norm(centre - previous_centre, axis=1) / 200)
    return int(np.argmax(score))


def in_picture(points2d, width, height, margin=None):
    """Per point: inside the image by more than the margin (the edge freeze's test)."""
    m = EDGE_MARGIN * width if margin is None else margin
    p = np.asarray(points2d, float)
    return (np.isfinite(p).all(1) & (p[:, 0] > m) & (p[:, 0] < width - m) & (p[:, 1] > m) & (p[:, 1] < height - m))


def body_from_joints(joints3d_mm, joints2d, width, height, now):
    """The tracker's "body" dict from NLF's 24 SMPL joints (camera frame, mm) and their 2D positions (pixels)."""
    j3 = np.asarray(joints3d_mm, float) / 1000.0
    j3 = j3 - (j3[1] + j3[2]) / 2                 # hip-centred, as MediaPipe's world landmarks
    j2 = np.asarray(joints2d, float)
    world, image, visibility = np.zeros((LANDMARKS, 3)), np.zeros((LANDMARKS, 2)), np.zeros(LANDMARKS)
    slots, joints = list(SLOTS), list(SLOTS.values())
    world[slots], image[slots] = j3[joints], j2[joints]
    visibility[slots] = in_picture(j2[joints], width, height).astype(float)
    return {"detected": True, "time": now, "world": np.round(world, 5).tolist(),
            "visibility": visibility.tolist(), "image": np.round(image, 1).tolist(), "size": [width, height]}


class NlfBody:
    """NLF-L on a CUDA GPU, one image at a time: returns (24x3 joints in mm, 24x2 image points) or None."""

    def __init__(self, path=NLF_MODEL, device="cuda"):
        import torch
        import torchvision  # noqa: F401  (registers the operators the TorchScript model needs)
        if not torch.cuda.is_available():
            raise RuntimeError("NLF needs a CUDA GPU")
        if not Path(path).is_file():
            raise FileNotFoundError(f"{path} is missing")
        self.torch = torch
        self.device = torch.device(device)
        self.model = torch.jit.load(str(path)).to(self.device).eval()
        joints = slice(-24, None)                  # the SMPL path's query weights: its last 24 points are the joints
        m = self.model
        self.weights = {"w_tensor": m.parametric_w_tensor_smpl[joints], "b_tensor": m.parametric_b_tensor_smpl[joints],
                        "w_tensor_flipped": m.parametric_w_tensor_flipped_smpl[joints],
                        "b_tensor_flipped": m.parametric_b_tensor_flipped_smpl[joints]}
        self.stream = torch.cuda.Stream(self.device)   # its own stream, so it can overlap the hand model
        self.box, self.centre, self.detected_at = None, None, -math.inf

    def reset(self):
        self.box, self.centre, self.detected_at = None, None, -math.inf

    def __call__(self, image_rgb, now):
        torch = self.torch
        height, width = image_rgb.shape[:2]
        kw = {"default_fov_degrees": FOV_DEGREES}
        with torch.inference_mode(), torch.cuda.stream(self.stream):
            x = torch.from_numpy(np.ascontiguousarray(image_rgb)).to(self.device).permute(2, 0, 1)[None]
            if self.box is None or now - self.detected_at >= DETECT_SECONDS:
                out = self.model.detect_poses_batched(x, self.weights, num_aug=1, **kw)
                self.detected_at = now
                boxes = out["boxes"][0].cpu().numpy() if "boxes" in out and len(out["boxes"][0]) else None
                if boxes is None:
                    self.reset()
                    return None
                i = pick(boxes, self.centre)
                self.box = boxes[i]
            else:
                box = [torch.from_numpy(self.box[None]).to(self.device)]
                out = self.model.estimate_poses_batched(x, box, self.weights, num_aug=1, **kw)
                i = 0
            joints3d = out["poses3d"][0][i].cpu().numpy()
            joints2d = out["poses2d"][0][i].cpu().numpy()
        if not (np.isfinite(joints3d).all() and np.isfinite(joints2d).all()):
            self.reset()
            return None
        self.box = keypoint_box(joints2d, float(self.box[4]), width, height)  # the next frame's box
        self.centre = self.box[:2] + self.box[2:4] / 2
        return joints3d, joints2d
