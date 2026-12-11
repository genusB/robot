"""Ground truth for a benchmark view: the 8 arm/torso joints in the view's camera frame, the arm directions our
retargeter would compute from them, and which frames count.

A frame counts for an arm when: exactly one person; the ground truth of the torso and that arm is confident;
the person faces the camera (torso forward within FACING_DEG of the camera axis); and the arm's shoulder,
elbow and wrist are inside the view. Frames where an arm is outside the view are kept apart: a tracker should
freeze there, not follow.
"""
import numpy as np

from . import frames as F
from . import panoptic as P

COCO8 = [3, 9, 4, 10, 5, 11, 6, 12]          # l/r shoulder, l/r elbow, l/r wrist, l/r hip in Panoptic's COCO19
ARM = {0: (0, 2, 4), 1: (1, 3, 5)}           # indices into the 8 joints: shoulder, elbow, wrist (0 left, 1 right)
FACING_DEG = 35.0
MARGIN_PX = 8


def unit(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return v / n


def torso_frames(kp):
    """(N, 3, 3) rows forward, left, up, built exactly as teleop.torso_frame (camera axes: x right, y down,
    z away from the camera)."""
    ls, rs, lh, rh = kp[:, 0], kp[:, 1], kp[:, 6], kp[:, 7]
    left = unit(ls - rs)
    up = (ls + rs) / 2 - (lh + rh) / 2
    up = unit(up - np.sum(up * left, -1, keepdims=True) * left)
    return np.stack([np.cross(left, up), left, up], 1)


def directions(kp):
    """(N, 2 arms [left, right], 2 segments [upper, fore], 3) unit vectors in the torso frame, as
    teleop.arm_directions computes them (person's left arm drives the robot's left arm)."""
    fr = torso_frames(kp)
    out = np.empty(kp.shape[:1] + (2, 2, 3))
    for a, (s, e, w) in ARM.items():
        out[:, a, 0] = unit(np.einsum("nij,nj->ni", fr, kp[:, e] - kp[:, s]))
        out[:, a, 1] = unit(np.einsum("nij,nj->ni", fr, kp[:, w] - kp[:, e]))
    return out


class Truth:
    def __init__(self, seq, cam, framing):
        self.view = F.make_view(seq, cam, framing)
        gt = P.gt_cache(seq)
        self.frames = gt["frames"]
        self.index = {int(f): k for k, f in enumerate(self.frames)}
        C = self.view.gt_camera(gt["joints"])
        self.kp = C[:, COCO8]                                  # (N, 8, 3) metres, camera frame
        conf = gt["conf"][:, COCO8]
        self.dirs = directions(self.kp)
        fwd = torso_frames(self.kp)[:, 0]
        self.facing_deg = np.degrees(np.arccos(np.clip(-fwd[:, 2], -1, 1)))
        uv = self.view.project(self.kp)
        inside = ((uv[..., 0] > MARGIN_PX) & (uv[..., 0] < F.OUT_W - MARGIN_PX) & (uv[..., 1] > MARGIN_PX)
                  & (uv[..., 1] < F.OUT_H - MARGIN_PX) & (self.kp[..., 2] > 0.3))
        base = (gt["people"] == 1) & (conf[:, [0, 1, 6, 7]].min(1) > 0.1) & (self.facing_deg < FACING_DEG)
        self.arm_ok = np.zeros((len(self.frames), 2), bool)     # ground truth usable for this arm
        self.arm_in_view = np.zeros((len(self.frames), 2), bool)
        for a, ids in ARM.items():
            ids = list(ids)
            self.arm_ok[:, a] = base & (conf[:, ids].min(1) > 0.1)
            self.arm_in_view[:, a] = inside[:, ids].all(1)
        self.eval = self.arm_ok & self.arm_in_view                 # frames scored for accuracy
        self.out_of_view = self.arm_ok & ~self.arm_in_view         # frames where a tracker should freeze

    def align(self, run_frames):
        """Row of the ground truth for each run frame (-1 when there is none)."""
        return np.array([self.index.get(int(f), -1) for f in run_frames])
