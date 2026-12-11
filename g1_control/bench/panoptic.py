"""CMU Panoptic Studio data: calibration, 3D body ground truth (COCO19 joints, cm) and HD camera geometry.

Licence: research use only, no commercial use, no redistribution (domedb.perception.cs.cmu.edu).
The data lives outside the repository's code, in data/panoptic/<sequence>/.
"""
import json
import tarfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "panoptic"
BASE_URL = "http://domedb.perception.cs.cmu.edu/webdata/dataset"
# COCO19 joint ids
J = {"neck": 0, "nose": 1, "pelvis": 2, "l_shoulder": 3, "l_elbow": 4, "l_wrist": 5, "l_hip": 6, "l_knee": 7,
     "l_ankle": 8, "r_shoulder": 9, "r_elbow": 10, "r_wrist": 11, "r_hip": 12, "r_knee": 13, "r_ankle": 14,
     "l_eye": 15, "l_ear": 16, "r_eye": 17, "r_ear": 18}


def gt_name(seq):
    """The ground-truth folder: COCO19 joints where published, else the older 15-joint format (same indices
    for neck, pelvis, shoulders, elbows, wrists, hips, knees and ankles; index 1 is the head top, not the nose)."""
    d = DATA / seq
    return "hdPose3d_stage1_coco19" if (d / "hdPose3d_stage1_coco19.tar").exists() else "hdPose3d_stage1"


def extract(seq):
    """Unpack the ground-truth tar once (data filter: no links, no absolute paths)."""
    d = DATA / seq
    out = d / gt_name(seq)
    if not out.exists():
        with tarfile.open(d / f"{gt_name(seq)}.tar") as tar:
            for m in tar.getmembers():               # regular files only, inside the folder (Python 3.10 has no filter=)
                target = (d / m.name).resolve()
                if not m.isfile() or d.resolve() not in target.parents:
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(tar.extractfile(m).read())
    return out


def cameras(seq):
    """{name: dict(K, dist, R, t (cm), size)} for the HD cameras."""
    cal = json.loads((DATA / seq / f"calibration_{seq}.json").read_text())
    out = {}
    for c in cal["cameras"]:
        if c["type"] != "hd":
            continue
        out[c["name"]] = {"K": np.array(c["K"], float), "dist": np.array(c["distCoef"], float).ravel(),
                          "R": np.array(c["R"], float), "t": np.array(c["t"], float).reshape(3),
                          "size": tuple(c["resolution"])}
    return out


def bodies(seq):
    """{hd frame index: [(id, joints (19, 3) cm, conf (19,))]} for every frame with a skeleton file."""
    folder = extract(seq)
    out = {}
    for f in sorted(folder.glob("body3DScene_*.json")):
        idx = int(f.stem.split("_")[1])
        try:
            data = json.loads(f.read_text())
        except json.JSONDecodeError:
            continue
        people = []
        for b in data.get("bodies", []):
            a = np.array(b.get("joints19", b.get("joints15")), float).reshape(-1, 4)
            if len(a) == 15:                       # pad to 19; eyes and ears unknown
                a = np.vstack([a, np.full((4, 4), np.nan)])
                a[15:, 3] = 0
            people.append((b["id"], a[:, :3], a[:, 3]))
        out[idx] = people
    return out


def to_camera(points_world, cam):
    """World (cm) -> camera frame (metres): x right, y down, z forward."""
    return (np.asarray(points_world, float) @ cam["R"].T + cam["t"]) / 100.0


def project(points_cam, cam, distort=True):
    """Camera-frame metres -> pixels (with Panoptic's 5-term distortion)."""
    p = np.asarray(points_cam, float)
    x, y = p[..., 0] / p[..., 2], p[..., 1] / p[..., 2]
    if distort:
        k1, k2, p1, p2, k3 = cam["dist"][:5]
        r2 = x * x + y * y
        radial = 1 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3
        x, y = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x), y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    K = cam["K"]
    return np.stack([K[0, 0] * x + K[0, 1] * y + K[0, 2], K[1, 1] * y + K[1, 2]], -1)


def gt_cache(seq):
    """Ground truth as arrays, cached in data/panoptic/<seq>/gt.npz: frames (N,), joints (N, 19, 3) cm world,
    conf (N, 19), people (N,) number of bodies in the frame (joints are the first body's)."""
    path = DATA / seq / "gt.npz"
    if not path.exists():
        b = bodies(seq)
        frames = np.array(sorted(b), int)
        joints = np.full((len(frames), 19, 3), np.nan)
        conf = np.zeros((len(frames), 19))
        people = np.array([len(b[i]) for i in frames], int)
        for k, i in enumerate(frames):
            if b[i]:
                joints[k], conf[k] = b[i][0][1], b[i][0][2]
        np.savez_compressed(path, frames=frames, joints=joints, conf=conf, people=people)
    d = np.load(path)
    return {k: d[k] for k in d.files}
