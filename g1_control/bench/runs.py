"""Raw per-frame model outputs, one file per (view, variant): data/bench_runs/<seq>_<cam>_<framing>/<variant>.npz.

Arrays (N frames):
  frames  (N,)       HD frame index
  kp3d    (N, 8, 3)  metres; camera frame (x right, y down, z forward) when `space` is "camera",
                     else hip-centred with camera-aligned axes ("world", MediaPipe)
  kp2d    (N, 8, 2)  pixels in the 1280x720 view
  conf    (N, 8)     the model's own per-joint score (higher is better), nan if it has none
  unc     (N, 8)     the model's own per-joint uncertainty (lower is better), nan if it has none
  box     (N, 5)     person box x1 y1 x2 y2 score used or found (nan if none)
  ms      (N,)       wall time spent on the frame (batch time / batch size for batched runs)
Missing frames (no person found) are nan.
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "data" / "bench_runs"
JOINTS = ("l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist", "l_hip", "r_hip")


def view_dir(view):
    return RUNS / f"{view.seq}_{view.cam}_{view.framing}"


def empty(n):
    nan = np.nan
    return {"frames": np.zeros(n, int), "kp3d": np.full((n, 8, 3), nan), "kp2d": np.full((n, 8, 2), nan),
            "conf": np.full((n, 8), nan), "unc": np.full((n, 8), nan), "box": np.full((n, 5), nan),
            "ms": np.full(n, nan)}


def save(view, variant, arrays, space, meta=None):
    d = view_dir(view)
    d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / f"{variant}.npz", **arrays, space=np.array(space),
                        meta=np.array(json.dumps(meta or {})), K=view.K)
    return d / f"{variant}.npz"


def load(seq, cam, framing, variant):
    d = np.load(RUNS / f"{seq}_{cam}_{framing}" / f"{variant}.npz")
    out = {k: d[k] for k in d.files}
    out["space"] = str(out["space"])
    out["meta"] = json.loads(str(out["meta"]))
    return out


def variants(seq, cam, framing):
    d = RUNS / f"{seq}_{cam}_{framing}"
    return sorted(p.stem for p in d.glob("*.npz") if p.stem != "wilor") if d.exists() else []
