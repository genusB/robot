"""The console's body tracker (tracking/nlf_body.py, exactly as wilor_service runs it) on a benchmark view, to check
that the app reproduces the benchmarked pipeline. Tracker environment; run with nothing else on the GPU.

python -m g1_control.bench.run_app_body SEQ CAM FRAMING [--stop N]
Saves the variant nlf-l-app with each frame's real time (live mode, batch 1), so evaluate.py scores it like
nlf-l-points30. Like the app, it uses NLF's default 55 degree field of view, not the view's calibration (which changed
nothing measurable in the benchmark), and times the detector by the clock (frame index / 30 here)."""
import argparse
import time

import numpy as np
import torch

from . import frames as F
from . import runs as R
from ..tracking.nlf_body import DETECT_SECONDS, FOV_DEGREES, NLF_MODEL, NlfBody
from .run_nlf import SMPL


def main(argv=None):
    a = argparse.ArgumentParser()
    a.add_argument("seq"); a.add_argument("cam"); a.add_argument("framing")
    a.add_argument("--stop", type=int, default=None, help="last frame (a quick test; nothing is saved)")
    args = a.parse_args(argv)
    view = F.make_view(args.seq, args.cam, args.framing)
    body = NlfBody()
    n = int(F.frame_count(view))
    arr = R.empty(n)
    k = -1
    for k, (idx, img) in enumerate(F.iter_frames(view, stop=args.stop)):
        arr["frames"][k] = idx
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = body(img, idx / 30.0)
        torch.cuda.synchronize()
        arr["ms"][k] = (time.perf_counter() - t0) * 1000
        if out is not None:
            j3, j2 = out
            arr["kp3d"][k] = j3[SMPL] / 1000.0
            arr["kp2d"][k] = j2[SMPL]
    last = k + 1
    arr = {kk: v[:last] for kk, v in arr.items()}
    meta = {"model": str(NLF_MODEL.relative_to(R.ROOT)), "source": "tracking/nlf_body.py", "intrinsics": "default",
            "fov_degrees": FOV_DEGREES, "detector_seconds": DETECT_SECONDS, "mode": "live, batch 1", "points_only": True}
    if args.stop is None:
        print(R.save(view, "nlf-l-app", arr, "camera", meta))
    print(f"{last} frames, median {np.nanmedian(arr['ms']):.1f} ms/frame, found {np.isfinite(arr['kp3d'][:, 0, 0]).mean():.1%}")


if __name__ == "__main__":
    main()
