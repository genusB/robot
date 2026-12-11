"""InstantHMR on a benchmark view (benchmark environment: onnxruntime-gpu 1.26, Python 3.14).

python -m g1_control.bench.run_instanthmr SEQ CAM FRAMING --variants fit2:calib:det fit2:default:det ...
Each variant is FIT:INTRINSICS:BOX[:FILTER] with FIT 0 (network only), 1 or 2 (kinematic fit on 1 or 2 crops),
INTRINSICS calib (the view's true focal length) or default (InstantHMR's fallback), BOX det or steady, and FILTER
none, one-euro or alpha-beta (InstantHMR's own pose filter). All variants run in one pass over the video.
Person boxes come from NLF-L's detector run on the same view (nlf-l-calib), like any detector would give them;
"steady" replaces them with a slow envelope (the last 0.5 s of boxes, then smoothed with a 0.5 s time constant)."""
import argparse
import sys
import time

import numpy as np

from . import frames as F
from . import runs as R

sys.path.insert(0, str(R.ROOT / "third_party" / "InstantHMR"))
IDS = [5, 6, 7, 8, 62, 41, 9, 10]          # MHR70: L/R shoulder, elbow, wrist (62 left, 41 right), hip


def steady_boxes(box, frames, fps=30.0, window_s=0.5, tau_s=0.5):
    out = np.full_like(box, np.nan)
    state = None
    hist = []
    for k in range(len(box)):
        if np.isfinite(box[k, 0]):
            hist.append((frames[k], box[k, :4]))
        hist = [(f, b) for f, b in hist if frames[k] - f <= window_s * fps]
        if not hist:
            continue
        b = np.array([h[1] for h in hist])
        env = np.r_[b[:, :2].min(0), b[:, 2:].max(0)]
        dt = (frames[k] - frames[k - 1]) / fps if k else 1 / fps
        state = env if state is None else state + (1 - np.exp(-dt / tau_s)) * (env - state)
        out[k, :4], out[k, 4] = state, box[k, 4] if np.isfinite(box[k, 4]) else 0.5
    return out


def main(argv=None):
    a = argparse.ArgumentParser()
    a.add_argument("seq"); a.add_argument("cam"); a.add_argument("framing")
    a.add_argument("--variants", nargs="+", default=["fit2:calib:det"])
    a.add_argument("--size", default="medium")
    args = a.parse_args(argv)
    from instanthmr.inference import InstantHMR
    from instanthmr.pipeline import keypoint_box
    from instanthmr.smoothing import PoseFilter
    view = F.make_view(args.seq, args.cam, args.framing)
    det = R.load(args.seq, args.cam, args.framing, "nlf-l-calib")
    boxes = {"det": det["box"], "steady": steady_boxes(det["box"], det["frames"])}
    by_frame = {k: {int(f): b for f, b in zip(det["frames"], v)} for k, v in boxes.items()}
    models, specs = {}, []
    for v in args.variants:
        parts = v.split(":")
        fit, intr, box = int(parts[0][3:]), parts[1], parts[2]
        filt = parts[3] if len(parts) > 3 else "none"
        name = f"instanthmr-{args.size}" + (f"-fit{fit}" if fit else "") + ".onnx"
        key = (name, filt)
        if key not in models:
            models[key] = InstantHMR(str(R.ROOT / "models" / "instanthmr" / name),
                                     body_path=str(R.ROOT / "models" / "instanthmr" / "mhr-body.onnx"), device="cuda",
                                     pose_filter=PoseFilter(filt) if filt != "none" else None)
        if filt != "none" and sum(1 for s in specs if (s["name"], s["filter"]) == key) > 0:
            raise SystemExit("one filtered variant per model graph (the filter keeps state)")
        variant = f"ihmr{fit}-{intr}-{box}" + (f"-{filt}" if filt != "none" else "")
        specs.append({"variant": variant, "name": name, "filter": filt, "intr": intr, "box": box, "key": key,
                      "out": R.empty(int(F.frame_count(view))), "prev": None})
    k = -1
    for k, (idx, img) in enumerate(F.iter_frames(view)):
        for s in specs:
            out = s["out"]
            out["frames"][k] = idx
            if s["box"] == "track":
                # InstantHMR's live mode: the detector once a second (or when lost), in between the box follows
                # the previous frame's 2D keypoints
                b = by_frame["det"].get(idx) if (s["prev"] is None or idx % 30 == 0) else s["prev"]
            else:
                b = by_frame[s["box"]].get(idx)
            if b is None or not np.isfinite(b[0]):
                s["prev"] = None
                continue
            m = models[s["key"]]
            focal = float(view.K[0, 0]) if s["intr"] == "calib" else None
            t0 = time.perf_counter()
            p = m.predict(img, [b[:4]], [float(b[4])], focal=focal, timestamp=idx / 30.0)[0]
            out["ms"][k] = (time.perf_counter() - t0) * 1000
            out["kp3d"][k] = p.joints_3d_cam[IDS]
            out["kp2d"][k] = p.joints_2d[IDS]
            out["box"][k] = b
            out["conf"][k] = float(b[4])
            if s["box"] == "track":
                s["prev"] = np.r_[keypoint_box(p.joints_2d, F.OUT_W, F.OUT_H), b[4]]
    for s in specs:
        out = {key: v[:k + 1] for key, v in s["out"].items()}
        m = models[s["key"]]
        focal = float(view.K[0, 0]) if s["intr"] == "calib" else None
        meta = {"model": s["name"], "provider": m.provider, "focal_used": m.focal_px(F.OUT_H, F.OUT_W, focal),
                "intrinsics": s["intr"], "box": s["box"], "filter": s["filter"]}
        print(R.save(view, s["variant"], out, "camera", meta))
        print(f"  {s['variant']}: {k + 1} frames, median {np.nanmedian(out['ms']):.1f} ms/frame on {m.provider}, "
              f"found {np.isfinite(out['kp3d'][:, 0, 0]).mean():.1%}")


if __name__ == "__main__":
    main()
