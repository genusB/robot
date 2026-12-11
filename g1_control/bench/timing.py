"""Per-frame latency of a model on this laptop, one frame at a time as in live use (frames preloaded, so video
decoding is not counted). Run with nothing else on the GPU.

python -m g1_control.bench.timing MODEL [--frames 300]
MODEL: mp-full, mp-heavy (tracker env), nlf-l, nlf-s, nlf-l-points (tracker env), ihmr0, ihmr1, ihmr2 (benchmark env)."""
import argparse
import json
import sys
import time

import numpy as np

from . import frames as F
from . import runs as R


def main(argv=None):
    a = argparse.ArgumentParser()
    a.add_argument("model")
    a.add_argument("--frames", type=int, default=300)
    a.add_argument("--view", default="171204_pose3:00_00:waist")
    args = a.parse_args(argv)
    seq, cam, framing = args.view.split(":")
    view = F.make_view(seq, cam, framing)
    imgs = [img for _, img in F.iter_frames(view, start=1500, stop=1500 + args.frames)]
    box = np.array([300, 40, 980, 720], np.float32)
    times = []
    if args.model.startswith("mp-"):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_tasks
        from mediapipe.tasks.python import vision
        path = R.ROOT / "models" / "mediapipe" / f"pose_landmarker_{args.model[3:]}.task"
        lm = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=mp_tasks.BaseOptions(model_asset_path=str(path)), running_mode=vision.RunningMode.VIDEO,
            num_poses=1))
        for i, img in enumerate(imgs):
            t0 = time.perf_counter()
            lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(img)), i * 33)
            times.append(time.perf_counter() - t0)
    elif args.model.startswith("nlf-"):
        import torch
        import torchvision  # noqa: F401
        from .run_nlf import MODELS
        points = args.model.endswith("-points")             # 24 joints only, no SMPL fit (run_nlf_track --points)
        m = torch.jit.load(str(R.ROOT / MODELS[args.model[4:5]])).cuda().eval()
        K = torch.tensor(view.K, dtype=torch.float32, device="cuda")[None]
        J = slice(-24, None)
        W = {"w_tensor": m.parametric_w_tensor_smpl[J], "b_tensor": m.parametric_b_tensor_smpl[J],
             "w_tensor_flipped": m.parametric_w_tensor_flipped_smpl[J],
             "b_tensor_flipped": m.parametric_b_tensor_flipped_smpl[J]}
        with torch.inference_mode():
            for img in imgs:
                t0 = time.perf_counter()
                x = torch.from_numpy(img).permute(2, 0, 1)[None].cuda()
                if points:
                    out = m.detect_poses_batched(x, W, intrinsic_matrix=K, num_aug=1)
                    if "poses3d" in out and len(out["poses3d"][0]):
                        out["poses3d"][0].cpu()
                    torch.cuda.synchronize()
                    times.append(time.perf_counter() - t0)
                    continue
                out = m.detect_smpl_batched(x, intrinsic_matrix=K)
                if "joints3d" in out and len(out["joints3d"][0]):
                    out["joints3d"][0].cpu()
                torch.cuda.synchronize()
                times.append(time.perf_counter() - t0)
    elif args.model.startswith("ihmr"):
        sys.path.insert(0, str(R.ROOT / "third_party" / "InstantHMR"))
        from instanthmr.inference import InstantHMR
        fit = int(args.model[4:])
        name = "instanthmr-medium" + (f"-fit{fit}" if fit else "") + ".onnx"
        m = InstantHMR(str(R.ROOT / "models" / "instanthmr" / name),
                       body_path=str(R.ROOT / "models" / "instanthmr" / "mhr-body.onnx"), device="cuda")
        for img in imgs:
            t0 = time.perf_counter()
            m.predict(img, [box], focal=float(view.K[0, 0]))
            times.append(time.perf_counter() - t0)
    else:
        raise SystemExit(f"unknown model {args.model}")
    t = np.array(times[20:]) * 1000          # skip warm-up
    res = {"model": args.model, "frames": len(t), "median_ms": float(np.median(t)), "p95_ms": float(np.percentile(t, 95)),
           "fps": float(1000 / np.median(t))}
    print(json.dumps(res))
    with open(R.RUNS / "timing.jsonl", "a") as fh:
        fh.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main()
