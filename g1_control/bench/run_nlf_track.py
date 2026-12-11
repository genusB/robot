"""NLF in live mode on a benchmark view (tracker environment): one frame at a time, the person detector only once a
second, in between the box follows the previous frame's 2D keypoints (as InstantHMR's live pipeline does).

python -m g1_control.bench.run_nlf_track SEQ CAM FRAMING [--model l|s] [--every 30] [--intr calib|default]
Saves nlf-<m>-track (SMPL fit) and nlf-<m>-track-np (direct points), with the real per-frame time of each frame
(detector frames included) so the live-loop simulation can use it. Run with nothing else on the GPU."""
import argparse
import time

import numpy as np
import torch
import torchvision  # noqa: F401  (registers the ops the TorchScript model needs)

from . import frames as F
from . import runs as R
from .run_nlf import MODELS, SMPL

PAD = 0.2                     # box margin around the 2D keypoints' extent, per side, as a share of the extent


def keypoint_box(joints2d, conf):
    """x, y, w, h, score box around a person's 2D joints, padded and clipped to the frame."""
    lo, hi = joints2d.min(0), joints2d.max(0)
    size = hi - lo
    lo, hi = lo - PAD * size, hi + PAD * size
    lo = np.maximum(lo, 0)
    hi = np.minimum(hi, [F.OUT_W, F.OUT_H])
    return np.r_[lo, hi - lo, conf].astype(np.float32)


def pick(boxes, prev):
    """The operator: the most confident large box, preferring the one nearest the previous box (as run_nlf)."""
    score = boxes[:, 4] * np.sqrt(boxes[:, 2] * boxes[:, 3])
    if prev is not None:
        c = boxes[:, :2] + boxes[:, 2:4] / 2
        score = score / (1 + np.linalg.norm(c - prev, axis=1) / 200)
    return int(np.argmax(score))


def main(argv=None):
    a = argparse.ArgumentParser()
    a.add_argument("seq"); a.add_argument("cam"); a.add_argument("framing")
    a.add_argument("--model", default="l"); a.add_argument("--intr", default="calib")
    a.add_argument("--every", type=int, default=30, help="run the detector every N frames")
    a.add_argument("--stop", type=int, default=None, help="last frame (a quick test; nothing is saved)")
    a.add_argument("--points", action="store_true",
                   help="ask NLF for the 24 SMPL joints only (its direct points), skipping the 1048-point SMPL fit")
    args = a.parse_args(argv)
    view = F.make_view(args.seq, args.cam, args.framing)
    model = torch.jit.load(str(R.ROOT / MODELS[args.model])).cuda().eval()
    K = torch.tensor(view.K, dtype=torch.float32, device="cuda")[None]
    kw = {"intrinsic_matrix": K} if args.intr == "calib" else {"default_fov_degrees": 55.0}
    if args.points:
        # the SMPL path's query weights: the last 24 of its 1048 points are the SMPL joints (checked: same output
        # as joints3d_nonparam within 1.2 mm)
        joints = slice(-24, None)
        W = {"w_tensor": model.parametric_w_tensor_smpl[joints], "b_tensor": model.parametric_b_tensor_smpl[joints],
             "w_tensor_flipped": model.parametric_w_tensor_flipped_smpl[joints],
             "b_tensor_flipped": model.parametric_b_tensor_flipped_smpl[joints]}
    n = int(F.frame_count(view))
    par, npar = R.empty(n), R.empty(n)
    detected = np.zeros(n, bool)
    box = None                  # current x, y, w, h, score
    prev_c = None
    k = -1
    with torch.inference_mode():
        for k, (idx, img) in enumerate(F.iter_frames(view, stop=args.stop)):
            for arr in (par, npar):
                arr["frames"][k] = idx
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            x = torch.from_numpy(img).permute(2, 0, 1)[None].cuda()
            detect = box is None or k % args.every == 0
            if detect and args.points:
                out = model.detect_poses_batched(x, W, num_aug=1, **kw)
            elif detect:
                out = model.detect_smpl_batched(x, **kw)
            if detect:
                i = None
                if "boxes" in out and len(out["boxes"][0]):
                    boxes = out["boxes"][0].cpu().numpy()
                    i = pick(boxes, prev_c)
                    box = boxes[i]
            else:
                b = [torch.from_numpy(box[None]).cuda()]
                out = (model.estimate_poses_batched(x, b, W, num_aug=1, **kw) if args.points
                       else model.estimate_smpl_batched(x, b, **kw))
                i = 0
            if i is not None and args.points:
                j3 = j3n = out["poses3d"][0][i]
                j2 = j2n = out["poses2d"][0][i]
                res = [t.cpu().numpy() for t in (j3, j3n, j2, j2n, out["uncertainties"][0][i])]
            elif i is not None:
                j3, j3n = out["joints3d"][0][i], out["joints3d_nonparam"][0][i]
                j2, j2n = out["joints2d"][0][i], out["joints2d_nonparam"][0][i]
                unc = out["joint_uncertainties"][0][i]
                res = [t.cpu().numpy() for t in (j3, j3n, j2, j2n, unc)]
            else:
                res = None
            torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) * 1000
            par["ms"][k] = npar["ms"][k] = ms
            detected[k] = detect
            if res is None:
                box = None
                continue
            j3, j3n, j2, j2n, unc = res
            xyxy = np.r_[box[:2], box[:2] + box[2:4], box[4]]
            for arr, a3, a2 in ((par, j3, j2), (npar, j3n, j2n)):
                arr["kp3d"][k] = a3[SMPL] / 1000.0
                arr["kp2d"][k] = a2[SMPL]
                arr["unc"][k] = unc[SMPL]
                arr["box"][k] = xyxy
            # the next frame's box follows this frame's keypoints (all 24 SMPL joints, model's own estimate)
            box = keypoint_box(j2, float(box[4]))
            prev_c = box[:2] + box[2:4] / 2
    last = k + 1
    par, npar = ({kk: v[:last] for kk, v in arr.items()} for arr in (par, npar))
    meta = {"model": MODELS[args.model], "intrinsics": args.intr, "detector_every": args.every, "pad": PAD,
            "mode": "live, batch 1", "points_only": args.points}
    name = (f"nlf-{args.model}-" + ("points" if args.points else "track") + ("" if args.every == 1 else f"{args.every}")
            + ("" if args.intr == "calib" else "-default"))
    if args.stop is None and args.points:
        print(R.save(view, name, npar, "camera", meta))
    elif args.stop is None:
        print(R.save(view, name, par, "camera", meta), R.save(view, name + "-np", npar, "camera", meta))
    else:
        from .truth import Truth, directions
        from .metrics import angle
        t = Truth(args.seq, args.cam, args.framing)
        rows = t.align(npar["frames"])
        ok = rows >= 0
        e = angle(directions(npar["kp3d"][ok]), t.dirs[rows[ok]])
        m = t.eval[rows[ok]][..., None].repeat(2, -1) & np.isfinite(e)
        print(f"test: arm error mean {e[m].mean():.1f} on {m.sum()} segments")
    d = detected[:last]
    print(f"{last} frames, median {np.nanmedian(par['ms']):.1f} ms/frame (tracked {np.nanmedian(par['ms'][:last][~d]):.1f},"
          f" detector frames {np.nanmedian(par['ms'][:last][d]):.1f}), found {np.isfinite(par['kp3d'][:, 0, 0]).mean():.1%}")


if __name__ == "__main__":
    main()
