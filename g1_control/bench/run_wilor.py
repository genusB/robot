"""WiLoR hands on a benchmark view (tracker environment), for the hand-size depth cue.

python -m g1_control.bench.run_wilor SEQ CAM FRAMING
Saves wilor.npz next to the model runs: per frame up to two hands (person's left, right) with the wrist in the
camera frame computed with the view's calibrated focal length (not WiLoR's nominal one), the hand box and score.
The wrist distance assumes WiLoR's average hand size; process.hand_depth rescales it per operator."""
import argparse
import time

import numpy as np

from . import frames as F
from . import runs as R


def main(argv=None):
    a = argparse.ArgumentParser()
    a.add_argument("seq"); a.add_argument("cam"); a.add_argument("framing")
    a.add_argument("--confidence", type=float, default=0.3)
    args = a.parse_args(argv)
    import cv2
    import torch
    from skimage.filters import gaussian
    from wilor_mini.utils import utils

    from ..tracking.wilor_service import WilorModel
    torch.set_num_threads(2)            # it ran eight cores flat out otherwise
    cv2.setNumThreads(2)
    model = WilorModel("cuda", torch.float16)
    if model.model is None:
        raise SystemExit("MANO is missing")
    view = F.make_view(args.seq, args.cam, args.framing)
    K = view.K
    n = F.frame_count(view)
    frames = np.zeros(n, int)
    wrist = np.full((n, 2, 3), np.nan)       # person's left, right
    box = np.full((n, 2, 5), np.nan)
    ms = np.full(n, np.nan)
    k = -1
    for k, (idx, img) in enumerate(F.iter_frames(view)):
        frames[k] = idx
        t0 = time.perf_counter()
        hands = model.detect(img, args.confidence)
        best = {}
        for h in hands:
            side = 1 if h["right"] else 0
            if side not in best or h["confidence"] > best[side]["confidence"]:
                best[side] = h
        for side, h in best.items():
            b = np.array(h["box"], float)
            center = (b[2:4] + b[0:2]) / 2.0
            size = 2.5 * float((b[2:4] - b[0:2]).max())
            flip = not h["right"]
            image = img
            down = size / 256 / 2.0
            if down > 1.1:
                image = gaussian(image, sigma=(down - 1) / 2, channel_axis=2, preserve_range=True)
            patch, _ = utils.generate_image_patch_cv2(image, center[0], center[1], size, size, 256, 256, flip, 1.0, 0,
                                                      border_mode=cv2.BORDER_CONSTANT)
            with torch.no_grad():
                batch = torch.from_numpy(np.ascontiguousarray(patch[None])).to("cuda", dtype=torch.float16)
                out = {kk: v.float().cpu().numpy() for kk, v in model.model(batch).items()}
            points = out["pred_keypoints_3d"][0]
            cam = out["pred_cam"][0].copy()
            if flip:
                points[:, 0] = -points[:, 0]
                cam[1] = -cam[1]
            bs = size * cam[0] + 1e-9
            # WiLoR's crop camera to the full image (as HaMeR's cam_crop_to_full), with the true focal length
            # and principal point instead of the nominal 5000 px and the image centre
            t = np.array([2 * (center[0] - K[0, 2]) / bs + cam[1], 2 * (center[1] - K[1, 2]) / bs + cam[2],
                          2 * K[0, 0] / bs])
            wrist[k, side] = points[0] + t
            box[k, side] = [*b, h["confidence"]]
        ms[k] = (time.perf_counter() - t0) * 1000
    keep = slice(0, k + 1)
    path = R.view_dir(view)
    path.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path / "wilor.npz", frames=frames[keep], wrist=wrist[keep], box=box[keep], ms=ms[keep])
    print(path / "wilor.npz", f"{k + 1} frames, median {np.nanmedian(ms):.1f} ms/frame, "
          f"left {np.isfinite(wrist[keep, 0, 0]).mean():.1%} right {np.isfinite(wrist[keep, 1, 0]).mean():.1%}")


if __name__ == "__main__":
    main()
