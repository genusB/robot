"""MediaPipe Pose Landmarker on a benchmark view (tracker environment), configured as our tracker runs it.

python -m g1_control.bench.run_mediapipe SEQ CAM FRAMING --model full|heavy [--step 1]"""
import argparse
import time

import numpy as np

from . import frames as F
from . import runs as R

IDS = [11, 12, 13, 14, 15, 16, 23, 24]


def main(argv=None):
    a = argparse.ArgumentParser()
    a.add_argument("seq"); a.add_argument("cam"); a.add_argument("framing")
    a.add_argument("--model", default="full"); a.add_argument("--step", type=int, default=1)
    args = a.parse_args(argv)
    import mediapipe as mp
    from mediapipe.tasks import python as mp_tasks
    from mediapipe.tasks.python import vision
    path = R.ROOT / "models" / "mediapipe" / f"pose_landmarker_{args.model}.task"
    options = vision.PoseLandmarkerOptions(
        base_options=mp_tasks.BaseOptions(model_asset_path=str(path)),
        running_mode=vision.RunningMode.VIDEO, num_poses=1, min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5, min_tracking_confidence=0.5)
    landmarker = vision.PoseLandmarker.create_from_options(options)
    view = F.make_view(args.seq, args.cam, args.framing)
    rows = []
    for idx, img in F.iter_frames(view, step=args.step):
        t0 = time.perf_counter()
        res = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(img)),
                                          int(round(idx * 1000 / 30)))
        ms = (time.perf_counter() - t0) * 1000
        if res.pose_world_landmarks:
            w, l = res.pose_world_landmarks[0], res.pose_landmarks[0]
            res = ([[w[i].x, w[i].y, w[i].z] for i in IDS], [[l[i].x * F.OUT_W, l[i].y * F.OUT_H] for i in IDS],
                   [w[i].visibility for i in IDS])
        else:
            res = None
        rows.append((idx, res, ms))
    out = R.empty(len(rows))
    for k, (idx, res, ms) in enumerate(rows):
        out["frames"][k], out["ms"][k] = idx, ms
        if res is None:
            continue
        out["kp3d"][k], out["kp2d"][k], out["conf"][k] = res
    meta = {"model": path.name, "mode": "VIDEO", "step": args.step}
    print(R.save(view, f"mp-{args.model}", out, "world", meta))
    print(f"{len(rows)} frames, median {np.nanmedian(out['ms']):.1f} ms/frame (CPU), found {np.isfinite(out['kp3d'][:, 0, 0]).mean():.1%}")


if __name__ == "__main__":
    main()
