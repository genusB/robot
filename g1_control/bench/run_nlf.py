"""NLF on a benchmark view (tracker environment: torch + torchvision).

python -m g1_control.bench.run_nlf SEQ CAM FRAMING --model l|s --intr calib|default [--step 1]
Saves nlf-<model>-<intr> (parametric SMPL joints) and nlf-<model>-<intr>-np (the network's own points, which
carry its uncertainties). Boxes from NLF's built-in detector are saved too; other models reuse them."""
import argparse
import time

import numpy as np
import torch
import torchvision  # noqa: F401  (registers the ops the TorchScript file uses)

from . import frames as F
from . import runs as R

MODELS = {"l": "models/nlf/nlf_l_multi_0.3.2.patch6.torchscript", "s": "models/nlf/nlf_s_multi_0.2.2.patch2.torchscript"}
SMPL = [16, 17, 18, 19, 20, 21, 1, 2]       # L/R shoulder, elbow, wrist, hip in SMPL's 24 joints


def main(argv=None):
    a = argparse.ArgumentParser()
    a.add_argument("seq"); a.add_argument("cam"); a.add_argument("framing")
    a.add_argument("--model", default="l"); a.add_argument("--intr", default="calib")
    a.add_argument("--step", type=int, default=1); a.add_argument("--batch", type=int, default=8)
    args = a.parse_args(argv)
    view = F.make_view(args.seq, args.cam, args.framing)
    model = torch.jit.load(str(R.ROOT / MODELS[args.model])).cuda().eval()
    K = torch.tensor(view.K, dtype=torch.float32, device="cuda")[None]
    n = len(range(0, int(F.frame_count(view)), args.step))
    par, npar = R.empty(n), R.empty(n)
    prev = None
    stream = F.iter_frames(view, step=args.step)
    with torch.inference_mode():
        for s in range(0, n, args.batch):
            chunk = [c for _, c in zip(range(args.batch), stream)]
            if not chunk:
                break
            x = torch.from_numpy(np.stack([img for _, img in chunk])).permute(0, 3, 1, 2).cuda()
            kw = {"intrinsic_matrix": K.repeat(len(chunk), 1, 1)} if args.intr == "calib" else {"default_fov_degrees": 55.0}
            torch.cuda.synchronize(); t0 = time.perf_counter()
            out = model.detect_smpl_batched(x, **kw)
            torch.cuda.synchronize(); ms = (time.perf_counter() - t0) * 1000 / len(chunk)
            for b, (idx, _) in enumerate(chunk):
                k = s + b
                for arr in (par, npar):
                    arr["frames"][k], arr["ms"][k] = idx, ms
                if "boxes" not in out:          # no one in the whole batch
                    continue
                boxes = out["boxes"][b].cpu().numpy()
                if len(boxes) == 0:
                    continue
                # one operator: the most confident large box, preferring the one nearest the previous box
                score = boxes[:, 4] * np.sqrt(boxes[:, 2] * boxes[:, 3])
                if prev is not None:
                    c = boxes[:, :2] + boxes[:, 2:4] / 2
                    score = score / (1 + np.linalg.norm(c - prev, axis=1) / 200)
                i = int(np.argmax(score))
                prev = boxes[i, :2] + boxes[i, 2:4] / 2
                box = np.r_[boxes[i, :2], boxes[i, :2] + boxes[i, 2:4], boxes[i, 4]]
                unc = out["joint_uncertainties"][b][i].cpu().numpy()[SMPL]
                for arr, k3, k2 in ((par, "joints3d", "joints2d"), (npar, "joints3d_nonparam", "joints2d_nonparam")):
                    arr["kp3d"][k] = out[k3][b][i].cpu().numpy()[SMPL] / 1000.0
                    arr["kp2d"][k] = out[k2][b][i].cpu().numpy()[SMPL]
                    arr["unc"][k] = unc
                    arr["box"][k] = box
    last = s + len(chunk)
    par, npar = ({k: v[:last] for k, v in arr.items()} for arr in (par, npar))
    meta = {"model": MODELS[args.model], "intrinsics": args.intr, "step": args.step, "batch": args.batch}
    name = f"nlf-{args.model}-{args.intr}"
    print(R.save(view, name, par, "camera", meta), R.save(view, name + "-np", npar, "camera", meta))
    print(f"{n} frames, median {np.nanmedian(par['ms']):.1f} ms/frame at batch {args.batch}, "
          f"found {np.isfinite(par['kp3d'][:, 0, 0]).mean():.1%}")


if __name__ == "__main__":
    main()
