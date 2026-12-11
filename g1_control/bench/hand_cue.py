"""Direct check of the hand-size depth cue: how far in front of the shoulder is the wrist (camera axis)?

python -m g1_control.bench.hand_cue SEQ:CAM:FRAMING [MODEL_RUN ...]
Compares, on scored frames with a detected hand, the wrist-minus-shoulder depth from each body model and from
WiLoR's hand size (rescaled per arm in the first 3 s against the body model, as process.hand_depth does), with
the ground truth. Reports mean absolute error and, for reaches towards the camera, the error and the share of
frames with the wrong sign."""
import argparse

import numpy as np

from . import process as Q
from .evaluate import load_stream
from .truth import ARM, Truth


def main(argv=None):
    a = argparse.ArgumentParser()
    a.add_argument("view")
    a.add_argument("runs", nargs="*", default=["mp-full", "ihmr2-calib-det", "nlf-l-calib"])
    args = a.parse_args(argv)
    seq, cam, framing = args.view.split(":")
    truth = Truth(seq, cam, framing)
    for name in args.runs:
        s, _ = load_stream(seq, cam, framing, name)
        w = s.meta.get("wilor")
        if w is None:
            raise SystemExit("no wilor.npz for this view")
        cs = Q.to_camera(s)
        hs = Q.hand_depth(s)
        rows = truth.align(s.frames)
        ok_rows = rows >= 0
        r = np.where(ok_rows, rows, 0)
        lines = []
        for a_, (sh, el, wr) in ARM.items():
            gt = truth.kp[r, wr, 2] - truth.kp[r, sh, 2]
            body = cs.kp3d[:, wr, 2] - cs.kp3d[:, sh, 2]
            hand = hs.kp3d[:, wr, 2] - hs.kp3d[:, sh, 2]
            changed = np.abs(hs.kp3d[:, wr, 2] - cs.kp3d[:, wr, 2]) > 1e-9      # frames where the cue applied
            m = ok_rows & truth.eval[r, a_] & changed & np.isfinite(body) & np.isfinite(hand)
            reach = m & (gt < -0.15)                     # wrist at least 15 cm in front of the shoulder
            lines.append((a_, m.sum(), np.abs(body - gt)[m].mean(), np.abs(hand - gt)[m].mean(),
                          reach.sum(), np.abs(body - gt)[reach].mean() if reach.any() else np.nan,
                          np.abs(hand - gt)[reach].mean() if reach.any() else np.nan,
                          (np.sign(body[reach] + 0.05) != -1).mean() if reach.any() else np.nan,
                          (np.sign(hand[reach] + 0.05) != -1).mean() if reach.any() else np.nan))
        print(f"{args.view} {name}")
        for a_, n, eb, eh, nr, ebr, ehr, sb, shh in lines:
            print(f"  {'left ' if a_ == 0 else 'right'} arm: {n} frames with a hand; wrist depth error body {eb * 100:.1f} cm,"
                  f" hand cue {eh * 100:.1f} cm | reaching ({nr} frames): body {ebr * 100:.1f} cm, hand {ehr * 100:.1f} cm;"
                  f" not in front: body {sb:.1%}, hand {shh:.1%}")


if __name__ == "__main__":
    main()
