"""Tables from data/bench_runs/results.jsonl.

python -m g1_control.bench.report [--framing waist] [--smooth 0.3] [--test-views VIEW ...] [--prefix edge]

Model comparison at equal smoothness: for each model run, the processing pipeline is chosen on one sequence (the
lowest robot p95 error among pipelines whose robot arm acceleration is at most --smooth deg/frame^2) and scored
on the other sequence; the two held-out scores are averaged. This keeps filter tuning from flattering a model."""
import argparse
import json
from collections import defaultdict

import numpy as np

from . import runs as R

COLS = [("err_mean", "dir err mean", 1), ("err_p95", "dir err p95", 1), ("reach_sign_err", "towards/away wrong", 3),
        ("reach_fore_err_mean", "reach fwd err", 1), ("bursts_per_min", "bursts/min", 1), ("accel_deg", "accel", 2),
        ("still_spread_deg", "still spread", 2), ("lag_ms", "lag ms", 0), ("robot_err_mean", "robot err", 1),
        ("robot_err_p95", "robot p95", 1), ("robot_accel_deg", "robot accel", 2), ("coverage", "coverage", 3),
        ("held_frac", "frozen in view", 3), ("follows_out_of_view", "follows out of view", 2),
        ("live_ms", "model ms (live)", 0)]


def load(path):
    rows = [json.loads(line) for line in open(path)]
    by = defaultdict(dict)                       # (variant) -> {(view, pipeline): row}
    for r in rows:
        by[r["variant"]][(r["view"], r["pipeline"])] = r
    return rows, by


def fmt(v, nd):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "-"
    return f"{v:.{nd}f}"


def table(lines, header):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in line) + " |" for line in lines]
    return "\n".join(out)


def mean_over(rs, key):
    vals = [r[key] for r in rs if r.get(key) is not None and np.isfinite(r[key])]
    return float(np.mean(vals)) if vals else np.nan


def main(argv=None):
    a = argparse.ArgumentParser()
    a.add_argument("--framing", default="waist")
    a.add_argument("--smooth", type=float, default=0.3)
    a.add_argument("--results", default=str(R.RUNS / "results.jsonl"))
    a.add_argument("--select", default="robot_err_p95")
    a.add_argument("--test-views", nargs="*", default=None, help="score only on these views (selection still uses the others)")
    a.add_argument("--prefix", default="", help="only pipelines starting with this, e.g. edge")
    a.add_argument("--variants", nargs="*", default=None)
    args = a.parse_args(argv)
    rows, by = load(args.results)
    if args.variants:
        by = {k: v for k, v in by.items() if k in args.variants}
    views = sorted({r["view"] for r in rows if r["view"].endswith(":" + args.framing)})
    print(f"Views: {', '.join(views)}\n")

    def per_pipeline(variant, pipeline):
        rs = [by[variant].get((v, pipeline)) for v in views]
        return rs if all(rs) else None

    # 1. raw model output, and the deployed stabiliser, averaged over the views
    for title, pipe in (("Raw model output (no processing)", "raw"), ("With the deployed stabiliser", "deployed")):
        lines = []
        for variant in sorted(by):
            rs = per_pipeline(variant, pipe)
            if rs:
                lines.append([variant] + [fmt(mean_over(rs, k), nd) for k, _, nd in COLS])
        lines.sort(key=lambda l: float(l[COLS.index(next(c for c in COLS if c[0] == "robot_err_p95")) + 1])
                   if l[COLS.index(next(c for c in COLS if c[0] == "robot_err_p95")) + 1] != "-" else 1e9)
        print(f"### {title}\n\n" + table(lines, ["model run"] + [c[1] for c in COLS]) + "\n")

    # 2. equal smoothness, pipeline chosen on the other view
    lines = []
    for variant in sorted(by):
        held_out = []
        chosen = []
        tests = [v for v in views if args.test_views is None or v in args.test_views]
        for test in tests:
            others = [v for v in views if v != test]
            if not others:
                continue
            cands = defaultdict(list)
            for (v, p), r in by[variant].items():
                if v in others and p.startswith(args.prefix):
                    cands[p].append(r)
            ok = {p: mean_over(rs, args.select) for p, rs in cands.items()
                  if len(rs) == len(others) and mean_over(rs, "robot_accel_deg") <= args.smooth}
            if not ok:
                continue
            best = min(ok, key=ok.get)
            r = by[variant].get((test, best))
            if r:
                held_out.append(r)
                chosen.append(best)
        if len(held_out) == len(tests):
            lines.append([variant, " / ".join(chosen)] + [fmt(mean_over(held_out, k), nd) for k, _, nd in COLS])
    key = 2 + [c[0] for c in COLS].index("robot_err_p95")
    lines.sort(key=lambda l: float(l[key]) if l[key] != "-" else 1e9)
    print(f"### Equal smoothness (robot arm acceleration <= {args.smooth} deg/frame^2), pipeline chosen on the other "
          f"sequence by {args.select}\n\n" + table(lines, ["model run", "pipeline (per held-out view)"] + [c[1] for c in COLS]) + "\n")

    # 3. every pipeline for the best few model runs
    top = [l[0] for l in lines[:3]]
    for variant in top:
        plines = []
        for pipe in sorted({p for (_, p) in by[variant]}):
            rs = per_pipeline(variant, pipe)
            if rs:
                plines.append([pipe] + [fmt(mean_over(rs, k), nd) for k, _, nd in COLS])
        print(f"### All pipelines for {variant}\n\n" + table(plines, ["pipeline"] + [c[1] for c in COLS]) + "\n")


if __name__ == "__main__":
    main()
