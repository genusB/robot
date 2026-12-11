"""Score every saved model run with every processing pipeline (benchmark environment: SciPy, MuJoCo, teleop).

python -m g1_control.bench.evaluate [--views SEQ:CAM:FRAMING ...] [--variants PATTERN ...] [--pipelines PATTERN ...]
                                    [--fit] [--jobs 10]
Results: data/bench_runs/results.jsonl (one line per view x model run x pipeline); finished lines are skipped."""
import argparse
import fnmatch
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from . import metrics as M
from . import process as Q
from . import runs as R

VIEWS = ["161021_hands2:00_00:waist", "171204_pose3:00_00:waist", "171026_pose3:00_25:waist", "171204_pose3:00_00:full", "171026_pose3:00_25:full"]
DEPLOYED = {"interval_deg": 10.0, "smoothing_s": 0.25, "hand_interval": 40, "depth_fix": 0}


def live_ms(variant):
    """Median batch-1 latency measured by timing.py for this run's model (None if not measured yet)."""
    path = R.RUNS / "timing.jsonl"
    if not path.exists():
        return None
    key = ("nlf-l-points" if variant == "nlf-l-points" else "nlf-l" if variant.startswith("nlf-l") else
           "nlf-s" if variant.startswith("nlf-s") else variant[:5] if variant.startswith("ihmr") else variant)
    ms = None
    for line in open(path):
        r = json.loads(line)
        if r["model"] == key and ms is None:
            ms = r["median_ms"]                  # the first measurement (idle machine) is the one scored
    return ms


def pipelines(stream, fit=False):
    """Named processing pipelines: none, the deployed stabiliser, filter sweeps, a validity gate, DepthFix and
    (with fit) the per-frame temporal fit. Gate thresholds use the model's own signal when it has one."""
    g = {}
    if np.isfinite(stream.unc).any():
        g["max_unc"] = float(np.nanpercentile(stream.unc[:, :6], 97))      # NLF: reject its worst 3 %
    p = {"raw": [], "deployed": [(Q.stabilizer, {"settings": DEPLOYED})],
         "median+lp0.25": [(Q.stabilizer, {"settings": {**DEPLOYED, "interval_deg": 0.0}})],
         "median+lp0.1": [(Q.stabilizer, {"settings": {**DEPLOYED, "interval_deg": 0.0, "smoothing_s": 0.1}})]}
    for tau in (0.033, 0.067, 0.1, 0.2, 0.3):
        p[f"lp{tau:g}"] = [(Q.low_pass, {"tau": tau})]
    for mc, beta in ((0.3, 0.3), (0.5, 0.3), (0.7, 0.3), (0.5, 0.5), (1.0, 0.3), (2.0, 0.3), (1.0, 0.0),
                     (1.0, 1.0), (0.5, 1.0)):
        p[f"1euro{mc:g}/{beta:g}"] = [(Q.one_euro, {"min_cutoff": mc, "beta": beta})]
    p["gate"] = [(Q.gate, g)]
    p["gate+lp0.1"] = [(Q.gate, g), (Q.low_pass, {"tau": 0.1})]
    p["gate+1euro0.5/0.3"] = [(Q.gate, g), (Q.one_euro, {"min_cutoff": 0.5, "beta": 0.3})]
    # freeze an arm whose shoulder, elbow or wrist the model itself places at the image border (left the picture)
    p["edge"] = [Q.edge]
    EDGE_FILTERS = ((0.2, 0.3), (0.3, 0.1), (0.3, 0.3), (0.5, 0.3), (0.7, 0.3), (0.5, 0.5), (1.0, 0.3), (2.0, 0.3))
    for mc, beta in EDGE_FILTERS:
        p[f"edge+1euro{mc:g}/{beta:g}"] = [Q.edge, (Q.one_euro, {"min_cutoff": mc, "beta": beta})]
    for tau in (0.1, 0.15, 0.2, 0.3):
        p[f"edge+lp{tau:g}"] = [Q.edge, (Q.low_pass, {"tau": tau})]
    p["edge+deployed"] = [Q.edge, (Q.stabilizer, {"settings": DEPLOYED})]
    # the live app as deployed: visibility hold, then the stabiliser
    p["visible+deployed"] = [Q.visible, (Q.stabilizer, {"settings": DEPLOYED})]
    if stream.space == "world" or stream.meta.get("variant", "").endswith("-np"):
        p["depthfix"] = [Q.depth_fix]
        p["depthfix+deployed"] = [Q.depth_fix, (Q.stabilizer, {"settings": DEPLOYED})]
        p["depthfix+lp0.1"] = [Q.depth_fix, (Q.low_pass, {"tau": 0.1})]
    if stream.meta.get("wilor") is not None:
        p["hand"] = [Q.hand_depth]
        p["hand-noelbow"] = [(Q.hand_depth, {"elbow": False})]
        p["hand0.5"] = [(Q.hand_depth, {"weight": 0.5})]
        p["hand+lp0.1"] = [Q.hand_depth, (Q.low_pass, {"tau": 0.1})]
        p["hand+deployed"] = [Q.hand_depth, (Q.stabilizer, {"settings": DEPLOYED})]
    # the same on the live loop: the model's measured latency on this laptop decides which frames it sees and when
    ms = live_ms(stream.meta.get("variant", ""))
    if stream.meta.get("mode") == "live, batch 1":
        ms = stream.meta["ms"]                       # recorded frame by frame in live mode
    if ms is not None:
        rt = (Q.realtime, {"ms": ms})
        p["live"] = [rt]
        p["live+edge"] = [rt, Q.edge]
        for mc, beta in EDGE_FILTERS:
            p[f"live+edge+1euro{mc:g}/{beta:g}"] = [rt, Q.edge, (Q.one_euro, {"min_cutoff": mc, "beta": beta})]
        for tau in (0.1, 0.15, 0.2, 0.3):
            p[f"live+edge+lp{tau:g}"] = [rt, Q.edge, (Q.low_pass, {"tau": tau})]
        p["live+deployed"] = [rt, (Q.stabilizer, {"settings": DEPLOYED})]
        p["live+visible+deployed"] = [rt, Q.visible, (Q.stabilizer, {"settings": DEPLOYED})]
        p["live+edge+deployed"] = [rt, Q.edge, (Q.stabilizer, {"settings": DEPLOYED})]
    if fit:
        p["fit"] = [Q.temporal_fit]
        p["fit+lp0.1"] = [Q.temporal_fit, (Q.low_pass, {"tau": 0.1})]
        p["fit+gate+lp0.1"] = [Q.temporal_fit, (Q.gate, g), (Q.low_pass, {"tau": 0.1})]
    return p


def load_stream(seq, cam, framing, variant):
    d = R.load(seq, cam, framing, variant)
    wpath = R.RUNS / f"{seq}_{cam}_{framing}" / "wilor.npz"
    wilor = dict(np.load(wpath)) if wpath.exists() else None
    return Q.Stream(d["frames"], d["kp3d"], d["kp2d"], d["conf"], d["unc"], d["space"], d["K"],
                    {**d["meta"], "free_bones": True, "variant": variant, "wilor": wilor, "ms": d["ms"]}), d


_TRUTH = {}


def job(view, variant, wanted, fit):
    """All wanted pipelines for one model run (in a worker process)."""
    from .truth import Truth
    seq, cam, framing = view.split(":")
    if view not in _TRUTH:
        _TRUTH[view] = Truth(seq, cam, framing)
    truth = _TRUTH[view]
    stream, d = load_stream(seq, cam, framing, variant)
    rows = truth.align(stream.frames)
    out = []
    for pname, steps in pipelines(stream, fit).items():
        if pname not in wanted:
            continue
        t0 = time.perf_counter()
        est, held = Q.chain(stream, steps)
        res = M.score(truth, rows, est, held)
        if pname.startswith("live"):
            res["live_ms"] = (float(np.nanmedian(d["ms"])) if stream.meta.get("mode") == "live, batch 1"
                              else live_ms(variant))
        res.update(view=view, variant=variant, pipeline=pname, model_ms=float(np.nanmedian(d["ms"])),
                   model_ms_p95=float(np.nanpercentile(d["ms"], 95)), eval_s=time.perf_counter() - t0)
        out.append(res)
    return out


def main(argv=None):
    a = argparse.ArgumentParser()
    a.add_argument("--views", nargs="*", default=VIEWS)
    a.add_argument("--variants", nargs="*", default=["*"])
    a.add_argument("--pipelines", nargs="*", default=["*"])
    a.add_argument("--fit", action="store_true")
    a.add_argument("--jobs", type=int, default=10)
    a.add_argument("--out", default=str(R.RUNS / "results.jsonl"))
    args = a.parse_args(argv)
    done = set()
    try:
        for line in open(args.out):
            r = json.loads(line)
            done.add((r["view"], r["variant"], r["pipeline"]))
    except FileNotFoundError:
        pass
    tasks = []
    for v in args.views:
        seq, cam, framing = v.split(":")
        for name in R.variants(seq, cam, framing):
            if not any(fnmatch.fnmatch(name, p) for p in args.variants):
                continue
            stream, _ = load_stream(seq, cam, framing, name)
            wanted = [p for p in pipelines(stream, args.fit)
                      if any(fnmatch.fnmatch(p, q) for q in args.pipelines) and (v, name, p) not in done]
            if wanted:
                tasks.append((v, name, wanted))
    print(f"{len(tasks)} runs to score, {sum(len(t[2]) for t in tasks)} pipelines", flush=True)
    with open(args.out, "a") as fh, ProcessPoolExecutor(args.jobs) as pool:
        futures = {pool.submit(job, v, n, w, args.fit): (v, n) for v, n, w in tasks}
        for f in as_completed(futures):
            v, n = futures[f]
            try:
                results = f.result()
            except Exception as e:      # keep going; report which run failed
                print(f"FAILED {v} {n}: {e!r}", flush=True)
                continue
            for res in results:
                fh.write(json.dumps(res) + "\n")
            fh.flush()
            raw = next((r for r in results if r["pipeline"] == "raw"), results[0])
            print(f"{v:26s} {n:26s} {len(results):2d} pipelines; raw mean {raw['err_mean']:.1f} p95 {raw['err_p95']:.1f} "
                  f"sign {raw['reach_sign_err']:.3f}", flush=True)


if __name__ == "__main__":
    main()
