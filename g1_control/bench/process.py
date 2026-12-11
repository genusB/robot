"""Processing between a model's raw joints and the arm directions the retargeter gets. All causal.

Each step takes a Stream (raw joints and the model's own signals, frame by frame) and returns arm directions
(N, 2, 2, 3) plus a "held" flag (N, 2) for frames where an arm was frozen. The deployed pipeline is
`stabilizer` with teleop's default settings.
"""
import math
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares

from .. import teleop as T
from ..tracking.retarget import OneEuro
from .truth import ARM, directions, unit

MP_IDS = [11, 12, 13, 14, 15, 16, 23, 24]


@dataclass
class Stream:
    frames: np.ndarray            # (N,) HD frame index (30 fps)
    kp3d: np.ndarray              # (N, 8, 3)
    kp2d: np.ndarray              # (N, 8, 2)
    conf: np.ndarray              # (N, 8)
    unc: np.ndarray               # (N, 8)
    space: str                    # "camera" or "world"
    K: np.ndarray
    meta: dict = field(default_factory=dict)

    @property
    def t(self):
        return self.frames / 30.0

    @property
    def found(self):
        return np.isfinite(self.kp3d).all((1, 2))


def angle(a, b):
    return np.degrees(np.arccos(np.clip(np.sum(unit(a) * unit(b), -1), -1, 1)))


# ---------------------------------------------------------------------------------------------- joint-space steps

def to_camera(s):
    """MediaPipe's hip-centred world joints placed in the camera frame: the translation that best reprojects
    them onto its own 2D landmarks (linear least squares with the view's intrinsics)."""
    if s.space == "camera":
        return s
    K = s.K
    out = np.full_like(s.kp3d, np.nan)
    for n in np.flatnonzero(s.found):
        X, uv = s.kp3d[n], s.kp2d[n]
        du, dv = uv[:, 0] - K[0, 2], uv[:, 1] - K[1, 2]
        A = np.vstack([np.c_[np.full(8, K[0, 0]), np.zeros(8), -du], np.c_[np.zeros(8), np.full(8, K[1, 1]), -dv]])
        b = np.r_[du * X[:, 2] - K[0, 0] * X[:, 0], dv * X[:, 2] - K[1, 1] * X[:, 1]]
        t = np.linalg.lstsq(A, b, rcond=None)[0]
        out[n] = X + t
    return Stream(s.frames, out, s.kp2d, s.conf, s.unc, "camera", s.K, s.meta)


def depth_fix(s):
    """teleop.DepthFix (rebuild arm depth from image-plane length and the person's own segment length)."""
    fix = T.DepthFix()
    out = s.kp3d.copy()
    for n in np.flatnonzero(s.found):
        w = np.zeros((33, 3))
        w[MP_IDS] = s.kp3d[n]
        out[n] = fix.correct(w)[MP_IDS]
    return Stream(s.frames, out, s.kp2d, s.conf, s.unc, s.space, s.K, s.meta)


def bone_lengths(s, seconds=3.0):
    """Upper-arm and forearm lengths per arm (2, 2), from the median of the first `seconds` of found frames
    (the operator's calibration pose)."""
    idx = np.flatnonzero(s.found)
    idx = idx[s.t[idx] <= s.t[idx[0]] + seconds] if len(idx) else idx
    L = np.zeros((2, 2))
    for a, (sh, el, wr) in ARM.items():
        L[a, 0] = np.median(np.linalg.norm(s.kp3d[idx, el] - s.kp3d[idx, sh], axis=-1))
        L[a, 1] = np.median(np.linalg.norm(s.kp3d[idx, wr] - s.kp3d[idx, el], axis=-1))
    return L


def temporal_fit(s, w2d=3.0, w3d=1.0, wbone=3.0, wacc=1.0, wz=1.0, seconds=3.0):
    """Per-frame fit of each arm's elbow and wrist (shoulder kept), in the spirit of VNect: stay near the model's
    3D, reproject onto the model's 2D, keep the calibrated bone lengths, and penalise acceleration and motion
    along the camera axis against the previous fitted frames. Residuals are in metres (2D error times depth)."""
    s = to_camera(s)
    L = bone_lengths(s, seconds)
    K = s.K
    f = np.array([K[0, 0], K[1, 1]])
    c = K[:2, 2]
    out = s.kp3d.copy()
    hist = {0: [], 1: []}
    last_t = None
    for n in np.flatnonzero(s.found):
        if last_t is not None and s.t[n] - last_t > 0.2:        # a gap: restart the temporal terms
            hist = {0: [], 1: []}
        last_t = s.t[n]
        for a, (sh, el, wr) in ARM.items():
            S, X0 = s.kp3d[n, sh], s.kp3d[n, [el, wr]]
            uv = s.kp2d[n, [el, wr]]
            prev = hist[a]

            def res(x):
                X = x.reshape(2, 3)
                r = [w3d * (X - X0).ravel()]
                proj = X[:, :2] / X[:, 2:3] * f + c
                r.append(w2d * ((proj - uv) / f * X[:, 2:3]).ravel())
                r.append(wbone * np.array([np.linalg.norm(X[0] - S) - L[a, 0], np.linalg.norm(X[1] - X[0]) - L[a, 1]]))
                if len(prev) >= 2:
                    r.append(wacc * (X - 2 * prev[-1] + prev[-2]).ravel())
                if len(prev) >= 1:
                    r.append(wz * (X[:, 2] - prev[-1][:, 2]))
                return np.concatenate(r)

            x = least_squares(res, X0.ravel(), method="lm", max_nfev=60).x.reshape(2, 3)
            out[n, [el, wr]] = x
            prev.append(x)
            del prev[:-2]
    return Stream(s.frames, out, s.kp2d, s.conf, s.unc, "camera", s.K, s.meta)


def hand_depth(s, weight=1.0, seconds=3.0, min_conf=0.5, max_px=60.0, elbow=True):
    """The hand-size depth cue (our own idea): WiLoR's wrist distance, which assumes an average hand, is rescaled
    per arm by the ratio body-model wrist depth / hand depth over the first `seconds` (a calibration), then the
    model's wrist is slid along its own camera ray to that depth (blended by `weight`). With `elbow`, the elbow
    is slid along its ray to keep the calibrated upper-arm and forearm lengths. Needs meta["wilor"]."""
    w = s.meta.get("wilor")
    if w is None:
        return s
    s = to_camera(s)
    L = bone_lengths(s, seconds)
    pos = {int(f): k for k, f in enumerate(w["frames"])}
    rows = np.array([pos.get(int(f), -1) for f in s.frames])
    out = s.kp3d.copy()
    for a, (sh, el, wr) in ARM.items():
        hw = np.where(rows[:, None] >= 0, w["wrist"][np.maximum(rows, 0), a], np.nan)        # (N, 3)
        hb = np.where(rows[:, None] >= 0, w["box"][np.maximum(rows, 0), a], np.nan)           # (N, 5)
        uvh = hw[:, :2] / hw[:, 2:3] * np.diag(s.K)[:2] + s.K[:2, 2]
        near = np.linalg.norm(uvh - s.kp2d[:, wr], axis=-1) < max_px
        ok = s.found & np.isfinite(hw).all(-1) & (hb[:, 4] >= min_conf) & near
        idx = np.flatnonzero(ok)
        if len(idx) < 10:
            continue
        calib = idx[s.t[idx] <= s.t[idx[0]] + seconds]
        k = np.median(s.kp3d[calib, wr, 2] / hw[calib, 2])
        for n in idx:
            W = s.kp3d[n, wr]
            z = weight * k * hw[n, 2] + (1 - weight) * W[2]
            Wn = W * (z / W[2])
            out[n, wr] = Wn
            if elbow:
                S, E = s.kp3d[n, sh], s.kp3d[n, el]
                zs = E[2] + np.linspace(-0.4, 0.4, 161)
                cand = E[None] * (zs / E[2])[:, None]
                cost = ((np.linalg.norm(cand - S, axis=1) - L[a, 0]) ** 2 + (np.linalg.norm(Wn - cand, axis=1) - L[a, 1]) ** 2
                        + 0.05 * (zs - E[2]) ** 2)
                out[n, el] = cand[int(np.argmin(cost))]
    return Stream(s.frames, out, s.kp2d, s.conf, s.unc, "camera", s.K, s.meta)


# ------------------------------------------------------------------------------------------ direction-space steps

def raw(s):
    d = directions(s.kp3d)
    return d, np.zeros(d.shape[:2], bool)


def stabilizer(s, settings=None, dirs=None, held=None):
    """The deployed pipeline: teleop.Stabilizer (median of 7, 0.25 s low-pass, 10 deg interval by default)."""
    st = T.Stabilizer(dict(settings or T.DEFAULT_SETTINGS))
    d = directions(s.kp3d) if dirs is None else dirs
    out = np.full_like(d, np.nan)
    for n in np.flatnonzero(s.found):
        for a, side in enumerate(T.SIDES):
            if not np.isfinite(d[n, a]).all():
                continue
            (u, f), moved = st.update(side, d[n, a, 0], d[n, a, 1], float(s.t[n]))
            out[n, a] = u, f
    # holding still is the interval's purpose, not a freeze; freezes from earlier steps pass through
    return out, (np.zeros(d.shape[:2], bool) if held is None else held)


def one_euro(s, min_cutoff=1.5, beta=0.5, d_cutoff=1.0, dirs=None, held=None):
    d = directions(s.kp3d) if dirs is None else dirs
    out = np.full_like(d, np.nan)
    filters = [OneEuro(6, min_cutoff, beta, d_cutoff) for _ in range(2)]
    last = [None, None]
    for n in range(len(d)):
        for a in range(2):
            if not np.isfinite(d[n, a]).all():
                continue
            if last[a] is not None and s.t[n] - last[a] > 0.3:
                filters[a].reset()
            last[a] = s.t[n]
            v = filters[a](d[n, a].ravel(), float(s.t[n]))
            out[n, a] = unit(v.reshape(2, 3))
    return out, (np.zeros(d.shape[:2], bool) if held is None else held)


def low_pass(s, tau=0.1, dirs=None, held=None):
    """First-order low-pass on directions, fixed time constant (the baseline a speed-adaptive filter must beat)."""
    d = directions(s.kp3d) if dirs is None else dirs
    out = np.full_like(d, np.nan)
    state, last = [None, None], [None, None]
    for n in range(len(d)):
        for a in range(2):
            if not np.isfinite(d[n, a]).all():
                continue
            if state[a] is None or s.t[n] - last[a] > 0.3:
                state[a] = d[n, a].copy()
            else:
                al = 1 - math.exp(-(s.t[n] - last[a]) / tau)
                state[a] = unit(state[a] + al * (d[n, a] - state[a]))
            last[a] = s.t[n]
            out[n, a] = state[a]
    return out, (np.zeros(d.shape[:2], bool) if held is None else held)


def gate(s, jump_dps=900.0, min_conf=0.5, max_unc=None, bone_tol=0.3, reopen=3, max_hold_s=1.0, dirs=None):
    """A validity gate per arm: an arm's reading is rejected when the model's own score is low (or its
    uncertainty high), its segment lengths differ from the calibrated ones by more than bone_tol (only for
    models whose bone lengths are free), or a segment turned faster than jump_dps from the last accepted reading.
    A rejected arm holds its last accepted directions. It reopens after `reopen` consecutive self-consistent
    readings, or after max_hold_s (so a real fast move is not lost for good)."""
    d = directions(s.kp3d) if dirs is None else dirs
    out = np.full_like(d, np.nan)
    held = np.zeros(d.shape[:2], bool)
    L = bone_lengths(s)
    free_bones = bool(s.meta.get("free_bones"))
    accepted = [None, None]
    acc_t = [None, None]
    streak = [0, 0]
    last_raw = [None, None]
    last_t = [None, None]
    for n in range(len(d)):
        for a, (sh, el, wr) in ARM.items():
            if not np.isfinite(d[n, a]).all():
                continue
            t = float(s.t[n])
            ok = True
            if np.isfinite(s.conf[n, [sh, el, wr]]).all() and s.conf[n, [sh, el, wr]].min() < min_conf:
                ok = False
            if max_unc is not None and np.isfinite(s.unc[n, [sh, el, wr]]).all() and s.unc[n, [sh, el, wr]].max() > max_unc:
                ok = False
            if free_bones:
                lu = np.linalg.norm(s.kp3d[n, el] - s.kp3d[n, sh]) / L[a, 0]
                lf = np.linalg.norm(s.kp3d[n, wr] - s.kp3d[n, el]) / L[a, 1]
                if abs(lu - 1) > bone_tol or abs(lf - 1) > bone_tol:
                    ok = False
            consistent = last_raw[a] is not None and angle(d[n, a], last_raw[a]).max() <= jump_dps * max(t - last_t[a], 1 / 30)
            last_raw[a], last_t[a] = d[n, a].copy(), t
            streak[a] = streak[a] + 1 if (ok and consistent) else (1 if ok else 0)
            if accepted[a] is None:
                if ok:
                    accepted[a], acc_t[a] = d[n, a].copy(), t
                    out[n, a] = accepted[a]
                continue
            jump = angle(d[n, a], accepted[a]).max() > jump_dps * max(t - acc_t[a], 1 / 30)
            if ok and not jump:
                accepted[a], acc_t[a] = d[n, a].copy(), t
            elif ok and (streak[a] >= reopen or t - acc_t[a] >= max_hold_s):
                accepted[a], acc_t[a] = d[n, a].copy(), t
            else:
                held[n, a] = True
            out[n, a] = accepted[a]
    return out, held


def edge(s, margin_px=8.0, width=1280, height=720, dirs=None):
    """Freeze an arm while the model's own 2D shoulder, elbow or wrist is within margin_px of the image border or
    outside it: that arm has left the picture and the model is guessing. The arm holds its last in-picture
    directions (none before the first one) and follows again as soon as all three points are back inside."""
    d = directions(s.kp3d) if dirs is None else dirs
    out = np.full_like(d, np.nan)
    held = np.zeros(d.shape[:2], bool)
    last = [None, None]
    for n in range(len(d)):
        for a, ids in ARM.items():
            if not np.isfinite(d[n, a]).all():
                continue
            p = s.kp2d[n, list(ids)]
            inside = bool(np.isfinite(p).all() and (p[:, 0] > margin_px).all() and (p[:, 0] < width - margin_px).all()
                          and (p[:, 1] > margin_px).all() and (p[:, 1] < height - margin_px).all())
            if inside:
                last[a] = d[n, a].copy()
            else:
                held[n, a] = True
            if last[a] is not None:
                out[n, a] = last[a]
    return out, held


def visible(s, min_conf=0.5, dirs=None):
    """The live app's rule (teleop.arm_directions): an arm whose shoulder, elbow or wrist score is below min_conf
    (MediaPipe's visibility) holds its last directions."""
    d = directions(s.kp3d) if dirs is None else dirs
    out = np.full_like(d, np.nan)
    held = np.zeros(d.shape[:2], bool)
    last = [None, None]
    for n in range(len(d)):
        for a, ids in ARM.items():
            if not np.isfinite(d[n, a]).all():
                continue
            c = s.conf[n, list(ids)]
            if not (np.isfinite(c).all() and c.min() < min_conf):
                last[a] = d[n, a].copy()
            else:
                held[n, a] = True
            if last[a] is not None:
                out[n, a] = last[a]
    return out, held


def realtime(s, ms, fps=30.0):
    """The live loop on this laptop: the model takes `ms` per frame, and when it is free it starts on the newest
    camera frame that has arrived (frames that came in meanwhile are dropped). `ms` is one number, or the measured
    time of each frame (a run made in live mode, where detector frames take longer). At each camera frame interval the
    robot has the newest result that was ready before the interval ended. So a model slower than the camera both
    updates less often and lags; the lag metric then shows the whole delay, model time included."""
    t = s.t
    n = len(t)
    ready_at = np.full(n, np.inf)            # when frame k's result is ready (inf: never processed)
    free = -np.inf                           # when the model is next free
    k = 0
    while k < n:
        if t[k] < free:                      # busy when frame k arrived: when free, take the newest frame by then
            k = max(k, int(np.searchsorted(t, free, side="right")) - 1)
        start = max(free, t[k])
        step = float(ms[k]) if np.ndim(ms) else float(ms)
        free = start + (step if np.isfinite(step) else float(np.nanmedian(ms))) / 1000.0   # runs even if nobody is found
        if s.found[k]:
            ready_at[k] = free
        k += 1
    order = np.flatnonzero(np.isfinite(ready_at))
    src = np.full(n, -1)
    if len(order):
        r = ready_at[order]
        for i in range(n):
            c = int(np.searchsorted(r, t[i] + 1.0 / fps, side="right")) - 1      # ready before this interval ends
            if c >= 0:
                src[i] = order[c]
    ok = src >= 0
    take = np.where(ok, src, 0)
    kp3d = np.where(ok[:, None, None], s.kp3d[take], np.nan)
    kp2d = np.where(ok[:, None, None], s.kp2d[take], np.nan)
    conf = np.where(ok[:, None], s.conf[take], np.nan)
    unc = np.where(ok[:, None], s.unc[take], np.nan)
    return Stream(s.frames, kp3d, kp2d, conf, unc, s.space, s.K, {**s.meta, "realtime_ms": float(np.nanmedian(ms))})


def chain(s, steps):
    """Apply joint-space steps, then direction steps; e.g. [temporal_fit, (gate, {}), (one_euro, {...})]."""
    dirs, held = None, None
    for step in steps:
        fn, kw = step if isinstance(step, tuple) else (step, {})
        if fn in (to_camera, depth_fix, temporal_fit, hand_depth, realtime):
            s = fn(s, **kw)
            continue
        if fn in (gate, edge, visible):
            dirs, h = fn(s, dirs=dirs, **kw)
            held = h if held is None else held | h
        elif fn in (one_euro, low_pass, stabilizer):
            dirs, held = fn(s, dirs=dirs, held=held, **kw)
        else:
            dirs, held = fn(s, **kw)
    if dirs is None:
        dirs, held = raw(s)
    return dirs, held
