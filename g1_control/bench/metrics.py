"""Metrics for teleoperation: arm direction errors in the torso frame (what the retargeter consumes), towards/away
mistakes, failure bursts, shake, lag and freeze quality. All on the frames truth.Truth marks for scoring."""
import numpy as np

from .process import angle

BURST_DEG = 30.0
BURST_FRAMES = 3              # 0.1 s at 30 fps
STILL_WINDOW = 15             # 0.5 s
STILL_GT_DEG = 3.0            # the true direction moves less than this within the window
REACH = 0.5                   # |forward component| above this: the segment points clearly towards/away


def runs(mask):
    """Lengths of consecutive True runs."""
    m = np.r_[False, mask, False].astype(int)
    d = np.diff(m)
    return np.flatnonzero(d == -1) - np.flatnonzero(d == 1)


_RETARGETER = None


def robot_angles(dirs, valid, fps=30.0, max_speed=2.0):
    """G1 arm joint commands (N, 2, 4) the deployed loop would send: retarget each arm (warm start), then limit
    the change to max_speed rad/s. Frames without a valid reading keep the previous command."""
    global _RETARGETER
    from .. import teleop as T
    if _RETARGETER is None:
        _RETARGETER = T.ArmRetargeter()
    out = np.full(dirs.shape[:2] + (4,), np.nan)
    for a, side in enumerate(T.SIDES):
        q, cmd = np.zeros(4), None
        for n in range(len(dirs)):
            if valid[n, a] and np.isfinite(dirs[n, a]).all():
                q = _RETARGETER.retarget(side, dirs[n, a, 0], dirs[n, a, 1], q)
                cmd = q.copy() if cmd is None else cmd + np.clip(q - cmd, -max_speed / fps, max_speed / fps)
            if cmd is not None:
                out[n, a] = cmd
    return out


def robot_directions(q):
    """(N, 2, 2, 3) robot upper-arm and forearm directions (torso frame) for joint commands (N, 2, 4)."""
    from .. import teleop as T
    out = np.full(q.shape[:2] + (2, 3), np.nan)
    for a, side in enumerate(T.SIDES):
        for n in np.flatnonzero(np.isfinite(q[:, a]).all(-1)):
            out[n, a] = _RETARGETER.forward(side, q[n, a])
    return out


def score(truth, rows, est, held, fps=30.0, robot=True):
    """truth: Truth; rows: ground-truth row per run frame (-1 none); est (N, 2, 2, 3); held (N, 2) bool."""
    ok_rows = rows >= 0
    r = np.where(ok_rows, rows, 0)
    ev = truth.eval[r] & ok_rows[:, None]                     # (N, 2) scored arm-frames
    gt = truth.dirs[r]                                        # (N, 2, 2, 3)
    have = np.isfinite(est).all((2, 3))
    err = angle(est, gt)                                      # (N, 2, 2)
    out = {"eval_arm_frames": int(ev.sum()), "coverage": float((have & ev).sum() / max(ev.sum(), 1))}
    m = ev & have
    e = err[m]                                                # (M, 2) upper, fore
    allseg = e.ravel()
    out.update(err_mean=float(np.mean(allseg)), err_median=float(np.median(allseg)),
               err_p90=float(np.percentile(allseg, 90)), err_p95=float(np.percentile(allseg, 95)),
               upper_mean=float(e[:, 0].mean()), fore_mean=float(e[:, 1].mean()))
    # towards / away along the person's forward axis (the camera axis when they face it)
    gfwd, efwd = gt[..., 0], est[..., 0]                       # (N, 2, 2)
    clear = (np.abs(gfwd) > REACH) & m[..., None]
    out["reach_sign_err"] = float((np.sign(gfwd[clear]) != np.sign(efwd[clear])).mean()) if clear.any() else np.nan
    fwd_reach = (gfwd[..., 1] > REACH) & m                     # forearm reaching forward, towards the camera
    out["reach_fore_err_mean"] = float(err[..., 1][fwd_reach].mean()) if fwd_reach.any() else np.nan
    out["reach_fore_err_p90"] = float(np.percentile(err[..., 1][fwd_reach], 90)) if fwd_reach.any() else np.nan
    # failure bursts: >= BURST_FRAMES consecutive scored frames over BURST_DEG (either segment of an arm)
    n_bursts, burst_frames, longest = 0, 0, 0
    for a in range(2):
        bad = (err[:, a].max(-1) > BURST_DEG) & m[:, a]
        # break runs at unscored frames
        seg = np.split(bad, np.flatnonzero(~m[:, a]))
        for piece in seg:
            lengths = runs(piece)
            lengths = lengths[lengths >= BURST_FRAMES]
            n_bursts += len(lengths)
            burst_frames += int(lengths.sum())
            longest = max(longest, int(lengths.max()) if len(lengths) else 0)
    minutes = m.sum() / fps / 60.0
    out.update(bursts_per_min=n_bursts / max(minutes, 1e-9), burst_frac=burst_frames / max(m.sum(), 1),
               longest_burst_s=longest / fps)
    # shake: angular acceleration of the estimate on consecutive scored frames, and its excess over the truth's
    acc_e, acc_g = [], []
    for a in range(2):
        mm = m[:, a]
        c3 = mm[2:] & mm[1:-1] & mm[:-2]
        if c3.any():
            ea = est[2:, a] - 2 * est[1:-1, a] + est[:-2, a]
            ga = gt[2:, a] - 2 * gt[1:-1, a] + gt[:-2, a]
            acc_e.append(np.degrees(np.linalg.norm(ea[c3], axis=-1)).ravel())
            acc_g.append(np.degrees(np.linalg.norm((ea - ga)[c3], axis=-1)).ravel())
    out["accel_deg"] = float(np.mean(np.concatenate(acc_e))) if acc_e else np.nan
    out["accel_err_deg"] = float(np.mean(np.concatenate(acc_g))) if acc_g else np.nan
    # still-hold spread: windows where the truth barely moves
    spreads = []
    for a in range(2):
        for s0 in range(0, len(m) - STILL_WINDOW, STILL_WINDOW):
            w = slice(s0, s0 + STILL_WINDOW)
            if not m[w, a].all():
                continue
            g = gt[w, a]
            if angle(g, g.mean(0)).max() > STILL_GT_DEG:
                continue
            x = est[w, a]
            spreads.append(angle(x, x.mean(0)).mean())
    out["still_spread_deg"] = float(np.median(spreads)) if spreads else np.nan
    out["still_windows"] = len(spreads)
    # lag: the shift (frames) of the estimate that best matches the truth
    best = (0, np.inf)
    for L in range(0, 13):
        mm = m[L:] & m[:len(m) - L]
        if mm.sum() < 50:
            break
        v = angle(est[L:], gt[:len(gt) - L])[mm].mean()
        if v < best[1]:
            best = (L, v)
    out["lag_ms"] = best[0] / fps * 1000
    # freezing: share of in-view frames held, and how many arm-frames outside the view the tracker still follows
    out["held_frac"] = float(held[m].mean()) if m.any() else np.nan
    out["held_when_bad"] = float(held[m & (err.max(-1) > BURST_DEG)].mean()) if (m & (err.max(-1) > BURST_DEG)).any() else np.nan
    out["held_when_good"] = float(held[m & (err.max(-1) < 15)].mean()) if (m & (err.max(-1) < 15)).any() else np.nan
    oov = truth.out_of_view[r] & ok_rows[:, None]
    out["follows_out_of_view"] = float((have & ~held)[oov].mean()) if oov.any() else np.nan
    if robot:
        # The robot side: both the estimate and the truth go through the deployed retargeter and speed limit;
        # compare where the robot's upper arm and forearm then point (forward kinematics).
        key = rows.tobytes()
        if getattr(truth, "_q_key", None) != key:
            q_gt = robot_angles(gt, ok_rows[:, None] & truth.arm_ok[r], fps)
            truth._fk_gt, truth._q_key = robot_directions(q_gt), key
        fk_est = robot_directions(robot_angles(est, have, fps))
        rerr = angle(fk_est, truth._fk_gt).max(-1)            # (N, 2) worse of the two segments
        sel = m & np.isfinite(rerr)
        out["robot_err_mean"] = float(rerr[sel].mean()) if sel.any() else np.nan
        out["robot_err_p95"] = float(np.percentile(rerr[sel], 95)) if sel.any() else np.nan
        racc, rspread = [], []
        for a in range(2):
            c3 = sel[2:, a] & sel[1:-1, a] & sel[:-2, a]
            if c3.any():
                fa = fk_est[:, a]
                racc.append(np.degrees(np.linalg.norm(fa[2:] - 2 * fa[1:-1] + fa[:-2], axis=-1))[c3].ravel())
            for s0 in range(0, len(m) - STILL_WINDOW, STILL_WINDOW):
                w = slice(s0, s0 + STILL_WINDOW)
                if sel[w, a].all() and angle(gt[w, a], gt[w, a].mean(0)).max() <= STILL_GT_DEG:
                    x = fk_est[w, a]
                    rspread.append(angle(x, x.mean(0)).mean())
        out["robot_accel_deg"] = float(np.mean(np.concatenate(racc))) if racc else np.nan
        out["robot_still_spread_deg"] = float(np.median(rspread)) if rspread else np.nan
    return out
