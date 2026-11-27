"""Self-maintaining camera calibration (2026-11-23, user: "find a solution, I don't want to do the calibration always").

No cube-in-the-jaws sessions: the mission itself produces calibration points while it works.
  * "held":  a grasp that held -> the object's top-camera pixel <-> the jaw centre from FK (mission, since 2026-11-22)
  * "wrist": wrist-camera centring finished and Qwen says "centred" -> the object's pixel <-> the planned object xy plus
             the shift the wrist camera needed (this works on MISSED grasps too)
Both are appended to calib_points_auto_<arm>.jsonl.

refit(arm): a CORRECTION on top of the current calibration (calib['auto_corr'], 2x3 affine applied after
perceive.to_mm_z), fitted to the newest points with RANSAC (outliers out). It is adopted only when its leave-one-out
error is clearly better than the uncorrected calibration on the same points; the previous file is kept as
calib*_before_autocal.json and every refit is logged in logs/autocal.jsonl.
drift(arm, shifts): the last wrist-camera shifts; a consistently large median = the arm moved -> refit now.
"""
import json, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent
FILES = {"right": HERE / "calib.json", "left": HERE / "calib_left.json"}
POINTS = {a: HERE / f"calib_points_auto_{a}.jsonl" for a in FILES}
LOG = HERE / "logs" / "autocal.jsonl"
MIN_POINTS = 8          # newest-first, up to MAX_POINTS
MAX_POINTS = 40
MAX_AGE_DAYS = 3
INLIER_MM = 12.0
MIN_SPREAD_MM = 40.0    # second singular value of the point cloud (not all on a line)
GAIN_MM = 2.0           # adopt only if the leave-one-out error improves by this much
DRIFT_MM = 15.0         # median |wrist shift| over the last DRIFT_N picks
DRIFT_N = 5

# COMPETITION FREEZE (2026-11-27): CHAND_COMPETITION=1 -> nothing learned during a scored run changes the robot. Calibration,
# grasp offsets (grasp_memory.json) and grasp-style history (grasp_brain.jsonl) stay as they were at the start; what WOULD
# have been learned is still logged for later review (logs/frozen_proposed.jsonl, grasp_brain_competition.jsonl).
PROPOSED = HERE / "logs" / "frozen_proposed.jsonl"
FROZEN_FILES = ["calib.json", "calib_left.json", "grasp_memory.json", "grasp_brain.jsonl", "tune.json",
                "wrist_jac_right.json", "wrist_jac_left.json"]
MOTOR_CAL = Path.home() / ".cache/huggingface/lerobot/calibration/robots/so_follower"


def frozen():
    import os
    return os.environ.get("CHAND_COMPETITION") == "1"


def propose(kind, **rec):
    """Frozen mode: log an update that was NOT applied."""
    rec.update(kind=kind, t=time.strftime("%Y-%m-%d %H:%M:%S"))
    PROPOSED.parent.mkdir(parents=True, exist_ok=True)
    with open(PROPOSED, "a") as f:
        f.write(json.dumps(rec, default=str) + "\n")


def fingerprints():
    """{file: sha256[:12] or 'absent'} of everything the freeze protects + the follower motor calibrations."""
    import hashlib
    paths = [HERE / n for n in FROZEN_FILES] + sorted(MOTOR_CAL.glob("thumbi_*.json"))
    return {(p.name if p.parent == HERE else f"motor/{p.name}"):
            (hashlib.sha256(p.read_bytes()).hexdigest()[:12] if p.exists() else "absent") for p in paths}


def banner(say=print):
    say(f"PROFILE: {'COMPETITION (frozen: no calibration / grasp memory / style-history updates)' if frozen() else 'practice (learning ON)'}")
    for k, v in fingerprints().items():
        say(f"  fingerprint {k:34s} {v}")


def log_point(arm, kind, px, z_mm, true_xy, **extra):
    rec = {"t": time.strftime("%Y-%m-%d %H:%M:%S"), "kind": kind, "px": [float(px[0]), float(px[1])],
           "z_top_mm": float(z_mm), "true_xy": [round(float(true_xy[0]), 1), round(float(true_xy[1]), 1)], **extra}
    with open(POINTS[arm], "a") as f:
        f.write(json.dumps(rec) + "\n")


def _load(arm, since=None):
    """Points newer than `since` (the calibration file's own time: older points belong to an older setup)."""
    out, now = [], time.time()
    if not POINTS[arm].exists():
        return out
    for line in POINTS[arm].read_text().splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        try:
            age = (now - time.mktime(time.strptime(r["t"], "%Y-%m-%d %H:%M:%S"))) / 86400
        except (KeyError, ValueError):
            continue
        if age > MAX_AGE_DAYS:
            continue
        xy = r.get("true_xy") or (r.get("jaw_centre_mm") or [None, None])[:2]      # old 'held' lines: jaw centre
        if xy[0] is None or "px" not in r or "z_top_mm" not in r:
            continue
        if since and r.get("t", "") <= since:
            continue
        out.append({"px": r["px"], "z": float(r["z_top_mm"]), "xy": [float(xy[0]), float(xy[1])], "kind": r.get("kind", "held"),
                    "t": r["t"]})
    return out[-MAX_POINTS:]


def _fit(P, Q):
    """2x3 affine with P (pred) -> Q (true), least squares."""
    X = np.c_[P, np.ones(len(P))]
    C, *_ = np.linalg.lstsq(X, Q, rcond=None)
    return C.T


def _apply(C, P):
    return (np.c_[P, np.ones(len(P))] @ C.T)


def _ransac(P, Q, iters=300, rng=np.random.default_rng(0)):
    best = None
    n = len(P)
    for _ in range(iters):
        idx = rng.choice(n, 3, replace=False)
        try:
            C = _fit(P[idx], Q[idx])
        except np.linalg.LinAlgError:
            continue
        r = np.linalg.norm(_apply(C, P) - Q, axis=1)
        inl = r < INLIER_MM
        if best is None or inl.sum() > best.sum():
            best = inl
    return best


def refit(arm, calib_path=None, say=print, dry=False):
    """Fit/refresh calib['auto_corr'] for this arm from the newest auto points. Returns a summary dict."""
    import perceive
    path = Path(calib_path or FILES[arm])
    calib = json.loads(path.read_text())
    frz = frozen()
    dry = dry or frz                                  # competition freeze: fit + report, never write the calibration
    pts = _load(arm, since=calib.get("t"))
    res = {"arm": arm, "t": time.strftime("%Y-%m-%d %H:%M:%S"), "n": len(pts), "adopted": False}
    if len(pts) < MIN_POINTS:
        res["why"] = f"only {len(pts)} points (need {MIN_POINTS})"; say(f"  autocal {arm}: {res['why']}"); return res
    base = {k: v for k, v in calib.items() if k != "auto_corr"}
    P = np.array([perceive.to_mm_z_base(p["px"][0], p["px"][1], p["z"], base) for p in pts], float)
    Q = np.array([p["xy"] for p in pts], float)
    inl = _ransac(P, Q)
    if inl is None or inl.sum() < MIN_POINTS:
        res["why"] = f"only {0 if inl is None else int(inl.sum())} consistent points"; say(f"  autocal {arm}: {res['why']}"); return res
    Pi, Qi = P[inl], Q[inl]
    if np.linalg.svd(Qi - Qi.mean(0), compute_uv=False)[-1] < MIN_SPREAD_MM:
        res["why"] = "points too clustered"; say(f"  autocal {arm}: {res['why']}"); return res
    loo_c, loo_0, loo_old = [], [], []
    old = np.asarray(calib["auto_corr"], float) if calib.get("auto_corr") is not None else None
    for i in range(len(Pi)):
        m = np.arange(len(Pi)) != i
        C = _fit(Pi[m], Qi[m])
        loo_c.append(float(np.linalg.norm(_apply(C, Pi[i:i + 1])[0] - Qi[i])))
        loo_0.append(float(np.linalg.norm(Pi[i] - Qi[i])))
        if old is not None:
            loo_old.append(float(np.linalg.norm(_apply(old, Pi[i:i + 1])[0] - Qi[i])))
    cur = float(np.mean(loo_old)) if old is not None else float(np.mean(loo_0))
    new = float(np.mean(loo_c))
    res.update(inliers=int(inl.sum()), err_uncorrected=round(float(np.mean(loo_0)), 1), err_current=round(cur, 1),
               err_new=round(new, 1))
    if new < cur - GAIN_MM:
        C = _fit(Pi, Qi)
        res["adopted"] = True; res["corr"] = np.round(C, 5).tolist()
        if not dry:
            path.with_name(path.stem + "_before_autocal.json").write_text(path.read_text())
            calib["auto_corr"] = C.tolist(); calib["auto_corr_t"] = res["t"]; calib["auto_corr_n"] = int(inl.sum())
            path.write_text(json.dumps(calib, indent=1))
        say(f"  autocal {arm}: ADOPTED correction from {int(inl.sum())}/{len(pts)} points: error {cur:.1f} -> {new:.1f} mm")
    else:
        say(f"  autocal {arm}: kept the current calibration ({int(inl.sum())}/{len(pts)} points: {cur:.1f} mm, "
            f"correction would give {new:.1f} mm)")
    if frz:
        res["frozen"] = True; propose("autocal", **res)
        if res["adopted"]:
            say(f"  autocal {arm}: FROZEN (competition) -> correction NOT applied, logged to {PROPOSED.name}")
    elif not dry:
        LOG.parent.mkdir(parents=True, exist_ok=True)
        with open(LOG, "a") as f:
            f.write(json.dumps(res) + "\n")
    return res


def drifting(shifts_mm):
    """True when the last DRIFT_N wrist-camera shifts have a median size above DRIFT_MM."""
    s = [float(np.hypot(*v)) for v in shifts_mm[-DRIFT_N:]]
    return len(s) >= DRIFT_N and float(np.median(s)) > DRIFT_MM


if __name__ == "__main__":
    import sys
    for a in (sys.argv[1:] or ["right", "left"]):
        refit(a, dry="--dry" in sys.argv)
