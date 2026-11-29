"""Game 2 Round 2 - FIRST FOLD trial with both arms (2026-11-22).

Same architecture as Game 1: top camera finds the cloth (grey on the white table) -> corners -> arm mm (per-arm
calibration) -> kin.py IK -> execute.Mover (contact guard, torque caps) on both arms in parallel.

Fold 1 = "fold in half along one axis": each arm grabs one corner of one edge and both carry their corners together
onto the two opposite corners. With our reach (140-420 mm at table level) a 300 mm cloth only works laid as a DIAMOND
(rotated ~45 deg) centred between the arms ~160 mm in front of the base line (offline search 2026-11-22); the script
picks the edge + arm assignment with the shortest worst reach for whatever pose it sees.

Gentle cloth pinch: hover 15 mm over the grasp point, step down 2 mm at a time and stop when the arm feels the table
(shoulder/elbow load +6 % over the hover baseline or tracking error > 2.5 deg), go up 1 mm, close.

  python fold_trial.py --dry      # detect + plan + annotated image only (no motion)
  python fold_trial.py            # live: SPACE in the window starts, Q stops (arms go home)
"""
import atexit, json, os, sys, time, threading
from pathlib import Path
import numpy as np
import cv2
import kin, execute, perceive, cams, two_arm

HERE = Path(__file__).parent
DRY = "--dry" in sys.argv
SCOOP = "--side-pinch" not in sys.argv    # default (user 2026-11-23): FIXED jaw = spatula slid under the NEAR edge, moving jaw closes on top
FROM_FAR = (not SCOOP) and "--from-near" not in sys.argv   # side pinch: grab the FAR corners (user: easier)
SCOOP_IN_MM = 40.0               # along the near edge, this far in from the side corner
SCOOP_BEFORE_MM, SCOOP_PAST_MM = 8.0, 12.0    # fixed fingertip starts this far before the edge, slides this far under it
                                               # (was 15+22: user 2026-11-23 "too long, the arm drags the cloth across the table")
SCOOP_TILTS = (30, 25, 35, 20)   # tool tilted OUTWARD; 5-DOF arm can only tilt radially (IK check: 25 deg ok from r 170, 35 from 190)
SCOOP_STEP_MM = 4.0
CLOTH_HELD_POS = 1.5             # jaw pos: empty 0.9-1.3, one cloth layer 1.8-2.0 (scoop test 2026-11-23)
GRASP_TEST = "--grasp-test" in sys.argv   # pinch, lift 40 mm, photo, put back, release: no fold
TEST_LIFT_MM = 40.0
LO, HI = 120.0, 440.0            # reach at table level (kin check 2026-11-22: vertical 120-320, tilted to 440)
EDGE_IN_MM, EDGE_OUT_MM = 35.0, 8.0   # side-edge pinch: along the edge from the corner / fixed finger outside it
INSET_MM = 35.0                  # grasp this far in from the corner along the diagonal (jaws on cloth, not the tip)
HOVER_MM, LIFT_MM, PLACE_MM = 30.0, 70.0, 20.0
PINCH_SINK_MM = 2.0              # after the first touch, sink 2 mm into the fluffy cloth so the moving finger drags it
TOUCH_FLOOR_MM = 1.0             # NEVER command the fingertips below table + this (user 2026-11-23: "its pressing on the table, dont do that")
TOUCH_LOAD = 6.0                 # contact = lift/elbow/wrist_flex load off its free-air value by this much (% of max), 2 steps running
FEEL_START_MM = 30.0             # start feeling this high over the modelled table (real table was up to +8 mm)
TOUCH_ERR_DEG = 1.2              # ... or a joint lags its goal this much (the arm is being held up by something)
REST_FILE = HERE / "rest_poses.json"   # real folded rest per arm, saved whenever an arm starts folded
OUT = HERE / "logs" / "fold"
OUT.mkdir(parents=True, exist_ok=True)


def find_cloth(img):
    """Largest low-saturation, darker-than-table region (grey cloth) -> 4 corners (px, image order) or None."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    table_v = np.percentile(hsv[..., 2], 80)
    # very dark = cloth whatever the saturation (dark grey reads S 50-90, noisy at low V); mid-dark needs low S
    dark = (hsv[..., 2] < 90)
    dark[:70, :] = False
    if dark.sum() > 8000:                                  # a really dark cloth: darkness alone (shadows/bins are lighter)
        # adaptive: cloth V 28-46 vs arm shadows 56-90 (2026-11-23) -> keep only up to the cloth's own median + 15
        thr = float(np.median(hsv[..., 2][dark])) + 15.0
        m = ((hsv[..., 2] < thr) & dark).astype(np.uint8) * 255
    else:
        m = ((hsv[..., 1] < 60) & (hsv[..., 2] < table_v - 45)).astype(np.uint8) * 255
    m[:70, :] = 0                                          # robot bases at the top of the image
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    # wide opening: cuts thin necks, e.g. the arm-base shadow joined to the cloth (2026-11-23: corner jumped to the base)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19)))
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return None, m
    c = max(cs, key=cv2.contourArea)
    if cv2.contourArea(c) < 8000:
        return None, m
    peri = cv2.arcLength(c, True)
    for eps in (0.02, 0.03, 0.04, 0.06):
        ap = cv2.approxPolyDP(c, eps * peri, True)
        if len(ap) == 4:
            return ap.reshape(4, 2).astype(float), m
    return cv2.boxPoints(cv2.minAreaRect(c)).astype(float), m


def plan_fold(corners_px, cal):
    """Corners px -> best fold: (arm_a, P_a, Q_a, arm_b, P_b, Q_b) in each arm's own mm + px, or None."""
    tz = {a: execute.table_z(cal[a]) for a in cal}
    mm = {a: [np.array(perceive.to_mm_z(u, v, tz[a] + 2.0, cal[a])) for u, v in corners_px] for a in cal}
    # order corners around the polygon (angle about the centroid)
    c0 = corners_px.mean(0)
    order = np.argsort(np.arctan2(corners_px[:, 1] - c0[1], corners_px[:, 0] - c0[0]))
    best = None
    for k in range(4):
        i1, i2, j1, j2 = order[k], order[(k + 1) % 4], order[(k + 3) % 4], order[(k + 2) % 4]   # edge (i1,i2) -> (j1,j2)
        for A, B in (("right", "left"), ("left", "right")):
            def inset(arm, i):
                p = mm[arm][i]; cen = np.mean(mm[arm], 0)
                return p + INSET_MM * (cen - p) / np.linalg.norm(cen - p)
            Pa, Qa, Pb, Qb = inset(A, i1), inset(A, j1), inset(B, i2), inset(B, j2)
            rs = [np.hypot(*Pa), np.hypot(*Qa), np.hypot(*Pb), np.hypot(*Qb)]
            if min(rs) < LO or max(rs) > HI:
                continue
            if best is None or max(rs) < best[0]:
                best = (max(rs), dict(a=A, Pa=Pa, Qa=Qa, b=B, Pb=Pb, Qb=Qb,
                                      raw={A: (mm[A][i1], mm[A][j1], np.mean(mm[A], 0)), B: (mm[B][i2], mm[B][j2], np.mean(mm[B], 0))}, px=(corners_px[i1], corners_px[j1], corners_px[i2], corners_px[j2]),
                                      reach=np.round(rs).tolist()))
    return None if best is None else best[1]


def px_of(arm, cal, xy, z_above=0.0):
    """Inverse of perceive.to_mm_z by search (for drawing planned points on the top image)."""
    tz = execute.table_z(cal[arm]); best = None
    for step in (16, 4, 1):
        us = range(0, 640, step) if best is None else range(best[1] - 2 * step, best[1] + 2 * step + 1, step)
        vs = range(0, 480, step) if best is None else range(best[2] - 2 * step, best[2] + 2 * step + 1, step)
        for u in us:
            for v in vs:
                d = np.hypot(*(np.array(perceive.to_mm_z(u, v, tz + z_above, cal[arm])) - xy))
                if best is None or d < best[0]:
                    best = (d, u, v)
    return best[1], best[2]


def ik_scoop(arm, cal, xy, z_above, tilt, seed):
    """Tool tilted OUTWARD by `tilt`, jaw line in the radial plane with the FIXED finger (kin tip) lowest/inward and the
    moving finger above/outward -> the fixed jaw works as a spatula sliding outward along the table."""
    tz = execute.table_z(cal[arm]); u = np.asarray(xy, float) / np.linalg.norm(xy); th = np.radians(tilt)
    ax = np.array([u[0] * np.sin(th), u[1] * np.sin(th), -np.cos(th)])
    xt = np.array([-u[0] * np.cos(th), -u[1] * np.cos(th), -np.sin(th)])
    p = np.array([xy[0], xy[1], tz + z_above]); q = np.array(seed, float)
    q, e = kin.ik(p, q, down=False, axis=ax)
    for _ in range(3):
        best = (-9.0, q[4])
        for r in np.arange(-150.0, 150.0, 2.0):
            qq = q.copy(); qq[4] = r; c = float(kin.fk(qq)[:3, 0] @ xt)
            if c > best[0]:
                best = (c, r)
        q[4] = best[1]; q, e = kin.ik(p, q, down=False, axis=ax)
    al = float(kin.fk(q)[:3, 0] @ xt)
    return (q, ax) if (e < 3.0 and al > 0.95) else (None, ax)


def roll_signed(seed, x_dir):
    """Wrist roll putting the tool x axis (fixed finger -> away from the moving one) along +x_dir, jaws level."""
    n = np.asarray(x_dir, float)[:2]; n /= max(1e-9, np.linalg.norm(n))
    lo, hi = np.rad2deg(kin.LIMITS["wrist_roll"]); best, cost_b = seed[4], 9.0
    for roll in np.arange(max(lo + 5, -150), min(hi - 5, 150), 2.5):
        q = np.array(seed, float); q[4] = roll
        x = kin.fk(q)[:3, 0]; h = float(np.linalg.norm(x[:2]))
        c = (1 - float(x[:2] @ n) / max(h, 1e-6)) + 3.0 * (1 - h) + 0.001 * abs(roll - seed[4])
        if c < cost_b:
            best, cost_b = roll, c
    return float(best)


def ik_down(arm, cal, xy, z_above, seed, close_dir=None, signed=False):
    """Tool as vertical as reach allows (tilt outward only when needed); jaws across close_dir."""
    tz = execute.table_z(cal[arm])
    p = np.array([xy[0], xy[1], tz + z_above]); u = np.array(xy) / np.linalg.norm(xy)
    for tilt in (0, 15, 30, 45, 55):
        t = np.radians(tilt); ax = np.array([u[0] * np.sin(t), u[1] * np.sin(t), -np.cos(t)])
        s = np.array(seed, float)
        if close_dir is not None:
            s[4] = roll_signed(s, close_dir) if signed else execute.roll_for_close(s, close_dir)
        q, e = kin.ik(p, s, down=False, axis=ax)
        if e < 3.0:
            if close_dir is not None:
                q2 = q.copy(); q2[4] = roll_signed(q, close_dir) if signed else execute.roll_for_close(q, close_dir)
                q, e = kin.ik(p, q2, down=False, axis=ax)
            if e < 3.0:
                return q, tilt, ax
    raise ValueError(f"{arm}: no IK for {np.round(xy)} at +{z_above} mm")


def feel_down(arm, mv, J, cal):
    """Feel for the cloth top from FEEL_START_MM in 2 mm steps (2026-11-23 v3).
    First 3 steps = free air: learn this pose's normal load + noise. Contact = load off by > max(6%, 3 noise) on two
    steps in a row, or a joint lagging > 1.2 deg. Grasp at the FIRST touching step. Never below table + 1 mm.
    Why: one-read 3% fired on noise at +13 mm; the real table sat ~+6..8 mm above the model (run 2 pressed)."""
    tz = execute.table_z(cal[arm]); hist = []; contact = None; hits = 0
    mv.bias_limit = 0.0                               # no sag bias near the table: it pushes the tip down
    def load5():
        return np.mean([mv._read_load()[1:4].copy() for _ in range(5)], axis=0)
    z = FEEL_START_MM
    while z >= TOUCH_FLOOR_MM:
        q, e = kin.ik(np.array([J["P"][0], J["P"][1], tz + z]), mv.q, down=False, axis=J["ax"])
        mv.move(q, settle_s=0.4)
        qm = mv.read(); ld = load5(); err = float(np.abs(q - qm)[1:4].max())
        if len(hist) < 3:
            hist.append((ld, err)); z -= 2.0; continue
        base = np.mean([h[0] for h in hist], axis=0); noise = np.std([h[0] for h in hist], axis=0).max()
        lag0 = float(np.mean([h[1] for h in hist]))
        if lag0 > 8.0:                                   # blocked before the cloth: something is in the way -> stop here
            print(f"  [{arm}] BLOCKED in free air (lag {lag0:.1f} deg): not going lower", flush=True)
            contact = None; z = None; break
        dl = float(np.abs(ld - base).max()); thr = max(TOUCH_LOAD, 3.0 * noise)
        dlag = err - lag0                                # lag vs this pose's own free-air lag (was absolute: false touch at +22)
        hit = dl > thr or dlag > TOUCH_ERR_DEG
        hits = hits + 1 if hit else 0
        print(f"  [{arm}] feel z {z:+.0f} mm: load change {dl:.1f}% (limit {thr:.1f})  lag +{dlag:.1f} deg{'  <- touch' if hit else ''}", flush=True)
        if hits >= 2:
            contact = z + 2.0; break                  # the first of the two touching steps
        if not hit:
            hist = hist[1:] + [(ld, err)]             # free air: keep the reference fresh
        z -= 2.0
    if z is None:                                      # blocked: stay where it is, report, no grasp at a bad height
        return "blocked"
    z_g = max(contact - J.get("sink", PINCH_SINK_MM), TOUCH_FLOOR_MM) if contact is not None else TOUCH_FLOOR_MM
    J["z_touch"] = z_g
    q, _ = kin.ik(np.array([J["P"][0], J["P"][1], tz + z_g]), mv.q, down=False, axis=J["ax"])
    mv.move(q, settle_s=0.3)
    return contact


def main():
    cal = {"right": json.loads((HERE / "calib.json").read_text()), "left": json.loads((HERE / "calib_left.json").read_text())}
    skill = json.loads((HERE / "skill.json").read_text())
    cam = cams.Cams.start(("top",))
    atexit.register(cam.stop)      # stop the camera threads before Python exits (else "exception not rethrown" core dump)
    img = cam.fresh("top", settle_frames=4)
    img = cv2.resize(img, (640, int(img.shape[0] * 640 / img.shape[1]))) if img.shape[1] > 640 else img
    corners, mask = find_cloth(img)
    vis = img.copy()
    if corners is None:
        cv2.imwrite(str(OUT / "fold_nocloth.jpg"), img); print("NO CLOTH FOUND (see logs/fold/fold_nocloth.jpg)"); return
    cv2.polylines(vis, [corners.astype(np.int32)], True, (0, 255, 255), 2)
    plan = plan_fold(corners, cal)
    if plan is None:
        cv2.imwrite(str(OUT / "fold_plan.jpg"), vis)
        print("cloth found but NO reachable fold for this pose -> lay it as a diamond (45 deg), centred between the arms,"
              " ~16 cm in front of the bases"); return
    if FROM_FAR:                                           # user 2026-11-23: grab the far corners, fold them onto the near ones
        plan["Pa"], plan["Qa"], plan["Pb"], plan["Qb"] = plan["Qa"], plan["Pa"], plan["Qb"], plan["Pb"]
        px = plan["px"]; plan["px"] = [px[1], px[0], px[3], px[2]]
        plan["raw"] = {k: (v[1], v[0], v[2]) for k, v in plan["raw"].items()}
    for (p, q), col in zip(((plan["px"][0], plan["px"][1]), (plan["px"][2], plan["px"][3])), ((0, 0, 255), (255, 0, 0))):
        cv2.arrowedLine(vis, tuple(int(x) for x in p), tuple(int(x) for x in q), col, 3, tipLength=0.08)
    cv2.putText(vis, f"{plan['a']}=red  {plan['b']}=blue  reach {plan['reach']}", (10, 470), 0, 0.5, (0, 0, 0), 2)
    cv2.imwrite(str(OUT / "fold_plan.jpg"), vis)
    print(f"FOLD PLAN: {plan['a']} arm carries {np.round(plan['Pa']).tolist()} -> {np.round(plan['Qa']).tolist()} mm, "
          f"{plan['b']} arm {np.round(plan['Pb']).tolist()} -> {np.round(plan['Qb']).tolist()} mm, reach {plan['reach']}", flush=True)
    seed = np.array(skill["grasp"]["q_deg"], float)
    jobs = {}

    def walk_edge(arm, inside, d):
        """From a point inside the cloth walk along unit d (1 mm steps) until the cloth mask ends -> edge point (mm)."""
        for k in range(120):
            pt = inside + k * d; u, v = px_of(arm, cal, pt, 2.0)
            if not (0 <= v < mask.shape[0] and 0 <= u < mask.shape[1]) or mask[v, u] == 0:
                return pt
        return None

    def scoop_job(arm, C, T, m, sn, seed):
        g_fit = C - SCOOP_IN_MM * sn                        # on the near edge, SCOOP_IN_MM in from the side corner
        E = walk_edge(arm, g_fit + 40.0 * m, -m)            # the REAL near edge there
        if E is None:
            raise ValueError(f"{arm}: near edge not found in the cloth mask")
        u = E / np.linalg.norm(E)
        S, F = E - SCOOP_BEFORE_MM * u, E + SCOOP_PAST_MM * u
        L = float((T - C) @ m)
        Pl = E + (L - 15.0) * m                             # the held strip lands just inside the far edge
        sd = seed.copy(); sd[0] = -np.degrees(np.arctan2(S[1], S[0]))
        for t in SCOOP_TILTS:
            q_hover, ax = ik_scoop(arm, cal, S, HOVER_MM, t, sd)
            if q_hover is None: continue
            # the slide runs at table height: every step from S to F must be reachable there too
            q_chk, ok = q_hover, True
            for f in np.linspace(0, 1, 6):
                q_chk, _ = ik_scoop(arm, cal, S + f * (F - S), 1.0, t, q_chk)
                if q_chk is None:
                    ok = False; break
            if not ok:
                print(f"  {arm}: tilt {t}: slide start r {np.hypot(*S):.0f} not reachable at table height", flush=True)
                continue
            q_end, _ = ik_scoop(arm, cal, F, 1.0, t, q_hover)
            q_up, _ = ik_scoop(arm, cal, F, LIFT_MM, t, q_end if q_end is not None else q_hover)
            q_carry, _ = ik_scoop(arm, cal, Pl, LIFT_MM, t, q_up if q_up is not None else q_hover)
            q_place, _ = ik_scoop(arm, cal, Pl, PLACE_MM, t, q_carry if q_carry is not None else q_hover)
            if any(x is None for x in (q_end, q_up, q_carry, q_place)):
                continue
            for pt, col in ((S, (0, 255, 0)), (F, (255, 0, 255)), (Pl, (0, 160, 255))):
                cv2.circle(vis, px_of(arm, cal, pt, 2.0), 6, col, -1)
            cv2.line(vis, px_of(arm, cal, S, 2.0), px_of(arm, cal, F, 2.0), (255, 0, 255), 2)
            cv2.imwrite(str(OUT / "fold_plan.jpg"), vis)
            print(f"  {arm}: SCOOP tilt {t} deg, fixed fingertip slides r {np.hypot(*S):.0f} -> {np.hypot(*F):.0f} mm "
                  f"under the near edge (r {np.hypot(*E):.0f}), lays it at r {np.hypot(*Pl):.0f}", flush=True)
            return dict(scoop=True, P=S, F=F, Q=Pl, u=u, tilt=t, ax=ax, q_hover=q_hover, q_up=q_up, q_carry=q_carry,
                        q_place=q_place, close=None, sink=0.0)
        raise ValueError(f"{arm}: no scoop pose: near edge at r {np.hypot(*E):.0f} mm is too close to the base "
                         f"(needs >= ~185 mm) -> slide the cloth ~{max(0, 185 - np.hypot(*E)):.0f} mm away from the arms")
    for arm, P, Q in ((plan["a"], plan["Pa"], plan["Qa"]), (plan["b"], plan["Pb"], plan["Qb"])):
        # SIDE-EDGE PINCH (2026-11-23): flat cloth slips out of jaws closing on its top. Fixed finger (kin tip) goes
        # EDGE_OUT_MM outside the side edge, EDGE_IN_MM along it from the corner; the moving finger lies on the cloth
        # and drags the edge into the fixed finger. Jaw line = sideways -> stays level when the tool tilts outward.
        C, T, cen = plan["raw"][arm]
        m = (T - C) / np.linalg.norm(T - C)                 # fold direction (carried corner -> target corner)
        sn = np.array([-m[1], m[0]]); sn = sn if sn @ (C - cen) > 0 else -sn   # side edge outward normal
        if SCOOP:
            jobs[arm] = scoop_job(arm, C, T, m, sn, seed)
            continue
        # the 4-corner fit is +-15 mm off on a crumpled edge: find the REAL edge in the cloth mask at this spot, walking
        # outward from 40 mm inside until the mask ends
        def real_edge(on_fit):                              # walk outward from 40 mm inside until the cloth mask ends
            a0 = on_fit - 40.0 * sn
            for k in range(90):
                pt = a0 + k * sn; u, v = px_of(arm, cal, pt, 2.0)
                if not (0 <= v < mask.shape[0] and 0 <= u < mask.shape[1]) or mask[v, u] == 0:
                    return pt
            return on_fit
        e_far, e_near = real_edge(C + EDGE_IN_MM * m), real_edge(T - EDGE_IN_MM * m)
        print(f"  {arm}: real side edge {float((e_far - C - EDGE_IN_MM * m) @ sn):+.0f} mm (far) "
              f"{float((e_near - T + EDGE_IN_MM * m) @ sn):+.0f} mm (near) vs the corner fit", flush=True)
        P = e_far + EDGE_OUT_MM * sn                         # fixed finger just outside the real edge
        Q = e_near + EDGE_OUT_MM * sn                        # the same edge point after the fold lands over the near edge
        close = sn
        sd = seed.copy(); sd[0] = -np.degrees(np.arctan2(P[1], P[0]))
        q_hover, tilt_p, ax_p = ik_down(arm, cal, P, HOVER_MM, sd, close, signed=True)
        q_up, _, _ = ik_down(arm, cal, P, LIFT_MM, q_hover, close, signed=True)
        q_carry, tilt_q, _ = ik_down(arm, cal, Q, LIFT_MM, q_up, close, signed=True)
        q_place, _, _ = ik_down(arm, cal, Q, PLACE_MM, q_carry, close, signed=True)
        xj = kin.fk(q_hover)[:3, 0]
        for pt, col in ((P, (0, 255, 0)), (Q, (0, 160, 255))):
            cv2.circle(vis, px_of(arm, cal, pt, 2.0), 6, col, -1)
        mv_px = px_of(arm, cal, P - 30.0 * sn, 2.0)              # where the moving finger lands (~30 mm inward)
        cv2.circle(vis, mv_px, 6, (255, 0, 255), 2)
        cv2.imwrite(str(OUT / "fold_plan.jpg"), vis)
        print(f"  {arm}: fixed finger at {np.round(P).tolist()} mm (r {np.hypot(*P):.0f}), x_jaw.out {float(xj[:2] @ sn):+.2f} "
              f"level {abs(xj[2]):.2f}", flush=True)
        jobs[arm] = dict(P=P, Q=Q, close=close, q_hover=q_hover, q_up=q_up, q_carry=q_carry, q_place=q_place, ax=ax_p, tilt=(tilt_p, tilt_q))
        print(f"  {arm}: tool tilt at grasp {tilt_p} deg, at place {tilt_q} deg", flush=True)
    if DRY:
        print("DRY: plan OK, no motion. Picture: logs/fold/fold_plan.jpg"); return

    import tkinter as tk
    root = tk.Tk(); root.title("FOLD TRIAL - SPACE start, Q stop"); lab = tk.Label(root, font=("Sans", 16), width=60, height=4); lab.pack()
    st = {"go": False, "quit": False, "end": False}
    # closing the window = Q (freeze); closing it again while frozen = end the program (arms hold where they are)
    root.protocol("WM_DELETE_WINDOW", lambda: st.update(end=True) if st["quit"] else st.update(quit=True))
    root.bind("<Key>", lambda e: st.update(go=True) if e.char == " " else (st.update(quit=True) if e.char.lower() == "q" else None))
    while not st["go"] and not st["quit"]:
        try: lab.configure(text="SPACE = start the fold, Q = quit"); root.update()
        except tk.TclError: st["quit"] = True
        time.sleep(0.05)
    if st["quit"]:
        return
    arms = {}
    for a in ("right", "left"):
        f = two_arm.connect(a); execute.boost_gripper(f); execute.smooth_servos(f)
        arms[a] = execute.Mover(f, lambda: st["quit"], name=a)      # Q = both arms freeze where they are
        q0 = arms[a].q.copy()
        rests = json.loads(REST_FILE.read_text()) if REST_FILE.exists() else {}
        if q0[1] < -85 and q0[2] > 80:                 # starts folded = the real rest -> remember it
            rests[a] = np.round(q0, 2).tolist(); REST_FILE.write_text(json.dumps(rests, indent=1))
            arms[a].rest = q0
        elif a in rests:
            arms[a].rest = np.array(rests[a], float)
        else:                                           # unknown rest: finish lifted where it started, never down at the cloth
            arms[a].rest = q0
            print(f"  [{a}] no saved rest pose: it will finish at its start pose", flush=True)
    bar = threading.Barrier(2)
    log = {}

    def touch_down(arm, mv, J):
        return feel_down(arm, mv, J, cal)                  # moved to module level 29 Nov (same body, Round 2 reuses it)

    def run(arm):
        mv, J = arms[arm], jobs[arm]
        try:
            mv.gripper(55.0, wait=0.4)
            mv.move(J["q_up"]); mv.move(J["q_hover"], settle_s=0.4)
            c = touch_down(arm, mv, J); log[arm] = {"table_contact_mm": c}
            if c == "blocked":                         # something in the way: both arms abort (barrier) and go home
                bar.abort(); mv.move(J["q_up"]); return
            print(f"  [{arm}] table felt at {c} mm (nominal 0)", flush=True)
            if J.get("scoop"):
                # slide the fixed jaw outward along the table under the edge; the moving jaw closes gradually on the way
                tz = execute.table_z(cal[arm]); n = int(np.ceil(np.linalg.norm(J["F"] - J["P"]) / SCOOP_STEP_MM))
                for k in range(1, n + 1):
                    f = k / n; xy = J["P"] + f * (J["F"] - J["P"])
                    q, e = kin.ik(np.array([xy[0], xy[1], tz + J["z_touch"]]), mv.q, down=False, axis=J["ax"])
                    if e > 3.0:
                        print(f"  [{arm}] slide step {k}: no IK ({e:.0f} mm) -> stop sliding here", flush=True); break
                    f_edge = SCOOP_BEFORE_MM / (SCOOP_BEFORE_MM + SCOOP_PAST_MM)    # tip passes the cloth edge here
                    g_cmd = 55.0 if f <= f_edge else 55.0 - (f - f_edge) / (1 - f_edge) * 30.0   # close once under the edge
                    mv.move(q, grip=g_cmd, settle_s=0.03)
                    lag = float(np.abs(q - mv.read())[1:4].max())
                    if lag > 6.0:
                        print(f"  [{arm}] slide stopped at {f*100:.0f}%: pushing something (lag {lag:.1f} deg)", flush=True)
                        break
                print(f"  [{arm}] scoop slide done: {np.linalg.norm(xy - J['P']):.0f} mm", flush=True)
                J["P"] = xy                                   # grasp-test lift/put-back happen here
            g = mv.grasp_ff(execute.GRIP_CLOSED, deg_s=12.0) if J.get("scoop") else mv.grasp_ff(execute.GRIP_CLOSED)
            log[arm]["grip"] = {k: (round(float(v), 2) if isinstance(v, (int, float, np.floating)) else v)
                                for k, v in g.items() if k != "trace"}
            cloth_in = float(g.get("pos", 0)) > CLOTH_HELD_POS
            log[arm]["cloth_in_jaws"] = cloth_in
            print(f"  [{arm}] pinch: jaw pos {g.get('pos')} -> {'CLOTH IN THE JAWS' if cloth_in else 'empty (closed on air)'}", flush=True)
            bar.wait(timeout=60)                       # both corners pinched -> lift together
            if GRASP_TEST:
                mv.bias_limit = execute.MAX_BIAS
                q_t, _ = kin.ik(np.array([J["P"][0], J["P"][1], execute.table_z(cal[arm]) + TEST_LIFT_MM]), mv.q, down=False, axis=J["ax"])
                mv.move(q_t, settle_s=0.4)
                bar.wait(timeout=60)
                if arm == plan["a"]:                   # one photo with both corners up
                    im = cam.fresh("top", settle_frames=3)
                    cv2.imwrite(str(OUT / f"grasp_test_{time.strftime('%H%M%S')}.jpg"), im)
                    print("  GRASP TEST photo saved (both corners should be in the air)", flush=True)
                time.sleep(1.5)
                pos, load, _ = mv.grip_sense()
                log[arm]["after_lift"] = {"jaw_pos": round(float(pos), 2), "jaw_load": float(load)}
                print(f"  [{arm}] after lift: jaw pos {pos:.1f} (empty jaws close to ~0.9)", flush=True)
                bar.wait(timeout=60)
                mv.bias_limit = 0.0
                q_dn, _ = kin.ik(np.array([J["P"][0], J["P"][1], execute.table_z(cal[arm]) + 8.0]), mv.q, down=False, axis=J["ax"])
                mv.move(q_dn, settle_s=0.3)                # lay the corner back 8 mm over the table, then open
                mv.gripper(55.0, wait=0.4)
                mv.move(J["q_up"], settle_s=0.2)
                return
            mv.bias_limit = execute.MAX_BIAS
            mv.move(J["q_up"], settle_s=0.2)
            bar.wait(timeout=60)
            mv.move(J["q_carry"], settle_s=0.2)        # same-duration joint moves -> roughly together
            bar.wait(timeout=60)
            mv.move(J["q_place"], settle_s=0.3)
            mv.gripper(55.0, wait=0.4)
            if J.get("scoop"):
                q_off, _ = ik_scoop(arm, cal, J["Q"], LIFT_MM, J["tilt"], J["q_place"])
            else:
                q_off, _, _ = ik_down(arm, cal, J["Q"], LIFT_MM, J["q_place"], J["close"])
            if q_off is not None:
                mv.move(q_off)
        finally:
            try:
                execute.go_home_safe(mv, mv.rest, cal[arm])
            except Exception as e:
                print(f"  [{arm}] home failed: {e}", flush=True)
    ts = [threading.Thread(target=run, args=(a,), daemon=True) for a in ("right", "left")]
    for t in ts: t.start()
    while any(t.is_alive() for t in ts) and not st["end"]:
        try:
            lab.configure(text="FOLDING ... (Q = freeze both arms)" if not st["quit"] else "FROZEN - arms holding. Close this window to end")
            root.update()
        except tk.TclError:
            st["quit"] = True                          # window gone -> freeze, keep the arm threads alive (no crash)
        time.sleep(0.05)
    img2 = cam.fresh("top", settle_frames=3)
    img2 = cv2.resize(img2, (640, int(img2.shape[0] * 640 / img2.shape[1]))) if img2.shape[1] > 640 else img2
    tag = time.strftime("%H%M%S")
    cv2.imwrite(str(OUT / f"fold_after_{tag}.jpg"), img2)
    json.dump({"plan": {k: (np.round(v, 1).tolist() if isinstance(v, np.ndarray) else v) for k, v in plan.items() if k != "px"}, "log": log},
              open(OUT / f"fold_{tag}.json", "w"), indent=1, default=str)
    print(f"FOLD TRIAL DONE: photo logs/fold/fold_after_{tag}.jpg", flush=True)
    for a in arms:
        try: arms[a].f.disconnect()
        except Exception: pass


# =====================================================================================================================
# GAME 2 ROUND 2 (29 Nov 2026): four pastel 300 mm cloths, TWO folds each; the two CENTRAL cloths first, the outer two
# only later (user: "just build a simple logic ... fold both microfibres first and then the other two").
#   python fold_trial.py --round2 --dry           # look + plan (fold 1 AND the fold 2 it leaves) for the central cloths
#   python fold_trial.py --round2                 # live: SPACE starts (or --go), Q freezes both arms
#   --until grasp   : Experiment C - both arms scoop the chosen edge, lift 15 mm, held check, put back, release
#   --until fold1   : one first fold, look, verify, stop
#   --until cloth   : both folds of the first cloth, stop
#   --cloths 4      : after the central two, also the outer two (only if they can be folded where they lie)
#   --max-s 300     : no new fold starts unless it fits before this deadline
# Same fold primitive as the proven fold 1 (fixed-jaw scoop under an edge, feel_down, carry, release, go_home_safe).
# New: colour cloth finder (4 colours = 4 identities, touching cloths stay separate), two-stage planner (a fold-1
# candidate is rejected when it leaves no reachable fold 2), cloth-held check HELD/EMPTY/UNKNOWN (only HELD moves the
# cloth), anchor-and-fold for fold 2 (one arm holds the stationary half during the scoop + lift), fold verification
# from a fresh top photo (area ratio AND shape), per-cloth state + bounded retries, 300 s deadline.
# =====================================================================================================================
def _arg(name, default):
    if name in sys.argv and sys.argv.index(name) + 1 < len(sys.argv):
        return sys.argv[sys.argv.index(name) + 1]
    return default


R2 = "--round2" in sys.argv
R2_CLOTHS = int(_arg("--cloths", "2"))
R2_UNTIL = _arg("--until", "all")                 # grasp | fold1 | cloth | all
R2_MAX_S = float(_arg("--max-s", "300"))
R2_GO = "--go" in sys.argv
# grab for an edge the arm does NOT face radially (29 Nov user: build both, the live grasp test picks):
#   pinch  = side-edge pinch (23 Nov 8515b56): fixed finger 8 mm OUTSIDE the edge, moving finger on the cloth drags it in
#   vscoop = upright sideways scoop: fixed finger leads, slides along the table from 8 mm before to 12 mm under the edge
R2_SIDE = _arg("--side", "pinch")
# Lab hue angle (deg, atan2(b*, a*) after the table white balance). Pastels: pink a+, yellow b+, green a- b+, blue b-.
CLOTH_HUE = {"pink": 10.0, "yellow": 95.0, "green": 150.0, "blue": 255.0}
CLOTH_HUE_TOL = float(os.environ.get("CHAND_CLOTH_HUE_TOL", "45"))
CLOTH_CHROMA_MIN = float(os.environ.get("CHAND_CLOTH_CHROMA", "7"))    # TUNE live: table ~0-4 after white balance
CLOTH_CHROMA_MAX = 48.0                          # hot-pink fingertips / saturated objects are above this
CLOTH_MIN_PX = 5000                              # 300 mm cloth ~ 250 x 255 px; folded twice ~ 16k px
TOP_PX = 70                                      # robot bases at the top of the image (same as find_cloth)
ZONE = perceive.BLACK_LINE_POLY                  # inner edge of the black tape (640x480, measured 28 Nov)
R2_INSET = {1: 40.0, 2: 25.0}                    # grab this far in from the corners along the edge (fold 2 edge = 150 mm)
SCOOP_R_MIN = 175.0                              # scoop needs the edge this far from the base (proven fold: >= ~185)
SCOOP_ALIGN = 0.70                               # cos(arm radial dir, into-cloth dir): the 5-DOF wrist only tilts radially
MIN_GAP_MM = 90.0                                # the two grasp points at least this far apart (hands side by side)
ANCHOR_PENALTY, ZONE_PENALTY = 40.0, 60.0        # planner score = worst reach mm + penalties
ARC_MM = 100.0                                   # carry: lift 70 -> mid-way up to this -> over -> place 20
LIFT_CHECK_MM = 15.0                             # small lift for the cloth-held check
CLOTH_EMPTY_POS = float(os.environ.get("CHAND_CLOTH_EMPTY", "1.3"))   # jaw pos: empty 0.9-1.3, cloth 1.8-2.0 (23 Nov)
FOLD_EST_S = 70.0                                # one fold incl. look; no fold starts later than deadline - this
SYNC_S = 45.0                                    # bounded wait at every two-arm checkpoint
SYNC = ("anchored", "closed", "checked", "up", "clear", "mid", "over", "placed")


def order4(p):
    p = np.asarray(p, float); c0 = p.mean(0)
    return p[np.argsort(np.arctan2(p[:, 1] - c0[1], p[:, 0] - c0[0]))]


def corners_of(c):
    peri = cv2.arcLength(c, True)
    for eps in (0.02, 0.03, 0.04, 0.06):
        ap = cv2.approxPolyDP(c, eps * peri, True)
        if len(ap) == 4 and cv2.isContourConvex(ap):
            return order4(ap.reshape(4, 2))
    return order4(cv2.boxPoints(cv2.minAreaRect(c)))


def find_cloths(img):
    """Pastel cloths on the white table -> [dict(colour, contour, mask, area, corners(4 px, ordered), centre)].
    Lab chroma after a table white balance; every pixel goes to the NEAREST of the 4 colour hues, so two cloths that
    touch never merge (different colours). Also returns (a0, b0, chroma, hue) for the diagnostic image."""
    lab = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    L, a, b = lab[..., 0], lab[..., 1] - 128.0, lab[..., 2] - 128.0
    band = (slice(TOP_PX + 5, 160), slice(None))             # bare table between the bases and the black line
    a0, b0 = float(np.median(a[band])), float(np.median(b[band]))
    a, b = a - a0, b - b0
    chroma = np.hypot(a, b); hue = np.degrees(np.arctan2(b, a)) % 360.0
    ok = (chroma > CLOTH_CHROMA_MIN) & (chroma < CLOTH_CHROMA_MAX) & (L > 70)
    ok[:TOP_PX, :] = False
    names = list(CLOTH_HUE); hs = np.array([CLOTH_HUE[n] for n in names])
    d = np.abs((hue[..., None] - hs + 180.0) % 360.0 - 180.0)
    best, dmin = d.argmin(-1), d.min(-1)
    out = []
    for i, name in enumerate(names):
        m = (ok & (best == i) & (dmin < CLOTH_HUE_TOL)).astype(np.uint8) * 255
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cs:
            continue
        c = max(cs, key=cv2.contourArea); area = float(cv2.contourArea(c))
        if area < CLOTH_MIN_PX:
            continue
        full = np.zeros(m.shape, np.uint8); cv2.drawContours(full, [c], -1, 255, -1)
        mo = cv2.moments(c)
        out.append(dict(colour=name, contour=c, mask=full, area=area, corners=corners_of(c),
                        centre=(mo["m10"] / mo["m00"], mo["m01"] / mo["m00"]),
                        chroma=round(float(np.median(chroma[full > 0])), 1)))
    return out, (a0, b0, chroma, hue)


class Geo:
    """px <-> each arm's mm on the table (+2 mm), and the right-arm frame as the common frame."""
    def __init__(self, cal):
        self.cal = cal; self.tz = {a: execute.table_z(cal[a]) for a in cal}

    def mm(self, arm, p):
        return np.array(perceive.to_mm_z(float(p[0]), float(p[1]), self.tz[arm] + 2.0, self.cal[arm]))

    def r(self, arm, p):
        return float(np.hypot(*self.mm(arm, p)))


def in_zone(pts_px):
    return all(cv2.pointPolygonTest(ZONE, (float(u), float(v)), False) >= 0 for u, v in pts_px)


def _lerp(p, q, t):
    return np.asarray(p, float) + t * (np.asarray(q, float) - np.asarray(p, float))


def plan_cloth(cl, geo, stage, others=(), lookahead=True):
    """Every edge fold of this cloth outline, best first, + the rejection reasons. Geometry only (reach, scoop
    direction per arm, hand gap, neighbour cloth at the edge, final square inside the black line); the IK and the
    real-edge walk run in build_jobs for the chosen candidate. stage 1 looks ahead: a fold 1 is only a candidate if
    the rectangle it leaves has a fold 2."""
    P = np.asarray(cl["corners"], float); cands, rejects = [], []
    R = np.array([geo.mm("right", p) for p in P])
    for k in range(4):
        i1, i2, j2, j1 = k, (k + 1) % 4, (k + 2) % 4, (k + 3) % 4     # edge i1-i2 is carried onto edge j1-j2
        Le = float(np.linalg.norm(R[i2] - R[i1]))
        depth = 0.5 * float(np.linalg.norm(R[j1] - R[i1]) + np.linalg.norm(R[j2] - R[i2]))
        tag = f"edge {k} ({Le:.0f}x{depth:.0f} mm)"
        if stage == 2 and Le > 0.85 * depth:
            rejects.append(f"{tag}: long edge (fold 2 carries a SHORT edge)"); continue
        if min(Le, depth) < 60:
            rejects.append(f"{tag}: too small"); continue
        t = min(0.45, R2_INSET[stage] / Le); s = (depth - 15.0) / depth
        stay = [_lerp(P[i1], P[j1], 0.5), _lerp(P[i2], P[j2], 0.5), P[j2], P[j1]]     # what is left after this fold
        bad_nb = []
        for tt in (t, 0.5, 1 - t):                                     # just outside the edge: another cloth there?
            g = _lerp(P[i1], P[i2], tt); o = _lerp(g, _lerp(P[j1], P[j2], tt), -12.0 / depth)
            for oc in others:
                u, v = int(round(o[0])), int(round(o[1]))
                if 0 <= v < oc["mask"].shape[0] and 0 <= u < oc["mask"].shape[1] and oc["mask"][v, u]:
                    bad_nb.append(oc["colour"])
        if bad_nb:
            rejects.append(f"{tag}: {bad_nb[0]} cloth lies against this edge (scoop would go under it)"); continue

        def scoop_ok(arm, tt):
            g = _lerp(P[i1], P[i2], tt); o = _lerp(P[j1], P[j2], tt); pl = _lerp(g, o, s)
            G, O = geo.mm(arm, g), geo.mm(arm, o); rg, rp = float(np.hypot(*G)), geo.r(arm, pl)
            m = (O - G) / max(1e-6, np.linalg.norm(O - G)); al = float(G @ m) / max(rg, 1e-6)
            if rg < (SCOOP_R_MIN if float(G @ m) / max(rg, 1e-6) >= SCOOP_ALIGN else LO): return None, f"{arm} grab r {rg:.0f} < {SCOOP_R_MIN:.0f} (too close to its base)"
            if rg > HI: return None, f"{arm} grab r {rg:.0f} > {HI:.0f}"
            if not LO <= rp <= HI: return None, f"{arm} place r {rp:.0f} outside {LO:.0f}-{HI:.0f}"
            role = dict(kind="scoop", g_px=g, o_px=o, pl_px=pl, depth=depth, r=max(rg, rp))
            if al < SCOOP_ALIGN:                                    # not facing this arm radially -> sideways grab
                if R2_SIDE not in ("pinch", "vscoop"):
                    return None, f"{arm} scoop direction off its radial line (cos {al:.2f} < {SCOOP_ALIGN})"
                role.update(kind="side", r=max(rg, rp) + 10.0)      # small preference for the proven radial scoop
            return role, None

        def anchor_ok(arm):
            h = _lerp(_lerp(P[i1], P[i2], 0.5), _lerp(P[j1], P[j2], 0.5), 0.75)   # middle of the half that stays
            rh = geo.r(arm, h)
            if not LO <= rh <= HI - 60: return None, f"{arm} anchor r {rh:.0f} outside {LO:.0f}-{HI - 60:.0f}"
            return dict(kind="anchor", h_px=h, r=rh), None

        for A, B in (("right", "left"), ("left", "right")):
            ra, wa = scoop_ok(A, t); rb, wb = scoop_ok(B, 1 - t)
            if ra and rb:
                gap = float(np.linalg.norm(geo.mm("right", ra["g_px"]) - geo.mm("right", rb["g_px"])))
                if gap < MIN_GAP_MM:
                    rejects.append(f"{tag} {A}+{B}: hands only {gap:.0f} mm apart")
                else:
                    cands.append(dict(stage=stage, key=f"s{stage}e{k}{A[0]}{B[0]}", edge=k, roles={A: ra, B: rb},
                                      kind="pair", stay=stay, score=max(ra["r"], rb["r"]),
                                      arrows=[(ra["g_px"], ra["pl_px"]), (rb["g_px"], rb["pl_px"])]))
            else:
                rejects.append(f"{tag} {A}+{B} pair: {wa or wb}")
            if stage == 2:                                         # anchor-and-fold: A folds the edge middle, B holds
                rm, wm = scoop_ok(A, 0.5); rh, wh = anchor_ok(B)
                if rm and rh:
                    cands.append(dict(stage=stage, key=f"s{stage}e{k}{A[0]}A", edge=k, roles={A: rm, B: rh},
                                      kind="anchor", stay=stay, score=max(rm["r"], rh["r"]) + ANCHOR_PENALTY,
                                      arrows=[(rm["g_px"], rm["pl_px"])]))
                else:
                    rejects.append(f"{tag} {A} folds, {B} anchors: {wm or wh}")
    for c in cands:
        if stage == 2:
            c["final"] = c["stay"]
        elif lookahead:
            nxt, why = plan_cloth(dict(corners=order4(c["stay"]), colour=cl["colour"]), geo, 2, others, lookahead=False)
            if not nxt:
                c["score"] = None; rejects.append(f"{c['key']}: fold 1 OK but NO fold 2 after it ({why[:2]})"); continue
            c["next"] = nxt[0]; c["final"] = nxt[0]["stay"]; c["score"] += 0.3 * nxt[0]["score"]
        if "final" in c and not in_zone(c["final"]):
            c["score"] += ZONE_PENALTY; c["zone_ok"] = False
        else:
            c["zone_ok"] = True
    cands = sorted([c for c in cands if c["score"] is not None], key=lambda c: c["score"])
    return cands, rejects


def scoop_job_r2(arm, geo, mask, role, seed):
    """Proven scoop (scoop_job in main) for any edge: find the REAL edge in the mask (walk in px from 40 mm inside),
    fixed fingertip from SCOOP_BEFORE before it to SCOOP_PAST under it along the arm's radial line, carry with a
    mid-way arc, place 15 mm inside the far edge."""
    cal = geo.cal; g, o = np.asarray(role["g_px"], float), np.asarray(role["o_px"], float)
    d = (o - g) / np.linalg.norm(o - g); mmpx = role["depth"] / np.linalg.norm(o - g)
    E_px = None
    for kpx in range(0, int(120 / mmpx)):                          # from 40 mm inside back out until the mask ends
        p = g + (40.0 / mmpx - kpx) * d; u, v = int(round(p[0])), int(round(p[1]))
        if not (0 <= v < mask.shape[0] and 0 <= u < mask.shape[1]) or mask[v, u] == 0:
            E_px = p; break
    if E_px is None:
        raise ValueError(f"{arm}: cloth edge not found in the mask")
    E, O = geo.mm(arm, E_px), geo.mm(arm, o); m = (O - E) / np.linalg.norm(O - E)
    u = E / np.linalg.norm(E)
    S, F = E - SCOOP_BEFORE_MM * u, E + SCOOP_PAST_MM * u
    L = float((O - E) @ m); Pl = E + (L - 15.0) * m; Mid = E + 0.5 * (L - 15.0) * m
    sd = np.array(seed, float); sd[0] = -np.degrees(np.arctan2(S[1], S[0]))
    why = []
    for t in SCOOP_TILTS:
        q_hover, ax = ik_scoop(arm, cal, S, HOVER_MM, t, sd)
        if q_hover is None:
            why.append(f"tilt {t}: no hover IK"); continue
        q_chk, ok = q_hover, True
        for f in np.linspace(0, 1, 6):                             # the whole slide at table height must be reachable
            q_chk, _ = ik_scoop(arm, cal, S + f * (F - S), 1.0, t, q_chk)
            if q_chk is None:
                ok = False; break
        if not ok:
            why.append(f"tilt {t}: slide not reachable at table height"); continue
        q_end, _ = ik_scoop(arm, cal, F, 1.0, t, q_hover)
        q_up, _ = ik_scoop(arm, cal, F, LIFT_MM, t, q_end if q_end is not None else q_hover)
        q_mid, _ = ik_scoop(arm, cal, Mid, ARC_MM, t, q_up if q_up is not None else q_hover)
        q_carry, _ = ik_scoop(arm, cal, Pl, LIFT_MM, t, q_mid if q_mid is not None else q_up if q_up is not None else q_hover)
        q_place, _ = ik_scoop(arm, cal, Pl, PLACE_MM, t, q_carry if q_carry is not None else q_hover)
        if any(x is None for x in (q_end, q_up, q_carry, q_place)):
            why.append(f"tilt {t}: lift/carry/place IK"); continue
        q_off, _ = ik_scoop(arm, cal, Pl, LIFT_MM, t, q_place)
        return dict(kind="scoop", P=S, F=F, Q=Pl, E_px=E_px, u=u, tilt=t, ax=ax, q_hover=q_hover, q_up=q_up,
                    q_mid=q_mid, q_carry=q_carry, q_place=q_place, q_off=q_off, sink=0.0,
                    r=(round(float(np.hypot(*S))), round(float(np.hypot(*Pl)))))
    raise ValueError(f"{arm}: no scoop pose at edge r {np.hypot(*E):.0f} ({'; '.join(why)})")


def side_job(arm, geo, mask, role, seed):
    """Sideways grab (any edge direction), tool as upright as reach allows (ik_down), jaw line across the edge.
    pinch : fixed finger (kin tip) EDGE_OUT_MM outside the real edge, moving finger inward on the cloth, feel down,
            sink PINCH_SINK_MM, close -> the moving finger drags the edge into the fixed one (no slide).
    vscoop: fixed finger INWARD (leading), starts SCOOP_BEFORE_MM before the edge, slides SCOOP_BEFORE+PAST along the
            table into the cloth while the moving finger closes behind it."""
    cal = geo.cal; g, o = np.asarray(role["g_px"], float), np.asarray(role["o_px"], float)
    d = (o - g) / np.linalg.norm(o - g); mmpx = role["depth"] / np.linalg.norm(o - g)
    E_px = None
    for kpx in range(0, int(120 / mmpx)):
        p = g + (40.0 / mmpx - kpx) * d; u, v = int(round(p[0])), int(round(p[1]))
        if not (0 <= v < mask.shape[0] and 0 <= u < mask.shape[1]) or mask[v, u] == 0:
            E_px = p; break
    if E_px is None:
        raise ValueError(f"{arm}: cloth edge not found in the mask")
    E, O = geo.mm(arm, E_px), geo.mm(arm, o); m = (O - E) / np.linalg.norm(O - E)
    if R2_SIDE == "pinch":
        S = F = E - EDGE_OUT_MM * m; xdir = -m; sink = PINCH_SINK_MM
    else:
        S, F = E - SCOOP_BEFORE_MM * m, E + SCOOP_PAST_MM * m; xdir = m; sink = 0.0
    L = float((O - E) @ m); Pl = S + (L - 15.0) * m; Mid = S + 0.5 * (L - 15.0) * m
    sd = np.array(seed, float); sd[0] = -np.degrees(np.arctan2(S[1], S[0]))
    try:
        q_hover, tilt, ax = ik_down(arm, cal, S, HOVER_MM, sd, xdir, signed=True)
        ik_down(arm, cal, F, 1.0, q_hover, xdir, signed=True)          # slide end / grasp at table height
        q_up, _, _ = ik_down(arm, cal, F, LIFT_MM, q_hover, xdir, signed=True)
        try:
            q_mid, _, _ = ik_down(arm, cal, Mid, ARC_MM, q_up, xdir, signed=True)
        except ValueError:
            q_mid = None
        q_carry, _, _ = ik_down(arm, cal, Pl, LIFT_MM, q_mid if q_mid is not None else q_up, xdir, signed=True)
        q_place, _, _ = ik_down(arm, cal, Pl, PLACE_MM, q_carry, xdir, signed=True)
    except ValueError as e:
        raise ValueError(f"{arm}: {R2_SIDE} at edge r {np.hypot(*E):.0f}: {e}")
    return dict(kind="scoop", grab=R2_SIDE, P=S, F=F, Q=Pl, E_px=E_px, tilt=tilt, ax=ax, q_hover=q_hover, q_up=q_up,
                q_mid=q_mid, q_carry=q_carry, q_place=q_place, q_off=q_carry, sink=sink,
                r=(round(float(np.hypot(*S))), round(float(np.hypot(*Pl)))))


def anchor_job(arm, geo, role, seed):
    H = geo.mm(arm, role["h_px"]); sd = np.array(seed, float); sd[0] = -np.degrees(np.arctan2(H[1], H[0]))
    q_hover, tilt, ax = ik_down(arm, geo.cal, H, HOVER_MM, sd)
    q_up, _, _ = ik_down(arm, geo.cal, H, ARC_MM, q_hover)
    return dict(kind="anchor", P=H, ax=ax, tilt=tilt, q_hover=q_hover, q_up=q_up, sink=0.0, r=round(float(np.hypot(*H))))


def build_jobs(cand, cl, geo, seed):
    mk = {"scoop": lambda a, r: scoop_job_r2(a, geo, cl["mask"], r, seed), "side": lambda a, r: side_job(a, geo, cl["mask"], r, seed),
          "anchor": lambda a, r: anchor_job(a, geo, r, seed)}
    return {arm: mk[role["kind"]](arm, role) for arm, role in cand["roles"].items()}


def cloth_status(pos):
    if pos != pos:
        return "FAULT"
    if pos >= CLOTH_HELD_POS:
        return "HELD"
    if pos <= CLOTH_EMPTY_POS:
        return "EMPTY"
    return "UNKNOWN"


def box_mm(cl, geo):
    """minAreaRect of the cloth -> (long, short) side in mm (right-arm frame)."""
    b = cv2.boxPoints(cv2.minAreaRect(cl["contour"])); B = [geo.mm("right", p) for p in b]
    s = sorted([float(np.linalg.norm(B[1] - B[0])), float(np.linalg.norm(B[2] - B[1]))])
    return s[1], s[0]


def verify_fold(cl, area0, stage, geo):
    """Fold done? Area ratio AND shape (never area alone). Returns (ok, text)."""
    if cl is None:
        return False, "cloth not detected after the fold"
    ratio = cl["area"] / area0; lo_, sh = box_mm(cl, geo); asp = lo_ / max(sh, 1.0)
    txt = f"area {ratio:.2f} of unfolded, box {lo_:.0f} x {sh:.0f} mm (aspect {asp:.2f})"
    if stage == 1:
        return (0.30 <= ratio <= 0.72 and 1.35 <= asp <= 2.9), txt + " - want ~0.5, 300x150, aspect ~2"
    return (0.12 <= ratio <= 0.42 and asp <= 1.6), txt + " - want ~0.25, 150x150, aspect ~1"


def draw_r2(img, cloths, geo, cand=None, jobs=None, rejects=(), title=""):
    vis = img.copy()
    over = vis.copy()                                               # reach rings: right = red tint, left = blue tint
    for v in range(TOP_PX, vis.shape[0], 8):
        for u in range(0, vis.shape[1], 8):
            for arm, col in (("right", (0, 0, 255)), ("left", (255, 0, 0))):
                if SCOOP_R_MIN <= geo.r(arm, (u, v)) <= HI:
                    cv2.circle(over, (u + (2 if arm == "left" else -2), v), 1, col, -1)
    vis = cv2.addWeighted(over, 0.5, vis, 0.5, 0)
    cv2.polylines(vis, [ZONE.astype(np.int32)], True, (0, 0, 0), 2)
    for cl in cloths:
        cv2.drawContours(vis, [cl["contour"]], -1, (60, 60, 60), 2)
        for i, (u, v) in enumerate(cl["corners"]):
            cv2.circle(vis, (int(u), int(v)), 5, (0, 255, 255), -1); cv2.putText(vis, str(i), (int(u) + 4, int(v) - 4), 0, 0.4, (0, 0, 0), 1)
        cu, cv_ = (int(x) for x in cl["centre"])
        cv2.putText(vis, f"{cl['colour']} {cl.get('state', '')}", (cu - 40, cv_), 0, 0.5, (0, 0, 0), 2)
    if cand is not None:
        for g, pl in cand["arrows"]:
            cv2.arrowedLine(vis, tuple(int(x) for x in g), tuple(int(x) for x in pl), (0, 0, 255), 3, tipLength=0.08)
        cv2.polylines(vis, [np.array(cand["stay"], np.int32)], True, (0, 200, 0), 2)       # after this fold
        if cand.get("final") is not None:
            cv2.polylines(vis, [np.array(cand["final"], np.int32)], True, (255, 0, 255), 2)  # final square
        if cand.get("next") is not None:
            for g, pl in cand["next"]["arrows"]:
                cv2.arrowedLine(vis, tuple(int(x) for x in g), tuple(int(x) for x in pl), (255, 0, 255), 2, tipLength=0.08)
        for arm, role in cand["roles"].items():
            if role["kind"] == "anchor":
                cv2.drawMarker(vis, tuple(int(x) for x in role["h_px"]), (255, 255, 0), cv2.MARKER_TILTED_CROSS, 18, 3)
    if jobs:
        for arm, J in jobs.items():
            if J["kind"] == "scoop":
                cv2.circle(vis, tuple(int(x) for x in J["E_px"]), 6, (0, 255, 0), -1)
                cv2.putText(vis, f"{arm} {J.get('grab', 'scoop')} t{J['tilt']}", tuple(int(x) + 6 for x in J["E_px"]), 0, 0.45, (0, 0, 0), 2)
    y = 18
    for line_ in ([title] + list(rejects)[:12]):
        cv2.putText(vis, line_[:95], (4, y), 0, 0.38, (0, 0, 0), 2); cv2.putText(vis, line_[:95], (4, y), 0, 0.38, (255, 255, 255), 1); y += 14
    return vis


def run_fold_r2(arms, jobs, cal, until_grasp=False):
    """One fold with both arms in lock-step (checkpoints SYNC, bounded waits). Scoop arms: open, hover, feel, slide
    under the edge, close, lift 15 mm, held check; anchor arm: jaws closed, feel down onto the half that stays, hold
    through the scoop + lift, then leave. Only when EVERY scoop arm reads HELD do they carry (lift, mid-way arc,
    over, place, open). Any fault -> the paired operation stops: scoop arms open and go home; a guard trip freezes
    that arm (no automatic home with an unknown pose). Returns (ok, reason, log)."""
    bar = threading.Barrier(len(jobs), timeout=SYNC_S); status, log, out = {}, {}, {"fail": None}

    def sync(name):
        bar.wait()

    def lift_by(mv, J, arm, dz):
        q, _ = kin.ik(np.array([J["P"][0], J["P"][1], execute.table_z(cal[arm]) + dz]), mv.q, down=False, axis=J["ax"])
        mv.move(q, settle_s=0.4)

    def scoop(arm, mv, J):
        lg = log[arm] = {"kind": J.get("grab", "scoop"), "tilt": J["tilt"], "r": J["r"]}
        mv.gripper(55.0, wait=0.4); mv.move(J["q_up"]); mv.move(J["q_hover"], settle_s=0.4)
        sync("anchored")
        c = feel_down(arm, mv, J, cal); lg["table_contact_mm"] = c
        if c == "blocked":
            raise RuntimeError(f"{arm}: blocked before the table")
        tz = execute.table_z(cal[arm]); n = int(np.ceil(np.linalg.norm(J["F"] - J["P"]) / SCOOP_STEP_MM)); xy = J["P"]   # pinch: n = 0
        f_edge = SCOOP_BEFORE_MM / (SCOOP_BEFORE_MM + SCOOP_PAST_MM)
        for k in range(1, n + 1):                              # proven scoop slide (main/run), unchanged
            f = k / n; xy_k = J["P"] + f * (J["F"] - J["P"])
            q, e = kin.ik(np.array([xy_k[0], xy_k[1], tz + J["z_touch"]]), mv.q, down=False, axis=J["ax"])
            if e > 3.0:
                print(f"  [{arm}] slide step {k}: no IK ({e:.0f} mm) -> stop sliding here", flush=True); break
            mv.move(q, grip=55.0 if f <= f_edge else 55.0 - (f - f_edge) / (1 - f_edge) * 30.0, settle_s=0.03)
            xy = xy_k
            lag = float(np.abs(q - mv.read())[1:4].max())
            if lag > 6.0:
                print(f"  [{arm}] slide stopped at {f*100:.0f}%: pushing something (lag {lag:.1f} deg)", flush=True); break
        lg["slide_mm"] = round(float(np.linalg.norm(xy - J["P"])), 1); J["P"] = xy
        g = mv.grasp_ff(execute.GRIP_CLOSED, deg_s=12.0)
        lg["close"] = {k: (round(float(v), 2) if isinstance(v, (int, float, np.floating)) else v) for k, v in g.items() if k != "trace"}
        s1 = cloth_status(float(g.get("pos", float("nan"))))
        sync("closed")
        mv.bias_limit = execute.MAX_BIAS
        lift_by(mv, J, arm, J["z_touch"] + LIFT_CHECK_MM); time.sleep(0.5)
        pos, load, cur = mv.grip_sense(); s2 = cloth_status(float(pos))
        status[arm] = "HELD" if (s1 == "HELD" and s2 == "HELD") else (s2 if s1 == "HELD" else s1)
        lg.update(pos_closed=lg["close"].get("pos"), pos_lifted=round(float(pos), 2), load_lifted=load, status=status[arm])
        print(f"  [{arm}] cloth check: closed pos {lg['pos_closed']} ({s1}), after {LIFT_CHECK_MM:.0f} mm lift pos {pos:.2f} ({s2}) -> {status[arm]}", flush=True)
        sync("checked")
        if until_grasp or any(s != "HELD" for s in status.values()):
            lift_by(mv, J, arm, 8.0); mv.gripper(55.0, wait=0.4); mv.move(J["q_up"], settle_s=0.2)
            return
        mv.move(J["q_up"], settle_s=0.2); sync("up")
        sync("clear")                                          # anchor arm is out of the way
        if J.get("q_mid") is not None:
            mv.move(J["q_mid"], settle_s=0.1)
        sync("mid")
        mv.move(J["q_carry"], settle_s=0.2); sync("over")
        mv.move(J["q_place"], settle_s=0.3); mv.gripper(55.0, wait=0.4); sync("placed")
        if J.get("q_off") is not None:
            mv.move(J["q_off"])

    def anchor(arm, mv, J):
        lg = log[arm] = {"kind": "anchor", "r": J["r"]}
        mv.gripper(execute.GRIP_CLOSED, wait=0.4); mv.move(J["q_up"]); mv.move(J["q_hover"], settle_s=0.4)
        c = feel_down(arm, mv, J, cal); lg["cloth_contact_mm"] = c
        if c == "blocked" or c is None:
            raise RuntimeError(f"{arm}: anchor did not feel the cloth ({c})")
        status[arm] = "HELD"
        sync("anchored"); sync("closed"); sync("checked")
        if until_grasp or any(s != "HELD" for s in status.values()):
            mv.move(J["q_up"]); return
        sync("up")
        mv.bias_limit = execute.MAX_BIAS; mv.move(J["q_up"], settle_s=0.1)
        execute.go_home_safe(mv, mv.rest, cal[arm], park=True); lg["left_early"] = True
        for n_ in ("clear", "mid", "over", "placed"):
            sync(n_)

    def worker(arm):
        mv, J = arms[arm], jobs[arm]; guard = False
        try:
            (scoop if J["kind"] == "scoop" else anchor)(arm, mv, J)
        except threading.BrokenBarrierError:
            out["fail"] = out["fail"] or "the other arm stopped (checkpoint broken)"
        except execute.Contact as e:                              # guard trip: freeze, do not move this arm again
            guard = True; out["fail"] = f"{arm}: unexpected contact ({e})"; bar.abort()
        except Exception as e:
            out["fail"] = out["fail"] or f"{arm}: {e}"; bar.abort()
        finally:
            if guard:
                print(f"  [{arm}] GUARD TRIP: arm frozen where it is (no automatic home)", flush=True); return
            try:
                if J["kind"] == "scoop" and out["fail"]:
                    mv.gripper(55.0, wait=0.4)                     # never drag a cloth home
                execute.go_home_safe(mv, mv.rest, cal[arm], park=True)
            except Exception as e:
                print(f"  [{arm}] home failed: {e}", flush=True)
    ts = [threading.Thread(target=worker, args=(a,), daemon=True) for a in jobs]
    for t in ts: t.start()
    for t in ts: t.join()
    if out["fail"]:
        return False, out["fail"], log
    if any(s != "HELD" for s in status.values()):
        return False, "cloth not held: " + ", ".join(f"{a} {s}" for a, s in status.items()), log
    return True, "grasp check only" if until_grasp else "fold motion done", log


def round2():
    cal = {"right": json.loads((HERE / "calib.json").read_text()), "left": json.loads((HERE / "calib_left.json").read_text())}
    seed = np.array(json.loads((HERE / "skill.json").read_text())["grasp"]["q_deg"], float)
    geo = Geo(cal); run_dir = OUT / f"r2_{time.strftime('%Y%m%d_%H%M%S')}"; run_dir.mkdir(parents=True, exist_ok=True)
    cam = cams.Cams.start(("top",)); atexit.register(cam.stop)
    events = []

    def note(msg, **kw):
        print(msg, flush=True); events.append(dict(t=round(time.time() - t0[0], 1), msg=msg, **kw))

    def look(tag):
        img = cam.fresh("top", settle_frames=4)
        img = cv2.resize(img, (640, int(img.shape[0] * 640 / img.shape[1]))) if img.shape[1] > 640 else img
        cloths, (a0, b0, chroma, _) = find_cloths(img)
        cv2.imwrite(str(run_dir / f"{tag}_raw.jpg"), img)
        cv2.imwrite(str(run_dir / f"{tag}_chroma.jpg"), np.clip(chroma * 6, 0, 255).astype(np.uint8))
        return img, cloths

    t0 = [time.time()]
    img, cloths = look("start")
    note(f"seen {len(cloths)} cloths: " + ", ".join(f"{c['colour']} (centre {np.round(c['centre']).astype(int).tolist()}, "
                                                    f"{c['area']:.0f} px, chroma {c['chroma']})" for c in cloths))
    if not cloths:
        cv2.imwrite(str(run_dir / "plan.jpg"), draw_r2(img, [], geo, title="NO CLOTH FOUND")); print(f"NO CLOTH FOUND - see {run_dir}"); return
    # central first: closest to the middle between the arms (image u 320); outer two only with --cloths 4
    order = [c["colour"] for c in sorted(cloths, key=lambda c: abs(c["centre"][0] - 320.0))][:max(1, R2_CLOTHS)]
    st_c = {c["colour"]: dict(state="UNFOLDED", stage=1, area0=c["area"], tries=0, used=[], fails=[]) for c in cloths if c["colour"] in order}
    note(f"order: {order} (central first)")

    # ---------- DRY: plan the first fold (with its fold 2 look-ahead) for every target cloth, no motion ----------
    if DRY:
        for col in order:
            cl = next(c for c in cloths if c["colour"] == col); others = [c for c in cloths if c is not cl]
            tp = time.time(); cands, rejects = plan_cloth(cl, geo, 1, others)
            jobs, cand, why = None, None, []
            for cand_ in cands[:4]:
                try:
                    jobs = build_jobs(cand_, cl, geo, seed); cand = cand_; break
                except ValueError as e:
                    why.append(f"{cand_['key']}: {e}")
            title = (f"{col}: fold1 {cand['key']} {cand['kind']} zone_ok={cand['zone_ok']} reach " +
                     " ".join(f"{a}{j['r']}" for a, j in jobs.items())) if cand else f"{col}: NO FEASIBLE FOLD"
            cv2.imwrite(str(run_dir / f"plan_{col}.jpg"), draw_r2(img, cloths, geo, cand, jobs, why + rejects, title))
            note(f"DRY {title}  ({time.time() - tp:.1f} s, {len(cands)} geometric candidates)",
                 rejects=rejects, ik=why, next=(cand or {}).get("next", {}).get("key"))
        json.dump(events, open(run_dir / "events.json", "w"), indent=1, default=str)
        print(f"DRY done, no motion. Pictures + events: {run_dir}"); return

    # ---------- LIVE ----------
    import tkinter as tk
    root = tk.Tk(); root.title("ROUND 2 FOLDING - SPACE start, Q stop"); lab = tk.Label(root, font=("Sans", 16), width=60, height=4); lab.pack()
    st = {"go": R2_GO, "quit": False, "end": False, "msg": ""}
    root.protocol("WM_DELETE_WINDOW", lambda: st.update(end=True) if st["quit"] else st.update(quit=True))
    root.bind("<Key>", lambda e: st.update(go=True) if e.char == " " else (st.update(quit=True) if e.char.lower() == "q" else None))
    while not st["go"] and not st["quit"]:
        try: lab.configure(text=f"SPACE = start ({', '.join(order)}; until {R2_UNTIL}), Q = quit"); root.update()
        except tk.TclError: st["quit"] = True
        time.sleep(0.05)
    if st["quit"]:
        return
    t0[0] = time.time()
    arms = {}
    for a in ("right", "left"):
        f = two_arm.connect(a); execute.boost_gripper(f); execute.smooth_servos(f)
        arms[a] = execute.Mover(f, lambda: st["quit"], name=a)
        q0 = arms[a].q.copy(); rests = json.loads(REST_FILE.read_text()) if REST_FILE.exists() else {}
        if q0[1] < -85 and q0[2] > 80:
            rests[a] = np.round(q0, 2).tolist(); REST_FILE.write_text(json.dumps(rests, indent=1)); arms[a].rest = q0
        elif a in rests:
            arms[a].rest = np.array(rests[a], float)
        else:
            arms[a].rest = q0; print(f"  [{a}] no saved rest pose: it will finish at its start pose", flush=True)

    def left_s():
        return R2_MAX_S - (time.time() - t0[0])

    def game():
        nonlocal img, cloths
        n_fold = 0
        for col in order:
            S = st_c[col]
            while S["state"] not in ("COMPLETE", "DEFERRED", "FAULT") and not st["quit"]:
                if left_s() < FOLD_EST_S:
                    note(f"{col}: {left_s():.0f} s left < {FOLD_EST_S:.0f} s for a fold -> stop starting new folds"); return
                cl = next((c for c in cloths if c["colour"] == col), None)
                if cl is None:
                    S["state"] = "DEFERRED"; S["fails"].append("cloth not detected"); break
                others = [c for c in cloths if c is not cl]; stage = S["stage"]
                cands, rejects = plan_cloth(cl, geo, stage, others)
                cands = [c for c in cands if c["key"] not in S["used"]]      # never the identical failed trajectory again
                jobs, cand, why = None, None, []
                for cand_ in cands[:4]:
                    try:
                        jobs = build_jobs(cand_, cl, geo, seed); cand = cand_; break
                    except ValueError as e:
                        why.append(f"{cand_['key']}: {e}")
                tag = f"{col}_f{stage}_try{S['tries'] + 1}"
                title = f"{col} fold {stage}: " + (f"{cand['key']} {cand['kind']}" if cand else "NO FEASIBLE FOLD")
                cv2.imwrite(str(run_dir / f"{tag}_plan.jpg"), draw_r2(img, cloths, geo, cand, jobs, why + rejects, title))
                if cand is None:
                    S["state"] = "DEFERRED"; S["fails"].append(f"fold {stage}: no feasible plan"); note(title, rejects=rejects, ik=why); break
                S["state"] = ("FIRST" if stage == 1 else "SECOND") + "_FOLD_IN_PROGRESS"; S["used"].append(cand["key"])
                note(f"{title} ({S['state']}), reach " + " ".join(f"{a}{j['r']}" for a, j in jobs.items()), plan=cand["key"])
                st["msg"] = f"{col}: fold {stage} ({cand['kind']})"
                ok, why_, lg = run_fold_r2(arms, jobs, cal, until_grasp=(R2_UNTIL == "grasp"))
                note(f"{col} fold {stage}: motion {'OK' if ok else 'FAILED'} - {why_}", arms=lg)
                if st["quit"]:
                    return
                img, cloths = look(f"{tag}_after")
                if R2_UNTIL == "grasp":
                    return
                cl2 = next((c for c in cloths if c["colour"] == col), None)
                vok, vtxt = verify_fold(cl2, S["area0"], stage, geo) if ok else (False, why_)
                note(f"{col} fold {stage} check: {'VERIFIED' if vok else 'NOT verified'} - {vtxt}")
                n_fold += 1
                if vok:
                    S["stage"] += 1; S["tries"] = 0
                    S["state"] = "FIRST_FOLD_VERIFIED" if stage == 1 else "SECOND_FOLD_VERIFIED"
                    if stage == 2:
                        inside = in_zone(cl2["contour"].reshape(-1, 2))
                        S["state"] = "COMPLETE"; S["inside_zone"] = inside
                        note(f"{col}: COMPLETE, {'fully inside' if inside else 'NOT fully inside'} the black line")
                else:
                    S["tries"] += 1; S["fails"].append(f"fold {stage}: {vtxt}")
                    ratio = (cl2["area"] / S["area0"]) if cl2 is not None else 0.0
                    if ratio < (0.72 if stage == 1 else 0.42):            # it DID change shape but wrongly: re-folding
                        S["state"] = "DEFERRED"                          # the same stage would make it worse
                        note(f"{col}: changed shape but not a clean fold (area {ratio:.2f}) -> DEFERRED (no recovery primitive yet)")
                    elif S["tries"] >= 2:
                        S["state"] = "DEFERRED"; note(f"{col}: DEFERRED after 2 tries at fold {stage}")
                if R2_UNTIL == "fold1" and n_fold >= 1:
                    return
            if R2_UNTIL in ("fold1", "cloth"):
                return
    th = threading.Thread(target=game, daemon=True); th.start()
    while th.is_alive() and not st["end"]:
        try:
            lab.configure(text=(f"{st['msg']}  |  {max(0, left_s()):.0f} s left  (Q = freeze both arms)") if not st["quit"]
                          else "FROZEN - arms holding. Close this window to end"); root.update()
        except tk.TclError:
            st["quit"] = True
        time.sleep(0.05)
    if not st["quit"]:                                              # 5 s stability check of the result
        time.sleep(5.0); img_end, cl_end = look("end_plus5s")
        cv2.imwrite(str(run_dir / "end.jpg"), draw_r2(img_end, [dict(c, state=st_c.get(c["colour"], {}).get("state", "")) for c in cl_end], geo,
                                                      title=f"end after {time.time() - t0[0]:.0f} s"))
    summary = {c: {k: v for k, v in s.items()} for c, s in st_c.items()}
    json.dump(dict(summary=summary, events=events, total_s=round(time.time() - t0[0], 1)), open(run_dir / "run.json", "w"), indent=1, default=str)
    print("ROUND 2 SUMMARY:", flush=True)
    for c, s in summary.items():
        print(f"  {c:7s} {s['state']:22s} {'; '.join(s['fails'][-2:])}", flush=True)
    print(f"  total {time.time() - t0[0]:.0f} s, logs {run_dir}", flush=True)
    for a in arms:
        try: arms[a].f.disconnect()
        except Exception: pass


if __name__ == "__main__":
    round2() if R2 else main()
