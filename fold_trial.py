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
import atexit, json, sys, time, threading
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


if __name__ == "__main__":
    main()
