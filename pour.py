#!/usr/bin/env python3
"""GAME 2 Round 1 - RICE POUR (29 Nov 2026; user 07:00: this is the only Game 2 Round 1 flow, no options).

  eyes      : ONE top photo; SAM 3 masks fitted with an upright-cylinder model -> cylinder + bowl base positions.
  left arm  : SWEEP - stands up, comes down into a low L (gripper closed, pointing outward, 30 mm over the table) at
              protractor SWEEP_FROM around its base (0 = toward the right base, 90 = straight into the table), turns ONLY
              its base to SWEEP_TO (the bowl is pushed along the arc toward the right arm), straight up, home.
  then      : a new top photo, the right arm plans on the real bowl position.
  right arm : wrist-camera centred side grasp on the cylinder (Game 1), carries it upright above the bowl, spout fixed
              over the bowl, tips to 115 deg, hold, back upright, puts it back, home.

  python pour.py [--img top.jpg]                                          dry plan -> logs/pour/<time>/plan.jpg
  python pour.py --prepare-live --objects pour_objects.json --until bowl  LIVE: left sweep only
  python pour.py --prepare-live --objects pour_objects.json [--go]        LIVE: sweep + grasp + pour
  window: SPACE = start / resume, Q = pause (arms hold), close = end. After a failure the arms FREEZE and stay
  powered (nothing is dropped); end with the window, then HOME from the launcher.
"""
import argparse, json, sys, time
from pathlib import Path
import cv2
import numpy as np
import execute, kin, perceive, two_arm

HERE = Path(__file__).parent
OUT_ROOT = HERE / "logs" / "pour"

# objects (user 29 Nov: cylinder ~150 tall x 50 dia, bowl ~100 dia x 50 tall, PLA)
CYL_H, CYL_R = 150.0, 25.0
BOWL_R, BOWL_H, BOWL_WALL = 50.0, 50.0, 3.0
# right arm: cylinder grasp
CYL_GRIP_H = 60.0                  # grip height above the table (body, below the middle: rice keeps the weight low)
CYL_TILTS = (80.0, 75.0, 70.0, 65.0)   # side grasp tool tilt from vertical; the first that plans
JAW_REACH = 40.0                   # right fingers reach this far from the grip centre (rim check)
# left arm: rim pinch
RIM_DEPTH = 18.0                   # fingertips this far below the rim
RIM_GAP = 2.0                      # fixed finger this far inside the inner wall before the close
RIM_FORCE = 30.0                   # % torque cap for the pinch (the max any script uses)
LEFT_TILTS = (20.0, 30.0, 10.0)    # left tool tilt outward from straight down (constant for the whole job)
# meeting spot + pour
BOWL_LIFT_MM = 25.0                # user: raise the bowl only a few centimetres
FLOW_DEG = 35.0                    # ~2/3 full rice starts to run about here -> from here on the lip is over the bowl
LIP_IN_MM = BOWL_R - BOWL_WALL - 10.0   # lowest lip point within this of the bowl centre (rice lands inside)
CLEAR = 10.0                       # cylinder / jaws above the rim
HOVER = 40.0                       # cylinder comes in this much higher, then straight down to the meeting pose
# speeds (deg/s of the fastest joint)
V_LOADED, V_LINE = 22.0, 15.0
V_TILT_FAST, V_TILT_SLOW, V_UPRIGHT = 30.0, 12.0, 25.0
POUR_HOLD_S = 5.0


def rotz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def unit(v):
    v = np.asarray(v, float)
    return v / max(1e-9, np.linalg.norm(v))


# ------------------------------------------------------------------------------------------------ frames
def frame_map(calR, calL):
    """Right base frame <-> left base frame through the top camera: the same pixel in both arms' FLAT calibrations
    (A_px_to_mm), over the tape box; 2D rigid fit. Heights are 'above the table' in both frames.
    (29 Nov: the two 3D models P_mm_to_px disagree by up to 212 mm far from their calibration points -> flat maps,
    rms ~17 mm; the top-camera check at the meeting spot removes what is left.)"""
    tzR, tzL = execute.table_z(calR), execute.table_z(calL)
    S, D = [], []
    for u in range(30, 620, 20):
        for v in range(160, 470, 20):
            if perceive.in_work_area(u, v):
                S.append(perceive.to_mm(u, v, calR)); D.append(perceive.to_mm(u, v, calL))
    S, D = np.array(S, float), np.array(D, float)
    ms, md = S.mean(0), D.mean(0)
    U, _, Vt = np.linalg.svd((S - ms).T @ (D - md))
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1; R = Vt.T @ U.T
    t = md - R @ ms
    res = np.linalg.norm(S @ R.T + t - D, axis=1)
    return dict(R=R, t=t, tzR=tzR, tzL=tzL, rms=float(np.sqrt((res ** 2).mean())), n=len(S),
                projection_R=calR['P_mm_to_px'])


def r2l(F, p):
    p = np.asarray(p, float)
    return np.r_[F["R"] @ p[:2] + F["t"], p[2] - F["tzR"] + F["tzL"]]


def l2r(F, p):
    p = np.asarray(p, float)
    return np.r_[F["R"].T @ (p[:2] - F["t"]), p[2] - F["tzL"] + F["tzR"]]


# ------------------------------------------------------------------------------------------------ eyes
def fit_upright(m, cal, r, h, z0):
    """Base centre (x, y, arm frame) of an upright cylinder (radius r, height h, bottom at z0) whose projected silhouette
    best overlaps the mask. Returns (xy, IoU)."""
    P = np.asarray(cal["P_mm_to_px"], float)
    ys, xs = np.nonzero(m)
    x0, y0 = max(0, xs.min() - 80), max(0, ys.min() - 80)
    M = m[y0:min(m.shape[0], ys.max() + 80), x0:min(m.shape[1], xs.max() + 80)]
    ang = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    ring = np.c_[np.cos(ang), np.sin(ang)] * r

    def iou(xy):
        pts = np.r_[np.c_[xy + ring, np.full(24, z0)], np.c_[xy + ring, np.full(24, z0 + h)]]
        px = np.round(perceive.project(P, pts) - [x0, y0]).astype(np.int32)
        sil = np.zeros(M.shape, np.uint8)
        cv2.fillConvexPoly(sil, cv2.convexHull(px), 1)
        s = sil.astype(bool)
        return (s & M).sum() / max(1, (s | M).sum())

    xy = np.array(perceive.to_mm_z(xs.mean(), ys.mean(), z0 + h / 2, cal), float)
    best = (iou(xy), xy)
    for step, span in ((8.0, 56.0), (2.0, 8.0)):
        c = best[1]
        for dx in np.arange(-span, span + 0.1, step):
            for dy in np.arange(-span, span + 0.1, step):
                s = iou(c + [dx, dy])
                if s > best[0]:
                    best = (s, c + [dx, dy])
    return best[1], float(best[0])


def sam_masks(img):
    import sam3_detect
    res = sam3_detect.segment_many(img, {"cylinder": 0.25, "cup": 0.2, "bowl": 0.2})
    out = []
    for p, rs in (res or {}).items():
        for r in sorted(rs, key=lambda r: -r["score"]):
            m = np.asarray(r["mask"], bool); a = int(m.sum())
            if not 600 <= a <= 30000:
                continue
            ys, xs = np.nonzero(m)
            if not perceive.in_work_area(xs.mean(), ys.mean()):
                continue                                         # arms / outside the black tape box
            if any((m & o["m"]).sum() / (m | o["m"]).sum() > 0.5 for o in out):
                continue
            out.append(dict(m=m, uv=(float(xs.mean()), float(ys.mean())), score=float(r["score"]), prompt=p, area=a))
    return sorted(out, key=lambda o: -o["score"])[:4]


def find_objects(img, calR, calL):
    """-> dict(cyl_R (x,y) right frame, bowl_L (x,y) left frame, ...) or (None, why)."""
    masks = sam_masks(img)
    if len(masks) < 2:
        return None, f"SAM 3 found {len(masks)} object(s) in the box (need the cylinder and the bowl)"
    tzR, tzL = execute.table_z(calR), execute.table_z(calL)
    for o in masks:
        o["cyl"] = fit_upright(o["m"], calR, CYL_R, CYL_H, tzR)
        o["bowl"] = fit_upright(o["m"], calL, BOWL_R, BOWL_H, tzL)
    best = None
    for i, a in enumerate(masks):
        for j, b in enumerate(masks):
            if i != j and (best is None or a["cyl"][1] + b["bowl"][1] > best[0]):
                best = (a["cyl"][1] + b["bowl"][1], a, b)
    _, c, b = best
    if c["cyl"][1] < 0.45 or b["bowl"][1] < 0.45:
        return None, f"weak fits (cylinder IoU {c['cyl'][1]:.2f}, bowl IoU {b['bowl'][1]:.2f})"
    return dict(cyl_R=c["cyl"][0], cyl_iou=c["cyl"][1], cyl_mask=c["m"], bowl_L=b["bowl"][0], bowl_iou=b["bowl"][1],
                bowl_mask=b["m"], n_masks=len(masks)), "ok"


# ------------------------------------------------------------------------------------------------ cylinder in the hand
def cyl_geom(q, cyl):
    """World (right frame) geometry of the held cylinder at joints q: grip centre, axis, surface points, mouth, lowest
    lip point, right jaw points."""
    T = kin.fk(q); R, p = T[:3, :3], T[:3, 3]
    c = R @ cyl["p"] + p
    a = unit(R @ cyl["a"])
    e1 = unit(np.cross(a, [1.0, 0, 0]) if abs(a[0]) < 0.9 else np.cross(a, [0, 1.0, 0])); e2 = np.cross(a, e1)
    ang = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    ring = np.outer(np.cos(ang), e1) + np.outer(np.sin(ang), e2)
    s = np.linspace(-CYL_GRIP_H, CYL_H - CYL_GRIP_H, 9)
    pts = (c + s[:, None, None] * a + CYL_R * ring[None]).reshape(-1, 3)
    mouth = c + (CYL_H - CYL_GRIP_H) * a
    lip = mouth + CYL_R * ring
    # jaws + GRIPPER BODY (live 035546: the gripper brushed the rim and pushed the bowl ~2 cm): fingertips, both jaws,
    # and a 44 x 44 mm block 0..80 mm back along the tool axis from the tip
    body = [p - k * R[:, 2] + u * R[:, 0] + w * R[:, 1] for k in (0.0, 25.0, 50.0, 80.0)
            for u in (-22.0, 22.0) for w in (-22.0, 22.0)]
    jaws = np.array([c + JAW_REACH * R[:, 0], c - JAW_REACH * R[:, 0], p] + body)
    return dict(c=c, a=a, pts=np.r_[pts, jaws], mouth=mouth, lip_low=lip[np.argmin(lip[:, 2])],
                bottom=c - CYL_GRIP_H * a)


def solve_hold(G, q_seed, cyl, axis0, az0):
    """Joints that put the cylinder's grip centre at G, upright (tool axis = the grasp axis turned to G's azimuth,
    wrist roll unchanged). Returns (q, position error mm, cylinder tilt from vertical deg)."""
    G = np.asarray(G, float)
    axis = rotz(np.arctan2(G[1], G[0]) - az0) @ axis0
    q = np.asarray(q_seed, float).copy()
    T = kin.fk(q); tip = G - T[:3, :3] @ cyl["p"]
    for _ in range(4):
        q, _ = kin.ik(tip, q, down=False, axis=axis)
        d = G - cyl_geom(q, cyl)["c"]
        if np.linalg.norm(d) < 0.8:
            break
        tip = tip + d
    g = cyl_geom(q, cyl)
    return q, float(np.linalg.norm(G - g["c"])), float(np.degrees(np.arccos(np.clip(g["a"][2], -1, 1))))


def hold_path(pts_G, q_seed, cyl, axis0, az0, step=8.0):
    """Cylinder kept upright along the polyline pts_G (grip centre), IK every ~step mm, refused on a posture jump."""
    P = [np.asarray(pts_G[0], float)]
    for a, b in zip(pts_G[:-1], pts_G[1:]):
        a, b = np.asarray(a, float), np.asarray(b, float)
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / step)))
        P += [a + (b - a) * t for t in np.linspace(0, 1, n + 1)[1:]]
    q, path, worst, tilt = np.asarray(q_seed, float), [], 0.0, 0.0
    for G in P:
        q, e, tl = solve_hold(G, q, cyl, axis0, az0)
        path.append(q.copy()); worst = max(worst, e); tilt = max(tilt, tl)
    path = np.array(path)
    if len(path) > 1 and np.abs(np.diff(path, axis=0)).max() > 12:
        worst = max(worst, 99.0)
    return path, worst, tilt


def in_limits(q, margin=3.0):
    lo = np.rad2deg([kin.LIMITS[j][0] for j in kin.JOINTS]) + margin
    hi = np.rad2deg([kin.LIMITS[j][1] for j in kin.JOINTS]) - margin
    return bool(np.all(q >= lo) and np.all(q <= hi))


# ------------------------------------------------------------------------------------------------ left arm: rim pinch
def rim_q(B_L, rim_z, skill, alpha):
    """Left joints for the rim pinch at the rim point NEAREST the left base (the bowl hangs radially outward). FIXED
    finger (tool +x) OUTSIDE the wall, moving finger inside (29 Nov scan: fixed-inside needs a wrist roll past its end
    stop). Tool tilted alpha deg outward from straight down and kept so for the whole job: straight down cannot lift
    above ~5 cm (wrist_flex limit); grabbing with the SAME tilt keeps the bowl level. Returns (q, tip, ok, err)."""
    u = np.r_[unit(B_L[:2]), 0.0]
    wall = np.r_[B_L[:2], 0.0] - (BOWL_R - BOWL_WALL / 2) * u
    tip = np.r_[(wall - (BOWL_WALL / 2 + RIM_GAP) * u)[:2], rim_z - RIM_DEPTH]
    a = np.radians(alpha); axis = np.r_[u[:2] * np.sin(a), -np.cos(a)]
    s = np.array(skill["grasp"]["q_deg"], float)          # demo grasp posture, turned to this azimuth (pan = -azimuth)
    s[0] -= np.degrees(np.arctan2(tip[1], tip[0]) - np.arctan2(skill["picked"]["y_mm"], skill["picked"]["x_mm"]))
    q, e = kin.ik(tip, s, down=False, axis=axis)
    lo, hi = np.rad2deg(kin.LIMITS["wrist_roll"]) + [4, -4]
    rolls = np.arange(lo, hi, 2.0)
    q[4] = max(rolls, key=lambda r: float(kin.fk(np.r_[q[:4], r])[:3, 0] @ -u))
    q, e = kin.ik(tip, q, down=False, axis=axis)
    xu = float(kin.fk(q)[:3, 0] @ -u)
    ok = e < 3.0 and in_limits(q) and 150.0 <= np.hypot(*tip[:2]) <= 360.0 and xu >= np.cos(a) - 0.06
    return q, tip, bool(ok), float(e)


def left_axis(tip, alpha):
    a = np.radians(alpha); u = unit(np.asarray(tip, float)[:2])
    return np.r_[u * np.sin(a), -np.cos(a)]


def left_line(q, a, b, alpha, step=8.0):
    """Straight tip line with the tool tilted alpha outward (radial) at every point, wrist roll held."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = max(2, int(np.ceil(np.linalg.norm(b - a) / step)) + 1)
    q, path, worst = np.asarray(q, float), [], 0.0
    for t in np.linspace(0, 1, n):
        p = a + (b - a) * t
        q, e = kin.ik(p, q, down=False, axis=left_axis(p, alpha))
        path.append(q.copy()); worst = max(worst, e)
    path = np.array(path)
    if np.abs(np.diff(path, axis=0)).max() > 12:
        worst = max(worst, 99.0)
    return path, worst


def left_path(q_from, pts, alpha, step=8.0):
    """Tilted-tool straight segments through pts (left frame), seeded along. -> (path, worst err)."""
    path, worst, q = [], 0.0, np.asarray(q_from, float)
    for a, b in zip(pts[:-1], pts[1:]):
        p_, e_ = left_line(q, a, b, alpha, step)
        path += list(p_[1:]); worst = max(worst, e_); q = p_[-1]
    return np.array(path), worst


# ------------------------------------------------------------------------------------------------ planning
def side_grasps(cyl_R, skill, calR, tilts=None):
    """Right side grasps on the cylinder: Game 1 plan_pick (first tilt that plans) AND the same grasp with the wrist
    turned 180 deg (jaws swapped; fine for a round object) - the two pour (tilt) directions the wrist roll allows."""
    out, why = [], ""
    for tilt in (tilts or CYL_TILTS):
        try:
            g = execute.plan_pick({"x_mm": cyl_R[0], "y_mm": cyl_R[1], "approach_tilt_deg": tilt, "grip_h_mm": CYL_GRIP_H,
                                   "width_mm": 2 * CYL_R, "size": "large"}, skill, calR)
        except ValueError as ex:
            why = str(ex); continue
        g.update(tilt_deg=tilt, flip=False); out.append(g)
        lo, hi = np.rad2deg(kin.LIMITS["wrist_roll"]) + [4, -4]
        r0 = g["q_grasp"][4]; r1 = r0 + 180.0 if r0 + 180.0 <= hi else r0 - 180.0
        if lo <= r1 <= hi:
            tz = execute.table_z(calR, cyl_R); u = np.r_[unit(cyl_R), 0.0]
            centre = np.r_[cyl_R, tz + CYL_GRIP_H]; axis = g["axis"]
            q = g["q_grasp"].copy(); q[4] = r1
            for _ in range(3):
                tip = centre + execute.LOW_DEEP_MM * u + CYL_R * kin.fk(q)[:3, 0]
                q, e = kin.ik(tip, q, down=False, axis=axis)
            desc, e2 = execute.line(tip - execute.APPROACH_MM * axis, tip, q, axis, backwards=True)
            lift, e3 = execute.line(tip, tip + [0, 0, execute.LIFT_MM], q, axis)
            if max(e, e2, e3) <= 6 and in_limits(q):
                g2 = dict(g, q_grasp=q, q_pre=desc[0], descend=desc, lift=lift, q_lift=lift[-1], tilt_deg=tilt, flip=True)
                out.append(g2)
        break
    return out, why


def in_hand(g, cyl_R, calR):
    Tg = kin.fk(g["q_grasp"])
    C0 = np.r_[cyl_R, execute.table_z(calR, cyl_R) + CYL_GRIP_H]
    cyl = dict(p=Tg[:3, :3].T @ (C0 - Tg[:3, 3]), a=Tg[:3, :3].T @ np.array([0, 0, 1.0]))
    return cyl, Tg[:3, 2].copy(), float(np.arctan2(C0[1], C0[0]))


def hold_ok(G, qs, cyl, axis0, az0):
    qm, e, tl = solve_hold(G, qs, cyl, axis0, az0)
    return qm if (e <= 3.0 and tl <= 6.0 and in_limits(qm)) else None


def left_capsules(tip_R, axis_R, shoulder_R):
    """The left arm near the bowl as 3 capsules (right frame): fingers, gripper/wrist, forearm to the shoulder."""
    f_end = tip_R - 45.0 * axis_R
    wrist = tip_R - 110.0 * axis_R
    return [(tip_R, f_end, 18.0), (f_end, wrist, 30.0), (wrist, shoulder_R, 35.0)]


def seg_dist3(pts, a, b):
    ab = b - a; t = np.clip(((pts - a) @ ab) / max(1e-9, ab @ ab), 0, 1)
    return np.linalg.norm(pts - (a + t[:, None] * ab), axis=1)


# ------------------------------------------------------------------------------------------------ OPTION 1: right arm only
# 29 Nov user: "first the simple version: the right gripper pours the rice cylinder over the bowl" - bowl stays on the
# table, the left arm never moves. Grasp = the wrist-centred side grasp of the 03:07 run that held (31 %) and poured
# (old pour_trial.py, tag pour-option1-20261129; copy backups/pour_reference_20261129/pour_trial_option1_reference.py).
# Pour = the cylinder upright beside the bowl, then wrist roll to ~125 deg (user: 120-130) with the lowest lip point over
# the bowl interior from FLOW_DEG on; the whole cylinder + jaws stay above the rim near the bowl and above the table.
O1_TILTS = (60.0, 70.0)            # tool tilt of the side grasp: the proven run's values (user demos ~60)
O1_GRIP_FRAC = 0.35                # grip at this share of the cylinder height (proven run: 52 mm on a 150 mm cylinder)
O1_FIELDS = ("cylinder_height_mm", "cylinder_outer_diameter_mm", "bowl_diameter_mm", "bowl_height_mm")
# wrist-camera centring (from the proven run; targets = the user's own successful teleop grasps)
WR_CX, WR_TARGET_RATIO, WR_TARGET_W = 320.0, 0.365, 228.0
WR_CENTRE_TOL_MM, WR_STEP_MAX_MM, WR_ADVANCE_STEP_MM, WR_ADVANCE_EXTRA_MM, WR_TIP_MIN_Z = 2.5, 12.0, 8.0, 25.0, 12.0
CUP_HELD_MIN_POS = 15.0            # jaw % after the close on the 50 mm cylinder: below = edge pinch / air (held 27-31)
CARRY_BIAS_LIMIT = 25.0            # deg of sag compensation while the right carries the FULL cylinder in the air (live
                                   # 07:31, 150 g rice: shoulder 8.3 deg low with execute.MAX_BIAS 12 -> tracking abort);
                                   # back to MAX_BIAS before it goes down to the table
# user 07:45: EXCEPTION only while the right carries + pours the FULL cylinder: use the arm's strength (live 07:40: the
# sag integral froze at the 30 % anti-windup load -> shoulder 10.4 deg low -> abort). Normal values come back before the
# cylinder goes down to the table. The servo firmware overload cut-out (80 % for 2.5 s) and the 6 deg arrival check stay.
# user 07:50: MAX power for the 150 g payload -> every arm joint at Torque_Limit 1000 (100 %) while carrying/pouring.
CARRY_TORQUE = {j: 1000 for j in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")}
CARRY_BIAS_LOAD_PCT = 100.0        # sag integral never frozen by load while carrying (normal execute.BIAS_LOAD_MAX_PCT 30)
CARRY_GUARD_LOAD = (95.0, 95.0, 95.0, 95.0, 95.0)   # guard trip loads per joint (normal execute.GUARD_LOAD_PCT 35/45/40/35/30)
_NORMAL = dict(bias_load=execute.BIAS_LOAD_MAX_PCT, guard=execute.GUARD_LOAD_PCT.copy())
CARRY_CLIP_DEG = 45.0              # live 07:59: with max_relative_target 5 deg every command was clamped to 5 deg from the
                                   # present pose (LeRobot 'clamped to be safe') -> bias -25 but load stuck at 24 %, 11.8 low
CARRY_GRIP_PCT = 50.0             # user 07:57: stronger squeeze while carrying the full cylinder (normal grip_force_pct ~20)
LAND_SETTLE_S = 2.5               # bias 25 -> 3 deg bleeds at 0.2 deg/tick (50 Hz) = 2.2 s
CARRY_SETTLE_S = 3.0               # live 07:56: follow() integrates the sag only at the path end and wait_arrival not at
                                   # all -> 11 deg low at 25 % load; hold the target this long WITH the integrator


def land(mv):
    """Soft landing (user 08:00: the full cylinder was dropped from ~40 mm - the carry exception was switched off BEFORE
    going down, the wound-up sag bias kept the arm ~9 deg high and it released there): at the put-down pose switch the
    exception off, sag bias to the near-table limit, hold the pose until the bias has bled off, then the caller opens."""
    carry_strength(mv, False)
    mv.bias_limit = execute.MAX_BIAS_NEAR_TABLE
    mv.move(mv.q.copy(), settle_s=LAND_SETTLE_S, tol=0.0)   # tol 0: hold the full time, the bias bleeds to the limit


def settle_loaded(mv):
    """Hold the last target and let the sag integral catch up, so the loaded arm really arrives."""
    mv.move(mv.q.copy(), settle_s=CARRY_SETTLE_S, tol=1.0)


def carry_strength(mv, on):
    """Right arm full strength (on=True) while it carries/pours the full cylinder in the air; normal again (False)."""
    for j, v in CARRY_TORQUE.items():
        try:
            mv.f.bus.write('Torque_Limit', j, int(v if on else execute.TORQUE_CAP[j]))
        except Exception as ex:
            print(f"  right: Torque_Limit {j} not written ({ex!r})", flush=True)
    execute.BIAS_LOAD_MAX_PCT = CARRY_BIAS_LOAD_PCT if on else _NORMAL["bias_load"]
    execute.GUARD_LOAD_PCT = np.array(CARRY_GUARD_LOAD) if on else _NORMAL["guard"].copy()
    mv.bias_limit = CARRY_BIAS_LIMIT if on else execute.MAX_BIAS
    mv.set_clip(CARRY_CLIP_DEG if on else None)        # LeRobot max_relative_target: 5 deg -> servo error cap -> ~25 % load
    try:
        execute.set_grip_force(mv.f, CARRY_GRIP_PCT if on else execute.grip_force_pct())
    except Exception as ex:
        print(f"  right: grip force not written ({ex!r})", flush=True)
JAW_OPEN_FOR_CUP = 40.0
RELEASE_OPEN = 65.0                # jaw % before sliding off the cylinder (wider than the 48 % grasp opening)
O1_CLEAR = 20.0                    # cylinder body / jaws above the bowl rim (r ~420 with 150 g: sag margin)


def bowl_right(obj, calR):
    """Bowl base centre in the RIGHT frame (refit of the bowl mask with the right camera model)."""
    xy, iou = fit_upright(obj["bowl_mask"], calR, BOWL_R, BOWL_H, execute.table_z(calR))
    return np.asarray(xy, float), float(iou)


def wrist_cylinder(img):
    """Grey cylinder in the wrist image (proven run): biggest dark low-saturation blob, measured on the lower part of
    the visible body. -> dict(xc, w, ratio=(xc-320)/w, mask) or None."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV); S_, V = hsv[..., 1], hsv[..., 2]
    pink = cv2.inRange(hsv, *perceive.PINK_HSV) > 0
    dark = ((V < 120) & (S_ < 90) & ~pink).astype(np.uint8)
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(dark)
    best = None
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a < 3000 or w > 0.95 * img.shape[1] or h < 0.25 * img.shape[0]:
            continue
        if x <= 2 and w < 0.25 * img.shape[1]:                  # bowl rim cut by the left edge
            continue
        if best is None or a > best[0]:
            best = (a, i)
    if best is None:
        return None
    m = lab == best[1]; ys, xs = np.nonzero(m); y0, y1 = ys.min(), ys.max()
    band = (ys > y0 + 0.55 * (y1 - y0)) & (ys < y0 + 0.9 * (y1 - y0))
    rows = np.unique(ys[band])
    if len(rows) < 5:
        return None
    L = np.array([xs[ys == r].min() for r in rows]); R = np.array([xs[ys == r].max() for r in rows])
    xc = float((np.median(L) + np.median(R)) / 2); w = float(np.median(R - L))
    return dict(xc=xc, w=w, ratio=(xc - WR_CX) / max(w, 1.0), mask=m)


def back_out(mv, dist_mm, grip, deg_s=10.0):
    """Straight back along the tool axis (fingers slide off the cylinder without dragging it; 29 Nov live 031231: the
    old joint-space retreat drifted 16 mm sideways with the fingers still around the cylinder and knocked it over)."""
    T = kin.fk(mv.q); a3 = T[:3, 3]; z = T[:3, 2]
    path, err = execute.line(a3, a3 - z * dist_mm, mv.q, z, step_mm=4)
    if err > 4:
        raise Stop(f"no straight back-out line (err {err:.1f} mm)")
    mv.follow(np.vstack([mv.q, path]), grip=grip, peak_deg_s=deg_s)


def centred_grasp(mv, plan, cam, TZ, skill, say, quit_fn, gdir):
    """Proven run 030718 (unchanged logic): stand-off -> centre across the jaws -> advance (re-centring) until the
    cylinder is as wide as in the user's grasps -> open -> close -> jaw check -> 30 mm straight up -> hold check.
    -> dict(ok, q_grasp, lift, descend, log)."""
    g_c = execute.CENTRE_OPEN if execute.CENTRE_OPEN > 0 else 45.0
    g_open = max(skill["gripper"]["open"] + 8, JAW_OPEN_FOR_CUP + 8)
    cup_d = 2 * CYL_R
    log, n_shot = [], [0]

    def shot(tag, im, c):
        n_shot[0] += 1; v = im.copy()
        if c is not None:
            v[c["mask"]] = (0.6 * v[c["mask"]] + (0, 0, 100)).astype(np.uint8)
            cv2.line(v, (int(c["xc"]), 0), (int(c["xc"]), 479), (0, 0, 255), 2)
        tx = int(WR_CX + WR_TARGET_RATIO * (c["w"] if c else WR_TARGET_W))
        cv2.line(v, (tx, 0), (tx, 479), (0, 255, 0), 1)
        cv2.putText(v, tag, (5, 20), 0, 0.6, (0, 0, 255), 2)
        cv2.imwrite(str(gdir / f"{n_shot[0]:02d}_{tag}.jpg"), v)

    def measure(tag):
        mv.wait_arrival(tol=1.5, max_s=2.0); time.sleep(0.25)
        im = cam.fresh("right_wrist", settle_frames=2); c = wrist_cylinder(im); shot(tag, im, c)
        return c

    def move_tip(delta, axis, deg_s=10.0):
        T = kin.fk(mv.q); a3 = T[:3, 3]; b3 = a3 + np.asarray(delta, float)
        b3[2] = max(b3[2], TZ + WR_TIP_MIN_Z)
        path, err = execute.line(a3, b3, mv.q, axis, step_mm=3)
        if err > 4:
            return False
        mv.follow(np.vstack([mv.q, path]), grip=g_c, peak_deg_s=deg_s); return True

    def centre(tag, n_it=4):
        c = None
        for it in range(n_it):
            if quit_fn():
                return None
            c = measure(f"{tag}{it}")
            if c is None:
                log.append({"step": f"{tag}{it}", "note": "cylinder not seen"}); return None
            e_mm = (c["ratio"] - WR_TARGET_RATIO) * cup_d
            log.append({"step": f"{tag}{it}", "xc": round(c["xc"]), "w": round(c["w"]), "ratio": round(c["ratio"], 3),
                        "e_mm": round(e_mm, 1)})
            say(f"centring {tag}{it}: cylinder {e_mm:+.1f} mm across the jaws, width {c['w']:.0f} px")
            if abs(e_mm) < WR_CENTRE_TOL_MM:
                break
            T = kin.fk(mv.q)
            d = float(np.clip(-0.8 * e_mm, -WR_STEP_MAX_MM, WR_STEP_MAX_MM))      # +x (jaw axis) moves the image +x
            if not move_tip(T[:3, 0] * d, T[:3, 2]):
                log.append({"step": f"{tag}{it}", "note": "side step not reachable"}); break
        return c

    for attempt in (1, 2):
        say(f"grasp attempt {attempt}: stand-off pose, jaws {g_c:.0f} %")
        mv.move(plan["q_pre"], grip=g_c, settle_s=0.4)
        q_start = mv.q.copy()
        c = centre("pre")
        if c is None:
            return dict(ok=False, why="cylinder not seen from the stand-off pose", log=log)
        planned = float(np.linalg.norm(kin.fk_xyz(plan["q_grasp"]) - kin.fk_xyz(plan["q_pre"])))
        adv = 0.0
        while c is not None and c["w"] < WR_TARGET_W - 4 and adv < planned + WR_ADVANCE_EXTRA_MM and not quit_fn():
            ax = kin.fk(mv.q)[:3, 2]
            d_now = 450.0 * cup_d / max(c["w"], 1.0); togo = max(2.0, d_now * (1 - c["w"] / WR_TARGET_W))
            stepmm = float(min(WR_ADVANCE_STEP_MM, togo, planned + WR_ADVANCE_EXTRA_MM - adv))
            if kin.fk_xyz(mv.q)[2] + ax[2] * stepmm < TZ + WR_TIP_MIN_Z:
                log.append({"note": "table limit"}); break
            if not move_tip(ax * stepmm, ax, deg_s=8.0):
                log.append({"note": "advance not reachable"}); break
            adv += stepmm
            c = centre(f"in{int(adv)}_", n_it=2)
        log.append({"advanced_mm": round(adv, 1), "planned_mm": round(planned, 1), "w": None if c is None else round(c["w"])})
        if c is None:
            return dict(ok=False, why="cylinder lost while advancing", log=log)
        q_g = mv.q.copy()                                 # commanded (paths are built from it)
        q_meas = mv.read()                               # measured: the cylinder model uses these (review 04:30)
        back_mm = float(np.linalg.norm(kin.fk_xyz(q_g) - kin.fk_xyz(q_start))) + 15.0
        say(f"close (advanced {adv:.0f} mm, planned {planned:.0f}, width {c['w']:.0f} px)")
        mv.gripper(g_open, wait=0.35)
        ff = mv.grasp_ff(execute.GRIP_CLOSED)
        log.append({"close": {k_: ff.get(k_) for k_ in ("contact", "held", "pos", "load")}})
        im = cam.fresh("right_wrist", settle_frames=2); shot("closed", im, wrist_cylinder(im))
        if ff["held"] and ff["pos"] >= CUP_HELD_MIN_POS:
            T = kin.fk(mv.q); up = T[:3, 3] + [0, 0, 30.0]
            lift, err = execute.line(T[:3, 3], up, mv.q, T[:3, 2], step_mm=4)
            if err > 4:
                return dict(ok=False, why="no straight lift", log=log, holding=True)
            mv.follow(np.vstack([mv.q, lift]), peak_deg_s=12)
            still, pos, load, cur = mv.holding()
            log.append({"after_lift": {"still": bool(still), "pos": pos, "load": load}})
            im = cam.fresh("right_wrist", settle_frames=2); shot("lifted", im, wrist_cylinder(im))
            if still and pos >= CUP_HELD_MIN_POS:
                say(f"HOLDING the cylinder (jaw {pos:.0f} %)")
                return dict(ok=True, q_grasp=q_g, q_meas=q_meas, lift=np.vstack([q_g, lift]), back_mm=back_mm,
                            g_open=g_open, log=log)
            say(f"slipped after lift (jaw {pos:.0f} %) -> put down, retry")
            mv.follow(np.vstack([mv.q, lift[::-1]]), peak_deg_s=10)
        else:
            say(f"bad close (jaw {ff['pos']:.0f} %, contact {ff['contact']}) -> open, back out, retry")
        mv.gripper(RELEASE_OPEN, wait=0.4)
        back_out(mv, back_mm, RELEASE_OPEN)
    return dict(ok=False, why="2 attempts failed", log=log)


def safe_abort(mR, trail, G, restR, calR, ev, mL=None, trailL=None, restL=None, calL=None):
    """Review 04:30 / live 035039 + 042059: a frozen arm loses its grip in 1-3 min -> a loaded arm that stopped for a
    LOGIC reason (no plan, failed check) goes back the way it came instead: right retraces its loaded moves, puts the
    cylinder down, releases, backs out, goes home; the left (option 2) sets the lifted bowl back down and lets go.
    Not used for guard contacts / telemetry faults / STOP (those freeze). -> True when everything is down and home."""
    ok = True
    if mR is not None and G is not None:
        ev("ABORT: cylinder back the way it came, down, release, home")
        for pth in reversed(trail):
            mR.follow(np.vstack([mR.q, np.asarray(pth)[::-1]]), peak_abs=20.0)
        mR.follow(np.vstack([mR.q, G["lift"][::-1][1:]]), peak_deg_s=12)   # down, still carry-strong (tracks the path)
        land(mR)                                             # exception off at the table, bias bleeds off: soft landing
        mR.wait_arrival(tol=2.0, max_s=2.0)
        mR.gripper(RELEASE_OPEN, wait=0.6)
        back_out(mR, G["back_mm"], RELEASE_OPEN)
        execute.go_home_safe(mR, restR, calR)
    if mL is not None and trailL:
        ev("ABORT: left sets the bowl back down, lets go, home")
        for pth in reversed(trailL):
            mL.follow(np.vstack([mL.q, np.asarray(pth)[::-1]]), peak_deg_s=V_LINE)
        mL.gripper(RIM_OPEN2, wait=0.5)
        tip = kin.fk_xyz(mL.q); p_, e_ = left_line(mL.q, tip, tip + [0, 0, 110.0], LEFT_TILTS[0], 8.0)
        if e_ <= 4.0:
            mL.follow(p_[1:], grip=RIM_OPEN2, peak_deg_s=V_LINE)
        execute.go_home_safe(mL, restL, calL)
    return ok


# ------------------------------------------------------------------------------------------------ DEEP POUR (both options)
# 29 Nov live 032108: the roll-only pour (wrist roll about a tool axis 55 deg below horizontal) tipped the cylinder only
# to 95 deg -> rice would not empty and part of the 50 mm mouth was past the rim. Deep pour: the LOWEST LIP point (the
# spout) stays at one spot over the bowl while the cylinder tips to POUR_TILT_END; at every tilt it is as low as the
# body allows (whole cylinder + jaws above the rim near the bowl) = the cylinder comes down onto the bowl as it tips.
# The arm uses all 5 joints (wrist flex + roll + arm) - solved per step by a small damped least-squares on the cylinder.
POUR_TILT_START, POUR_TILT_END, POUR_TILT_STEP = 10.0, 115.0, 5.0   # cylinder axis from vertical (user 04:55: 135 too much -> 115)
POUR_FLOW_TILT = 50.0              # ~2/3 full rice starts to run around 55-65 deg; from here the spout must be in place
LIP_OFFS = (0.0, -12.0, 12.0)      # spout this far from the bowl centre along the pour direction (searched)
# user 08:15: the rice piles ~1 cm toward the near side (= the user's side = bottom of the top-camera picture) ->
# aim the drop DROP_SHIFT_PIC mm from the bowl centre, in the picture's directions (x right, y down): 10 mm "up".
DROP_SHIFT_PIC = (0.0, -10.0)
_CAL_R = {}                        # right calibration, set by main() (picture directions -> right-arm frame)


def drop_shift(B, z):
    """DROP_SHIFT_PIC (top-camera picture directions, mm on the table) as a right-arm-frame (x, y) offset at B."""
    if not _CAL_R or not any(DROP_SHIFT_PIC):
        return np.zeros(2)
    u, v = perceive.project(_CAL_R["P_mm_to_px"], [np.r_[B, z]])[0]
    o = np.array(perceive.to_mm_z(u, v, z, _CAL_R))
    ex = unit(np.array(perceive.to_mm_z(u + 20.0, v, z, _CAL_R)) - o)
    ey = unit(np.array(perceive.to_mm_z(u, v + 20.0, z, _CAL_R)) - o)
    return DROP_SHIFT_PIC[0] * ex + DROP_SHIFT_PIC[1] * ey


SPOUT_OFF_PENALTY = 10.0           # user 08:10: rice piled on the near side with the spout 12 mm toward the arm (off -12)
                                   # -> the centred spout wins whenever it works; +-12 only as a fallback
LIP_ABOVE_RIM = 12.0
W_AXIS = 120.0                     # mm per radian of cylinder-axis error in the solver
JAW_PAD = 15.0                     # extra radius around the grip for the right jaws in the clearance profile


def cyl_lip(q, cyl):
    """Lowest mouth-rim point (spout) and cylinder axis at joints q (cheap: one FK)."""
    T = kin.fk(q); R, p = T[:3, :3], T[:3, 3]
    a = unit(R @ cyl["a"]); mouth = R @ cyl["p"] + p + (CYL_H - CYL_GRIP_H) * a
    e = np.array([0, 0, -1.0]) + a[2] * a
    n = np.linalg.norm(e)
    return (mouth + CYL_R * e / n if n > 1e-6 else mouth), a


def cyl_ik(q0, cyl, lip_t, a_t, iters=200, w_dir=15.0, w_reg=0.3):
    """Joints that put the spout at lip_t with the cylinder TILTED as a_t (a_t's angle from vertical is held; its compass
    direction is only a weak wish, w_dir mm/rad: 6 targets for 5 joints). -> (q, spout err mm, tilt err deg)."""
    lo = np.rad2deg([kin.LIMITS[j][0] for j in kin.JOINTS]) + 1.0
    hi = np.rad2deg([kin.LIMITS[j][1] for j in kin.JOINTS]) - 1.0
    a_t = unit(a_t)

    def res(qq):
        L, a = cyl_lip(qq, cyl)
        # tilt as an ANGLE (review 04:30: a_z - a_t_z has no gradient at vertical -> no convergence from upright seeds)
        return np.r_[L - lip_t, W_AXIS * (np.arccos(np.clip(a[2], -1, 1)) - beta_t), w_dir * (a[:2] - a_t[:2]),
                     w_reg * (qq - q_ref)]
    beta_t = float(np.arccos(np.clip(a_t[2], -1, 1)))
    q = np.clip(np.asarray(q0, float), lo, hi); q_ref = q.copy(); f = res(q); lam = 1e-2   # w_reg: stay near the seed
    for _ in range(iters):
        if np.linalg.norm(f[:3]) < 0.4 and abs(f[3]) < W_AXIS * 0.003:
            break
        J = np.empty((len(f), 5))
        for k in range(5):
            dq = np.zeros(5); dq[k] = 0.05
            J[:, k] = (res(q + dq) - f) / 0.05
        step = np.linalg.solve(J.T @ J + lam * np.eye(5), -J.T @ f)
        step *= min(1.0, 8.0 / max(1e-9, np.abs(step).max()))
        qn = np.clip(q + step, lo, hi); fn = res(qn)
        if fn @ fn < f @ f:
            q, f, lam = qn, fn, max(1e-4, lam * 0.3)
        else:
            lam *= 5.0
            if lam > 1e4:
                break
    L, a = cyl_lip(q, cyl)
    return q, float(np.linalg.norm(L - lip_t)), float(abs(np.degrees(np.arccos(np.clip(a[2], -1, 1))
                                                         - np.arccos(np.clip(a_t[2], -1, 1)))))


def lip_height(beta, psi, spout_xy, B, rim):
    """Lowest spout height at tilt beta (pour direction psi) that keeps an ideal cylinder (+ jaw pad around the grip)
    above rim + O1_CLEAR wherever it is over the bowl."""
    b = np.radians(beta); u = np.r_[np.cos(psi), np.sin(psi), 0.0]
    a = np.r_[np.sin(b) * u[:2], np.cos(b)]
    s = unit(np.cos(b) * u - np.sin(b) * np.array([0, 0, 1.0]))          # spout direction in the mouth plane
    e2 = np.cross(a, s)
    ang = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    out = []
    for t in np.linspace(0, CYL_H, 13):                                  # t = distance down the axis from the mouth
        r_ = CYL_R + (JAW_PAD if abs(t - (CYL_H - CYL_GRIP_H)) < 30 else 0.0)
        ring = np.outer(np.cos(ang), s) + np.outer(np.sin(ang), e2)
        out.append(-CYL_R * s - t * a + r_ * ring)                       # relative to the spout
    rel = np.vstack(out)
    pts_xy = np.asarray(spout_xy) + rel[:, :2]
    near = np.linalg.norm(pts_xy - B, axis=1) < BOWL_R + 10.0
    need = rim + LIP_ABOVE_RIM
    if near.any():
        need = max(need, rim + O1_CLEAR - float(rel[near, 2].min()))
    return need, a


def deep_pour(cyl, B, rim, tz, q_seed, psi, off, avoid=None, step=POUR_TILT_STEP, first_reg=False):
    """Spout fixed over the bowl (B + off along psi), cylinder tipping from POUR_TILT_START to POUR_TILT_END, spout as
    low as the body allows. avoid(pts) -> reason or None (other arm). -> (dict, why)."""
    u = np.r_[np.cos(psi), np.sin(psi)]
    spout_xy = np.asarray(B, float) + off * u + drop_shift(B, rim)
    path, q, worst, info = [], np.asarray(q_seed, float), 0.0, []
    for beta in np.arange(POUR_TILT_START, POUR_TILT_END + 0.1, step):
        h, a_t = lip_height(beta, psi, spout_xy, B, rim)
        if path:
            h = max(h, info[-1]["spout_h"] + rim - 25.0)          # never drop faster than 25 mm per step
        for _ in range(4):                                         # raise the spout until the WHOLE gripper clears
            q_new, e, ea = cyl_ik(q, cyl, np.r_[spout_xy, h], a_t, w_reg=0.3 if (path or first_reg) else 0.0)
            if e > 2.5 or ea > 3.0:
                return None, f"no arm pose at tilt {beta:.0f} (spout {e:.1f} mm, axis {ea:.1f} deg)"
            g = cyl_geom(q_new, cyl)
            near = np.linalg.norm(g["pts"][:, :2] - B, axis=1) < BOWL_R + 8.0
            short = (rim + O1_CLEAR) - (g["pts"][near, 2].min() if near.any() else np.inf)
            if short <= 0:
                break
            h += short + 2.0
        if short > 0:
            return None, f"cylinder / jaws hit the bowl at tilt {beta:.0f}"
        if path and np.abs(q_new - path[-1]).max() > 2.0 * step + 6.0:
            return None, f"posture jump at tilt {beta:.0f}"
        if not in_limits(q_new, margin=2.0):
            return None, f"joint limit at tilt {beta:.0f}"
        if g["pts"][:, 2].min() < tz + CLEAR:
            return None, f"cylinder / jaws hit the table at tilt {beta:.0f}"
        if avoid is not None:
            why = avoid(g["pts"])
            if why:
                return None, f"{why} at tilt {beta:.0f}"
        path.append(q_new.copy()); q = q_new; worst = max(worst, e)
        info.append(dict(tilt=float(beta), spout_h=float(h - rim), r=float(np.hypot(*kin.fk_xyz(q_new)[:2]))))
    flow = [i for i in info if i["tilt"] >= POUR_FLOW_TILT]
    return dict(path=np.array(path), psi=float(psi), off=float(off), spout_xy=spout_xy, B=np.asarray(B, float), rim=rim,
                info=info, r_max=max(i["r"] for i in info), fall_flow=flow[0]["spout_h"], fall_end=flow[-1]["spout_h"],
                tilt_end=POUR_TILT_END), "ok"


def deep_search(cyl, B, rim, tz, q_seed, avoid=None, hint=None, want_all=False):
    """Best deep pour around the bowl: pour directions x spout offsets; most compact arm wins. hint = (psi, off) first."""
    cands = ([hint] if hint is not None else []) + [(p, o) for p in np.radians(np.arange(0, 360, 30)) for o in LIP_OFFS]
    best, whys, found = None, {}, []
    for psi, off in cands:
        D, why = deep_pour(cyl, B, rim, tz, q_seed, psi, off, avoid, step=15.0)      # coarse first
        if D is None:
            k = why.split(" at tilt")[0]; whys[k] = whys.get(k, 0) + 1; continue
        D, why = deep_pour(cyl, B, rim, tz, q_seed, psi, off, avoid)                  # then every 5 deg
        if D is None:
            k = why.split(" at tilt")[0]; whys[k] = whys.get(k, 0) + 1; continue
        D["score"] = D["r_max"] + 0.5 * D["fall_flow"] + SPOUT_OFF_PENALTY * abs(off)
        found.append(D)
        if best is None or D["score"] < best["score"]:
            best = D
        if hint is not None and (psi, off) == tuple(hint):
            break                                                                        # the planned one still works
    if want_all:
        return sorted(found, key=lambda d: d["score"]), whys
    return best, whys


POUR_LEVELS = ((115.0, 20.0), (115.0, 15.0), (110.0, 15.0))   # (tip end deg, gripper-over-rim mm); user 04:55: 115 max


def deep_plan(cyl, B, rim, tz, q_from, axis0, az0, avoid=None, hint=None, seed=None, level=None):
    """Pour + carry into it, at the first POUR_LEVELS level that fits (user 04:25: the right arm must go whenever it
    can; at the reach edge the 135 deg / 20 mm pour may not fit after the real grasp). -> (D, entry, why)."""
    global POUR_TILT_END, O1_CLEAR
    keep = (POUR_TILT_END, O1_CLEAR); whys = {}
    levels = POUR_LEVELS[[tuple(l) for l in POUR_LEVELS].index(tuple(level)):] if level is not None else POUR_LEVELS
    try:
        for end, clear in levels:
            POUR_TILT_END, O1_CLEAR = end, clear
            D, entry, why = _deep_plan1(cyl, B, rim, tz, q_from, axis0, az0, avoid, hint, seed)
            if D is not None:
                D["level"] = (end, clear)
                return D, entry, why
            whys[f"{end:.0f}/{clear:.0f}"] = why
        return None, None, f"no pour at any level: {whys}"
    finally:
        POUR_TILT_END, O1_CLEAR = keep


def _deep_plan1(cyl, B, rim, tz, q_from, axis0, az0, avoid=None, hint=None, seed=None):
    """Pour + carry into it: pours in order of compactness until one whose carry works. -> (D, entry, why).
    seed: start pose for the pour solver (live replan: the planned first pour pose, not the low lifted pose)."""
    whys = {}
    seeds = [q_from] if seed is None else [seed, q_from]   # review 04:30: several start poses (convergence is seed-dependent)
    for sd in seeds:                                   # deep_search tries the hint first, then all others
        Ds, w = deep_search(cyl, B, rim, tz, sd, avoid, hint=hint, want_all=True)
        for k, v in w.items():
            whys[k] = whys.get(k, 0) + v
        for D in Ds:
            entry, why = deep_entry(D, cyl, axis0, az0, q_from, B, rim, tz, avoid)
            if entry is not None:
                return D, entry, "ok"
            whys[why] = whys.get(why, 0) + 1
    return None, None, f"no pour with a working carry ({whys})"


ENTRY_DROP = 25.0                  # straight drop onto the pour start (was HOVER 40: no room at r ~410, elbow at its limit)


def _blend_ok(qs, cyl, B, rim, tz, avoid, max_tilt=30.0):
    """Joint-space blend check: cylinder <= max_tilt from upright, above the rim near the bowl, above the table, clear of
    the other arm, inside the joint limits. -> None or the reason."""
    for q in qs:
        g = cyl_geom(q, cyl)
        if np.degrees(np.arccos(np.clip(g["a"][2], -1, 1))) > max_tilt:
            return f"tips the cylinder > {max_tilt:.0f} deg"
        near = np.linalg.norm(g["pts"][:, :2] - B, axis=1) < BOWL_R + 8.0
        if (near.any() and g["pts"][near, 2].min() < rim + O1_CLEAR) or (tz is not None and g["pts"][:, 2].min() < tz + CLEAR):
            return "hits the bowl / table"
        if avoid is not None and avoid(g["pts"]):
            return "hits the left arm"
        if not in_limits(q, margin=1.0):
            return "leaves the joint limits"
    return None


def _blend(qa, qb, step_deg=3.0):
    n = max(4, int(np.ceil(float(np.abs(qb - qa).max()) / step_deg)))
    return np.array([qa + (qb - qa) * t for t in np.linspace(0, 1, n + 1)[1:]])


def deep_entry(D, cyl, axis0, az0, q_from, B, rim, tz=None, avoid=None):
    """Carry from q_from (cylinder held upright at its spot) to the first pour pose: straight up, across HIGH, straight
    down on the SAME arm branch as the pour, small blend into the first tilt. Live 035039: the upright pose found from
    the pick side was another elbow branch (37 deg from the pour) -> the branch change now happens high above
    everything (joint blend checked: cylinder <= 30 deg, clear of bowl / table / other arm). -> (path, why)"""
    q_first = D["path"][0]
    G = cyl_geom(q_first, cyl)["c"]
    G_from = cyl_geom(q_from, cyl)["c"]
    Zc = max(G_from[2], G[2] + ENTRY_DROP)
    seed = np.asarray(q_first, float).copy(); seed[4] = q_from[4]          # pour branch, grasp roll (= upright)
    q_up = hold_ok(G, seed, cyl, axis0, az0)
    if q_up is None:
        qs = np.asarray(q_from, float).copy(); qs[0] -= np.degrees(np.arctan2(G[1], G[0]) - np.arctan2(G_from[1], G_from[0]))
        q_up = hold_ok(G, qs, cyl, axis0, az0)
    if q_up is None:
        return None, "cylinder can't stand upright above the bowl at the pour start"
    up, e1, t1 = hold_path([G_from, np.r_[G_from[:2], Zc]], q_from, cyl, axis0, az0)
    down_r, e2, t2 = hold_path([G, np.r_[G[:2], Zc]], q_up, cyl, axis0, az0)      # solved upward from q_up
    if max(e1, e2) > 4.0 or max(t1, t2) > 8.0:
        return None, f"no straight upright lift / drop (err {max(e1, e2):.1f} mm, tilt {max(t1, t2):.0f} deg)"
    down = down_r[::-1]
    across = _blend(up[-1], down[0])
    why = _blend_ok(across, cyl, B, rim, tz, avoid)
    if why:
        return None, f"carry across {why}"
    for q in down:
        g = cyl_geom(q, cyl)
        near = np.linalg.norm(g["pts"][:, :2] - B, axis=1) < BOWL_R + 8.0
        if near.any() and g["pts"][near, 2].min() < rim + O1_CLEAR:
            return None, "drop onto the pour start passes through the bowl"
    into = _blend(down[-1], q_first)
    why = _blend_ok(into, cyl, B, rim, tz, avoid)
    if why:
        return None, f"blend into the first tilt {why}"
    return np.vstack([up, across, down[1:], into]), "ok"


# ------------------------------------------------------------------------------------------------ OPTION 2 (new): bowl lifted
# 29 Nov user: "the left arm lifts the bowl 4-5 cm from the table and the right arm pours rice into it".
BOWL_LIFT2 = 45.0
RIM_OPEN2 = 58.0                   # ~90 mm jaw gap (Game 1 widest; 50 mm cylinder touches at ~32 %). 29 Nov live 034014:
                                   # at 35 % (+-24 mm) the left arm landed ~30 mm short (both fingers outside the wall)
RIM_GAP2 = 43.0                    # fixed finger this far outside the wall -> the wall sits mid-jaw, +-43 mm tolerance
RIM_DEPTH2 = 32.0                  # user 29 Nov: grip DEEP on the wall (weight climbs as the rice comes in): fingertips
                                   # 32 mm below the rim = 18 mm over the table (was 18 below the rim)
LEFT_AIM_ROUNDS, LEFT_AIM_OK, LEFT_AIM_GAIN = 5, 5.0, 1.4   # live 044520: 3 rounds at gain 1 ended 12 mm off ->
                                   # user: 'a finger sat on the brim, 10 mm more and it would have grasped'
LEFT_AIM_MAX = 70.0                # largest top-camera aim correction of the left arm that is trusted
RIM_EMPTY_POS = 1.5                # left jaw % when it closes on nothing (live 034014: 1.52, load 10 = pads on pads)
RIM_HELD_POS = RIM_EMPTY_POS + 1.0 # a 3 mm wall keeps the jaw at least this open
BOWL_MOVES = (0.0, 30.0, 60.0, 90.0, 120.0)   # bowl carried this far toward the right arm if the pour needs it
REACH_OK = 375.0                   # right arm max reach during the pour that counts as compact (Game 1 REACH_MM)


def left_avoid(tipL_R, alpha_axis_R, shoulder_R):
    caps = left_capsules(tipL_R, alpha_axis_R, shoulder_R)

    def avoid(pts):
        for a_, b_, r_ in caps:
            if seg_dist3(pts, a_, b_).min() < r_ + 8.0:
                return "cylinder hits the left arm"
        return None
    return avoid


LEFT_TRIES = 5                     # user 04:45: keep trying to bring the bowl in, don't give up after 2
V_BOWL = 12.0                      # left carries the bowl slowly (user: 'slowly put it towards the right arm')
PLACE_LIFT = 20.0                  # option 1: the left carries the bowl this high to the pour spot, then sets it down


def left_paths(qL0, tipL0, tipLm, alpha, lift=None, place=False):
    """Left: hover 120 mm above the pinch -> straight down (descL), pinch -> lift straight up -> across level to the pour
    spot (liftL); place=True: then straight down onto the table there. -> (descL, liftL, err_desc, err_lift)."""
    lift = BOWL_LIFT2 if lift is None else lift
    descL, e_d = left_line(qL0, tipL0, tipL0 + [0, 0, 120.0], alpha)
    up = tipL0 + [0, 0, lift]
    pts = [tipL0, up, np.r_[tipLm[:2], up[2]]] + ([tipLm] if abs(tipLm[2] - up[2]) > 1 else [])
    if place:
        pts.append(tipLm - [0, 0, lift])
    liftL, e_l = left_path(qL0, pts, alpha)
    return descL[::-1], liftL, e_d, e_l


def left_aim(img, q, calL, out=None):
    """Left arm's real aiming error from ONE top photo: its pink pads seen vs where the left calibration puts them (FK).
    The bowl was located with the same calibration in the same camera, so this error is what the pinch is off by.
    -> dict(dxy=(measured - FK) left frame mm, ...) or dict(dxy=None, why)."""
    T = kin.fk(q); tip, x, z = T[:3, 3], T[:3, 0], T[:3, 2]
    gap = 1.55 * RIM_OPEN2
    pads = np.array([tip - 20.0 * z, tip - gap * x - 20.0 * z])          # fixed + moving pad centres
    P = calL["P_mm_to_px"]
    pp = perceive.project(P, pads); c_pred = pp.mean(0)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    pink = cv2.inRange(hsv, *perceive.PINK_HSV) > 0
    ys, xs = np.nonzero(pink)
    near = np.hypot(xs - c_pred[0], ys - c_pred[1]) < 110
    if near.sum() < 60:
        return dict(dxy=None, why=f"left pads not seen near the prediction ({int(near.sum())} pink px)",
                    pred_px=np.round(c_pred).tolist())
    c_obs = np.array([xs[near].mean(), ys[near].mean()])
    zp = float(pads[:, 2].mean())
    m_pred = np.array(perceive.to_mm_z(*c_pred, zp, calL)); m_obs = np.array(perceive.to_mm_z(*c_obs, zp, calL))
    d = m_obs - m_pred
    if out is not None:
        v = img.copy(); v[pink & (np.hypot(*np.meshgrid(np.arange(img.shape[1]) - c_pred[0],
                                                          np.arange(img.shape[0]) - c_pred[1])) < 110)] = (255, 255, 0)
        cv2.circle(v, tuple(np.round(c_pred).astype(int)), 6, (0, 0, 255), 2)
        cv2.circle(v, tuple(np.round(c_obs).astype(int)), 6, (0, 255, 0), 2)
        cv2.imwrite(str(out), v)
    return dict(dxy=np.round(d, 1).tolist(), err_mm=round(float(np.linalg.norm(d)), 1), pred_px=np.round(c_pred).tolist(),
                obs_px=np.round(c_obs).tolist(), n_px=int(near.sum()))


# ------------------------------------------------------------------------------------------------ OPTION 5: left SWEEP
# user 29 Nov 06:40: the left comes down from above into an L (gripper closed, pointing outward, ~30 mm over the table)
# then turns ONLY its base (shoulder pan): the arm sweeps the bowl along an arc toward the right arm. Then the right
# grasps the cylinder and pours (option-1 right part).
# user 06:55: ONE common start point, like a protractor around the LEFT base: 0 deg = pointing at the right arm's base,
# 90 = straight into the table, 180 = away from it. Sweep from SWEEP_FROM (outside the black line) to SWEEP_TO.
SWEEP_FROM, SWEEP_TO = 120.0, 50.0     # protractor degrees (user 07:22: 120 -> 50; user tunes these)
# user 07:20: the left keeps the posture the user set by hand (read-only 07:20: arm stretched almost flat, gripper
# closed, fingertip ~450 mm out at table height) and ONLY the base turns. Beyond the stretch-test soft limits
# (shoulder 99.9 > 74.5, elbow -72.2 < -59.3) but inside the URDF range -> checked against the URDF limits here.
SWEEP_POSE = (99.9, -72.2, -13.5, -78.9)   # shoulder_lift, elbow_flex, wrist_flex, wrist_roll (deg)
SWEEP_RAISE = 30.0                 # shoulder_lift this much lower = arm raised, for coming down / leaving
SWEEP_WRIST_UP = 40.0              # after the sweep the wrist turns the gripper this far UP first (off the table)
SWEEP_SKIP_REACH = 400.0           # no sweep if the right pours into the bowl where it stands within this reach (mm)
SWEEP_TABLE_GAP = 5.0              # fingertip at least this far over the table (shoulder lifted just enough if needed)
SWEEP_CLEAR = 40.0                 # the arm comes down at least this far beside the bowl wall
V_SWEEP = 10.0


def sweep_plan(obj, calR, calL, skill, F):
    """-> (P, 'ok') or (None, why). P = right-only pour plan at the predicted bowl end + P['sweep'] (left joint paths).
    user 07:45: NO sweep when the right can pour into the bowl where it stands (reach <= SWEEP_SKIP_REACH)."""
    P0, _ = plan_o2(obj, calR, calL, skill, F, place=True, left_ok=False)
    if P0 is not None and P0["deep"]["r_max"] <= SWEEP_SKIP_REACH:
        P0.update(option=5, left=False)
        return P0, "ok"
    bowl_L = np.asarray(obj["bowl_L"], float); tzL = execute.table_z(calL, bowl_L)
    cyl_R = np.asarray(obj["cyl_R"], float); cyl_L = r2l(F, np.r_[cyl_R, execute.table_z(calR, cyl_R)])[:2]
    baseR = r2l(F, np.r_[0.0, 0.0, F["tzR"]])[:2]
    pol = lambda r, t: r * np.array([np.cos(t), np.sin(t)])
    rb, tb = float(np.hypot(*bowl_L)), float(np.arctan2(bowl_L[1], bowl_L[0]))
    t_rb = float(np.arctan2(baseR[1], baseR[0]))                         # protractor 0 = toward the right base
    s = 1.0 if np.cross(unit(baseR), unit(bowl_L)) > 0 else -1.0         # +s turns from the right base into the table
    prot = lambda t: float(np.degrees(s * ((t - t_rb + np.pi) % (2 * np.pi) - np.pi)))   # azimuth -> protractor deg
    az = lambda q: float(np.arctan2(*kin.fk_xyz(q)[1::-1]))
    lo = np.rad2deg([kin.URDF_LIMITS[j][0] for j in kin.JOINTS]) + 1.0
    hi = np.rad2deg([kin.URDF_LIMITS[j][1] for j in kin.JOINTS]) - 1.0

    def at(t):                                         # user posture, base turned so the arm points at azimuth t
        q = np.r_[0.0, SWEEP_POSE]
        for _ in range(3):
            q[0] -= np.degrees((az(q) - t + np.pi) % (2 * np.pi) - np.pi) * k
        return q
    q = np.r_[0.0, SWEEP_POSE]; qa = q.copy(); qa[0] += 5.0
    k = np.sign((az(qa) - az(q) + np.pi) % (2 * np.pi) - np.pi)        # +pan -> which way does the arm turn?
    t0 = t_rb + s * np.radians(SWEEP_FROM); t1 = t_rb + s * np.radians(SWEEP_TO)
    q0, q1 = at(t0), at(t1)
    lift_off = 0.0
    while True:                                        # fingertip above the table along the whole sweep
        low = min(kin.fk_xyz(qq)[2] - execute.table_z(calL, kin.fk_xyz(qq)[:2]) for qq in (q0, q1))
        if low >= SWEEP_TABLE_GAP or lift_off >= 15.0:
            break
        lift_off += 0.5; q0[1] -= 0.5; q1[1] -= 0.5
    if low < SWEEP_TABLE_GAP:
        return None, f"user sweep pose stays {low:.0f} mm over the table even with the shoulder lifted 15 deg"
    if not (np.all(q0 >= lo) and np.all(q0 <= hi) and np.all(q1 >= lo) and np.all(q1 <= hi)):
        return None, f"sweep {SWEEP_FROM:.0f}->{SWEEP_TO:.0f} deg leaves the joint range (pan {q0[0]:.0f} -> {q1[0]:.0f})"
    r_tip = float(np.hypot(*kin.fk_xyz(q0)[:2]))
    a_cl = np.degrees(np.arcsin(min(0.95, (BOWL_R + SWEEP_CLEAR) / rb)))
    if prot(tb) > SWEEP_FROM - a_cl:
        return None, f"bowl at {prot(tb):.0f} deg is at/behind the sweep start {SWEEP_FROM:.0f} deg (arm would land on it)"
    if rb > r_tip - 20.0:
        return None, f"bowl {rb:.0f} mm out, the arm only reaches {r_tip:.0f} mm"
    rc, tc = float(np.hypot(*cyl_L)), float(np.arctan2(cyl_L[1], cyl_L[0]))
    a_bw = np.degrees(np.arcsin(min(0.95, BOWL_R / rb)))
    end_deg = min(prot(tb), SWEEP_TO - a_bw)                             # bowl ends just ahead of the arm (or stays)
    a_cy = np.degrees((BOWL_R + CYL_R + 20.0) / max(rc, 1.0))
    if rc < r_tip + CYL_R + 10.0 and end_deg - a_cy < prot(tc) < SWEEP_FROM + 3.0:
        return None, f"the cylinder ({prot(tc):.0f} deg) stands in the sweep {SWEEP_FROM:.0f}->{SWEEP_TO:.0f} deg"
    B_end = pol(rb, t_rb + s * np.radians(end_deg))
    P, w = plan_o2(dict(obj, bowl_L=B_end), calR, calL, skill, F, place=True, left_ok=False)
    if P is None:
        return None, f"right can't pour where the sweep leaves the bowl ({end_deg:.0f} deg): {w[:120]}"
    q0u = q0.copy(); q0u[1] -= SWEEP_RAISE
    # user 07:35: after the sweep the gripper dragged on the table while folding -> WRIST UP first, then shoulder up
    q1w = max((q1 + np.r_[0, 0, 0, sg * SWEEP_WRIST_UP, 0] for sg in (1.0, -1.0)
               if lo[3] <= q1[3] + sg * SWEEP_WRIST_UP <= hi[3]), key=lambda qq: kin.fk_xyz(qq)[2])
    q1u = q1w.copy(); q1u[1] -= SWEEP_RAISE
    deg = SWEEP_FROM - SWEEP_TO
    P.update(option=5, bowl0_R=l2r(F, np.r_[bowl_L, tzL])[:2], left=False,
             sweep=dict(deg=deg, q_hover=q0u, down=np.linspace(q0u, q0, 13)[1:], path=np.linspace(q0, q1, int(deg / 2) + 2),
                        up=np.vstack([np.linspace(q1, q1w, 9)[1:], np.linspace(q1w, q1u, 13)[1:]]),
                        bowl_deg=round(prot(tb), 1), lift_off=lift_off,
                        r_tip=round(r_tip), pan=(round(q0[0], 1), round(q1[0], 1))))
    return P, "ok"


def run_sweep(S, calL, cam, ui, st, out):
    """Left only: stand up, above the start, straight down into the L, sweep (pan only), straight up; then it goes
    home in a BACKGROUND thread (user 07:05: the right starts right after the sweep). -> (result, thread or None);
    a stopped arm stays frozen and powered."""
    import threading
    from pour_checks import make_mover
    restL = np.array(json.loads((HERE / "rest_poses.json").read_text())["left"], float)
    say, g = ui["say"], execute.GRIP_CLOSED
    main_th = threading.main_thread()
    hold = lambda: (ui["pump"]() if threading.current_thread() is main_th else False) or st["pause"]   # no Tk off-main
    f = two_arm.connect("left"); f.config.disable_torque_on_disconnect = False
    mL = make_mover(execute.Mover, out / "joints_sweep.jsonl")(f, hold, name="left")
    try:
        execute.smooth_servos(f, cap=False)
        for joint, maximum in execute.TORQUE_CAP.items():
            f.bus.write('Torque_Limit', joint, min(f.bus.read('Torque_Limit', joint, normalize=False), maximum))
        qs = execute.stand_q(restL, calL)
        if qs is not None:
            say("left: stand up"); mL.move(qs, settle_s=0.2)
        say("left: above the sweep start"); mL.move(S["q_hover"], grip=g, settle_s=0.3)
        mL.follow(S["down"], grip=g, peak_deg_s=V_LINE)
        say(f"left: sweeping {S['deg']:.0f} deg toward the right arm"); mL.follow(S["path"][1:], grip=g, peak_deg_s=V_SWEEP)
        mL.follow(S["up"], grip=g, peak_deg_s=V_LINE)
    except (Exception, KeyboardInterrupt) as ex:
        try: mL.freeze()
        except Exception: pass
        try: f.disconnect()
        except Exception: pass
        return f"STOPPED: {ex!r} (left frozen, powered)", None

    def home():                                        # background: print only (no Tk calls off the main thread)
        try:
            execute.go_home_safe(mL, restL, calL)
            f.config.disable_torque_on_disconnect = True
            print("  left: home", flush=True)
        except Exception as ex:
            print(f"  left home STOPPED: {ex!r} (left frozen, powered)", flush=True)
            try: mL.freeze()
            except Exception: pass
        finally:
            try: f.disconnect()
            except Exception: pass
    th = threading.Thread(target=home, name="left_home"); th.start()
    say("left: sweep done -> going home while the right starts")
    return "done", th


def plan_o2(obj, calR, calL, skill, F, place=False, left_ok=True, hint=None):
    """place=False: OPTION 2, the left lifts the bowl BOWL_LIFT2 and holds it during the pour.
    place=True: OPTION 1, the left (only if needed) carries the bowl to a spot where the right pours easily, sets it
    down, lets go and goes home; the right then pours into the bowl on the table."""
    global RIM_GAP, RIM_DEPTH
    t0 = time.time()
    lift = PLACE_LIFT if place else BOWL_LIFT2
    cyl_R = np.asarray(obj["cyl_R"], float); tzR = execute.table_z(calR, cyl_R)
    bowl_L = np.asarray(obj["bowl_L"], float); tzL = execute.table_z(calL, bowl_L)
    grasps, why = side_grasps(cyl_R, skill, calR, tilts=O1_TILTS)
    if not grasps:
        return None, f"right arm: no side grasp on the cylinder ({why})"
    g = grasps[0]; g["cyl_xy"] = cyl_R.tolist()
    cyl, axis0, az0 = in_hand(g, cyl_R, calR)
    RIM_GAP, RIM_DEPTH = RIM_GAP2, RIM_DEPTH2
    B0_R = l2r(F, np.r_[bowl_L, tzL])[:2]
    RB = -B0_R / max(1e-9, np.linalg.norm(B0_R))                       # toward the right base
    whys, best = [], None
    for mv_mm in (BOWL_MOVES if left_ok else (0.0,)):
        if best is not None and best["deep"]["r_max"] <= REACH_OK:
            break                                               # compact enough: least bowl travel wins
        B_R = B0_R + mv_mm * RB
        B_L = r2l(F, np.r_[B_R, tzR])[:2]
        rim_R = tzR + BOWL_H + (0.0 if place else lift)        # rim during the pour
        rim_L = tzL + BOWL_H + lift                             # rim while the left carries it
        if place and mv_mm == 0.0:                              # bowl where it stands: maybe the left isn't needed
            D, entry, w = deep_plan(cyl, B_R, rim_R, tzR, g["lift"][-1], axis0, az0, hint=hint)
            if D is None:
                whys.append(f"bowl where it stands: {w}"); continue
            # user 29 Nov 04:10: Game 1 (right arm alone) worked well -> no left-arm help whenever the right can pour
            whys.append(f"bowl where it stands: OK, right reach {D['r_max']:.0f} -> right arm only")
            return dict(option=1, grasp=g, cyl=cyl, axis0=axis0, az0=az0, cyl_R=cyl_R, bowl_L=bowl_L, bowl_R=B_R,
                        bowl_move=0.0, tzR=tzR, tzL=tzL, rim_R=rim_R, deep=D, entry=entry, left=False, place=True,
                        lift=0.0, plan_s=time.time() - t0, tried=whys), "ok"
        if place and np.linalg.norm(B_R - cyl_R) < BOWL_R + CYL_R + 45.0:
            whys.append(f"move {mv_mm:.0f}: bowl would land next to the cylinder"); continue
        okL = False
        for alpha in LEFT_TILTS:
            qLm, tipLm, okL, _ = rim_q(B_L, rim_L, skill, alpha)
            if okL:
                break
        if not okL:
            whys.append(f"move {mv_mm:.0f}: left can't hold the rim there"); continue
        to_R = lambda v: np.r_[F["R"].T @ v[:2], v[2]]
        avoid = None if place else left_avoid(l2r(F, tipLm), to_R(left_axis(tipLm, alpha)), l2r(F, [0, 0, F["tzL"] + 120.0]))
        D, entry, w = deep_plan(cyl, B_R, rim_R, tzR, g["lift"][-1], axis0, az0, avoid)
        if D is None:
            whys.append(f"move {mv_mm:.0f}: {w}"); continue
        # left arm: above the rim, down, pinch, lift straight up, carry level to B_L
        qL0, tipL0, okL0, eL0 = rim_q(bowl_L, tzL + BOWL_H, skill, alpha)
        if not okL0:
            return None, f"left arm: can't pinch the bowl rim where it stands (IK {eL0:.1f})"
        descL, liftL, e_d, e_l = left_paths(qL0, tipL0, tipLm, alpha, lift, place)
        if max(e_d, e_l) > 4.0:
            whys.append(f"move {mv_mm:.0f}: no smooth bowl lift (err {max(e_d, e_l):.1f})"); continue
        cyl_L = r2l(F, np.r_[cyl_R, tzR])[:2]
        if any(np.linalg.norm(kin.fk_xyz(q)[:2] + (BOWL_R + RIM_GAP2) * unit(kin.fk_xyz(q)[:2]) - cyl_L)
               < BOWL_R + CYL_R + 20 for q in liftL):
            whys.append(f"move {mv_mm:.0f}: lifted bowl would pass the standing cylinder"); continue
        P = dict(option=1 if place else 2, grasp=g, cyl=cyl, axis0=axis0, az0=az0, cyl_R=cyl_R, bowl_L=bowl_L, bowl_R=B_R,
                 bowl_move=mv_mm, tzR=tzR, tzL=tzL, alpha=alpha, qL0=qL0, tipL0=tipL0, descL=descL, liftL=liftL,
                 tipLm=tipLm, rim_R=rim_R, deep=D, entry=entry, left=True, place=place, lift=lift)
        whys.append(f"move {mv_mm:.0f}: OK, right reach {D['r_max']:.0f}")
        if best is None or D["r_max"] < best["deep"]["r_max"]:
            best = P
    if best is None:
        return None, "; ".join(whys)
    best.update(plan_s=time.time() - t0, tried=whys)
    return best, "ok"


def summary_o2(P):
    D = P["deep"]
    two = "tipLm" in P
    return {"option": P["option"], "plan_s": round(P["plan_s"], 1), "cylinder_R": np.round(P["cyl_R"], 1).tolist(),
            "bowl_R_at_pour": np.round(P["bowl_R"], 1).tolist(), "bowl_lift_mm": P.get("lift", 0.0),
            "bowl_moved_toward_right_mm": P["bowl_move"], "left_tilt_deg": P.get("alpha"),
            "left_r_mm": round(float(np.hypot(*P["tipLm"][:2])), 0) if two else None, "grasp_tilt_deg": P["grasp"]["tilt_deg"],
            "pour_dir_deg": round(np.degrees(D["psi"]), 0), "spout_off_mm": D["off"], "tilt_end_deg": D["tilt_end"],
            "right_r_max_mm": round(D["r_max"], 0), "rice_fall_mm_flow_end": [round(D["fall_flow"], 0), round(D["fall_end"], 0)],
            "left_sweep_deg": P["sweep"]["deg"] if "sweep" in P else None}


def draw_deep(img, P, calR, obj, title):
    v = img.copy(); PR = calR["P_mm_to_px"]
    pj = lambda pts: np.round(perceive.project(PR, np.atleast_2d(pts))).astype(int)
    D = P["deep"]

    def circ(c, r, z, col, th=1):
        a = np.linspace(0, 2 * np.pi, 40)
        cv2.polylines(v, [pj(np.c_[c[0] + r * np.cos(a), c[1] + r * np.sin(a), np.full(40, z)]).reshape(-1, 1, 2)], True, col, th)
    for k, col in (("cyl_mask", (0, 200, 255)), ("bowl_mask", (0, 255, 0))):
        cs, _ = cv2.findContours(obj[k].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(v, cs, -1, col, 1)
    circ(P["bowl_R"], BOWL_R, D["rim"], (0, 255, 0), 2)
    if "bowl0_R" in P:                                   # option 5: bowl where it stands -> where the sweep leaves it
        circ(P["bowl0_R"], BOWL_R, D["rim"], (0, 140, 255), 1)
        a, b = pj([np.r_[P["bowl0_R"], D["rim"]], np.r_[P["bowl_R"], D["rim"]]])
        cv2.arrowedLine(v, tuple(a), tuple(b), (0, 140, 255), 2, tipLength=0.25)
    for q in D["path"][::4]:
        g = cyl_geom(q, P["cyl"]); a, b = pj([g["bottom"], g["mouth"]]); cv2.line(v, tuple(a), tuple(b), (255, 0, 255), 1)
    g = cyl_geom(D["path"][-1], P["cyl"]); a, b = pj([g["bottom"], g["mouth"]]); cv2.line(v, tuple(a), tuple(b), (255, 0, 255), 3)
    cv2.circle(v, tuple(pj(np.r_[D["spout_xy"], D["rim"]])[0]), 4, (0, 0, 255), -1)
    for q in P["entry"][::3]:
        cv2.circle(v, tuple(pj(cyl_geom(q, P["cyl"])["c"])[0]), 1, (255, 160, 0), -1)
    for i, t in enumerate(title):
        cv2.putText(v, t, (6, 18 + 16 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3)
        cv2.putText(v, t, (6, 18 + 16 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
    return v


def run_live_o2(P, F, calR, calL, skill, cam, ui, st, out, until):
    """Option 2: LEFT pinches the rim, lifts the bowl BOWL_LIFT2 and carries it level to the pour spot; top-camera check;
    RIGHT centred grasp, upright carry above the bowl, deep pour (spout fixed, tips to 135), hold, back, put back;
    LEFT sets the bowl back down where it stood. Any failure: both arms FREEZE powered (nothing dropped)."""
    from pour_checks import make_mover
    rests = json.loads((HERE / "rest_poses.json").read_text())
    restL, restR = np.array(rests["left"], float), np.array(rests["right"], float)
    say = ui["say"]; log = {"option": 2, "until": until, "events": []}
    T0 = time.time()

    def ev(t, **k):
        log["events"].append(dict(t=round(time.time() - T0, 2), what=t, **k)); say(t)
    hold = lambda: ui["pump"]() or st["pause"]
    arms, holding = {}, {"bowl": False, "cyl": False}
    G, trail, trailL = None, [], []
    tzR, g, D = P["tzR"], P["grasp"], P["deep"]
    alpha = P.get("alpha")
    use_left, place = P.get("left", True), P.get("place", False)
    log["option"], log["left_used"] = P["option"], use_left
    mL = None
    try:
        checked = make_mover(execute.Mover, out / "joints.jsonl")
        for a in (("left", "right") if use_left else ("right",)):
            f = two_arm.connect(a)
            f.config.disable_torque_on_disconnect = False
            arms[a] = checked(f, hold, name=a)
            execute.smooth_servos(f, cap=False)
            for joint, maximum in execute.TORQUE_CAP.items():
                f.bus.write('Torque_Limit', joint, min(f.bus.read('Torque_Limit', joint, normalize=False), maximum))
            execute.boost_gripper(f)
        mL, mR = arms.get("left"), arms["right"]
        for a, mv, rq, cal in ((("left", mL, restL, calL),) if use_left else ()) + (("right", mR, restR, calR),):
            qs = execute.stand_q(rq, cal)
            if qs is not None:
                ev(f"{a}: stand up"); mv.move(qs, settle_s=0.2)
        B_meas = np.asarray(P["bowl_R"], float); corr = {"dxy": [0.0, 0.0], "err_mm": None}
        if use_left:
            # ---- LEFT: rim pinch (wall mid-jaw), lift straight up, carry level to the pour spot
            ev("left: above the bowl rim"); mL.move(P["descL"][0], grip=RIM_OPEN2, settle_s=0.3)
            mL.wait_arrival(tol=2.0, max_s=3.0)          # live 034727: left elbow settles 7-9 deg behind (sag bias at its limit)
            # top camera: where are the left pads really (vs FK through the left calibration)? shift the whole left plan
            descL, liftL = P["descL"], P["liftL"]
            aims, d3 = [], np.zeros(3)
            for k in range(LEFT_AIM_ROUNDS):                 # measure -> shift, until the pads sit where FK says (< 5 mm)
                aim = left_aim(cam.fresh("top", settle_frames=3), mL.q, calL, out / f"left_aim_{k + 1}.jpg")
                ev(f"left aim check {k + 1} (top camera)", shifted_so_far_mm=np.round(d3[:2], 1).tolist(), **aim)
                aims.append(aim)
                if aim["dxy"] is None or aim["err_mm"] <= LEFT_AIM_OK:
                    break
                if aim["err_mm"] > LEFT_AIM_MAX or np.linalg.norm(d3[:2] - aim["dxy"]) > LEFT_AIM_MAX:
                    ev(f"left aim error {aim['err_mm']:.0f} mm not trusted -> going with what we have"); break
                d3 = d3 - LEFT_AIM_GAIN * np.r_[aim["dxy"], 0.0]   # overshoot: the sagging left arm makes ~60 % of a shift
                qc, ec = kin.ik(P["tipL0"] + d3, P["qL0"], down=False, axis=left_axis(P["tipL0"] + d3, alpha))
                dsc, lft, e_d, e_l = left_paths(qc, P["tipL0"] + d3, P["tipLm"] + d3, alpha, P["lift"], P["place"])
                if max(ec, e_d, e_l) > 4.0 or not in_limits(qc):
                    ev(f"left: corrected pinch not reachable (IK {max(ec, e_d, e_l):.1f} mm) -> using the last one"); break
                mL.move(dsc[0], grip=RIM_OPEN2, settle_s=0.3)
                mL.wait_arrival(tol=2.0, max_s=3.0)       # left elbow lags 7-9 deg: the camera judges, not the encoder
                descL, liftL = dsc, lft
            aim = dict(aims[-1], checks=len(aims), total_shift_mm=np.round(d3[:2], 1).tolist())
            log["left_aim"] = aim
            if until == "look":
                try: cv2.imwrite(str(out / "left_wrist_hover.jpg"), cam.fresh("left_wrist", settle_frames=2))
                except Exception: pass
                for a, mv, rq, cal in (("left", mL, restL, calL), ("right", mR, restR, calR)):
                    execute.go_home_safe(mv, rq, cal)
                log["result"] = "look done"
                for a in arms.values():
                    a.f.config.disable_torque_on_disconnect = True
                return arms, log
            mL.follow(descL[1:], grip=RIM_OPEN2, peak_deg_s=V_LINE)
            mL.wait_arrival(tol=2.0, max_s=3.0)
            try: cv2.imwrite(str(out / "left_wrist_before_pinch.jpg"), cam.fresh("left_wrist", settle_frames=2))
            except Exception: pass
            r = mL.grasp_ff(0.0, force_pct=RIM_FORCE)
            held, pos, load, _ = mL.holding(min_pos=0.6)
            held = held and pos >= RIM_HELD_POS          # thin wall: grasp_ff's lag 'contact' never fires; judge the jaw gap
            ev("left: rim pinch", contact=r["contact"], held=held, pos=pos, load=load, need_pos=RIM_HELD_POS)
            try: cv2.imwrite(str(out / "left_wrist_after_pinch.jpg"), cam.fresh("left_wrist", settle_frames=2))
            except Exception: pass
            if not held and place:
                ev("left: grip not confirmed -> carrying anyway (user 04:20: move it, check with the camera after)")
            elif not held:
                ev("left: pinch closed on air -> open, up, home (nothing moved)")
                mL.gripper(RIM_OPEN2, wait=0.4); mL.follow(descL[::-1], grip=RIM_OPEN2, peak_deg_s=V_LINE)
                for a, mv, rq, cal in (("left", mL, restL, calL), ("right", mR, restR, calR)):
                    execute.go_home_safe(mv, rq, cal)
                log["result"] = "left pinch missed"
                for a in arms.values():
                    a.f.config.disable_torque_on_disconnect = True
                return arms, log
            holding["bowl"] = True
            n_up = int(np.ceil(P["lift"] / 8.0)) + 1
            mL.follow(liftL[:n_up], peak_deg_s=V_LINE); trailL.append(liftL[:n_up])
            held, pos, load, _ = mL.holding(min_pos=0.6)
            held = held and pos >= RIM_HELD_POS
            ev(f"left: bowl lifted {P['lift']:.0f} mm", held=held, pos=pos, load=load)
            try: cv2.imwrite(str(out / "left_wrist_lifted.jpg"), cam.fresh("left_wrist", settle_frames=2))
            except Exception: pass
            if not held and not place:
                raise Stop("left: bowl slipped on the lift")
            if len(liftL) > n_up:
                ev(f"left: bowl carried {P['bowl_move']:.0f} mm toward the right arm")
                mL.follow(liftL[n_up:], peak_deg_s=V_BOWL if place else V_LOADED); trailL.append(liftL[n_up:])
            mL.wait_arrival(tol=2.0, max_s=3.0)
            if P["place"]:                                   # option 1: set down (liftL ended on the table), let go, leave
                mL.gripper(RIM_OPEN2, wait=0.5); holding["bowl"] = False
                tip = kin.fk_xyz(mL.q); p_, e_ = left_line(mL.q, tip, tip + [0, 0, 110.0], alpha, 8.0)
                if e_ > 4.0:
                    raise Stop("left: no straight line up after setting the bowl down")
                mL.follow(p_[1:], grip=RIM_OPEN2, peak_deg_s=V_LINE)
                ev(f"left: bowl set down {P['bowl_move']:.0f} mm closer to the right arm -> home")
                execute.go_home_safe(mL, restL, calL)
            # ---- top camera: where is the bowl really (lifted, or set down at the pour spot)?
            img = cam.fresh("top", settle_frames=3); cv2.imwrite(str(out / "bowl_up_top.jpg"), img)
            corr = bowl_check(img, dict(B=P["bowl_R"], rim=P["rim_R"]), calR)
            ev("top check: bowl at the pour spot", **corr)
            if corr.get("err_mm") is None or corr["err_mm"] > 30:
                if place and until == "bowl":                    # option 1: main() re-looks at the table and decides
                    corr = {"dxy": [0.0, 0.0], "err_mm": None}
                else:
                    raise Stop(f"bowl not where planned ({corr})")
            B_meas = np.asarray(P["bowl_R"], float) + np.asarray(corr["dxy"], float)
        if until != "bowl":
            # ---- RIGHT: proven centred grasp
            hp = execute.approach_high(mR.q, g)
            ev("right: to the cylinder (up, across, down)")
            if hp is not None:
                if hp["lift"] is not None:
                    mR.follow(hp["lift"][1:], peak_deg_s=25)
                mR.move(hp["q_hi"]); mR.follow(hp["down"][1:], peak_deg_s=25)
            gdir = out / "grasp"; gdir.mkdir(exist_ok=True)
            G = centred_grasp(mR, g, cam, tzR, skill, lambda t: ev(t), lambda: st["end"], gdir)
            json.dump(G["log"], open(gdir / "grasp_log.json", "w"), indent=1, default=str)
            if not G["ok"]:
                if G.get("holding"):
                    holding["cyl"] = True
                raise Stop(f"right grasp: {G['why']}")
            holding["cyl"] = True
            carry_strength(mR, True)                         # 150 g of rice in the air: full strength (exception)
            q_g = G.get("q_meas", G["q_grasp"]); Tg = kin.fk(q_g)
            c_world = Tg[:3, :3] @ P["cyl"]["p"] + Tg[:3, 3]
            # T_tool_cylinder from the MEASURED grasp: grip point as planned, axis VERTICAL at the measured joints (the cylinder
            # stood upright when grasped). 29 Nov 042059: the planned model through the measured joints read 6.3 deg tilted
            # -> 'cylinder can't stand upright above the bowl' -> no pour although one existed.
            cyl = dict(p=P["cyl"]["p"].copy(), a=Tg[:3, :3].T @ np.array([0, 0, 1.0]))
            axis0, az0 = Tg[:3, 2].copy(), float(np.arctan2(c_world[1], c_world[0]))
            log["model_tilt_deg"] = round(float(np.degrees(np.arccos(np.clip((Tg[:3, :3] @ P["cyl"]["a"])[2], -1, 1)))), 1)
            if P.get("bowl_relook"):                         # after the sweep: where did the bowl really end up?
                img = cam.fresh("top", settle_frames=3); cv2.imwrite(str(out / "top_after_sweep.jpg"), img)
                obj2, why = find_objects(img, calR, calL)
                if obj2 is None:
                    raise Stop(f"bowl not found after the sweep ({why})")
                B_meas = bowl_right(obj2, calR)[0]
                ev(f"after the sweep: bowl r {np.hypot(*B_meas):.0f} mm from the right base (planned "
                   f"{np.hypot(*P['bowl_R']):.0f})")
            # re-solve the pour on the measured grasp + measured bowl; left arm where it really is
            avoid = None
            if use_left and not place:                    # the left still holds the bowl next to the pour
                tipL = kin.fk_xyz(mL.read())               # measured (left elbow lags 7-9 deg)
                to_R = lambda v: np.r_[F["R"].T @ v[:2], v[2]]
                avoid = left_avoid(l2r(F, tipL), to_R(left_axis(tipL, alpha)), l2r(F, [0, 0, F["tzL"] + 120.0]))
            D2, entry, w = deep_plan(cyl, B_meas, P["rim_R"], tzR, mR.q, axis0, az0, avoid, hint=(D["psi"], D["off"]),
                                     seed=D["path"][0], level=D.get("level"))
            if D2 is None:
                ev(f"NO POUR on the real grasp / bowl ({w}) -> cylinder back down, home"); log["no_pour"] = w
            else:
                ev("pour re-planned", bowl_shift_mm=corr["dxy"], dir_deg=round(np.degrees(D2["psi"])), off=D2["off"],
                   reach=round(D2["r_max"]), fall=[round(D2["fall_flow"]), round(D2["fall_end"])])
                ev("right: carry upright above the bowl"); mR.follow(entry[1:], peak_deg_s=V_LOADED); trail.append(entry[1:])
                settle_loaded(mR)                            # let the sag integral catch up before the 6 deg check
                mR.require_arrival()
                held, pos, _, _ = mR.holding()
                if not held or pos < CUP_HELD_MIN_POS:
                    raise Stop("right: grip not confirmed above the bowl")
                try: cv2.imwrite(str(out / "pour_start_top.jpg"), cam.fresh("top", settle_frames=2))
                except Exception: pass
                path = D2["path"]
                if until == "meet":
                    time.sleep(2.0)
                else:
                    n_fast = int(round((POUR_FLOW_TILT - 10.0 - POUR_TILT_START) / POUR_TILT_STEP)) + 1
                    ev(f"POUR: tipping to {D2['tilt_end']:.0f} deg, spout fixed over the bowl")
                    mR.follow(path[1:n_fast], peak_abs=V_TILT_FAST); trail.append(path[1:n_fast])
                    mR.follow(path[n_fast:], peak_abs=V_TILT_SLOW); trail.append(path[n_fast:])
                    end_hold = time.monotonic() + POUR_HOLD_S
                    shot = False
                    while time.monotonic() < end_hold:
                        if hold():
                            time.sleep(0.05); continue
                        for nm, mv in ((("left", mL),) if (use_left and not place) else ()) + (("right", mR),):
                            mv.read()
                            h_, p_, _, _ = mv.holding(min_pos=0.6 if nm == "left" else 2.0)
                            if not h_ or (nm == "left" and p_ < RIM_HELD_POS):
                                raise Stop(f"{nm}: grip lost during the pour")
                        if not shot:
                            try: cv2.imwrite(str(out / "pouring_top.jpg"), cam.fresh("top", settle_frames=1))
                            except Exception: pass
                            shot = True
                        time.sleep(0.2)
                    ev("POUR: back upright"); mR.follow(path[::-1][1:], peak_abs=V_UPRIGHT); trail[-2:] = []
                    log["poured"] = True
                ev("right: away from the bowl"); mR.follow(entry[::-1][1:], peak_deg_s=V_LOADED); trail.clear()
            mR.follow(np.vstack([mR.q, G["lift"][::-1][1:]]), peak_deg_s=12)   # down, still carry-strong (tracks the path)
            land(mR)                                         # exception off at the table, bias bleeds off: soft landing
            q_actual = mR.require_arrival()
            if cyl_geom(q_actual, cyl)["a"][2] < np.cos(np.radians(8.0)):
                raise Stop("cylinder not upright at placement; keeping the grip")
            mR.gripper(RELEASE_OPEN, wait=0.6); holding["cyl"] = False
            back_out(mR, G["back_mm"], RELEASE_OPEN)
            if hp is not None:
                mR.follow(np.vstack([mR.q, hp["down"][::-1]]), peak_deg_s=25)
            ev("right: home"); execute.go_home_safe(mR, restR, calR)
        else:
            time.sleep(1.0)
            ev("right: home (bowl-only run)"); execute.go_home_safe(mR, restR, calR)   # review 04:30: was dropped
        # ---- LEFT (option 2 only): bowl back down where it stood, open, up, home
        if use_left and not place:
            ev("left: bowl back down"); mL.follow(liftL[::-1][1:], peak_deg_s=V_LINE)
            mL.require_arrival()
            mL.gripper(RIM_OPEN2, wait=0.5); holding["bowl"] = False
            mL.follow(np.vstack([mL.q, descL[::-1]]), grip=RIM_OPEN2, peak_deg_s=V_LINE)
            ev("left: home"); execute.go_home_safe(mL, restL, calL)
        try: cv2.imwrite(str(out / "after_top.jpg"), cam.fresh("top", settle_frames=3))
        except Exception: pass
        log["result"] = "done"
        for a in arms.values():
            a.f.config.disable_torque_on_disconnect = True
    except (Exception, KeyboardInterrupt) as ex:
        log["result"] = f"STOPPED: {ex!r}"
        logic = not isinstance(ex, (execute.Contact, KeyboardInterrupt)) and not any(
            getattr(a, "fault", None) for a in arms.values())
        if logic and (holding["cyl"] or (holding["bowl"] and not place)):
            try:
                safe_abort(arms.get("right") if holding["cyl"] else None, trail, G if holding["cyl"] else None,
                           restR, calR, ev, arms.get("left") if holding["bowl"] else None, trailL, restL, calL)
                holding.update(cyl=False, bowl=False)
                log["result"] += " -> aborted safely (objects down, arms home)"
                for a in arms.values():
                    a.f.config.disable_torque_on_disconnect = True
            except Exception as ex2:
                log["abort_error"] = repr(ex2)
        for a in arms.values():
            try:
                if any(holding.values()) or not log["result"].endswith("arms home)"):
                    a.freeze()
            except Exception: pass
        say(f"STOPPED: {ex}  - arms FROZEN and powered" + (" (holding " + ", ".join(k for k, v in holding.items() if v) + ")"
                                                          if any(holding.values()) else "") + ". Close the window to end.")
        print(f"STOPPED: {ex!r}", flush=True)
    finally:
        log["total_s"] = round(time.time() - T0, 1)
        json.dump(log, open(out / "run.json", "w"), indent=1, default=str)
    return arms, log


# ------------------------------------------------------------------------------------------------ picture
# ------------------------------------------------------------------------------------------------ live
class Stop(RuntimeError):
    pass


def bowl_check(img, M, calR):
    """Bowl centre from a top photo while the left arm holds it at the meeting spot (right frame, fitted at its real
    height) vs the plan. -> dict(err_mm, dxy) or dict(err_mm=None, why)."""
    try:
        masks = sam_masks(img)
    except Exception as ex:
        return dict(err_mm=None, why=f"SAM 3: {ex}")
    if not masks:
        return dict(err_mm=None, why="bowl not seen")
    want = perceive.project(calR["P_mm_to_px"], [np.r_[M["B"], M["rim"]]])[0]
    o = min(masks, key=lambda o: np.hypot(o["uv"][0] - want[0], o["uv"][1] - want[1]))
    xy, iou = fit_upright(o["m"], calR, BOWL_R, BOWL_H, M["rim"] - BOWL_H)
    d = xy - M["B"]
    if iou < 0.4:
        return dict(err_mm=None, why=f"weak bowl fit (IoU {iou:.2f})")
    return dict(err_mm=round(float(np.linalg.norm(d)), 1), dxy=np.round(d, 1).tolist(), iou=round(iou, 2))


def emit(kind, **k):
    """One JSON status line for the ROS round_server (same protocol as mission.py's Game 1 worker)."""
    print("THUMBI_EVENT " + json.dumps(dict(kind=kind, t=round(time.time(), 3), **k), default=str), flush=True)


# ------------------------------------------------------------------------------------------------ main
def run_round(A, P, F, calR, calL, skill, cam, ui, st, out):
    """Everything after GO (window SPACE or ROS /thumbi/start): option 1 left-helper loop, then the live run."""
    say = ui["say"]
    if A.option == 5 and "sweep" in P:                 # left sweeps, camera looks again, right grasps + pours
        res, th = run_sweep(P["sweep"], calL, cam, ui, st, out)
        if res != "done" or A.until == "bowl" or st["end"]:
            if th is not None:
                th.join(60.0)
            say(f"sweep: {res}"); return {}, {"result": res if res != "done" else "sweep done", "total_s": 0}
        # user 08:18: the right starts AT ONCE (the cylinder never moves); the top camera re-measures the bowl after the
        # grasp (the left is home by then) and the pour is re-planned there with the warm-up pour first
        say("left: sweep done -> right grasps now, the camera checks the bowl after the grasp")
        P, out = dict(P, bowl_relook=True), out / "pour"; out.mkdir(exist_ok=True)
        arms, log = run_live_o2(P, F, calR, calL, skill, cam, ui, st, out, A.until)
        th.join(60.0)                                      # left home before the round reports its end
        return arms, log
    if A.option == 1 and P.get("left") and A.until in ("meet", "pour"):
        # user 04:20: left moves the bowl to the pour spot (no grip check), the camera looks again: bowl reachable ->
        # right pours; not moved -> the left tries once more; still not -> stop
        for attempt in range(1, LEFT_TRIES + 1):   # user 04:45: trust it, keep going until Q / window closed
            say(f"left: moving the bowl toward the right arm (try {attempt})")
            (out / f"left_try{attempt}").mkdir(exist_ok=True)
            arms, log = run_live_o2(P, F, calR, calL, skill, cam, ui, st, out / f"left_try{attempt}", "bowl")
            for a_ in arms.values():
                try: a_.f.disconnect()
                except Exception: pass
            if str(log.get("result", "")).startswith("STOPPED") or st["end"]:
                say(f"left try {attempt}: {log.get('result')} - stopping"); return arms, log
            img = cam.fresh("top", settle_frames=3); cv2.imwrite(str(out / f"top_after_left{attempt}.jpg"), img)
            obj2, why = find_objects(img, calR, calL)
            if obj2 is None:
                say(f"after the left move the camera can't find both objects ({why}) - stopping")
                return {}, {"result": f"STOPPED: objects not found after the left move ({why})", "total_s": 0}
            P2, why = plan_o2(obj2, calR, calL, skill, F, place=True)
            if P2 is None:
                say(f"no plan after the left move ({why}) - stopping")
                return {}, {"result": f"STOPPED: no plan after the left move ({why})", "total_s": 0}
            say(f"after left try {attempt}: bowl at r {np.hypot(*bowl_right(obj2, calR)[0]):.0f} from the right base, "
                f"{'right can pour there' if not P2.get('left') else 'still too far'}")
            P = P2
            if not P.get("left"):
                break
        if P.get("left"):
            say(f"the bowl is still out of the right arm's reach after {LEFT_TRIES} left tries - stopping")
            return {}, {"result": f"STOPPED: bowl out of reach after {LEFT_TRIES} left tries", "total_s": 0}
        out = out / "pour"; out.mkdir(exist_ok=True)
    arms, log = run_live_o2(P, F, calR, calL, skill, cam, ui, st, out, A.until)
    return arms, log


def ros_live(A, P, S, F, calR, calL, skill, cam, out):
    """ROS 2 worker: warm (camera, SAM, plan done) -> 'ready' -> wait for 'go' on stdin -> round -> 'summary'.
    stdin: go = start / resume, pause = pause (arms hold). SIGINT (goal cancel / launcher STOP) = KeyboardInterrupt."""
    import threading
    st = {"go": False, "pause": False, "end": False, "started": False}

    def reader():
        for line in sys.stdin:
            cmd = line.strip().lower()
            if cmd == "go":
                st.update(go=True, pause=False)
            elif cmd == "pause":
                st["pause"] = True
            elif cmd in ("stop", "end"):
                st.update(end=True, pause=True)
    threading.Thread(target=reader, daemon=True).start()

    def say(t):
        print(f"  {t}", flush=True)
        emit("event", detail=str(t)[:300])
    ui = dict(say=say, pump=lambda: False)
    emit("ready", waiting=True, detail=f"rice pour planned: {json.dumps(S)[:200]}")
    print("READY (warm) - waiting for GO (/thumbi/start)", flush=True)
    arms, log = {}, {"result": "not started", "total_s": 0}
    try:
        while not st["go"] and not st["end"]:
            time.sleep(0.05)
        if st["go"]:
            emit("phase", phase="started", detail="GO: round clock started")
            arms, log = run_round(A, P, F, calR, calL, skill, cam, ui, st, out)
    except KeyboardInterrupt:
        log = {"result": "STOPPED: cancelled before the round", "total_s": 0}
    finally:
        for a in arms.values():
            try: a.f.disconnect()
            except Exception: pass
        try: cam.stop()
        except Exception: pass
        res = str(log.get("result", ""))
        emit("summary", fault=not (res == "done" or res.endswith("arms home)") or res.endswith("arm home)")),
             verified_deliveries=1 if log.get("poured") else 0, simulated_deliveries=0,
             report=str(out / "run.json"), result=res, total_s=log.get("total_s"))
    return 0


def main():
    global CYL_H, CYL_R, BOWL_R, BOWL_H, BOWL_WALL, LIP_IN_MM, CYL_GRIP_H
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true", help="plan only, no motion")
    ap.add_argument("--prepare-live", action="store_true", help="explicitly enable a supervised preparation test")
    ap.add_argument("--objects", help="JSON with measured physical object dimensions and weights")
    ap.add_argument("--img", help="dry: plan on this top photo instead of the camera")
    ap.add_argument("--ros-worker", action="store_true", help="ROS 2 worker (thumbi_r1 round_server): no window, "
                    "THUMBI_EVENT lines on stdout, waits for 'go' / 'pause' on stdin; warm-up (camera, SAM, plan) before GO")
    ap.add_argument("--go", action="store_true", help="live: start without SPACE and exit when the run ends "
                    "(a stopped arm keeps its torque)")
    ap.add_argument("--option", help=argparse.SUPPRESS)                 # ROS round_server (game:=pour1) passes these;
    ap.add_argument("--right-only", action="store_true", help=argparse.SUPPRESS)   # ignored: one flow only
    ap.add_argument("--until", choices=("look", "bowl", "meet", "pour"), default="pour",
                    help="look = left aim only, bowl = left part only, meet = + cylinder over the bowl (no tip), pour = all")
    A = ap.parse_args()
    A.option = 5                                       # user 29 Nov 07:00: the only Game 2 Round 1 flow (left sweep)
    if A.prepare_live and (A.dry or A.img):
        ap.error("live preparation cannot use --dry or a saved image")
    A.dry = not A.prepare_live
    # the user-confirmed outer sizes (cylinder 150 x 50, bowl 100 x 50); the bowl wall stays 3 mm
    if A.objects:
        d = json.loads(Path(A.objects).read_text())
        bad = [k for k in O1_FIELDS if not isinstance(d.get(k), (int, float)) or d[k] <= 0]
        if bad:
            ap.error("pour_objects.json needs: " + ", ".join(bad))
        CYL_H, CYL_R = float(d["cylinder_height_mm"]), d["cylinder_outer_diameter_mm"] / 2
        BOWL_R, BOWL_H = d["bowl_diameter_mm"] / 2, float(d["bowl_height_mm"])
        LIP_IN_MM = BOWL_R - BOWL_WALL - 10.
    elif A.prepare_live:
        ap.error("live runs need --objects pour_objects.json (cylinder + bowl sizes)")
    CYL_GRIP_H = O1_GRIP_FRAC * CYL_H
    out = OUT_ROOT / time.strftime("%Y%m%d_%H%M%S"); out.mkdir(parents=True, exist_ok=True)
    calR, calL = two_arm.calib("right"), two_arm.calib("left")
    _CAL_R.update(calR)                                # drop_shift(): picture directions -> right frame
    skill = json.loads((HERE / "skill.json").read_text())
    F = frame_map(calR, calL)
    print(f"frames: right<->left via the top camera, {F['n']} points, rms {F['rms']:.1f} mm", flush=True)
    cam = None
    if A.img:
        img = cv2.imread(A.img)
        if img is None:
            ap.error("cannot read --img")
        img = cv2.resize(img, (640, 480))
    else:
        import cams
        cam = cams.Cams.start(); time.sleep(1.5)
        img = cam.fresh("top", settle_frames=3)
    cv2.imwrite(str(out / "top.jpg"), img)
    t0 = time.time()
    obj, why = find_objects(img, calR, calL)
    print(f"eyes: {why} ({time.time() - t0:.1f} s)", flush=True)
    if obj is None:
        cv2.imwrite(str(out / "plan.jpg"), img)
        if cam is not None:
            cam.stop()
        return 2
    print(f"  cylinder base R {np.round(obj['cyl_R'], 1)} (IoU {obj['cyl_iou']:.2f}), bowl L {np.round(obj['bowl_L'], 1)} "
          f"(IoU {obj['bowl_iou']:.2f})", flush=True)
    # option 1: the right pours into the bowl on the table (the left moves the bowl closer only if needed and allowed);
    # option 2: the left lifts the bowl and holds it during the pour
    P, why = sweep_plan(obj, calR, calL, skill, F)
    if P is None:
        print(f"PLAN FAILED: {why}", flush=True)
        cv2.imwrite(str(out / "plan.jpg"), img)
        if A.ros_worker:
            emit("event", detail=f"PLAN FAILED: {why}"[:300]); emit("summary", fault=True, verified_deliveries=0,
                                                                     simulated_deliveries=0, report=str(out))
        if cam is not None:
            cam.stop()
        return 3
    S = summary_o2(P)
    print("PLAN:", json.dumps(S), flush=True)
    json.dump(S, open(out / "plan.json", "w"), indent=1)
    cv2.imwrite(str(out / "plan.jpg"), draw_deep(
        img, P, calR, obj, [f"RICE POUR: " + ((f"left sweeps the bowl {P['sweep']['deg']:.0f} deg" if "sweep" in P else "no sweep (right reaches the bowl)") if A.option == 5 else (f"left sets the bowl down {P['bowl_move']:.0f} mm closer" if P.get("left") else "bowl stays where it is") if A.option == 1 else f"left lifts the bowl {BOWL_LIFT2:.0f} mm, moves it {P['bowl_move']:.0f} mm") + "; right tips "
                            f"to {P['deep']['tilt_end']:.0f} deg", f"right reach {P['deep']['r_max']:.0f} mm, rice falls "
                            f"{P['deep']['fall_flow']:.0f}->{P['deep']['fall_end']:.0f} mm, plan {P['plan_s']:.0f} s"]))
    print(f"picture: {out / 'plan.jpg'}", flush=True)
    if A.ros_worker:
        emit("plan_image", path=str(out / "plan.jpg"), frame_time=time.time())
        emit("plan", detail=json.dumps(S)[:300])
    if A.dry:
        print("DRY: no motion", flush=True)
        if A.ros_worker:
            emit("ready", waiting=False); emit("summary", fault=False, verified_deliveries=0, simulated_deliveries=1,
                                               report=str(out / "plan.json"))
        if cam is not None:
            cam.stop()
        return 0
    if A.ros_worker:
        return ros_live(A, P, S, F, calR, calL, skill, cam, out)
    import tkinter as tk
    root = tk.Tk(); root.title(f"RICE POUR ({A.until}) - SPACE start/resume, Q pause, close = end")
    lab = tk.Label(root, font=("Sans", 15), width=70, height=4, wraplength=900); lab.pack()
    st = {"go": bool(A.go), "pause": False, "end": False}
    root.protocol("WM_DELETE_WINDOW", lambda: st.update(end=True))

    def key(e):
        if e.char == " ":
            st.update(go=True, pause=False)
        elif e.char.lower() == "q":
            st["pause"] = True
    root.bind("<Key>", key)

    def pump():
        try: root.update()
        except tk.TclError: st["end"] = True
        if st["end"]:
            st["pause"] = True        # window closed mid-run: hold where we are
        return False

    def say(t):
        print(f"  {t}", flush=True)
        try: lab.configure(text=t + ("   [PAUSED - SPACE resumes]" if st["pause"] else "")); root.update()
        except tk.TclError: pass
    say(f"SPACE = start the rice pour ({A.until}): right tips the cylinder to {S['tilt_end_deg']:.0f} deg"
        f".  Q = pause.  Plan picture: {out.name}/plan.jpg")
    while not st["go"] and not st["end"]:
        pump(); time.sleep(0.05)
    if st["end"]:
        return 0
    arms, log = run_round(A, P, F, calR, calL, skill, cam, dict(say=say, pump=pump), st, out)
    say(f"{log['result']}  ({log['total_s']} s).  Close the window to end.")
    while not st["end"] and not A.go:
        try: root.update()
        except tk.TclError: break
        time.sleep(0.05)
    for a in arms.values():
        try: a.f.disconnect()
        except Exception: pass
    try: cam.stop()
    except Exception: pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
