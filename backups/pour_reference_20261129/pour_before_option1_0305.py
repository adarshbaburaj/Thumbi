#!/usr/bin/env python3
"""GAME 2 Round 1 - POURING, rebuilt from scratch (29 Nov 2026, user: "as simple as possible").

  right arm : low SIDE grasp on the rice cylinder (Game 1 plan_pick, round shapes from the side), lift it upright,
              bring it beside the lifted bowl, pour by WRIST ROLL (the cylinder turns across the jaw axis, so the line
              contacts hold it), back upright, put it back where it stood.
  left arm  : pinches the bowl RIM (fixed finger outside), raises it 25 mm and carries it to
              the meeting spot and holds it level during the whole pour (rulebook 5.8.1.104-105), puts it back down.
  eyes      : ONE top photo; SAM 3 masks; each mask is fitted with an upright-cylinder model through the 3D camera
              model (P_mm_to_px), the better fit decides cylinder vs bowl -> real base positions (not the tops).
              With the bowl at the meeting spot a second top photo checks it and nudges the left arm (<= 35 mm).
  planner   : searches the cylinder's grip point at the meeting spot so that from FLOW_DEG (rice starts to run) to the
              end tilt the LOWEST LIP POINT stays over the bowl interior, no part of the cylinder or the right jaws goes
              below the rim over the bowl, the cylinder keeps away from the left arm, and the left arm reaches the rim
              with the tool straight down. Bowl as high as possible around BOWL_LIFT_MM (user: lift it, looks cool).

  python pour.py --dry [--img top.jpg]     plan only, no motion -> logs/pour/<time>/plan.jpg + plan.json
  python pour.py --until bowl              LIVE: left lifts the bowl to the meeting spot, top check, puts it back
  python pour.py --until meet              LIVE: + right brings the cylinder (no tilt), everything back
  python pour.py                           dry planning by default
  python pour.py --prepare-live --objects pour_objects.json  supervised LIVE preparation only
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
CYL_OPEN = 60.0                    # % jaw before the close (a 50 mm cylinder is held at ~31 %)
JAW_REACH = 40.0                   # right fingers reach this far from the grip centre (rim check)
# left arm: rim pinch
RIM_DEPTH = 18.0                   # fingertips this far below the rim
RIM_GAP = 2.0                      # fixed finger this far inside the inner wall before the close
RIM_OPEN = 25.0
RIM_FORCE = 30.0                   # % torque cap for the pinch (the max any script uses)
LEFT_TILTS = (20.0, 30.0, 10.0)    # left tool tilt outward from straight down (constant for the whole job)
LEFT_BODY_R = 32.0                 # left gripper / forearm half width (obstacle for the cylinder)
# meeting spot + pour
BOWL_LIFT_MM = 25.0                # user: raise the bowl only a few centimetres
BOWL_LIFT_MIN = 20.0
FLOW_DEG = 35.0                    # ~2/3 full rice starts to run about here -> from here on the lip is over the bowl
POUR_END = (130.0, 140.0, 120.0)
LIP_IN_MM = BOWL_R - BOWL_WALL - 10.0   # lowest lip point within this of the bowl centre (rice lands inside)
CLEAR = 10.0                       # cylinder / jaws above the rim
HOVER = 40.0                       # cylinder comes in this much higher, then straight down to the meeting pose
# speeds (deg/s of the fastest joint)
V_TRAVEL, V_LOADED, V_LINE = 40.0, 22.0, 15.0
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
    jaws = np.array([c + JAW_REACH * R[:, 0], c - JAW_REACH * R[:, 0], p])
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
def side_grasps(cyl_R, skill, calR):
    """Right side grasps on the cylinder: Game 1 plan_pick (first tilt that plans) AND the same grasp with the wrist
    turned 180 deg (jaws swapped; fine for a round object) - the two pour (tilt) directions the wrist roll allows."""
    out, why = [], ""
    for tilt in CYL_TILTS:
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


def eval_spot(G, qm, cyl, sgn, th_end, F, skill, tzR, nope, step=10.0):
    """One candidate: cylinder grip centre at G (right frame, joints qm), tilt sgn*th_end. -> dict or None."""
    rlo, rhi = np.rad2deg(kin.LIMITS["wrist_roll"]) + [4, -4]
    if not rlo <= qm[4] + sgn * th_end <= rhi:
        return nope("wrist roll limit")
    ths = np.unique(np.r_[np.arange(0.0, th_end + 0.1, step), FLOW_DEG, th_end])
    geo = [cyl_geom(qm + [0, 0, 0, 0, sgn * th], cyl) for th in ths]
    flow = [gg["lip_low"] for th, gg in zip(ths, geo) if th >= FLOW_DEG]
    fx = np.array(flow)[:, :2]
    B = (fx.min(0) + fx.max(0)) / 2                              # bowl centre under the lip track
    # Check the entire bowl footprint on the physical table plane. A valid IK
    # solution may otherwise put the bowl beyond the tape, beside the rear rail.
    angles = np.linspace(0., 2 * np.pi, 24, endpoint=False)
    footprint = np.c_[B + (BOWL_R + CLEAR) * np.c_[np.cos(angles), np.sin(angles)],
                      np.full(len(angles), tzR)]
    pixels = perceive.project(F['projection_R'], footprint)
    if any(not perceive.in_work_area(u, v) for u, v in pixels):
        return nope('bowl footprint outside permitted workspace')
    if np.linalg.norm(fx - B, axis=1).max() > LIP_IN_MM:
        return nope("lip track wider than the bowl")
    allp = np.vstack([gg["pts"] for gg in geo])
    near = np.linalg.norm(allp[:, :2] - B, axis=1) < BOWL_R + 12
    if not near.any():
        return nope("cylinder never over the bowl")
    rim = tzR + BOWL_H + BOWL_LIFT_MM
    hb = BOWL_LIFT_MM
    if float(allp[near, 2].min()) < rim + CLEAR:
        return nope("cylinder below required bowl clearance")
    if float(allp[:, 2].min()) < tzR + CLEAR:
        return nope("cylinder too close to table")
    # left arm (geometric, before any IK): pinch at the rim point nearest the left base, tool tilted outward
    B_L = r2l(F, np.r_[B, rim])
    u = unit(B_L[:2])
    tipL_ = np.r_[B_L[:2] - (BOWL_R + RIM_GAP) * u, rim - RIM_DEPTH - F["tzR"] + F["tzL"]]
    to_R = lambda v: np.r_[F["R"].T @ v[:2], v[2]]
    caps = left_capsules(l2r(F, tipL_), to_R(left_axis(tipL_, LEFT_TILTS[0])), l2r(F, [0, 0, F["tzL"] + 120.0]))
    for a_, b_, r_ in caps:
        if seg_dist3(allp, a_, b_).min() < r_ + CYL_R * 0 + 8.0:
            return nope("cylinder hits the left arm")
    for alpha in LEFT_TILTS:
        qL, tipL, okL, eL = rim_q(B_L[:2], B_L[2], skill, alpha)
        if okL:
            break
    if not okL:
        return nope("left can't pinch the rim there")
    fall = float(flow[-1][2] - rim)
    score = abs(hb - BOWL_LIFT_MM) * 0.5 + fall * 0.3 + (np.hypot(*G[:2]) - 220) * 0.1 + (np.hypot(*tipL[:2]) - 200) * 0.1
    return dict(score=score, alpha=alpha, G=np.asarray(G, float), q_meet=qm, sgn=sgn, th_end=th_end, B=B, rim=rim, hb=hb,
                qL_meet=qL, tipL_meet=tipL, fall_end=fall, fall_flow=float(flow[0][2] - rim))


MEET_CACHE = HERE / "pour_meet.json"


def _meet_key(g):
    import hashlib
    h = hashlib.sha1()
    for f in ("calib.json", "calib_left.json", "rest_poses.json"):
        h.update((HERE / f).read_bytes())
    h.update(json.dumps([CYL_H, CYL_R, BOWL_R, BOWL_H, CYL_GRIP_H, RIM_DEPTH, FLOW_DEG, CLEAR, LIP_IN_MM, BOWL_LIFT_MM,
                         LEFT_TILTS, "small-lift-workspace-v2", g["tilt_deg"], g["flip"]]).encode())
    return h.hexdigest()[:16]


def plan(obj, calR, calL, skill, F):
    t0 = time.time()
    cyl_R = np.asarray(obj["cyl_R"], float); bowl_L = np.asarray(obj["bowl_L"], float)
    tzR = execute.table_z(calR, cyl_R); tzL = execute.table_z(calL, bowl_L)
    grasps, why = side_grasps(cyl_R, skill, calR)
    if not grasps:
        return None, f"right arm: no side grasp on the cylinder at r {np.hypot(*cyl_R):.0f} ({why})"
    LB = l2r(F, [0, 0, F["tzL"]])[:2]                   # left base in the right frame
    az_lb = np.arctan2(LB[1], LB[0])
    cache = json.loads(MEET_CACHE.read_text()) if MEET_CACHE.exists() else {}
    why_n = {}
    nope = lambda k: why_n.__setitem__(k, why_n.get(k, 0) + 1)
    best, n_ik = None, 0
    for g in grasps:
        cyl, axis0, az0 = in_hand(g, cyl_R, calR)
        key = _meet_key(g)
        if key in cache:                                 # the meeting spot is found once (it does not depend on where
            c = cache[key]                               # the objects start), then only re-checked with this grasp
            G = np.array(c["G"], float); qs = g["q_grasp"].copy(); qs[0] -= np.degrees(np.arctan2(G[1], G[0]) - az0)
            qm = hold_ok(G, qs, cyl, axis0, az0)
            M = None if qm is None else eval_spot(G, qm, cyl, c["sgn"], c["th_end"], F, skill, tzR, nope)
            if M is not None:
                best = dict(M, g=g, cyl=cyl, axis0=axis0, az0=az0, cached=True); break
        for daz in np.radians(np.arange(-60, 61, 15)):
            az = az_lb + daz
            for r in (230.0, 270.0, 310.0):
                for hz in (130.0, 160.0, 190.0, 220.0):
                    G = np.r_[r * np.cos(az), r * np.sin(az), tzR + hz]
                    qs = g["q_grasp"].copy(); qs[0] -= np.degrees(az - az0)
                    n_ik += 1
                    qm = hold_ok(G, qs, cyl, axis0, az0)
                    if qm is None:
                        nope("right can't hold it there upright"); continue
                    for sgn in (1.0, -1.0):
                        for th_end in POUR_END:
                            M = eval_spot(G, qm, cyl, sgn, th_end, F, skill, tzR, nope)
                            if M is not None and (best is None or M["score"] < best["score"]):
                                best = dict(M, g=g, cyl=cyl, axis0=axis0, az0=az0, cached=False, key=key)
        if best is not None:
            cache[best["key"]] = dict(G=best["G"].tolist(), sgn=best["sgn"], th_end=best["th_end"],
                                      t=time.strftime("%Y-%m-%d %H:%M:%S"))
            MEET_CACHE.write_text(json.dumps(cache, indent=1))
            break
    if best is None:
        return None, f"no meeting spot: the cylinder can't pour over a bowl the left arm can hold ({n_ik} tried; {why_n})"
    M = best
    # Recheck the winning tilt at two-degree intervals, including the endpoint.
    Mfine = eval_spot(M["G"], M["q_meet"], M["cyl"], M["sgn"], M["th_end"], F, skill, tzR, nope, step=2.0)
    if Mfine is None:
        return None, "winning candidate failed fine swept-geometry check"
    M.update(Mfine)
    g, cyl, axis0, az0 = M["g"], M["cyl"], M["axis0"], M["az0"]
    ths = np.arange(0.0, M["th_end"] + 0.1, 5.0)               # the winner again, finer
    M["lip_track"] = [cyl_geom(M["q_meet"] + [0, 0, 0, 0, M["sgn"] * th], cyl)["lip_low"].tolist() for th in ths]
    # 3) right carry path: lift end -> up -> across -> down to the meeting pose
    G_lift = cyl_geom(g["lift"][-1], cyl)["c"]
    Zc = max(G_lift[2], M["G"][2] + HOVER)
    carry, e_c, tl_c = hold_path([G_lift, np.r_[G_lift[:2], Zc], np.r_[M["G"][:2], Zc], M["G"]],
                                 g["lift"][-1], cyl, axis0, az0)
    if e_c > 4.0 or tl_c > 8.0:
        return None, f"right arm: no smooth upright carry to the meeting spot (err {e_c:.1f} mm, tilt {tl_c:.0f} deg)"
    # 4) left: start pinch, lift, carry to the meeting pose
    alpha = M["alpha"]
    qL0, tipL0, okL0, eL0 = rim_q(bowl_L, tzL + BOWL_H, skill, alpha)
    if not okL0:
        return None, f"left arm: can't pinch the bowl rim where it stands (r {np.hypot(*bowl_L):.0f}, IK {eL0:.1f})"
    tL = M["tipL_meet"]
    first_lift = min(30.0, BOWL_LIFT_MM)
    Zl = max(tipL0[2] + first_lift, tL[2])
    hoverL0 = tipL0 + [0, 0, 130.0]                     # high above the rim, then straight down
    descL, e_d = left_line(qL0, tipL0, hoverL0, alpha)
    descL = descL[::-1]
    liftL, e_l = left_path(qL0, [tipL0, tipL0 + [0, 0, first_lift], np.r_[tipL0[:2], Zl], np.r_[tL[:2], Zl], tL], alpha)
    if max(e_d, e_l) > 4.0:
        return None, f"left arm: no smooth bowl lift / carry (err {max(e_d, e_l):.1f} mm)"
    # bowl path vs the standing cylinder (left frame)
    cyl_L = r2l(F, np.r_[cyl_R, tzR])[:2]
    for q in liftL:
        tp = kin.fk_xyz(q); Bc = tp[:2] + (BOWL_R + RIM_GAP) * unit(tp[:2])     # fixed finger outside the wall
        if tp[2] + RIM_DEPTH - BOWL_H < tzL + CYL_H + 15 and np.linalg.norm(Bc - cyl_L) < BOWL_R + CYL_R + 15:
            return None, "left arm: the bowl would pass over the standing cylinder"
    # 5) the pour itself
    qm, sgn = M["q_meet"], M["sgn"]
    tilt = lambda th: qm + [0, 0, 0, 0, sgn * th]
    pour = dict(fast=[tilt(t) for t in np.arange(5, FLOW_DEG - 5 + 0.1, 5)],
                slow=[tilt(t) for t in np.arange(FLOW_DEG, M["th_end"] + 0.1, 5)],
                back=[tilt(t) for t in np.arange(M["th_end"] - 5, -0.1, -5)])
    P = dict(alpha=alpha, grasp=g, cyl=cyl, axis0=axis0, az0=az0, meet=M, carry=carry, qL0=qL0, tipL0=tipL0, hoverL0=hoverL0,
             descL=descL, liftL=liftL, pour=pour, cyl_R=cyl_R, bowl_L=bowl_L, tzR=tzR, tzL=tzL, plan_s=time.time() - t0)
    for name, path in dict(descend=g['descend'], lift=g['lift'], carry=carry,
                           bowl_descend=descL, bowl_carry=liftL, **pour).items():
        if any(not in_limits(q, margin=0.) for q in path):
            return None, f"{name}: nonfinite or out-of-limit trajectory"
    return P, "ok"


def seg_dist(pts, a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ab = b - a; t = np.clip(((pts - a) @ ab) / max(1e-9, ab @ ab), 0, 1)
    return np.linalg.norm(pts - (a + t[:, None] * ab), axis=1)


def summary(P, F):
    M = P["meet"]
    return {"plan_s": round(P["plan_s"], 1), "frame_rms_mm": round(F["rms"], 1),
            "cylinder_R": np.round(P["cyl_R"], 1).tolist(), "bowl_L": np.round(P["bowl_L"], 1).tolist(),
            "grasp_tilt_deg": P["grasp"]["tilt_deg"], "left_tilt_deg": P["alpha"], "meet_grip_R": np.round(M["G"], 1).tolist(),
            "meet_r_right": round(float(np.hypot(*M["G"][:2])), 0), "meet_r_left": round(float(np.hypot(*M["tipL_meet"][:2])), 0),
            "bowl_centre_R": np.round(M["B"], 1).tolist(), "bowl_bottom_above_table": round(M["hb"], 0),
            "pour_dir": "+roll" if M["sgn"] > 0 else "-roll", "pour_end_deg": M["th_end"],
            "rice_fall_mm_first_last": [round(M["fall_flow"], 0), round(M["fall_end"], 0)]}


# ------------------------------------------------------------------------------------------------ picture
def draw(img, P, F, calR, calL, obj):
    v = img.copy()
    PR, PL = calR["P_mm_to_px"], calL["P_mm_to_px"]
    pj = lambda Pm, pts: np.round(perceive.project(Pm, np.atleast_2d(pts))).astype(int)

    def circ(Pm, c, r, z, col, th=1):
        a = np.linspace(0, 2 * np.pi, 40)
        pts = np.c_[c[0] + r * np.cos(a), c[1] + r * np.sin(a), np.full(40, z)]
        cv2.polylines(v, [pj(Pm, pts).reshape(-1, 1, 2)], True, col, th)
    if obj is not None:
        for k, col in (("cyl_mask", (0, 200, 255)), ("bowl_mask", (0, 255, 0))):
            cs, _ = cv2.findContours(obj[k].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(v, cs, -1, col, 1)
    circ(PR, P["cyl_R"], CYL_R, P["tzR"], (0, 200, 255), 2); circ(PR, P["cyl_R"], CYL_R, P["tzR"] + CYL_H, (0, 200, 255), 1)
    circ(PL, P["bowl_L"], BOWL_R, P["tzL"] + BOWL_H, (0, 255, 0), 2)
    if P is not None:
        M = P["meet"]
        circ(PR, M["B"], BOWL_R, M["rim"], (0, 140, 0), 2)                     # lifted bowl rim at the meeting spot
        circ(PR, M["B"], BOWL_R - BOWL_WALL, M["rim"] - BOWL_H, (0, 90, 0), 1)
        for th, col in ((0.0, (255, 160, 0)), (M["th_end"], (255, 0, 255))):
            gg = cyl_geom(M["q_meet"] + [0, 0, 0, 0, M["sgn"] * th], P["cyl"])
            a, b = pj(PR, [gg["bottom"], gg["mouth"]])
            cv2.line(v, tuple(a), tuple(b), col, 3)
        lt = pj(PR, M["lip_track"])
        for i, p in enumerate(lt):
            cv2.circle(v, tuple(p), 2, (0, 0, 255) if i * 5 >= FLOW_DEG else (180, 180, 180), -1)
        k = pj(PL, P["meet"]["tipL_meet"] + [0, 0, RIM_DEPTH])[0]
        cv2.drawMarker(v, tuple(k), (0, 255, 0), cv2.MARKER_TILTED_CROSS, 14, 2)
        for q in P["carry"][::3]:
            cv2.circle(v, tuple(pj(PR, cyl_geom(q, P["cyl"])["c"])[0]), 1, (255, 160, 0), -1)
        for q in P["liftL"][::3]:
            cv2.circle(v, tuple(pj(PL, kin.fk_xyz(q))[0]), 1, (0, 255, 0), -1)
        s = summary(P, F)
        lines = [f"bowl lifted {s['bowl_bottom_above_table']:.0f} mm, pour {s['pour_dir']} to {s['pour_end_deg']:.0f} deg, "
                 f"rice falls {s['rice_fall_mm_first_last'][0]:.0f}->{s['rice_fall_mm_first_last'][1]:.0f} mm",
                 f"meet r right {s['meet_r_right']:.0f} / left {s['meet_r_left']:.0f} mm, grasp tilt {s['grasp_tilt_deg']:.0f}, "
                 f"frames {s['frame_rms_mm']:.1f} mm, plan {s['plan_s']:.1f} s"]
        for i, t in enumerate(lines):
            cv2.putText(v, t, (6, 18 + 16 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3)
            cv2.putText(v, t, (6, 18 + 16 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
    return v


# ------------------------------------------------------------------------------------------------ live
class Stop(RuntimeError):
    pass


def run_live(P, F, calR, calL, skill, cam, ui, st, out, until):
    import tkinter as tk  # noqa: F401  (window owned by main)
    from pour_checks import wrist_check, make_mover
    rests = json.loads((HERE / "rest_poses.json").read_text())
    say = ui["say"]
    arms, log = {}, {"events": []}

    def ev(t, **k):
        log["events"].append(dict(t=round(time.time() - T0, 2), what=t, **k)); say(t)
    T0 = time.time()
    hold = lambda: ui["pump"]() or st["pause"]
    restL, restR = np.array(rests["left"], float), np.array(rests["right"], float)
    holding_any = {"bowl": False, "cyl": False}
    try:
        checked = make_mover(execute.Mover, out / "joints.jsonl")
        for a in ("left", "right"):
            f = two_arm.connect(a)
            f.config.disable_torque_on_disconnect = False
            # Register before configuration, so partial setup failures are retained.
            arms[a] = checked(f, hold, name=a)
            execute.smooth_servos(f, cap=False)
            for joint, maximum in execute.TORQUE_CAP.items():
                current = f.bus.read('Torque_Limit', joint, normalize=False)
                f.bus.write('Torque_Limit', joint, min(current, maximum))
        mL, mR = arms["left"], arms["right"]
        # stand up
        for a, mv, rq, cal in (("left", mL, restL, calL), ("right", mR, restR, calR)):
            qs = execute.stand_q(rq, cal)
            if qs is not None:
                ev(f"{a}: stand up"); mv.move(qs, settle_s=0.2)
        # ---- LEFT: pinch the rim, lift, carry to the meeting spot
        ev("left: above the bowl rim"); mL.move(P["descL"][0], grip=RIM_OPEN, settle_s=0.3)
        mL.follow(P["descL"][1:], peak_deg_s=V_LINE)
        mL.require_arrival()
        wrist_check(cam, "left", "bowl rim", "before_close", out, ev)
        r = mL.grasp_ff(0.0, force_pct=RIM_FORCE)
        ev("left: rim pinch", held=r["held"], pos=r["pos"], load=r["load"])
        if not r["held"]:
            raise Stop("left: the rim pinch closed on air")
        holding_any["bowl"] = True
        n30 = int(np.ceil(min(30.0, BOWL_LIFT_MM) / 8.0))
        mL.follow(P["liftL"][:n30], peak_deg_s=V_LINE)
        held, pos, load, _ = mL.holding()
        ev("left: bowl lifted 30 mm", held=held, pos=pos, load=load)
        if not held:
            raise Stop("left: lost the bowl after the lift")
        mL.require_arrival()
        wrist_check(cam, "left", "bowl rim", "after_lift", out, ev)
        mL.follow(P["liftL"][n30:], peak_deg_s=V_LOADED)
        # ---- top camera: is the bowl where the plan wants it? nudge the left arm
        M = P["meet"]
        img = cam.fresh("top", settle_frames=3); cv2.imwrite(str(out / "meet_bowl_top.jpg"), img)
        corr = bowl_check(img, M, calR)
        ev("top check: bowl at the meeting spot", **corr)
        if corr.get("err_mm") is None:
            raise Stop("bowl alignment could not be measured; refusing cylinder approach")
        if corr.get("err_mm") is not None:
            if corr["err_mm"] > 10:
                raise Stop(f"bowl {corr['err_mm']:.0f} mm from the planned spot (> 10)")
            if corr["err_mm"] > 5:
                dL = np.r_[F["R"] @ (-np.asarray(corr["dxy"])), 0.0]
                tip = kin.fk_xyz(mL.q)
                p_, e_ = left_line(mL.q, tip, tip + dL, P["alpha"], 4.0)
                if e_ <= 3:
                    mL.follow(p_[1:], peak_deg_s=8); ev("left: bowl nudged", by_mm=np.round(-np.asarray(corr["dxy"]), 1).tolist())
                else:
                    raise Stop("bowl correction unreachable")
                corr = bowl_check(cam.fresh("top", settle_frames=3), M, calR)
                ev("bowl correction verification", **corr)
                if corr.get("err_mm") is None or corr["err_mm"] > 5:
                    raise Stop("bowl correction not verified")
        if until == "bowl":
            time.sleep(2.0)
        else:
            # ---- RIGHT: side grasp, lift, carry upright, down beside the bowl
            g = P["grasp"]
            hp = execute.approach_high(mR.q, g)
            ev("right: to the cylinder")
            if hp is not None:
                if hp["lift"] is not None:
                    mR.follow(hp["lift"][1:], peak_deg_s=25)
                mR.move(hp["q_hi"], grip=CYL_OPEN); mR.follow(hp["down"][1:], grip=CYL_OPEN, peak_deg_s=25)
            else:
                mR.move(g["q_pre"], grip=CYL_OPEN)
            mR.follow(g["descend"][1:], grip=CYL_OPEN, peak_deg_s=V_LINE)
            q_actual = mR.require_arrival()
            wrist_check(cam, "right", "cylinder body", "before_close", out, ev)
            r = mR.grasp_ff(0.0)
            ev("right: cylinder grasp", held=r["held"], pos=r["pos"], load=r["load"])
            if not r["held"]:
                raise Stop("right: closed on air at the cylinder")
            # Historical 50 mm cup success held near 31%; edge pinch was 6.1%.
            if r['pos'] < 15.:
                raise Stop("right: jaw gap suggests an edge pinch, not a body grasp")
            holding_any["cyl"] = True
            q_actual = mR.require_arrival()
            measured_g = dict(g, q_grasp=q_actual)
            measured_cyl, _, _ = in_hand(measured_g, P["cyl_R"], calR)
            # This is an estimate from measured FK plus the detected upright pose,
            # not a direct observation of contact or a claim of slip-free attachment.
            ev("measured attachment estimate", joints=q_actual.tolist(),
               tool_cylinder={k: v.tolist() for k, v in measured_cyl.items()})
            nominal_mouth = cyl_geom(q_actual, P["cyl"])["mouth"]
            measured_mouth = cyl_geom(q_actual, measured_cyl)["mouth"]
            if np.linalg.norm(nominal_mouth - measured_mouth) > 5:
                raise Stop("measured grasp differs from planned cylinder attachment (> 5 mm at mouth)")
            mR.follow(g["lift"][1:], peak_deg_s=V_LINE)
            held, pos, load, _ = mR.holding()
            ev("right: cylinder lifted", held=held, pos=pos, load=load)
            if not held:
                raise Stop("right: lost the cylinder after the lift")
            mR.require_arrival()
            wrist_check(cam, "right", "cylinder body", "after_lift", out, ev)
            mR.follow(P["carry"][1:], peak_deg_s=V_LOADED)
            q_actual = mR.require_arrival()
            actual_geo = cyl_geom(q_actual, measured_cyl)
            if np.linalg.norm(actual_geo["mouth"] - cyl_geom(M["q_meet"], P["cyl"])["mouth"]) > 5:
                raise Stop("measured cylinder mouth is outside the planned pour region")
            corr = bowl_check(cam.fresh("top", settle_frames=3), M, calR)
            ev("bowl alignment before tilt", **corr)
            if corr.get("err_mm") is None or corr["err_mm"] > 5:
                raise Stop("bowl alignment invalid before tilt")
            for n in ("top", "right_wrist", "left_wrist"):
                try: cv2.imwrite(str(out / f"meet_{n}.jpg"), cam.fresh(n, settle_frames=2))
                except Exception: pass
            ev("both arms at the meeting spot")
            if until == "meet":
                time.sleep(2.0)
            else:
                # ---- POUR
                ev("POUR: tilting"); mR.follow(P["pour"]["fast"], peak_abs=V_TILT_FAST)
                mR.follow(P["pour"]["slow"], peak_abs=V_TILT_SLOW)
                mR.require_arrival()
                wrist_check(cam, "right", "cylinder body", "retention_at_tilt", out, ev)
                end_hold = time.monotonic() + POUR_HOLD_S
                while time.monotonic() < end_hold:
                    if hold():
                        time.sleep(0.05); continue
                    for mv in (mL, mR):
                        mv.read()
                        held_, _, _, _ = mv.holding()
                        if not held_:
                            raise Stop("object retention lost during pour hold")
                    time.sleep(0.1)
                ev("POUR: back upright"); mR.follow(P["pour"]["back"], peak_abs=V_UPRIGHT)
                mR.require_arrival()
                try: cv2.imwrite(str(out / "after_pour_top.jpg"), cam.fresh("top", settle_frames=2))
                except Exception: pass
            # ---- RIGHT back: reverse carry (up and away), down to where it stood, open, back out
            ev("right: cylinder back"); mR.follow(P["carry"][::-1][1:], peak_deg_s=V_LOADED)
            T_ = kin.fk(mR.q); tg = kin.fk(g["q_grasp"])[:3, 3] + [0, 0, 3.0]
            p_, e_ = execute.line(T_[:3, 3], tg, mR.q, T_[:3, 2], step_mm=6)
            if e_ > 4:
                raise Stop("right: no straight line down to put the cylinder back")
            mR.follow(p_[1:], peak_deg_s=V_LINE)
            q_actual = mR.require_arrival()
            if cyl_geom(q_actual, measured_cyl)['a'][2] < np.cos(np.radians(6.)):
                raise Stop("cylinder not upright at placement; retaining grip")
            mR.gripper(CYL_OPEN, wait=0.4); holding_any["cyl"] = False
            T_ = kin.fk(mR.q)
            p_, e_ = execute.line(T_[:3, 3], T_[:3, 3] - 60.0 * T_[:3, 2], mR.q, T_[:3, 2], step_mm=6)
            if e_ <= 4:
                mR.follow(p_[1:], peak_deg_s=V_LINE)
            ev("right: home"); execute.go_home_safe(mR, restR, calR)
        # ---- LEFT back: reverse carry, set the bowl down where it stood, open, up, home
        ev("left: bowl back"); mL.follow(P["liftL"][::-1][1:-1], peak_deg_s=V_LOADED)
        tip = kin.fk_xyz(mL.q); p_, e_ = left_line(mL.q, tip, P["tipL0"] + [0, 0, 2.0], P["alpha"], 4.0)
        mL.follow(p_[1:], peak_deg_s=8)
        mL.gripper(RIM_OPEN, wait=0.4); holding_any["bowl"] = False
        tip = kin.fk_xyz(mL.q); p_, e_ = left_line(mL.q, tip, tip + [0, 0, 70.0], P["alpha"], 8.0)
        mL.follow(p_[1:], peak_deg_s=V_LINE)
        ev("left: home"); execute.go_home_safe(mL, restL, calL)
        log["result"] = "done"
        for a in arms.values():
            a.f.config.disable_torque_on_disconnect = True      # both at rest, nothing held
    except Exception as ex:
        log["result"] = f"STOPPED: {ex!r}"
        for a in arms.values():
            try: a.freeze()
            except Exception: pass
        say(f"STOPPED: {ex}  - arms FROZEN and powered" + (" (holding " + ", ".join(k for k, v in holding_any.items() if v) + ")"
                                                          if any(holding_any.values()) else "") + ". Close the window to end.")
        print(f"STOPPED: {ex!r}", flush=True)
    finally:
        log["total_s"] = round(time.time() - T0, 1)
        json.dump(log, open(out / "run.json", "w"), indent=1, default=str)
    return arms, log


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


# ------------------------------------------------------------------------------------------------ main
def main():
    global CYL_H, CYL_R, BOWL_R, BOWL_H, BOWL_WALL, LIP_IN_MM, CYL_GRIP_H
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true", help="plan only, no motion")
    ap.add_argument("--prepare-live", action="store_true", help="explicitly enable a supervised preparation test")
    ap.add_argument("--objects", help="JSON with measured physical object dimensions and weights")
    ap.add_argument("--img", help="dry: plan on this top photo instead of the camera")
    ap.add_argument("--until", choices=("bowl", "meet", "pour"), default="pour")
    A = ap.parse_args()
    if A.prepare_live and (A.dry or A.img):
        ap.error("live preparation cannot use --dry or a saved image")
    A.dry = not A.prepare_live
    if A.objects:
        from pour_checks import measurements
        try:
            dims = measurements(A.objects, live=A.prepare_live)
        except ValueError as error:
            ap.error(str(error))
        CYL_H, CYL_R = dims['cylinder_height_mm'], dims['cylinder_outer_diameter_mm'] / 2
        BOWL_R, BOWL_H = dims['bowl_diameter_mm'] / 2, dims['bowl_height_mm']
        BOWL_WALL = dims['bowl_lip_mm']
        CYL_GRIP_H = min(60., CYL_H * .4)
        LIP_IN_MM = BOWL_R - BOWL_WALL - 10.
    elif A.prepare_live:
        ap.error("live preparation requires --objects with validated actual measurements")
    else:
        print("DRY ONLY: using user dimensions; unmeasured lip/jaw geometry remains provisional", flush=True)
    out = OUT_ROOT / time.strftime("%Y%m%d_%H%M%S"); out.mkdir(parents=True, exist_ok=True)
    calR, calL = two_arm.calib("right"), two_arm.calib("left")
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
        cv2.imwrite(str(out / "plan.jpg"), img); return 2
    print(f"  cylinder base R {np.round(obj['cyl_R'], 1)} (IoU {obj['cyl_iou']:.2f}), bowl L {np.round(obj['bowl_L'], 1)} "
          f"(IoU {obj['bowl_iou']:.2f})", flush=True)
    P, why = plan(obj, calR, calL, skill, F)
    if P is None:
        print(f"PLAN FAILED: {why}", flush=True)
        cv2.imwrite(str(out / "plan.jpg"), img); return 3
    S = summary(P, F)
    print("PLAN:", json.dumps(S), flush=True)
    json.dump(S, open(out / "plan.json", "w"), indent=1)
    cv2.imwrite(str(out / "plan.jpg"), draw(img, P, F, calR, calL, obj))
    print(f"picture: {out / 'plan.jpg'}", flush=True)
    if A.dry:
        print("DRY: no motion", flush=True); return 0
    import tkinter as tk
    root = tk.Tk(); root.title(f"POUR ({A.until}) - SPACE start/resume, Q pause, close = end")
    lab = tk.Label(root, font=("Sans", 15), width=70, height=4, wraplength=900); lab.pack()
    st = {"go": False, "pause": False, "end": False}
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
    say(f"SPACE = start ({A.until}): bowl lifted {S['bowl_bottom_above_table']:.0f} mm, pour {S['pour_dir']} to "
        f"{S['pour_end_deg']:.0f} deg.  Q = pause.  Plan picture: {out.name}/plan.jpg")
    while not st["go"] and not st["end"]:
        pump(); time.sleep(0.05)
    if st["end"]:
        return 0
    arms, log = run_live(P, F, calR, calL, skill, cam, dict(say=say, pump=pump), st, out, A.until)
    say(f"{log['result']}  ({log['total_s']} s).  Close the window to end.")
    while not st["end"]:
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
