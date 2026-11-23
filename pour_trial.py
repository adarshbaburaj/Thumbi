"""Game 2 Round 1 (Pouring) trial (2026-11-23, rulebook v0.8 5.8.1.90-111).

Competition: source cup 60 mm dia x 150 mm tall, upright, 125 g rice; target bowl 140 mm dia x 80 mm; one arm controls
the cup, the other must hold/stabilise the bowl; 2 min per run; 60 pts >= 120 g in the bowl, 20 pts spill <= 10 g.
The setup on the day will differ from the bench (user: "during the competition it will be different, be prepared"), so
NOTHING here is tied to today's objects:
  - bowl and container are found by NAME with SAM 3 ("bowl"; "cup"/"cylinder"/"container"/"toy block"), not by colour;
    objects inside the Game 1 bins are ignored; the bowl is the biggest "bowl" mask that is not a bin
  - container pose from the top view: round outline = UPRIGHT (competition), elongated = LYING (today's bench test)
  - the arm nearer the container pours; bowl rim height is a parameter (--bowl-h, rulebook 80 mm)
  - pour point = POUR_IN_MM inside the rim on the container's side of the bowl, held high enough to clear the rim
Today (bench): the big green cylinder lies on its side -> top grasp with the tested Game 1 planner (execute.plan_pick),
lift, carry over the bowl, tip it (wrist flex) as a pour gesture, hold, bring it back level, put it back where it was.
UPRIGHT cup grasp (side grasp + pour by wrist roll) is NOT built yet: the program stops and says so.

  python pour_trial.py --dry                  # perception + plan + picture logs/pour/pour_plan.jpg, no motion
  python pour_trial.py --bowl-h 150           # live: SPACE starts, Q freezes, close window twice = end
"""
import atexit, json, sys, time, threading, argparse
from pathlib import Path
import numpy as np
import cv2
import kin, execute, perceive, cams, two_arm

HERE = Path(__file__).parent
OUT = HERE / "logs" / "pour"; OUT.mkdir(parents=True, exist_ok=True)
ap = argparse.ArgumentParser()
ap.add_argument("--dry", action="store_true")
ap.add_argument("--bowl-h", type=float, default=80.0, help="bowl rim height above the table, mm (rulebook 80)")
ap.add_argument("--arm", choices=("right", "left"), default=None, help="pouring arm (default: nearer the container)")
ap.add_argument("--tilt", type=float, default=75.0, help="pour tilt, deg")
ap.add_argument("--hold-s", type=float, default=2.0, help="seconds held tipped over the bowl")
ap.add_argument("--cup-h", type=float, default=150.0, help="upright container height, mm (rulebook 150)")
ap.add_argument("--cup-d", type=float, default=None, help="upright container diameter, mm (default: measured from the camera)")
ap.add_argument("--pose", choices=("auto", "upright", "lying"), default="auto", help="override the camera's upright/lying call")
ap.add_argument("--roll", type=float, default=100.0, help="upright pour: wrist roll, deg (tips the cup sideways)")
A = ap.parse_args()

BOWL_PROMPT = {"bowl": 0.30}
CUP_PROMPTS = {"cup": 0.30, "cylinder": 0.30, "container": 0.30, perceive.G1_PROMPT: 0.25}
BOWL_MIN_PX, CUP_AREA_PX = 8000, (1200, 15000)
UPRIGHT_ASPECT = 1.3            # top view of an upright cylinder is a circle; a lying one is ~2:1
POUR_IN_MM = 55.0               # pour point this far inside the rim, towards the bowl centre
CLEAR_MM = 45.0                 # the held object's lowest point stays this far above the rim
SIDE_TILT_DEG = 70.0            # upright cup: tool this far from vertical (execute low-side grasp)
GRIP_FRAC = 0.35                # grip the cup at this share of its height
JAW_MAX_MM = 55.0               # widest object the open jaws take (mission.JAW_MAX_MM)
JAW_OPEN_FOR_CUP = 40.0         # gripper % before closing on a cup (pick_place opens to open + 8)
POUR_MARGIN_MM = 25.0           # cup mouth at least this far inside the bowl rim when tipped
HANG_MM = {"lying": 35.0, "upright": 120.0}   # how far the object hangs below the fixed fingertip when held
OBJ_TOP_MM = {"lying": 45.0, "upright": 150.0}


def find_scene(img):
    import sam3_detect
    res = sam3_detect.segment_many(img, {**BOWL_PROMPT, **CUP_PROMPTS}) or {}
    _, bins = perceive.segment_g1(img)                    # Game 1 bins on the table: never the bowl, never pick from them
    binmask = np.zeros(img.shape[:2], bool)
    for b in bins.values():
        if b.get("src") != "sam":                         # colour-threshold "bins" can be the bowl itself (teal = "green")
            continue
        m = np.zeros(img.shape[:2], np.uint8); cv2.drawContours(m, [b["contour"].astype(np.int32)], -1, 1, -1)
        binmask |= cv2.dilate(m, np.ones((9, 9), np.uint8)) > 0
    bowls = [r for r in (res.get("bowl") or []) if r["mask"].sum() >= BOWL_MIN_PX and (r["mask"] & binmask).mean() < 0.3 * r["mask"].mean()]
    if not bowls:
        return None, None, "no bowl found"
    bowl = max(bowls, key=lambda r: r["mask"].sum())["mask"]
    table = perceive.table_mask(img)
    cands = []
    for p in CUP_PROMPTS:
        for r in res.get(p) or []:
            m = r["mask"]; a = int(m.sum())
            if not CUP_AREA_PX[0] <= a <= CUP_AREA_PX[1]:
                continue
            if (m & binmask).sum() > 0.3 * a or (m & bowl).sum() > 0.3 * a:
                continue
            if perceive.on_table(m, table) < perceive.G1_TABLE_MIN_FRAC:   # standing on white table, not in a bin/bowl
                continue
            cands.append((r["score"], p, m))
    if not cands:
        return bowl, None, "no container found outside the bowl and bins"
    sc, p, m = max(cands, key=lambda c: c[0])
    cs, _ = cv2.findContours(m.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = max(cs, key=cv2.contourArea)
    (cx, cy), (w, h), ang = cv2.minAreaRect(c)
    pose = "upright" if max(w, h) / max(1.0, min(w, h)) < UPRIGHT_ASPECT else "lying"
    return bowl, {"u": cx, "v": cy, "contour": c, "pose": pose, "prompt": p, "score": round(float(sc), 2),
                  "aspect": round(max(w, h) / max(1.0, min(w, h)), 2)}, "ok"


def bowl_geometry(bowl, cal, tz, rim_h):
    """Rim circle in this arm's mm (at rim height: the camera sees the rim, not the base)."""
    cs, _ = cv2.findContours(bowl.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = max(cs, key=cv2.contourArea).reshape(-1, 2)
    pts = np.array([perceive.to_mm_z(u, v, tz + rim_h, cal) for u, v in c[:: max(1, len(c) // 120)]])
    centre = pts.mean(0); rad = float(np.median(np.linalg.norm(pts - centre, axis=1)))
    return centre, rad, pts


cal_all = {}


def px_of(xy, z, c_, TZ):
    best_ = None
    for step in (16, 4, 1):
        us = range(0, 640, step) if best_ is None else range(best_[1] - 2 * step, best_[1] + 2 * step + 1, step)
        vs = range(0, 480, step) if best_ is None else range(best_[2] - 2 * step, best_[2] + 2 * step + 1, step)
        for u in us:
            for v in vs:
                dd = np.hypot(*(np.array(perceive.to_mm_z(u, v, TZ + z, c_)) - xy))
                if best_ is None or dd < best_[0]:
                    best_ = (dd, u, v)
    return best_[1], best_[2]


def plan_upright(img, vis, bowl, cup, cal, tz, skill):
    """COMPETITION CASE: upright cup. Low side grasp (tool ~70 deg from vertical, coming in from the arm's side, jaws
    level around the cup body at GRIP_FRAC of its height), carry keeping the SAME tool tilt (so the cup stays upright),
    pour by WRIST ROLL (rolls about the near-horizontal tool axis -> the cup tips sideways), then back."""
    H = A.cup_h
    r_of = {a: float(np.hypot(*perceive.to_mm_z(cup["u"], cup["v"], tz[a] + H, cal[a]))) for a in cal}
    arm = A.arm or min(r_of, key=r_of.get)
    c_, TZ = cal[arm], tz[arm]
    # the camera sees the TOP rim: its centre and size at height H
    (uc, vc), rad_px = cv2.minEnclosingCircle(cup["contour"])
    cxy = np.array(perceive.to_mm_z(uc, vc, TZ + H, c_))
    D = A.cup_d or float(np.linalg.norm(np.array(perceive.to_mm_z(uc + rad_px, vc, TZ + H, c_)) - cxy) * 2)
    grip_h = min(max(20.0, GRIP_FRAC * H), H - 20.0)
    rock = {"shape": "cylinder", "id": "pour_cup", "size": "large", "style": "low_side", "grasp": {"style": "low_side"},
            "x_mm": float(cxy[0]), "y_mm": float(cxy[1]), "approach_tilt_deg": SIDE_TILT_DEG, "width_mm": D, "grip_h_mm": grip_h}
    print(f"cup: centre {np.round(cxy).tolist()} mm (r {np.hypot(*cxy):.0f}), diameter {D:.0f} mm, height {H:.0f}, grip at {grip_h:.0f} mm", flush=True)
    if D > JAW_MAX_MM:
        print(f"WARNING: cup {D:.0f} mm is wider than the open jaws (~{JAW_MAX_MM:.0f} mm): grip where it is narrower or "
              f"use wider fingers", flush=True)
    sk = json.loads(json.dumps(skill)); sk["gripper"]["open"] = max(sk["gripper"]["open"], JAW_OPEN_FOR_CUP)
    try:
        plan = execute.plan_pick(rock, sk, c_)
    except ValueError as e:
        print(f"STOP: no side grasp: {e}"); cv2.imwrite(str(OUT / "pour_plan.jpg"), vis); return None
    Tg = kin.fk(plan["q_grasp"]); tip0 = Tg[:3, 3]; Rg = Tg[:3, :3]
    cup_c = np.array([cxy[0], cxy[1], TZ])                       # bottom centre
    mouth_t = Rg.T @ (cup_c + [0, 0, H] - tip0)                  # cup mouth and bottom in the tool frame (rigid grasp)
    bottom_t = Rg.T @ (cup_c - tip0)
    tool_off = tip0 - cup_c                                      # tip relative to the cup bottom centre (world, at grasp az)
    az0 = np.arctan2(cxy[1], cxy[0])
    centre, rad, rim = bowl_geometry(bowl, c_, TZ, A.bowl_h)

    def tool_axis(xy):
        u = np.asarray(xy) / np.linalg.norm(xy); t = np.radians(SIDE_TILT_DEG)
        return np.array([u[0] * np.sin(t), u[1] * np.sin(t), -np.cos(t)])

    def tip_for(cup_xy, z_bottom):                               # where the tip goes to put the cup bottom at cup_xy, z
        d = np.arctan2(cup_xy[1], cup_xy[0]) - az0; c, s_ = np.cos(d), np.sin(d)
        o = np.array([c * tool_off[0] - s_ * tool_off[1], s_ * tool_off[0] + c * tool_off[1], tool_off[2]])
        return np.array([cup_xy[0], cup_xy[1], TZ + z_bottom]) + o

    def ik_line(p0, p1, seed, n):                                # straight line, tool tilt kept (cup stays upright)
        out, q_ = [], np.array(seed, float)
        for f_ in np.linspace(0, 1, n)[1:]:
            p_ = p0 + f_ * (p1 - p0)
            q_, e_ = kin.ik(p_, q_, down=False, axis=tool_axis(p_[:2]))
            if e_ > 4.0 or np.abs(q_ - (out[-1] if out else seed)).max() > 25:
                return None
            out.append(q_.copy())
        return np.array(out)

    z_b = A.bowl_h + CLEAR_MM                                    # cup bottom this high while carrying / pouring
    p_lift = kin.fk_xyz(plan["q_lift"])
    cands = []
    for p_ in rim[:: max(1, len(rim) // 60)]:                    # cup centre outside-to-inside along the rim
        for k in (-0.6, -0.3, 0.0, 0.3):                         # (in cup diameters: just outside .. just inside)
            spot = p_ + (p_ - centre) / np.linalg.norm(p_ - centre) * (-k * D)
            cands.append(spot)
    cands.sort(key=lambda p_: np.hypot(*p_))
    best = None
    for spot in cands[:120]:
        tip = tip_for(spot, z_b)
        q_o, e = kin.ik(tip, plan["q_lift"], down=False, axis=tool_axis(spot))
        if e > 4.0:
            continue
        for sgn in (1, -1):
            q_p = q_o.copy(); q_p[4] += sgn * A.roll
            lo, hi = np.rad2deg(kin.LIMITS["wrist_roll"])
            if not lo + 3 <= q_p[4] <= hi - 3:
                continue
            Tp = kin.fk(q_p); mouth = Tp[:3, 3] + Tp[:3, :3] @ mouth_t; bot = Tp[:3, 3] + Tp[:3, :3] @ bottom_t
            dc = float(np.linalg.norm(mouth[:2] - centre))
            if dc > rad - POUR_MARGIN_MM or mouth[2] - TZ < A.bowl_h + 5 or bot[2] - TZ < A.bowl_h + 5:
                continue
            if best is None or dc < best[0]:
                best = (dc, spot, q_o, sgn, q_p, mouth)
        if best is not None and best[0] < rad * 0.6:
            break
    if best is None:
        cv2.imwrite(str(OUT / "pour_plan.jpg"), vis)
        print(f"STOP: no reachable spot by the bowl where a {A.roll:.0f} deg roll tips the cup mouth over the bowl"); return None
    dc, spot, q_o, sgn, q_p, mouth = best
    top = np.array([p_lift[0], p_lift[1], tip_for(spot, z_b)[2]])
    rise = ik_line(p_lift, top, plan["q_lift"], 8)
    across = ik_line(top, tip_for(spot, z_b), rise[-1], 14) if rise is not None else None
    if rise is None or across is None:
        cv2.imwrite(str(OUT / "pour_plan.jpg"), vis); print("STOP: no straight up-then-level carry keeping the cup upright"); return None
    q_over = across[-1].copy()
    path = np.array([q_over + (q_p - q_over) * f_ for f_ in np.linspace(0, 1, 14)])
    cv2.circle(vis, px_of(spot, A.bowl_h, c_, TZ), 8, (0, 165, 255), -1)
    cv2.circle(vis, px_of(mouth[:2], A.bowl_h, c_, TZ), 6, (255, 0, 255), -1)
    cv2.circle(vis, (int(uc), int(vc)), int(rad_px), (0, 255, 0), 2)
    cv2.putText(vis, f"{arm} arm: side grasp at {grip_h:.0f} mm, roll {sgn * A.roll:+.0f} deg", (10, 470), 0, 0.5, (0, 0, 0), 2)
    cv2.imwrite(str(OUT / "pour_plan.jpg"), vis)
    print(f"POUR PLAN (upright): {arm} arm side-grasps the cup at {grip_h:.0f} mm; carries it upright (bottom {z_b:.0f} mm) "
          f"to {np.round(spot).tolist()}; rolls {sgn * A.roll:+.0f} deg -> mouth {dc:.0f} mm from the bowl centre "
          f"(bowl radius {rad:.0f}), {mouth[2] - TZ:.0f} mm high", flush=True)
    return dict(arm=arm, plan=plan, skill=sk, rise=rise, across=across, q_over=q_over, pour_path=path, put_back="backout",
                log={"arm": arm, "pose": "upright", "cup_xy": cxy.tolist(), "cup_d": D, "grip_h": grip_h,
                     "spot": spot.tolist(), "roll": sgn * A.roll}, what=f"wrist roll {sgn * A.roll:+.0f} deg")


def main():
    cal = {"right": json.loads((HERE / "calib.json").read_text()), "left": json.loads((HERE / "calib_left.json").read_text())}
    cal_all.update(cal)
    skill = json.loads((HERE / "skill.json").read_text())
    cam = cams.Cams.start(("top",)); atexit.register(cam.stop)
    img = cam.fresh("top", settle_frames=4)
    img = cv2.resize(img, (640, int(img.shape[0] * 640 / img.shape[1]))) if img.shape[1] > 640 else img
    bowl, cup, why = find_scene(img)
    vis = img.copy()
    if bowl is not None:
        cs, _ = cv2.findContours(bowl.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, cs, -1, (255, 255, 0), 2)
    if cup is None:
        cv2.imwrite(str(OUT / "pour_plan.jpg"), vis); print(f"STOP: {why} (picture logs/pour/pour_plan.jpg)"); return
    cv2.drawContours(vis, [cup["contour"]], -1, (0, 0, 255), 2)
    if A.pose != "auto":
        cup["pose"] = A.pose
    print(f"container: '{cup['prompt']}' score {cup['score']} at px ({cup['u']:.0f},{cup['v']:.0f}), aspect {cup['aspect']} -> {cup['pose'].upper()}", flush=True)
    tz = {a: execute.table_z(cal[a]) for a in cal}
    if cup["pose"] == "upright":
        J = plan_upright(img, vis, bowl, cup, cal, tz, skill)
        if J is None:
            return
        return run_live(J, cam)

    # which arm pours: the nearer one (both cals map the same pixel)
    tz = {a: execute.table_z(cal[a]) for a in cal}
    r_of = {a: float(np.hypot(*perceive.to_mm_z(cup["u"], cup["v"], tz[a] + OBJ_TOP_MM["lying"], cal[a]))) for a in cal}
    arm = A.arm or min(r_of, key=r_of.get)
    other = "left" if arm == "right" else "right"
    c_ = cal[arm]; TZ = tz[arm]
    # grasp across the narrow width (Game 1 grasp predictor), tested planner
    gs = perceive.grasp_candidates(cup["contour"])
    A2 = np.asarray(c_["A_px_to_mm"], float)[:, :2]
    rock = {"shape": "cylinder", "id": "pour_src", "size": "large", "style": "vertical_1", "grasp": {"style": "vertical_1"}}
    if gs:
        g = gs[0]; n = A2 @ np.array(g["close_dir_px"])
        rock["x_mm"], rock["y_mm"] = perceive.to_mm_z(g["u"], g["v"], TZ + OBJ_TOP_MM["lying"], c_)
        rock["close_dir_mm"] = (n / np.linalg.norm(n)).tolist(); rock["width_mm"] = float(np.linalg.norm(A2 @ (np.array(g["close_dir_px"]) * g["width_px"])))
    else:
        rock["x_mm"], rock["y_mm"] = perceive.to_mm_z(cup["u"], cup["v"], TZ + OBJ_TOP_MM["lying"], c_)
    plan = execute.plan_pick(rock, skill, c_)
    # pour point: POUR_IN_MM inside the rim, on the container's side of the bowl
    centre, rad, rim = bowl_geometry(bowl, c_, TZ, A.bowl_h)
    src = np.array([rock["x_mm"], rock["y_mm"]])
    # pour point: POUR_IN_MM inside the rim; try the spots closest to this arm's base first (reach falls with height)
    inner = [centre + (p_ - centre) * max(0.0, 1 - POUR_IN_MM / max(1e-6, np.linalg.norm(p_ - centre))) for p_ in rim]
    inner.sort(key=lambda p_: np.hypot(*p_))
    z_need = A.bowl_h + CLEAR_MM + HANG_MM["lying"]
    q_over = None
    for p_ in inner[:40]:
        for z_try in np.arange(z_need, A.bowl_h + HANG_MM["lying"] + 14, -10):   # lower if needed, always above the rim
            q_, e = kin.ik(np.array([p_[0], p_[1], TZ + z_try]), plan["q_lift"], down=False)   # position only: carry may tilt
            if e <= 4.0:
                q_over, pour_xy, z_over = q_, p_, float(z_try); break
        if q_over is not None:
            break
    if q_over is None:
        cv2.imwrite(str(OUT / "pour_plan.jpg"), vis)
        print(f"STOP: no spot {POUR_IN_MM:.0f} mm inside the bowl rim is reachable high enough over a {A.bowl_h:.0f} mm rim "
              f"(nearest spot r {np.hypot(*inner[0]):.0f} mm)"); return
    def ik_line(p0, p1, seed, n):
        out, q_ = [], np.array(seed, float)
        for f in np.linspace(0, 1, n)[1:]:
            q_, e_ = kin.ik(p0 + f * (p1 - p0), q_, down=False)
            if e_ > 4.0 or np.abs(q_ - (out[-1] if out else seed)).max() > 25:   # no posture jumps
                return None
            out.append(q_.copy())
        return np.array(out)
    p_lift = kin.fk_xyz(plan["q_lift"])
    rise = ik_line(p_lift, np.array([p_lift[0], p_lift[1], TZ + z_over]), plan["q_lift"], 8)
    across = ik_line(np.array([p_lift[0], p_lift[1], TZ + z_over]), np.array([pour_xy[0], pour_xy[1], TZ + z_over]),
                     rise[-1] if rise is not None else plan["q_lift"], 14) if rise is not None else None
    if rise is None or across is None:
        cv2.imwrite(str(OUT / "pour_plan.jpg"), vis)
        print(f"STOP: no straight up-then-level path to the pour point at {z_over:.0f} mm"); return
    q_over = across[-1].copy()                              # kin.ik holds the wrist roll: still the grasp's roll
    # tip direction: the wrist flex sign that moves the held object TOWARDS the bowl centre and keeps it above the rim
    best = None
    for sgn in (1, -1):
        q_t = q_over.copy(); q_t[3] += sgn * A.tilt
        lo, hi = np.rad2deg(kin.LIMITS["wrist_flex"])
        if not lo + 3 <= q_t[3] <= hi - 3:
            continue
        p = kin.fk_xyz(q_t)
        inward = float((centre - p[:2]) @ (centre - pour_xy) / max(1e-6, np.linalg.norm(centre - pour_xy)))
        dist_c = float(np.linalg.norm(p[:2] - centre))
        if p[2] - TZ < A.bowl_h + 10 or dist_c > rad - 10:
            continue
        if best is None or dist_c < best[0]:
            best = (dist_c, sgn, q_t, p)
    if best is None:
        cv2.imwrite(str(OUT / "pour_plan.jpg"), vis)
        print(f"STOP: no wrist tilt of {A.tilt:.0f} deg keeps the tip inside the bowl above the rim"); return
    _, sgn, q_tip, p_tip = best

    def px(xy, z):
        best_ = None
        for step in (16, 4, 1):
            us = range(0, 640, step) if best_ is None else range(best_[1] - 2 * step, best_[1] + 2 * step + 1, step)
            vs = range(0, 480, step) if best_ is None else range(best_[2] - 2 * step, best_[2] + 2 * step + 1, step)
            for u in us:
                for v in vs:
                    dd = np.hypot(*(np.array(perceive.to_mm_z(u, v, TZ + z, c_)) - xy))
                    if best_ is None or dd < best_[0]:
                        best_ = (dd, u, v)
        return best_[1], best_[2]
    # drawn at RIM height: a point 200 mm up projects far off its xy in this camera (parallax), which reads as wrong
    cv2.circle(vis, px(pour_xy, A.bowl_h), 8, (0, 165, 255), -1)
    cv2.circle(vis, px(p_tip[:2], A.bowl_h), 6, (255, 0, 255), -1)
    cv2.circle(vis, px(src, OBJ_TOP_MM["lying"]), 6, (0, 255, 0), -1)
    cv2.putText(vis, f"{arm} arm pours: over {z_over:.0f} mm, tilt {sgn * A.tilt:+.0f} deg, rim {A.bowl_h:.0f} mm", (10, 470), 0, 0.5, (0, 0, 0), 2)
    cv2.imwrite(str(OUT / "pour_plan.jpg"), vis)
    print(f"POUR PLAN: {arm} arm picks at {np.round(src).tolist()} mm (r {np.hypot(*src):.0f}); bowl centre "
          f"{np.round(centre).tolist()} radius {rad:.0f} mm; pours at {np.round(pour_xy).tolist()} tip {z_over:.0f} mm over "
          f"the table; wrist flex {sgn * A.tilt:+.0f} deg -> tip at {np.round(p_tip[:2]).tolist()} {p_tip[2] - TZ:.0f} mm", flush=True)
    print(f"  {other} arm: stays at rest (bowl holding comes next: the rules need it for full credit)", flush=True)
    path = np.array([q_over + (q_tip - q_over) * f_ for f_ in np.linspace(0, 1, 12)])
    J = dict(arm=arm, plan=plan, skill=skill, rise=rise, across=across, q_over=q_over, pour_path=path,
             put_back="lift", log={"arm": arm, "pose": "lying", "src": src.tolist(), "pour_xy": pour_xy.tolist(),
                                   "z_over": z_over, "tilt": sgn * A.tilt}, what=f"wrist flex {sgn * A.tilt:+.0f} deg")
    return run_live(J, cam)


def run_live(J, cam):
    arm, plan, skill = J["arm"], J["plan"], J["skill"]
    if A.dry:
        print("DRY: plan OK, no motion. Picture: logs/pour/pour_plan.jpg"); return
    import tkinter as tk
    root = tk.Tk(); root.title("POUR TRIAL - SPACE start, Q stop"); lab = tk.Label(root, font=("Sans", 16), width=60, height=4); lab.pack()
    st = {"go": False, "quit": False, "end": False}
    root.protocol("WM_DELETE_WINDOW", lambda: st.update(end=True) if st["quit"] else st.update(quit=True))
    root.bind("<Key>", lambda ev: st.update(go=True) if ev.char == " " else (st.update(quit=True) if ev.char.lower() == "q" else None))
    while not st["go"] and not st["quit"]:
        try: lab.configure(text="SPACE = start the pour, Q = quit"); root.update()
        except tk.TclError: st["quit"] = True
        time.sleep(0.05)
    if st["quit"]:
        return
    f = two_arm.connect(arm); execute.boost_gripper(f); execute.smooth_servos(f)
    mv = execute.Mover(f, lambda: st["quit"], name=arm)
    rests = json.loads((HERE / "rest_poses.json").read_text()) if (HERE / "rest_poses.json").exists() else {}
    rest_q = np.array(rests.get(arm, mv.q), float)
    log = J["log"]
    rise, across, q_over, path = J["rise"], J["across"], J["q_over"], J["pour_path"]

    def pour(mv_, plan_):
        """Called by pick_place after a good lift: over the bowl, tip, hold, level, back, put down, open, back off."""
        q_l = mv_.q.copy()
        print("  up to pour height, then level over the rim", flush=True)
        mv_.follow(np.vstack([q_l, rise]), peak_deg_s=20)            # straight up above the pick spot
        mv_.follow(np.vstack([rise[-1], across]), peak_deg_s=20)     # level line at pour height over the rim
        mv_.move(q_over, settle_s=0.3)
        print(f"  POUR: {J['what']}", flush=True); mv_.follow(path, peak_deg_s=30)
        time.sleep(A.hold_s)
        print("  level again", flush=True); mv_.follow(path[::-1], peak_deg_s=30)
        mv_.follow(np.vstack([q_over, across[::-1], rise[::-1]]), peak_deg_s=20); mv_.move(q_l, settle_s=0.2)
        print("  put it back", flush=True); mv_.follow(plan_["lift"][::-1][1:], peak_deg_s=15)
        mv_.move(plan_["q_grasp"], settle_s=0.3)
        mv_.gripper(skill["gripper"]["open"] + 8, wait=0.5)
        if J["put_back"] == "backout":                        # side grasp: slide the jaws back out the way they came
            mv_.follow(plan_["descend"][::-1][1:], peak_deg_s=20)
        else:
            mv_.follow(plan_["lift"][1:], peak_deg_s=25)
        log["poured"] = True

    res = {}
    def run():
        try:
            res.update(execute.pick_place(mv, plan, skill, step=lambda s_: print(f"  [{arm}] {s_}", flush=True), place=pour))
        except Exception as ex:
            res["error"] = repr(ex); print(f"  [{arm}] stopped: {ex}", flush=True)
        finally:
            # 2026-11-23: after a miss pick_place left the arm down next to the object -> always end at rest
            if not st["quit"] and np.abs(mv.q - rest_q).max() > 5:
                try:
                    if J["put_back"] == "backout" and not log.get("poured"):
                        mv.gripper(skill["gripper"]["open"] + 8, wait=0.3)
                        mv.follow(plan["descend"][::-1], peak_deg_s=20)   # side grasp: back out first
                    up = mv.q.copy(); up[1] = max(up[1] - 15, rest_q[1]); mv.move(up, settle_s=0.2)
                    execute.go_home_safe(mv, rest_q, cal_all[arm])
                except Exception as ex:
                    print(f"  [{arm}] home failed: {ex}", flush=True)
    t = threading.Thread(target=run, daemon=True); t.start()
    while t.is_alive() and not st["end"]:
        try:
            lab.configure(text="POURING ... (Q = freeze)" if not st["quit"] else "FROZEN - arm holding. Close this window to end"); root.update()
        except tk.TclError:
            st["quit"] = True
        time.sleep(0.05)
    img2 = cam.fresh("top", settle_frames=3)
    tag = time.strftime("%H%M%S")
    cv2.imwrite(str(OUT / f"pour_after_{tag}.jpg"), img2)
    log["result"] = {k: v for k, v in res.items() if k in ("lifted", "error")}
    json.dump(log, open(OUT / f"pour_{tag}.json", "w"), indent=1, default=str)
    print(f"POUR TRIAL DONE ({'poured' if log.get('poured') else 'no pour'}): photo logs/pour/pour_after_{tag}.jpg", flush=True)
    try: f.disconnect()
    except Exception: pass


if __name__ == "__main__":
    main()
