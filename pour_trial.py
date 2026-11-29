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

  python pour_trial.py --inspect              # 29 Nov: NO motion. capture top (full res) + both wrists + joints (read only),
                                              # auto-detect cup/bowl, click reference points P1..P5, save JSON + pictures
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
ap.add_argument("--inspect", action="store_true", help="no motion: capture + auto-detect + click P1..P5 + save")
ap.add_argument("--build-library", action="store_true", help="no motion: solve the pour pose library (pour_library.npz)")
ap.add_argument("--look", action="store_true", help="LOOK ONLY: pouring arm to the stand-off pose in front of the cup, "
                "wrist photos (centre, +-10 mm sideways, 1/3 in), back out, home. Jaws never close.")
ap.add_argument("--look-tilt", type=float, default=60.0, help="tool tilt for --look (the live plan chose 60)")
ap.add_argument("--plain-grasp", action="store_true", help="old open-loop Game 1 pick_place instead of the centred grasp")
ap.add_argument("--grip-force", type=float, default=None, help="gripper force cap %% for the cup (default: tune "
                "grip_force_pct, 20); the real cup is ~150 g with rice")
ap.add_argument("--right-only", action="store_true", help="29 Nov user: pouring arm ONLY - never move the other arm "
                "(bowl out of reach = stop and say where to put it)")
ap.add_argument("--option", type=int, choices=(1, 2), default=1, help="1 = pouring arm alone (other arm only pushes the "
                "bowl in if it is out of reach); 2 = the other arm GRIPS THE BOWL LIP and holds it through the pour")
ap.add_argument("--bowl-h", type=float, default=50.0, help="bowl rim height above the table, mm (29 Nov user: 50; rulebook 80)")
ap.add_argument("--bowl-d", type=float, default=100.0, help="bowl opening diameter, mm (29 Nov user: 10 cm; camera "
                "outer ~106-116; the fit measures it and warns when they disagree)")
ap.add_argument("--arm", choices=("right", "left"), default=None, help="pouring arm (default: nearer the container)")
ap.add_argument("--tilt", type=float, default=75.0, help="pour tilt, deg")
ap.add_argument("--hold-s", type=float, default=2.0, help="seconds held tipped over the bowl")
ap.add_argument("--cup-h", type=float, default=150.0, help="upright container height, mm (rulebook 150)")
ap.add_argument("--cup-d", type=float, default=50.0, help="upright container diameter, mm (29 Nov user: 50)")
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


# ------------------------------------------------------------------------------------------------ 29 Nov geometry
# The official cup (grey tube 150 x 50 mm) and bowl (grey ring, 50 mm tall) are plain dark-grey objects on the white
# table: found as "darker than the local table" blobs, then an UPRIGHT CYLINDER MODEL (known height, diameter) is fitted
# to each blob through the arm's 3D camera model (P_mm_to_px). The fit gives the BASE centre in the arm frame, so the cup
# mouth (seen at 150 mm) and the bowl rim (50 mm) are never projected through the table plane. SAM "bowl" missed it.
DARK_DIFF = 24                  # darker than the local table by this much (V); table V varies 175..200 across the frame


def dark_objects(img, min_px=1200, max_px=60000):
    """Dark, low-saturation blobs on the table (the grey cup and bowl): list of (filled mask, stats)."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    S, V = hsv[..., 1].astype(np.float32), hsv[..., 2].astype(np.float32)
    small = cv2.resize(V, (V.shape[1] // 4, V.shape[0] // 4), interpolation=cv2.INTER_AREA).astype(np.uint8)
    bg = cv2.medianBlur(small, 41).astype(np.float32)          # local table brightness (window > 2x the bowl)
    bg = cv2.GaussianBlur(cv2.resize(bg, (V.shape[1], V.shape[0]), interpolation=cv2.INTER_LINEAR), (0, 0), 6)
    dark = (((bg - V) > DARK_DIFF) & (S < 90)).astype(np.uint8)
    # black tape = long straight very dark lines (a 61 px line fits in no object): cut it out so a bowl touching the
    # tape is not merged into it; the work area starts below the top tape line (arms, cables above it)
    vd = (V < 45).astype(np.uint8)
    hl = cv2.morphologyEx(vd, cv2.MORPH_OPEN, np.ones((1, 61), np.uint8))
    tape = cv2.dilate(hl | cv2.morphologyEx(vd, cv2.MORPH_OPEN, np.ones((61, 1), np.uint8)), np.ones((7, 7), np.uint8))
    dark &= 1 - tape
    rows = np.where(hl[:, W_ // 6: 5 * W_ // 6].mean(1) > 0.5)[0] if (W_ := V.shape[1]) else []
    rows = [r for r in rows if r < 0.6 * V.shape[0]]
    top_line = int(max(rows)) if len(rows) else 0
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(dark)
    H, W = dark.shape
    out = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if not min_px <= a <= max_px:
            continue
        if x <= 1 or y <= 1 or x + w >= W - 1 or y + h >= H - 1:      # cut by the frame edge (arms, cables, tape)
            continue
        if cen[i][1] < top_line - 8:                                 # centre clearly above the top tape = arms, cables
            continue                                                 # (29 Nov: a bowl TOUCHING the tape is kept)
        cs, _ = cv2.findContours((lab == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        c = max(cs, key=cv2.contourArea)
        fill = float(cv2.contourArea(c) / max(cv2.contourArea(cv2.convexHull(c)), 1))
        if fill < 0.7:                                               # thin tape / arm parts
            continue
        filled = np.zeros_like(dark); cv2.drawContours(filled, [c], -1, 1, -1)
        out.append((filled.astype(bool), dict(area=int(a), bbox=(int(x), int(y), int(w), int(h)), fill=round(fill, 2),
                                               contour=c, centroid=(float(cen[i][0]), float(cen[i][1])))))
    return out


def cyl_silhouette(P, xy, z0, h, r, shape, n=36, nz=6):
    """Filled image silhouette of an upright cylinder (base centre xy, base height z0, height h, radius r)."""
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    pts = []
    for z in np.linspace(z0, z0 + h, nz):
        hp = (P @ np.c_[xy[0] + r * np.cos(a), xy[1] + r * np.sin(a), np.full(n, z), np.ones(n)].T).T
        pts.append(hp[:, :2] / hp[:, 2:3])
    m = np.zeros(shape, np.uint8)
    cv2.fillConvexPoly(m, cv2.convexHull(np.vstack(pts).astype(np.float32)).astype(np.int32), 1)
    return m.astype(bool)


def fit_upright(mask, cal, TZ, h, d, d_range=None):
    """Upright cylinder (height h, diameter d) that best explains `mask` in this arm's camera model: base centre xy
    (arm mm), IoU, fitted diameter (d_range = (lo, hi) lets the diameter float), pixel of the base and top centres."""
    P = np.asarray(cal["P_mm_to_px"], float)
    ys, xs = np.nonzero(mask)
    xy = np.array(perceive.to_mm_z(xs.mean(), ys.mean(), TZ + h / 2, cal), float)
    x0, y0 = max(0, xs.min() - 60), max(0, ys.min() - 60)
    x1, y1 = min(mask.shape[1], xs.max() + 60), min(mask.shape[0], ys.max() + 60)
    sub = mask[y0:y1, x0:x1]
    T = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1.0]]) @ P

    def iou(p, dd):
        s_ = cyl_silhouette(T, p, TZ, h, dd / 2, sub.shape)
        return (s_ & sub).sum() / max(1, (s_ | sub).sum())
    ds = [d] if d_range is None else list(np.arange(d_range[0], d_range[1] + 0.1, 5.0))
    best = max(((iou(xy, dd), xy, dd) for dd in ds), key=lambda b: b[0])
    for step, span in ((6.0, 7), (2.0, 4), (0.7, 3)):
        c, dd0 = best[1], best[2]
        for dd in ([dd0] if d_range is None else [dd0 - step, dd0, dd0 + step]):
            for dx in np.arange(-span, span + 1) * step:
                for dy in np.arange(-span, span + 1) * step:
                    v = iou(c + [dx, dy], dd)
                    if v > best[0]:
                        best = (v, c + [dx, dy], dd)
    v, xy, dd = best

    def px(z):
        hp = P @ [xy[0], xy[1], z, 1.0]
        return (hp[:2] / hp[2]).tolist()
    return dict(xy=np.asarray(xy, float).tolist(), iou=round(float(v), 3), d=round(float(dd), 1), h=h,
                base_px=px(TZ), top_px=px(TZ + h), r_mm=round(float(np.hypot(*xy)), 1))


def find_scene_geo(img, cal, tz):
    """Bowl = the biggest dark blob, cup = the best upright-cup fit among the others. Fits in BOTH arm frames."""
    objs = dark_objects(img)
    if not objs:
        return None, None, "no dark objects on the table"
    objs.sort(key=lambda o: -o[1]["area"])
    bm, bst = objs[0]
    bowl_fit = {a: fit_upright(bm, cal[a], tz[a], A.bowl_h, A.bowl_d, d_range=(0.7 * A.bowl_d, 1.3 * A.bowl_d)) for a in cal}
    cups = []
    for m, st in objs[1:]:
        f = {a: fit_upright(m, cal[a], tz[a], A.cup_h, A.cup_d) for a in cal}
        cups.append((max(f[a]["iou"] for a in f), m, st, f))
    if not cups:
        return bm, None, "only one dark object (bowl?) - no cup"
    sc, cm, cst, cf = max(cups, key=lambda c: c[0])
    d_cam = {a: bowl_fit[a]["d"] for a in bowl_fit}
    if any(abs(v - A.bowl_d) > 0.2 * A.bowl_d for v in d_cam.values()):
        print(f"WARNING: bowl diameter from the camera {d_cam} mm vs --bowl-d {A.bowl_d:.0f} mm: re-measure", flush=True)
    cup = {"u": cst["centroid"][0], "v": cst["centroid"][1], "contour": cst["contour"], "pose": "upright", "prompt": "dark-geo",
           "score": round(float(sc), 2), "aspect": 1.0, "fit": cf, "mask": cm}
    return bm, dict(cup, bowl_fit=bowl_fit), "ok"


def find_scene(img):
    cal = {a: two_arm.calib(a) for a in ("right", "left")}
    tz = {a: execute.table_z(cal[a]) for a in cal}
    bowl, cup, why = find_scene_geo(img, cal, tz)
    if cup is not None:
        print(f"geometry: cup base {np.round(cup['fit']['right']['xy']).tolist()} mm right frame (r {cup['fit']['right']['r_mm']:.0f}, "
              f"IoU {cup['fit']['right']['iou']}); bowl centre {np.round(cup['bowl_fit']['right']['xy']).tolist()} "
              f"(r {cup['bowl_fit']['right']['r_mm']:.0f} right / {cup['bowl_fit']['left']['r_mm']:.0f} left), "
              f"diameter {cup['bowl_fit']['right']['d']:.0f} mm from the camera", flush=True)
        return bowl, cup, why
    print(f"geometry: {why} -> SAM fallback", flush=True)
    return find_scene_sam(img)


def find_scene_sam(img):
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


def bowl_geometry(bowl, cal, tz, rim_h, fit=None):
    """Rim circle in this arm's mm (at rim height: the camera sees the rim, not the base). 29 Nov: from the upright
    model fit when there is one (centre = base centre, radius = fitted opening / 2)."""
    if fit is not None:
        centre = np.asarray(fit["xy"], float); rad = fit["d"] / 2
        a = np.linspace(0, 2 * np.pi, 120, endpoint=False)
        return centre, rad, centre + rad * np.c_[np.cos(a), np.sin(a)]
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


POUR_TILTS = (60.0, 70.0)        # 29 Nov: tool angle from vertical for grasp + carry (user demos ~60; old fixed 70)
POUR_ROLLS = (110.0,)           # 29 Nov user: roll to 110 deg (was 100/90/110) ...
POUR_DUMP_ROLLS = (125.0, 120.0)          # ... then SLOWLY on to 120-125 deg (29 Nov user: 130-140 swung too far out)
POUR_DUMP_DEG_S = 8.0           # slow part of the roll
POUR_ROLL_DEG_S = 30.0
CUP_LOW_Z = (20.0, 35.0, 55.0)  # 29 Nov: cup bottom height BESIDE the bowl while pouring (user demos: low, beside, not over)
BOWL_WALL_MM = 4.0
SWEEP_CLEAR_MM = 8.0            # every sampled point of the cup stays this far from the bowl (or above its rim)
TABLE_CLEAR_MM = 8.0
LIP_IN_MM = 12.0                # the lowest point of the tipped cup's lip is at least this far inside the bowl rim
POUR_SPOT_MAX_R = 400.0         # cup spot distance from the pouring arm base (user demo 015428 poured at tip r 402)


def plan_upright(img, vis, bowl, cup, cal, tz, skill):
    """COMPETITION CASE: upright cup. Side grasp around the body at GRIP_FRAC of its height, carry upright (same tool
    tilt), pour by WRIST ROLL (rolls about the tool axis -> the cup tips sideways), then back.
    29 Nov rewrite (user demos): the cup is carried BESIDE the bowl, low, and the roll tips its mouth over the rim.
    Every candidate (tool tilt x cup height x spot around the bowl x roll) is checked with the WHOLE cylinder (rings of
    points from the measured size, rigid in the tool frame from the planned grasp): no point inside the bowl's
    cylinder below its rim, none near the table, during the carry and through the whole roll; the lowest point of the
    lip ends inside the rim. Among the valid ones: lip nearest the bowl centre, then the most compact arm."""
    H, Rc = A.cup_h, A.cup_d / 2
    r_of = {a: float(np.hypot(*cup["fit"][a]["xy"])) if cup.get("fit") else
            float(np.hypot(*perceive.to_mm_z(cup["u"], cup["v"], tz[a] + H, cal[a]))) for a in cal}
    arm = A.arm or min(r_of, key=r_of.get)
    c_, TZ = cal[arm], tz[arm]
    (uc, vc), rad_px = cv2.minEnclosingCircle(cup["contour"])
    if cup.get("fit"):
        cxy = np.array(cup["fit"][arm]["xy"], float); D = A.cup_d
        uc, vc = cup["fit"][arm]["top_px"]; rad_px = 0.5 * D * 0.9
    else:
        cxy = np.array(perceive.to_mm_z(uc, vc, TZ + H, c_))
        D = A.cup_d or float(np.linalg.norm(np.array(perceive.to_mm_z(uc + rad_px, vc, TZ + H, c_)) - cxy) * 2)
    grip_h = min(max(20.0, GRIP_FRAC * H), H - 20.0)
    print(f"cup: base centre {np.round(cxy).tolist()} mm (r {np.hypot(*cxy):.0f}), diameter {D:.0f} mm, height {H:.0f}, "
          f"grip at {grip_h:.0f} mm", flush=True)
    if D > JAW_MAX_MM:
        print(f"WARNING: cup {D:.0f} mm is wider than the open jaws (~{JAW_MAX_MM:.0f} mm)", flush=True)
    sk = json.loads(json.dumps(skill)); sk["gripper"]["open"] = max(sk["gripper"]["open"], JAW_OPEN_FOR_CUP)
    centre, rad, rim = bowl_geometry(bowl, c_, TZ, A.bowl_h, (cup.get("bowl_fit") or {}).get(arm))
    keep_out = rad + BOWL_WALL_MM + SWEEP_CLEAR_MM
    lo_r, hi_r = np.rad2deg(kin.LIMITS["wrist_roll"])
    # cylinder sample points in a cup frame (origin = bottom centre, z = axis): 7 rings x 12
    ang = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    ring = np.c_[np.cos(ang), np.sin(ang)] * Rc

    def bad(Pw, allow_table=False):
        dh = np.linalg.norm(Pw[:, :2] - centre, axis=1); zz = Pw[:, 2] - TZ
        if ((dh < keep_out) & (zz < A.bowl_h + SWEEP_CLEAR_MM)).any():
            return "bowl"
        if not allow_table and (zz < TABLE_CLEAR_MM).any():
            return "table"
        return None

    best, why_not = None, {}
    zone, need_drag = None, None
    TP0 = B0 = None
    if TILT_POUR:                                            # 29 Nov user: try the cup-tilt pour on the bowl AS IT IS first
        try:
            keep_t = rad + BOWL_WALL_MM + SWEEP_CLEAR_MM
            def bad_t(Pw, allow_table=False):
                dh = np.linalg.norm(Pw[:, :2] - centre, axis=1); zz = Pw[:, 2] - TZ
                if ((dh < keep_t) & (zz < A.bowl_h + SWEEP_CLEAR_MM)).any():
                    return "bowl"
                if hits_obstacle(Pw):
                    return "obstacle"
                return None if allow_table or not (zz < TABLE_CLEAR_MM).any() else "table"
            t_t = time.time(); TP0 = None
            for g_tilt in TILT_GRASP_TRY:                       # 29 Nov: 80 is not reachable for every cup spot
                try:
                    plan_t = grasp_for(g_tilt, cxy, c_, sk, D, TILT_GRIP_H_MM)
                except ValueError:
                    continue
                M_t = cup_model(plan_t, cxy, TZ)
                def world_t(q, pts=M_t["pts_t"]):
                    T = kin.fk(q); return T[:3, 3] + (T[:3, :3] @ pts.T).T
                TP0 = plan_tilt_pour(M_t, centre, rad, TZ, plan_t["q_lift"], lambda P_: bad_t(P_) is not None, world_t)
                if TP0 is not None:
                    print(f"tilt pour: grasp {g_tilt:.0f} deg at {TILT_GRIP_H_MM:.0f} mm", flush=True); break
            print(f"tilt pour (bowl as it is): {'OK' if TP0 else 'none'} ({time.time() - t_t:.1f} s)", flush=True)
            if TP0 is not None:
                B0 = dict(tilt=TILT_GRASP_DEG, plan=plan_t, q_o=TP0["path"][0], world=world_t, bad=bad_t,
                          tool_axis=lambda xy, t=float(np.degrees(np.arccos(np.clip(-kin.fk(plan_t['q_grasp'])[2, 2], -1, 1)))): tool_axis_t(xy, t), tip_for=None, z_b=TP0["z_b"],
                          spot=TP0["start"], tip_r=TP0["tip_r"], sgn=1, roll=0.0, d_low=0.0, low=np.r_[centre, TZ],
                          mouth=TP0["mouth_end"])
                best = (0.0, B0)
        except ValueError as e:
            print(f"tilt pour: no {TILT_GRASP_DEG:.0f} deg grasp ({e})", flush=True)
    if best is None and LIB_FILE.exists():                   # 29 Nov: library poses re-checked live (FK only)
        t_l = time.time(); models, plans = {}, {}
        for tilt in POUR_TILTS:
            try:
                plans[tilt] = grasp_for(tilt, cxy, c_, sk, D, grip_h); models[tilt] = cup_model(plans[tilt], cxy, TZ)
            except ValueError as e:
                why_not[f"tilt{tilt:.0f}"] = f"no side grasp: {e}"
        ck = (arm, round(float(cxy[0])), round(float(cxy[1])))
        if _LIB_CACHE.get(arm, {}).get("key") == ck:
            cands = _LIB_CACHE[arm]["cands"]
        else:
            cands = lib_candidates(models, TZ)
        _LIB_CACHE[arm] = dict(key=ck, cands=cands, models=models, plans=plans)
        zone = reach_zones(cands, models, cxy, rad, TZ, cal, tz, arm)
        draw_zones(vis, zone, cal, arm, TZ)
        res = best_for_bowl(cands, models, centre, rad, TZ)
        if res is None and len(zone):                        # bowl outside the zone: minor adjustment by the other arm
            nb = np.array([(np.linalg.norm(zone - z_, axis=1) < 15.0).sum() for z_ in zone])   # 8 neighbours + itself
            inner = zone[nb >= 9] if (nb >= 9).sum() >= 3 else zone        # aim INSIDE the zone, not on its edge
            order = np.argsort(np.linalg.norm(inner - centre, axis=1)); zone_aim = inner
            for i in order[:30]:
                r2 = best_for_bowl(cands, models, zone_aim[i], rad, TZ)
                if r2 is not None:
                    need_drag = zone_aim[i]; break
        print(f"library: {len(cands)} candidate pours, bowl zone {len(zone)} cells, {time.time() - t_l:.1f} s"
              + (f"; bowl must move {np.linalg.norm(need_drag - centre):.0f} mm to {np.round(need_drag).tolist()}" if need_drag is not None else ""), flush=True)
        if need_drag is not None:
            P_ = np.asarray(c_["P_mm_to_px"], float)
            def pxz(xy, z):
                h = P_ @ [xy[0], xy[1], z, 1.0]; return tuple(int(round(v)) for v in h[:2] / h[2])
            cv2.arrowedLine(vis, pxz(centre, TZ), pxz(need_drag, TZ), (0, 0, 255), 2, tipLength=0.2)
            cv2.circle(vis, pxz(need_drag, TZ), 5, (0, 0, 255), -1)
            cv2.imwrite(str(OUT / "pour_plan.jpg"), vis)
            print(f"bowl outside the pour zone -> push it {np.linalg.norm(need_drag - centre):.0f} mm to "
                  f"{np.round(need_drag).tolist()} ({arm} frame) first", flush=True)
            return dict(need_drag=need_drag.tolist(), bowl_centre=centre.tolist(), zone=zone.tolist(), arm=arm, rad=rad)
        if res is not None:
            sc, d_low, c = res; tilt = c["tilt"]; M = models[tilt]; plan = plans[tilt]
            def world(q, pts=M["pts_t"]):
                T = kin.fk(q); return T[:3, 3] + (T[:3, :3] @ pts.T).T
            def tool_axis(xy, t=tilt):
                return tool_axis_t(xy, t)
            def tip_for(cup_xy, z_bottom, M=M):
                d_ = np.arctan2(cup_xy[1], cup_xy[0]) - M["az0"]; cc, ss = np.cos(d_), np.sin(d_); o = M["tool_off"]
                return np.array([cup_xy[0], cup_xy[1], TZ + z_bottom]) + [cc * o[0] - ss * o[1], ss * o[0] + cc * o[1], o[2]]
            keep_out = rad + BOWL_WALL_MM + SWEEP_CLEAR_MM
            def bad(Pw, allow_table=False):
                dh = np.linalg.norm(Pw[:, :2] - centre, axis=1); zz = Pw[:, 2] - TZ
                if ((dh < keep_out) & (zz < A.bowl_h + SWEEP_CLEAR_MM)).any():
                    return "bowl"
                if hits_obstacle(Pw):
                    return "obstacle"
                return None if allow_table or not (zz < TABLE_CLEAR_MM).any() else "table"
            mouth = world(c["q_p"], np.array([M["bottom_t"] + A.cup_h * M["axis_t"]]))[0]
            best = (sc, dict(tilt=tilt, plan=plan, z_b=c["z_b"], spot=c["up_xy"], q_o=c["q_o"], q_p=c["q_p"], sgn=c["sgn"],
                             roll=c["roll"], dump=c.get("dump"), d_low=d_low, low=c["low"], mouth=mouth, tip_r=c["tip_r"], world=world,
                             tip_for=tip_for, tool_axis=tool_axis, bad=bad))
        else:
            cv2.imwrite(str(OUT / "pour_plan.jpg"), vis)
            print("STOP: no pour pose in the library for this bowl and no reachable zone cell", flush=True); return None
    for tilt in (() if best is not None else POUR_TILTS):
        rock = {"shape": "cylinder", "id": "pour_cup", "size": "large", "style": "low_side", "grasp": {"style": "low_side"},
                "x_mm": float(cxy[0]), "y_mm": float(cxy[1]), "approach_tilt_deg": tilt, "width_mm": D, "grip_h_mm": grip_h}
        try:
            plan = execute.plan_pick(rock, sk, c_)
        except ValueError as e:
            why_not[f"tilt{tilt:.0f}"] = f"no side grasp: {e}"; continue
        Tg = kin.fk(plan["q_grasp"]); tip0 = Tg[:3, 3]; Rg = Tg[:3, :3]
        cup_c = np.array([cxy[0], cxy[1], TZ])
        bottom_t = Rg.T @ (cup_c - tip0); axis_t = Rg.T @ np.array([0, 0, 1.0])     # T_tool_cylinder (rigid grasp)
        e1 = Rg.T @ np.array([1.0, 0, 0]); e2 = Rg.T @ np.array([0, 1.0, 0])
        pts_t = np.vstack([bottom_t + z_ * axis_t + ring[:, :1] * e1 + ring[:, 1:] * e2 for z_ in np.linspace(0, H, 7)])
        lip_t = pts_t[-12:]
        tool_off = tip0 - cup_c; az0 = np.arctan2(cxy[1], cxy[0])

        def world(q, pts=pts_t):
            T = kin.fk(q); return T[:3, 3] + (T[:3, :3] @ pts.T).T

        def tool_axis(xy, t=tilt):
            u = np.asarray(xy) / np.linalg.norm(xy); t = np.radians(t)
            return np.array([u[0] * np.sin(t), u[1] * np.sin(t), -np.cos(t)])

        def tip_for(cup_xy, z_bottom):
            d_ = np.arctan2(cup_xy[1], cup_xy[0]) - az0; c, s_ = np.cos(d_), np.sin(d_)
            o = np.array([c * tool_off[0] - s_ * tool_off[1], s_ * tool_off[0] + c * tool_off[1], tool_off[2]])
            return np.array([cup_xy[0], cup_xy[1], TZ + z_bottom]) + o

        spots = []
        for phi in np.linspace(0, 2 * np.pi, 36, endpoint=False):
            for gap in (2.0, 15.0, 30.0):
                sp = centre + (keep_out + Rc + gap) * np.array([np.cos(phi), np.sin(phi)])
                if 175 <= np.hypot(*sp) <= POUR_SPOT_MAX_R:
                    spots.append(sp)
        spots.sort(key=lambda sp: np.hypot(*sp))
        for z_b in CUP_LOW_Z:
            for spot in spots[:90]:
                q_o, e = kin.ik(tip_for(spot, z_b), plan["q_lift"], down=False, axis=tool_axis(spot))
                if e > 4.0 or bad(world(q_o)):
                    continue
                for roll in POUR_ROLLS:
                    for sgn in (1, -1):
                        q_p = q_o.copy(); q_p[4] += sgn * roll
                        if not lo_r + 3 <= q_p[4] <= hi_r - 3:
                            continue
                        hit = next((bad(world(q_o + f_ * (q_p - q_o))) for f_ in np.linspace(0.1, 1, 10)
                                    if bad(world(q_o + f_ * (q_p - q_o)))), None)
                        if hit:
                            why_not[hit] = why_not.get(hit, 0) + 1 if isinstance(why_not.get(hit, 0), int) else 1; continue
                        L = world(q_p, lip_t); low = L[np.argmin(L[:, 2])]
                        d_low = float(np.linalg.norm(low[:2] - centre))
                        if d_low > rad - LIP_IN_MM or low[2] - TZ < A.bowl_h + 3:
                            why_not["lip"] = why_not.get("lip", 0) + 1; continue
                        tip_r = float(np.hypot(*kin.fk(q_p)[:2, 3]))
                        score = d_low + 0.15 * tip_r + 0.2 * z_b
                        if best is None or score < best[0]:
                            mouth = world(q_p, np.array([bottom_t + H * axis_t]))[0]
                            best = (score, dict(tilt=tilt, plan=plan, z_b=z_b, spot=spot, q_o=q_o, q_p=q_p, sgn=sgn, roll=roll,
                                                d_low=d_low, low=low, mouth=mouth, tip_r=tip_r, world=world, tip_for=tip_for,
                                                tool_axis=tool_axis, bad=bad))
    if best is None:
        cv2.imwrite(str(OUT / "pour_plan.jpg"), vis)
        print(f"STOP: no pour pose beside the bowl (rejections: {why_not})"); return None
    B = best[1]
    TP = None
    if TILT_POUR and TP0 is not None:                        # already planned before the zone check
        TP, B = TP0, B0; grip_h = TILT_GRIP_H_MM
    elif TILT_POUR:                                          # 29 Nov: cup-tilt pour replaces the roll pour when it plans
        try:
            t_t = time.time()
            plan_t = grasp_for(TILT_GRASP_DEG, cxy, c_, sk, D, TILT_GRIP_H_MM); M_t = cup_model(plan_t, cxy, TZ)
            def world_t(q, pts=M_t["pts_t"]):
                T = kin.fk(q); return T[:3, 3] + (T[:3, :3] @ pts.T).T
            keep_t = rad + BOWL_WALL_MM + SWEEP_CLEAR_MM
            def bad_t(Pw, allow_table=False):
                dh = np.linalg.norm(Pw[:, :2] - centre, axis=1); zz = Pw[:, 2] - TZ
                if ((dh < keep_t) & (zz < A.bowl_h + SWEEP_CLEAR_MM)).any():
                    return "bowl"
                if hits_obstacle(Pw):
                    return "obstacle"
                return None if allow_table or not (zz < TABLE_CLEAR_MM).any() else "table"
            TP = plan_tilt_pour(M_t, centre, rad, TZ, plan_t["q_lift"], lambda P_: bad_t(P_) is not None, world_t)
            print(f"tilt pour: {'OK' if TP else 'none'} ({time.time() - t_t:.1f} s"
                  + (f", start {np.round(TP['start']).tolist()} side {TP['dphi']:+d} deg, cup bottom {TP['z_b']:.0f} mm, "
                     f"tip r <= {TP['tip_r']:.0f})" if TP else ") -> roll pour"), flush=True)
            if TP is not None:
                B = dict(B, tilt=TILT_GRASP_DEG, plan=plan_t, q_o=TP["path"][0], world=world_t, bad=bad_t,
                         tool_axis=lambda xy, t=float(np.degrees(np.arccos(np.clip(-kin.fk(plan_t['q_grasp'])[2, 2], -1, 1)))): tool_axis_t(xy, t),
                         tip_for=None, z_b=TP["z_b"], spot=TP["start"])
                grip_h = TILT_GRIP_H_MM; sk = sk
        except ValueError as e:
            print(f"tilt pour: no {TILT_GRASP_DEG:.0f} deg grasp ({e}) -> roll pour", flush=True)
    plan, world, tip_for, tool_axis = B["plan"], B["world"], B["tip_for"], B["tool_axis"]

    def ik_line(p0, p1, seed, n):                                # straight line, tool tilt kept, whole cup checked
        out, q_ = [], np.array(seed, float)
        for f_ in np.linspace(0, 1, n)[1:]:
            p_ = p0 + f_ * (p1 - p0)
            q_, e_ = kin.ik(p_, q_, down=False, axis=tool_axis(p_[:2]))
            if e_ > 4.0 or np.abs(q_ - (out[-1] if out else seed)).max() > 25 or B["bad"](world(q_)):
                return None
            out.append(q_.copy())
        return np.array(out)
    p_lift = kin.fk_xyz(plan["q_lift"]); p_spot = kin.fk_xyz(B["q_o"])
    z_carry = max(p_lift[2], p_spot[2], TZ + A.bowl_h + SWEEP_CLEAR_MM + 25 + (p_lift[2] - (TZ + 0)) * 0)
    # carry height: the cup bottom clears the rim when crossing; then straight down beside the bowl
    if tip_for is not None:
        z_carry = max(z_carry, tip_for(B["spot"], A.bowl_h + SWEEP_CLEAR_MM + 15)[2])
    else:                                                    # tilt pour: cup bottom clears the rim while crossing
        z_carry = max(z_carry, p_spot[2] + max(0.0, A.bowl_h + SWEEP_CLEAR_MM + 15 - B["z_b"]))
    top = np.array([p_lift[0], p_lift[1], z_carry]); over = np.array([p_spot[0], p_spot[1], z_carry])
    rise = ik_line(p_lift, top, plan["q_lift"], 8)
    across = ik_line(top, over, rise[-1], 14) if rise is not None else None
    down = ik_line(over, p_spot, across[-1], 8) if across is not None else None
    if rise is None or across is None or down is None:
        cv2.imwrite(str(OUT / "pour_plan.jpg"), vis); print("STOP: no clear upright carry (rise / across / down) to the pour spot"); return None
    across = np.vstack([across, down])
    if TP is not None:                                       # tilt pour: fast to the entry tilt, then slowly to 180
        across = np.vstack([across, TP["path"][0]])
        q_over = TP["path"][0].copy()
        i_e = int(np.searchsorted(TP["thetas"], TILT_ENTRY_DEG))
        path = TP["path"][: i_e + 1]; dump_path = TP["path"][i_e:]
    else:
        q_over = across[-1].copy()
        q_p = q_over.copy(); q_p[4] += B["sgn"] * B["roll"]
        path = np.array([q_over + (q_p - q_over) * f_ for f_ in np.linspace(0, 1, 16)])
        dump_path = None
        if B.get("dump"):
            q_d = q_over.copy(); q_d[4] += B["sgn"] * B["dump"]
            dump_path = np.array([q_p + (q_d - q_p) * f_ for f_ in np.linspace(0, 1, 10)])
    sp, dc = B["spot"], B["d_low"]
    cv2.circle(vis, px_of(sp, A.bowl_h, c_, TZ), 8, (0, 165, 255), -1)
    cv2.circle(vis, px_of(B["low"][:2], A.bowl_h, c_, TZ), 6, (255, 0, 255), -1)
    cv2.circle(vis, (int(uc), int(vc)), int(rad_px), (0, 255, 0), 2)
    cv2.putText(vis, f"{arm}: tilt {B['tilt']:.0f}, cup bottom {B['z_b']:.0f} mm beside bowl, roll {B['sgn'] * B['roll']:+.0f}",
                (10, 470), 0, 0.5, (0, 0, 0), 2)
    cv2.imwrite(str(OUT / "pour_plan.jpg"), vis)
    if TP is not None:
        print(f"POUR PLAN (cup tilt): {arm} arm side-grasps at {grip_h:.0f} mm, tool tilt {B['tilt']:.0f}; carries upright at "
              f"{z_carry - TZ:.0f} mm to the start beside the bowl {np.round(TP['start']).tolist()} (cup bottom {TP['z_b']:.0f} mm); "
              f"turns about a fixed pivot {np.round(TP['pivot'] - np.r_[0, 0, TZ]).tolist()} (arc aimed so 180 deg would be centred "
              f"on the bowl): fast to {TILT_ENTRY_DEG:.0f} deg, slowly to {TILT_END_DEG:.0f} deg; lip at the end "
              f"{np.linalg.norm(TP['lip_end'][:2] - centre):.0f} mm from the bowl centre, {TP['lip_end'][2] - TZ:.0f} mm high", flush=True)
    else:
      print(f"POUR PLAN (upright, beside the bowl): {arm} arm side-grasps at {grip_h:.0f} mm, tool tilt {B['tilt']:.0f}; carries "
          f"upright over at {z_carry - TZ:.0f} mm, down beside the bowl to cup bottom {B['z_b']:.0f} mm at "
          f"{np.round(sp).tolist()} (tip r {B['tip_r']:.0f}); rolls {B['sgn'] * B['roll']:+.0f} deg (then slowly to {(B['sgn'] * B['dump']) if B.get('dump') else 0:+.0f}) -> lowest lip point "
          f"{dc:.0f} mm from the bowl centre (radius {rad:.0f}), {B['low'][2] - TZ:.0f} mm high", flush=True)
    return dict(arm=arm, plan=plan, skill=sk, rise=rise, across=across, q_over=q_over, pour_path=path, dump_path=dump_path, put_back="backout",
                zone=(zone.tolist() if zone is not None else None),
                log={"arm": arm, "pose": "upright", "cup_xy": cxy.tolist(), "cup_d": D, "grip_h": grip_h, "tilt": B["tilt"],
                     "spot": sp.tolist(), "cup_bottom_z": B["z_b"], "roll": B["sgn"] * B["roll"],
                     "mouth_at_pour": B["mouth"].tolist(), "lip_low_at_pour": B["low"].tolist(), "mouth_to_bowl_centre_mm": dc,
                     "bowl_centre": centre.tolist(), "bowl_radius": rad, "carry_z": float(z_carry - TZ),
                     "dump": (B["sgn"] * B["dump"]) if B.get("dump") else None},
                what=(f"cup arc to {TILT_ENTRY_DEG:.0f} deg, then slowly to {TILT_END_DEG:.0f} deg" if TP is not None else
                      f"wrist roll {B['sgn'] * B['roll']:+.0f} deg" + (f", then slowly to {B['sgn'] * B['dump']:+.0f}" if B.get("dump") else "")),
                tilt_pour=TP is not None)

# ------------------------------------------------------------------------------------------------ 29 Nov pour library
# IK is ~48 ms per pose on the Orin, so searching pour poses live takes minutes. The pouring arm's "cup upright,
# beside the bowl" poses are solved ONCE offline (--build-library, no motion) on a grid of cup spots x cup heights x
# tool tilts. Live, every library pose is re-checked with FORWARD kinematics only, using the ACTUAL grasp of the cup
# seen now (T_tool_cylinder from the live grasp plan) and the bowl seen now: lip inside the rim, whole cylinder clear
# of bowl and table through the roll. The same numbers give the shaded reach zones (where the bowl / cup may stand).
LIB_FILE = HERE / "pour_library.npz"
LEFT_DRAG_R = (180.0, 340.0)    # bowl centre distance from the LEFT arm base that the left arm can drag / hold


def cup_model(plan, cxy, TZ):
    """T_tool_cylinder from a grasp plan: cylinder sample points + lip ring in the TOOL frame (rigid grasp)."""
    H, Rc = A.cup_h, A.cup_d / 2
    Tg = kin.fk(plan["q_grasp"]); tip0, Rg = Tg[:3, 3], Tg[:3, :3]
    cup_c = np.array([cxy[0], cxy[1], TZ])
    bottom_t = Rg.T @ (cup_c - tip0); axis_t = Rg.T @ np.array([0, 0, 1.0])
    e1 = Rg.T @ np.array([1.0, 0, 0]); e2 = Rg.T @ np.array([0, 1.0, 0])
    ang = np.linspace(0, 2 * np.pi, 12, endpoint=False); ring = np.c_[np.cos(ang), np.sin(ang)] * Rc
    pts_t = np.vstack([bottom_t + z_ * axis_t + ring[:, :1] * e1 + ring[:, 1:] * e2 for z_ in np.linspace(0, H, 7)])
    return dict(pts_t=pts_t, lip_t=pts_t[-12:], bottom_t=bottom_t, axis_t=axis_t, tool_off=tip0 - cup_c,
                az0=float(np.arctan2(cxy[1], cxy[0])))


def grasp_for(tilt, cxy, c_, sk, D, grip_h):
    rock = {"shape": "cylinder", "id": "pour_cup", "size": "large", "style": "low_side", "grasp": {"style": "low_side"},
            "x_mm": float(cxy[0]), "y_mm": float(cxy[1]), "approach_tilt_deg": tilt, "width_mm": D, "grip_h_mm": grip_h}
    return execute.plan_pick(rock, sk, c_)


def tool_axis_t(xy, tilt):
    u = np.asarray(xy, float) / np.linalg.norm(xy); t = np.radians(tilt)
    return np.array([u[0] * np.sin(t), u[1] * np.sin(t), -np.cos(t)])


def build_library(cup, cal, tz, skill):
    arm = A.arm or "right"; c_, TZ = cal[arm], tz[arm]
    cxy = np.array(cup["fit"][arm]["xy"], float); grip_h = min(max(20.0, GRIP_FRAC * A.cup_h), A.cup_h - 20.0)
    sk = json.loads(json.dumps(skill)); sk["gripper"]["open"] = max(sk["gripper"]["open"], JAW_OPEN_FOR_CUP)
    rows, t0 = [], time.time()
    for tilt in POUR_TILTS:
        plan = grasp_for(tilt, cxy, c_, sk, A.cup_d, grip_h); M = cup_model(plan, cxy, TZ)
        for z_b in CUP_LOW_Z:
            seed = np.array(plan["q_lift"], float)
            for az in np.radians(np.arange(-25, 95, 3.5)):
                q_prev = seed
                for r in np.arange(200, POUR_SPOT_MAX_R + 1, 15):
                    sp = np.array([r * np.cos(az), r * np.sin(az)])
                    d_ = az - M["az0"]; c, s_ = np.cos(d_), np.sin(d_); o = M["tool_off"]
                    tip = np.array([sp[0], sp[1], TZ + z_b]) + [c * o[0] - s_ * o[1], s_ * o[0] + c * o[1], o[2]]
                    q, e = kin.ik(tip, q_prev, down=False, axis=tool_axis_t(sp, tilt), iters=120)
                    if e <= 4.0:
                        rows.append([tilt, z_b, sp[0], sp[1], *q]); q_prev = q
        print(f"  tilt {tilt:.0f}: {len(rows)} poses so far ({time.time() - t0:.0f} s)", flush=True)
    L = np.array(rows, float)
    np.savez(LIB_FILE, poses=L, arm=arm, cup_xy=cxy, made=time.strftime("%Y-%m-%d %H:%M:%S"),
             dims=np.array([A.cup_h, A.cup_d, A.bowl_h, A.bowl_d]))
    print(f"LIBRARY: {len(L)} upright poses -> {LIB_FILE.name} ({time.time() - t0:.0f} s)", flush=True)


def lib_candidates(models, TZ):
    """Every library pose x roll: final lowest-lip point + the pose itself (FK only). models: tilt -> cup_model."""
    Z = np.load(LIB_FILE); L = Z["poses"]
    lo_r, hi_r = np.rad2deg(kin.LIMITS["wrist_roll"])
    out = []
    for row in L:
        tilt, z_b, q_o = row[0], row[1], row[4:9]
        M = models.get(float(tilt))
        if M is None:
            continue
        T0 = kin.fk(q_o); up = T0[:3, 3] + (T0[:3, :3] @ M["pts_t"].T).T
        if (up[:, 2] - TZ < TABLE_CLEAR_MM).any():
            continue
        for roll in POUR_ROLLS:
            for sgn in (1, -1):
                q_p = q_o.copy(); q_p[4] += sgn * roll
                if not lo_r + 3 <= q_p[4] <= hi_r - 3:
                    continue
                T = kin.fk(q_p); lip = T[:3, 3] + (T[:3, :3] @ M["lip_t"].T).T; low = lip[np.argmin(lip[:, 2])]
                for dump in POUR_DUMP_ROLLS:                     # 29 Nov: slow dump roll after the main roll
                    q_d = q_o.copy(); q_d[4] += sgn * dump
                    if not lo_r + 3 <= q_d[4] <= hi_r - 3:
                        continue
                    Td = kin.fk(q_d); lip_d = Td[:3, 3] + (Td[:3, :3] @ M["lip_t"].T).T; low_d = lip_d[np.argmin(lip_d[:, 2])]
                    out.append(dict(tilt=float(tilt), z_b=float(z_b), q_o=q_o, q_p=q_p, q_d=q_d, sgn=sgn, roll=roll, dump=dump,
                                    low=low, low_d=low_d, up_xy=up[:, :2].mean(0), tip_r=float(np.hypot(*T[:2, 3]))))
                    break
    return out


OBSTACLES = []                  # (xy in the pouring arm frame, radius mm): e.g. the left finger holding the bowl
_LIB_CACHE = {}                 # arm -> {models, plans, cands} from the last plan_upright (same cup)


def hits_obstacle(P_):
    return any((np.linalg.norm(P_[:, :2] - np.asarray(o_xy), axis=1) < o_r).any() for o_xy, o_r in OBSTACLES)


def sweep_ok(c, M, centre, rad, TZ):
    keep_out = rad + BOWL_WALL_MM + SWEEP_CLEAR_MM
    q_end = c.get("q_d", c["q_p"])
    for f_ in np.linspace(0, 1, 15):
        T = kin.fk(c["q_o"] + f_ * (q_end - c["q_o"])); P_ = T[:3, 3] + (T[:3, :3] @ M["pts_t"].T).T
        dh = np.linalg.norm(P_[:, :2] - centre, axis=1); zz = P_[:, 2] - TZ
        if ((dh < keep_out) & (zz < A.bowl_h + SWEEP_CLEAR_MM)).any() or (zz < TABLE_CLEAR_MM).any() or hits_obstacle(P_):
            return False
    return True


def best_for_bowl(cands, models, centre, rad, TZ, exact=True):
    """Best pour pose for a bowl centred at `centre` (arm mm): lip inside, cup beside (not in) the bowl, swept clear."""
    keep_out = rad + BOWL_WALL_MM + SWEEP_CLEAR_MM + A.cup_d / 2
    ok = []
    for c in cands:
        d_low = float(np.linalg.norm(c["low"][:2] - centre))
        if d_low > rad - LIP_IN_MM or c["low"][2] - TZ < A.bowl_h + 3:
            continue
        if "low_d" in c:                                     # the dumping lip stays inside the rim too
            if float(np.linalg.norm(c["low_d"][:2] - centre)) > rad - LIP_IN_MM or c["low_d"][2] - TZ < A.bowl_h + 3:
                continue
        if np.linalg.norm(c["up_xy"] - centre) < keep_out:
            continue
        ok.append((d_low + 0.15 * c["tip_r"] + 0.2 * c["z_b"], d_low, c))
    ok.sort(key=lambda o: o[0])
    if not exact:
        return ok[0] if ok else None
    for sc, d_low, c in ok[:40]:
        if sweep_ok(c, models[c["tilt"]], centre, rad, TZ):
            return sc, d_low, c
    return None


def reach_zones(cands, models, cup_xy, rad, TZ, cal, tz, arm, step=10.0):
    """Bowl-centre grid (pouring arm mm) where a pour works (FK approx.) AND the left arm can drag/hold the bowl."""
    other = "left" if arm == "right" else "right"
    P = {a: np.asarray(cal[a]["P_mm_to_px"], float) for a in cal}
    lows = np.array([c["low"] for c in cands]); ups = np.array([c["up_xy"] for c in cands])
    good_lip = lows[:, 2] - TZ >= A.bowl_h + 3
    keep_out = rad + BOWL_WALL_MM + SWEEP_CLEAR_MM + A.cup_d / 2
    zone = []
    for x in np.arange(80, 460, step):
        for y in np.arange(-150, 520, step):
            b = np.array([x, y])
            if np.linalg.norm(b - cup_xy) < rad + A.cup_d / 2 + 20:
                continue
            h = P[arm] @ [x, y, TZ + A.bowl_h, 1.0]; u, v = h[:2] / h[2]
            bl = np.array(perceive.to_mm_z(u, v, tz[other] + A.bowl_h, cal[other]))
            if not LEFT_DRAG_R[0] <= np.hypot(*bl) <= LEFT_DRAG_R[1]:
                continue
            m = good_lip & (np.linalg.norm(lows[:, :2] - b, axis=1) <= rad - LIP_IN_MM) & (np.linalg.norm(ups - b, axis=1) >= keep_out)
            if m.any():
                zone.append(b)
    return np.array(zone)


def draw_zones(vis, zone, cal, arm, TZ, step=10.0, cup_zone=True):
    P = np.asarray(cal[arm]["P_mm_to_px"], float)
    over = vis.copy()

    def px(x, y, z):
        h = P @ [x, y, z, 1.0]; return h[:2] / h[2]
    for b in zone:                                                    # bowl-centre zone (green), on the table plane
        q = [px(b[0] + dx, b[1] + dy, TZ) for dx, dy in ((-step / 2, -step / 2), (step / 2, -step / 2), (step / 2, step / 2), (-step / 2, step / 2))]
        cv2.fillConvexPoly(over, np.array(q, np.int32), (0, 200, 0))
    if cup_zone:                                                      # cylinder graspable zone (blue): REACH_MM ring
        for x in np.arange(-100, 420, 10.0):
            for y in np.arange(-300, 420, 10.0):
                if execute.REACH_MM[0] + 20 <= np.hypot(x, y) <= execute.REACH_MM[1] - 10:
                    u, v = px(x, y, TZ)
                    if 0 <= u < vis.shape[1] and 160 <= v < vis.shape[0]:
                        cv2.circle(over, (int(u), int(v)), 2, (255, 120, 0), -1)
    cv2.addWeighted(over, 0.35, vis, 0.65, 0, vis)


# ------------------------------------------------------------------------------------------------ 29 Nov cup-tilt pour
# User 29 Nov: "at ~100 deg it should be pouring into the bowl; fully upside down it should hang perfectly over the
# CENTRE of the bowl". A wrist ROLL about the 60-70 deg tilted tool axis can never turn the cup upside down (max tilt
# = 2 x the angle between cup and roll axis, ~120-140 deg). So the pour is planned on the CUP itself: for each tilt
# theta (cup axis = cos(theta) z + sin(theta) d, d = towards the bowl centre) all 5 joints are solved (numeric DLS on
# FK) so the MOUTH CENTRE follows: upright start beside the bowl -> just inside the rim at TILT_ENTRY_DEG -> over the
# bowl centre, TILT_END_Z_MM above the rim, at 180 deg. Whole cylinder checked against bowl / table / holding gripper.
TILT_POUR = True                # 29 Nov user: cup tilt pour (100 deg into the bowl, 180 deg inverted over the centre)
TILT_GRASP_DEG = 80.0           # needs a near-horizontal side grasp ...
TILT_GRASP_TRY = (80.0, 75.0, 70.0)   # 29 Nov: cup at r 270 -> 80 not reachable, 75/70 are
TILT_GRIP_H_MM = 75.0           # ... higher on the cup (offline IK: only this reaches 180 deg; 60-70 deg grasps stop at 66-90)
TILT_ENTRY_DEG = 70.0           # 29 Nov user: fast to here (rice starts to flow ~65-70 deg with the cup 1/3 full) ...
TILT_END_DEG = 125.0            # ... then slowly to 120-130 deg (user: NOT 180; 180 only defines the arc, see below)
TILT_ARC_TO_DEG = 180.0         # the arc is a rotation about a fixed pivot chosen so that AT 180 the inverted cylinder
                                # would hang centred over the bowl (user: "if it did 180 it would be perfect centre")
TILT_LIP_FROM_DEG = 65.0        # from this tilt on, the lowest lip point must be inside the rim (rice flowing)
TILT_LIP_IN_MM = 12.0           # 8 -> 12: the arm sags a few mm with the 150 g cup
CUP_PAYLOAD_G = 150.0           # 29 Nov user: cylinder ~150 g total with the rice
ARC_JAW_DOT_MAX = 0.5           # the arc's rotation axis must be ACROSS the jaw axis (|n . jaw| <= 0.5): pads resist
                                # that strongly; a rotation ABOUT the jaw axis is held by pad friction only -> cup slips
TILT_STEP_DEG = 6.0
TILT_ENTRY_IN_MM = 18.0         # mouth centre this far inside the rim at the entry tilt
TILT_ENTRY_Z_MM = 40.0          # ... and this far above the rim
TILT_END_Z_MM = 30.0            # inverted: cup mouth this far above the bowl rim, centred on the bowl
TILT_SLOW_DEG_S = 8.0           # 70 -> 125: slow (150 g cup)
TILT_FAST_DEG_S = 20.0
CARRY_DEG_S = 15.0              # upright carry with the 150 g cup (was 20)


def ik_cup(M, mouth, axis, seed, iters=60):
    """Joints putting the cup MOUTH centre at `mouth` (mm) with the cup axis (bottom -> mouth) along `axis`."""
    lo = np.rad2deg([kin.LIMITS[j][0] for j in kin.JOINTS]); hi = np.rad2deg([kin.LIMITS[j][1] for j in kin.JOINTS])
    mt = M["bottom_t"] + A.cup_h * M["axis_t"]

    def res(q):
        T = kin.fk(q); m = T[:3, 3] + T[:3, :3] @ mt; a = T[:3, :3] @ M["axis_t"]
        return np.r_[m - mouth, 120.0 * (a - axis)]
    q = np.clip(np.asarray(seed, float), lo + 1, hi - 1); r = res(q)
    for _ in range(iters):
        if np.linalg.norm(r[:3]) < 1.0 and np.linalg.norm(r[3:]) < 2.0:
            break
        Jm = np.zeros((6, 5))
        for k in range(5):
            dq = np.zeros(5); dq[k] = 0.3
            Jm[:, k] = (res(q + dq) - r) / 0.3
        step = np.linalg.solve(Jm.T @ Jm + 0.5 * np.eye(5), -Jm.T @ r)
        step = np.clip(step, -8, 8)
        q = np.clip(q + step, lo + 1, hi - 1); r = res(q)
    ang = float(np.degrees(np.arcsin(min(1.0, np.linalg.norm(r[3:]) / 120.0))))
    return q, float(np.linalg.norm(r[:3])), ang


def smooth01(t):
    t = float(np.clip(t, 0, 1)); return t * t * (3 - 2 * t)


def plan_tilt_pour(M, centre, rad, TZ, seed, bad, world, arm_r_max=POUR_SPOT_MAX_R + 30):
    """29 Nov user: the cup turns about ONE fixed horizontal pivot, placed halfway between the upright cup centre at the
    start and the centre the inverted cup would have over the bowl (mouth TILT_END_Z_MM over the rim, axis through the
    bowl centre) -> continuing the arc to 180 deg would hang it centred over the bowl. The pour stops at TILT_END_DEG.
    Search: start direction around the bowl x distance x cup height; every 6 deg all 5 joints solved for the cup
    centre + axis; whole cylinder clear; from TILT_LIP_FROM_DEG the lowest lip point inside the rim."""
    H = A.cup_h; z_up = np.array([0, 0, 1.0])
    c = np.asarray(centre, float)
    best = None; tried = 0
    base_dir = -c / np.linalg.norm(c)                                  # bowl -> pouring arm base
    mid_t = M["bottom_t"] + 0.5 * H * M["axis_t"]
    lo = np.rad2deg([kin.LIMITS[j][0] for j in kin.JOINTS]); hi = np.rad2deg([kin.LIMITS[j][1] for j in kin.JOINTS])

    def ik_mid(cen, axis, seed_):                                     # cup MIDDLE + axis (ik_cup solves the mouth)
        return ik_cup(M, cen + 0.5 * H * axis, axis, seed_)
    for dphi in (90, -90, 75, -75, 105, -105, 60, -60, 120, -120, 0):
        a_ = np.radians(dphi)
        u = np.array([np.cos(a_) * base_dir[0] - np.sin(a_) * base_dir[1], np.sin(a_) * base_dir[0] + np.cos(a_) * base_dir[1]])
        d = -u; d3 = np.r_[d, 0.0]; n = np.cross(z_up, d3)               # tip towards d: rotation axis n = z x d
        for Ds in (rad + BOWL_WALL_MM + SWEEP_CLEAR_MM + A.cup_d / 2 + 4, rad + 55, rad + 70):
            S = c + u * Ds
            if np.hypot(*S) > arm_r_max:
                continue
            for z_b in (25.0, 45.0, 65.0):
                tried += 1
                S3 = np.r_[S, TZ + z_b + H / 2]
                C3 = np.r_[c, TZ + A.bowl_h + TILT_END_Z_MM + H / 2]
                Pv = (S3 + C3) / 2.0
                q, e, ea = ik_mid(S3, z_up, seed)
                if e > 4 or ea > 4 or bad(world(q)):
                    continue
                jaw = kin.fk(q)[:3, 0]
                if abs(float(n @ jaw)) > ARC_JAW_DOT_MAX:              # would rotate the cup ABOUT the jaw axis -> slip
                    continue
                path, th = [q], [0.0]; ok = True; lip_end = None
                for t in np.arange(TILT_STEP_DEG, TILT_END_DEG + 0.1, TILT_STEP_DEG):
                    tr = np.radians(t)
                    R = np.cos(tr) * np.eye(3) + np.sin(tr) * np.array([[0, -n[2], n[1]], [n[2], 0, -n[0]], [-n[1], n[0], 0]]) \
                        + (1 - np.cos(tr)) * np.outer(n, n)
                    cen = Pv + R @ (S3 - Pv); ax = R @ z_up
                    q, e, ea = ik_mid(cen, ax, path[-1])
                    if e > 4 or ea > 4 or np.abs(q - path[-1]).max() > 20 or bad(world(q)):
                        ok = False; break
                    if t >= TILT_LIP_FROM_DEG:                         # rice flowing: lip inside the rim, above it
                        T = kin.fk(q); L = T[:3, 3] + (T[:3, :3] @ M["lip_t"].T).T; low = L[np.argmin(L[:, 2])]
                        if np.linalg.norm(low[:2] - c) > rad - TILT_LIP_IN_MM or low[2] - TZ < A.bowl_h + 3:
                            ok = False; break
                        lip_end = low
                    path.append(q); th.append(float(t))
                if not ok:
                    continue
                P_ = np.array(path); tip_r = max(float(np.hypot(*kin.fk(q_)[:2, 3])) for q_ in P_)
                travel = float(np.abs(np.diff(P_, axis=0)).sum())
                score = tip_r + 0.1 * travel
                if best is None or score < best["score"]:
                    best = dict(path=P_, thetas=np.array(th), start=S, d=d, z_b=z_b, dphi=dphi, Ds=Ds, score=score,
                                tip_r=tip_r, travel=travel, mouth_end=C3 - np.r_[0, 0, H / 2], pivot=Pv, lip_end=lip_end)
        if best is not None:
            break                                                      # first working direction is enough
    if best is not None:
        best["tried"] = tried
    return best


# ------------------------------------------------------------------------------------------------ 29 Nov --inspect
REF_POINTS = [  # key, label, physical height of what is clicked (mm above the table; None = table)
    ("1", "P1 cup mouth centre", "cup_h"), ("2", "P2 cup grasp point", "grip_h"), ("3", "P3 bowl rim centre", "bowl_h"),
    ("4", "P4 rice entry target", "bowl_h"), ("5", "P5 bowl lip grasp", "bowl_h"),
    ("6", "cup rim end A", "cup_h"), ("7", "cup rim end B", "cup_h"), ("8", "bowl rim end A", "bowl_h"),
    ("9", "bowl rim end B", "bowl_h"), ("0", "safe intermediate region", None), ("d", "pour direction (from P1)", "cup_h")]


def read_joints_readonly(arm):
    """Present joint positions WITHOUT touching torque or settings (opens the bus, reads, closes, torque unchanged)."""
    try:
        from lerobot.robots.so_follower import SOFollower, SOFollowerRobotConfig
        port, aid = two_arm.PORTS[arm]
        f = SOFollower(SOFollowerRobotConfig(port=port, id=aid))
        f.bus.connect()
        try:
            pos = f.bus.sync_read("Present_Position")
        finally:
            f.bus.disconnect(disable_torque=False)
        return {k: round(float(v), 2) for k, v in pos.items()}
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"[:200]}


def inspect_mode():
    """NO MOTION. Capture, auto-detect + plan (dry), click reference points, save. Keys: 1-5 P1..P5, 6-9 rim ends,
    0 safe region, d pour direction, then click; u = undo the selected label, s = save, q = save + quit."""
    import hashlib, tkinter as tk
    from PIL import Image, ImageTk
    ts = time.strftime("%Y%m%d_%H%M%S"); out = OUT / f"inspect_{ts}"; out.mkdir(parents=True, exist_ok=True)
    cal = {a: two_arm.calib(a) for a in ("right", "left")}; cal_all.update(cal)
    tz = {a: execute.table_z(cal[a]) for a in cal}
    cam = cams.Cams.start(("top", "right_wrist", "left_wrist")); atexit.register(cam.stop)
    full = cam.fresh_full("top", settle_frames=4); t_cap = time.time()
    img = cv2.resize(full, (640, 480), interpolation=cv2.INTER_AREA)
    wr = {w: cam.fresh(w, settle_frames=2) for w in ("right_wrist", "left_wrist")}
    joints = {a: read_joints_readonly(a) for a in ("right", "left")}
    print("joints (read only):", json.dumps(joints), flush=True)
    bowl, cup, why = find_scene(img)
    vis = img.copy(); plan_log = None
    if bowl is not None:
        cs, _ = cv2.findContours(bowl.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, cs, -1, (255, 255, 0), 1)
    if cup is not None:
        for nm, f_, col in (("cup", cup["fit"]["right"], (0, 255, 0)), ("bowl", cup["bowl_fit"]["right"], (0, 200, 0))):
            sil = cyl_silhouette(np.asarray(cal["right"]["P_mm_to_px"], float), f_["xy"], tz["right"], f_["h"], f_["d"] / 2, img.shape[:2])
            cs, _ = cv2.findContours(sil.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(vis, cs, -1, col, 1)
            cv2.circle(vis, tuple(int(round(x)) for x in f_["top_px"]), 3, (255, 0, 255), -1)
            cv2.circle(vis, tuple(int(round(x)) for x in f_["base_px"]), 3, (0, 200, 255), -1)
        skill = json.loads((HERE / "skill.json").read_text())
        try:
            J = plan_upright(img, vis, bowl, cup, cal, tz, skill)
            plan_log = (J["log"] if "log" in J else {"need_drag": J["need_drag"]}) if J else {"plan": "STOP (see console)"}
        except Exception as e:
            plan_log = {"plan_error": repr(e)}
        if plan_log and "mouth_at_pour" in plan_log:
            c_, TZ = cal[plan_log["arm"]], tz[plan_log["arm"]]
            a_ = tuple(int(round(x)) for x in cup["fit"][plan_log["arm"]]["top_px"])
            b_ = px_of(np.array(plan_log["mouth_at_pour"][:2]), A.bowl_h, c_, TZ)
            cv2.arrowedLine(vis, a_, b_, (255, 0, 255), 1, tipLength=0.08)
    # full-res display: the original + the 640 overlay drawings scaled up
    k = full.shape[1] / 640.0
    over = (vis != img).any(-1)
    big_vis = cv2.resize(vis, (full.shape[1], full.shape[0]), interpolation=cv2.INTER_NEAREST)
    big_m = cv2.resize(over.astype(np.uint8), (full.shape[1], full.shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)
    base = full.copy(); base[big_m] = big_vis[big_m]
    heights = {"cup_h": A.cup_h, "grip_h": min(max(20.0, GRIP_FRAC * A.cup_h), A.cup_h - 20.0), "bowl_h": A.bowl_h}
    pts, sel = {}, ["1"]
    names = {k_: (lab, h_) for k_, lab, h_ in REF_POINTS}
    disp_scale = 0.75

    def annotated():
        a_ = base.copy()
        for k_, (u, v) in pts.items():
            col = (0, 0, 255) if k_ in "12345" else (255, 128, 0)
            cv2.drawMarker(a_, (int(u), int(v)), col, cv2.MARKER_CROSS, 22, 2)
            cv2.putText(a_, names[k_][0].split(" ")[0] if k_ in "12345" else names[k_][0], (int(u) + 8, int(v) - 8), 0, 0.6, col, 2)
        if "1" in pts and "4" in pts:                                 # dotted line P1 -> P4
            p1, p4 = np.array(pts["1"], float), np.array(pts["4"], float)
            for f_ in np.linspace(0, 1, 40)[::2]:
                cv2.circle(a_, tuple((p1 + f_ * (p4 - p1)).astype(int)), 2, (0, 0, 255), -1)
        if "1" in pts and "d" in pts:
            cv2.arrowedLine(a_, tuple(map(int, pts["1"])), tuple(map(int, pts["d"])), (255, 0, 0), 2, tipLength=0.1)
        return a_

    def to_mm(k_, u, v):
        h_ = heights.get(names[k_][1], 0.0) if names[k_][1] else 0.0
        return {a: np.round(perceive.to_mm_z(u / k, v / k, tz[a] + h_, cal[a]), 1).tolist() for a in cal} | {"z_mm": h_}

    def save():
        ann = annotated()
        cv2.imwrite(str(out / "top_full.png"), full); cv2.imwrite(str(out / "top_640.png"), img)
        cv2.imwrite(str(out / "top_annotated.png"), ann)
        for w, im in wr.items():
            cv2.imwrite(str(out / f"{w}.jpg"), im)
        fp = {a: hashlib.sha256((HERE / CAL[a]).read_bytes()).hexdigest()[:16] for a in CAL}
        ref = {k_: {"label": names[k_][0], "px_full": [round(u, 1), round(v, 1)], "px_640": [round(u / k, 1), round(v / k, 1)],
                    "mm": to_mm(k_, u, v)} for k_, (u, v) in pts.items()}
        auto = {}
        if cup is not None:
            auto = {"cup": {a: {kk: vv for kk, vv in cup["fit"][a].items()} for a in cal},
                    "bowl": {a: dict(cup["bowl_fit"][a]) for a in cal}}
        cmp_ = {}
        if cup is not None:                                     # clicked vs automatic (same physical height, right frame)
            for k_, ref_xy in (("1", cup["fit"]["right"]["xy"]), ("3", cup["bowl_fit"]["right"]["xy"])):
                if k_ in ref:
                    cmp_[names[k_][0]] = round(float(np.hypot(*(np.array(ref[k_]["mm"]["right"]) - ref_xy))), 1)
        doc = {"time": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t_cap)), "saved": time.strftime("%Y-%m-%d %H:%M:%S"),
               "resolution_full": [full.shape[1], full.shape[0]], "resolution_work": [640, 480],
               "calib_fingerprint_sha256_16": fp, "calib_files": CAL, "table_z": tz, "joints_readonly": joints,
               "dimensions_mm": {"cup_h": A.cup_h, "cup_d": A.cup_d, "bowl_h": A.bowl_h, "bowl_d": A.bowl_d,
                                 "grip_h": heights["grip_h"]},
               "points": ref, "auto": auto, "clicked_vs_auto_mm": cmp_, "plan": plan_log, "detection": why}
        json.dump(doc, open(out / "refpoints.json", "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
        print(f"SAVED {out} (points {list(pts)}; clicked vs auto mm {cmp_})", flush=True)
        return cmp_

    root = tk.Tk(); root.title("POUR INSPECT (no motion) - 1-5 / 6-9 / 0 / d select, click, u undo, s save, q save+quit")
    cv_ = tk.Canvas(root, width=int(full.shape[1] * disp_scale), height=int(full.shape[0] * disp_scale)); cv_.pack()
    info = tk.Label(root, font=("Sans", 12), anchor="w", justify="left"); info.pack(fill="x")
    st = {"quit": False, "msg": ""}

    def redraw():
        a_ = cv2.resize(annotated(), (int(full.shape[1] * disp_scale), int(full.shape[0] * disp_scale)))
        im = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(a_, cv2.COLOR_BGR2RGB)))
        cv_.delete("all"); cv_.create_image(0, 0, anchor="nw", image=im); cv_.image = im
        todo = [names[k_][0] for k_ in "12345" if k_ not in pts]
        info.configure(text=f"selected: [{sel[0]}] {names[sel[0]][0]}   |   still needed: {', '.join(todo) or 'none (s = save)'}\n"
                            f"{st['msg']}")

    def click(ev):
        u, v = ev.x / disp_scale, ev.y / disp_scale
        pts[sel[0]] = (u, v)
        mm = to_mm(sel[0], u, v)
        st["msg"] = f"{names[sel[0]][0]}: px ({u:.0f},{v:.0f}) -> right {mm['right']} mm, left {mm['left']} mm at z {mm['z_mm']:.0f}"
        nxt = [k_ for k_ in "12345" if k_ not in pts]
        if sel[0] in "12345" and nxt:
            sel[0] = nxt[0]
        redraw()

    def key(ev):
        c = (ev.char or "").lower()
        if c in names:
            sel[0] = c
        elif c == "u":
            pts.pop(sel[0], None)
        elif c == "s":
            st["msg"] = f"saved, clicked vs auto mm: {save()}"
        elif c == "q":
            save(); st["quit"] = True
        redraw()
    cv_.bind("<Button-1>", click); root.bind("<Key>", key)
    root.protocol("WM_DELETE_WINDOW", lambda: st.update(quit=True))
    redraw()
    while not st["quit"]:
        try:
            root.update()
        except tk.TclError:
            break
        time.sleep(0.03)
    try: root.destroy()
    except Exception: pass
    print(f"INSPECT done: {out}", flush=True)


CAL = {"right": "calib.json", "left": "calib_left.json"}


def main():
    if A.inspect:
        return inspect_mode()
    if A.build_library:                                   # offline, NO motion: solve the pouring arm's upright poses once
        cal = {a: two_arm.calib(a) for a in ("right", "left")}; tz = {a: execute.table_z(cal[a]) for a in cal}
        cam = cams.Cams.start(("top",)); atexit.register(cam.stop)
        time.sleep(1.5)                                   # camera auto-exposure settles
        for _ in range(3):
            bowl, cup, why = find_scene_geo(cam.fresh("top", settle_frames=4), cal, tz)
            if cup is not None:
                break
        if cup is None:
            print(f"STOP: {why}"); return
        return build_library(cup, cal, tz, json.loads((HERE / "skill.json").read_text()))
    cal = {"right": json.loads((HERE / "calib.json").read_text()), "left": json.loads((HERE / "calib_left.json").read_text())}
    cal_all.update(cal)
    skill = json.loads((HERE / "skill.json").read_text())
    cam = cams.Cams.start(("top", "right_wrist", "left_wrist") if (A.look or not A.dry) else ("top",)); atexit.register(cam.stop)
    time.sleep(1.5)                                       # 29 Nov: first frames are still adjusting exposure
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
    if A.look:
        return look_mode(cup, cal, tz, skill, cam)
    if cup["pose"] == "upright":
        J = plan_upright(img, vis, bowl, cup, cal, tz, skill)
        if J is not None and A.right_only:                  # 29 Nov user: right arm only, no left-arm logic
            if "need_drag" in J:
                print(f"STOP (right only): bowl out of the pour zone -> move it {np.linalg.norm(np.subtract(J['need_drag'], J['bowl_centre'])):.0f} mm "
                      f"to {np.round(J['need_drag']).tolist()} ({J['arm']} frame), see logs/pour/pour_plan.jpg (green zone)", flush=True)
                return
            OBSTACLES.clear()
            return run_live(J, cam)
        if J is not None and A.option == 2:                 # option 2 (= the 03:16 run): push if needed, lip try / finger
            Jd = J if "need_drag" in J else dict(arm=J["arm"], rad=J["log"]["bowl_radius"], zone=J.get("zone") or [J["log"]["bowl_centre"]],
                                                  bowl_centre=J["log"]["bowl_centre"], need_drag=J["log"]["bowl_centre"])
            return run_bowl_push_and_pour(Jd, cup, cal, tz, skill, cam, img)
        if J is not None and "need_drag" in J:              # option 1, bowl out of reach: other arm pushes it in first
            return run_bowl_push_and_pour(J, cup, cal, tz, skill, cam, img)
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



# ------------------------------------------------------------------------------------------------ 29 Nov bowl push
# User 29 Nov: the official bowl spot is out of the pouring arm's reach -> the OTHER arm makes the "minor adjustment":
# closed jaws = a finger, low against the bowl's OUTER wall on the far side, pushes it in short straight strokes into
# the green zone, top-camera re-check after each stroke; then the finger rests on the wall on its own side (stabilise)
# while the pouring arm pours, and leaves after the cup is back.
PUSH_Z_MM = 18.0                # finger tip over the table while pushing (bowl wall 50 mm)
PUSH_GAP_MM = 15.0              # start this far from the wall
FINGER_R_MM = 14.0              # closed jaws: half width around the tip
PUSH_MAX_STROKE = 120.0
PUSH_DEG_S = 15.0
SAFE_Z_MM = 100.0               # finger height when moving above the table near the bowl
HOLD_IN_MM = 2.0                # hold: finger this far into the wall line (light contact)
PUSH_MAX_STROKES = 5


def xy_to_other(xy, z_h, cal, tz, frm, to):
    """Arm frame -> other arm frame through the camera (both calibrations see the same pixel)."""
    P = np.asarray(cal[frm]["P_mm_to_px"], float); h = P @ [xy[0], xy[1], tz[frm] + z_h, 1.0]; u, v = h[:2] / h[2]
    return np.array(perceive.to_mm_z(u, v, tz[to] + z_h, cal[to]), float)


def push_stroke(b_l, t_l, rad, TZ):
    """Stroke for the pushing arm (its own frame): start s (outside the wall, behind), end e. Tries the straight push
    direction first, then up to +-30 deg off it (the camera loop corrects). None = no reachable stroke."""
    d = np.asarray(t_l) - np.asarray(b_l); dist = float(np.linalg.norm(d))
    if dist < 3:
        return None
    u0 = d / dist; outer = rad + BOWL_WALL_MM
    for off in (0, 15, -15, 30, -30, 45, -45):
        a = np.radians(off); u = np.array([np.cos(a) * u0[0] - np.sin(a) * u0[1], np.sin(a) * u0[0] + np.cos(a) * u0[1]])
        s = np.asarray(b_l) - u * (outer + FINGER_R_MM + PUSH_GAP_MM)
        e = s + u * (PUSH_GAP_MM + min(dist * np.cos(a), PUSH_MAX_STROKE) + 3.0)
        if not all(175 <= np.hypot(*p_) <= 370 for p_ in (s, e)):
            continue
        # 29 Nov live: r 364 passed the distance test but had no straight-down pose 100 mm up -> check the REAL poses
        hover = next((h for h in (SAFE_Z_MM, 75.0) if vertical_ok(s, TZ + h)), None)
        if hover is None or not vertical_ok(s, TZ + PUSH_Z_MM) or not vertical_ok(e, TZ + PUSH_Z_MM):
            continue
        return dict(s=s, e=e, u=u, off=off, dist=dist, hover=hover)
    return None


def vertical_ok(xy, z, seed=None):
    q, e = kin.ik(np.r_[xy, z], np.zeros(5) if seed is None else seed, down=True)
    return e <= 4.0


def down_line(a3, b3, seed, step_mm=6.0):
    path, err = execute.line(a3, b3, seed, np.array([0, 0, -1.0]), step_mm=step_mm)
    return (path, err) if err <= 4.0 else (None, err)


def finger_to(mv, xy, TZ, z_mm, speed=20.0, hover=SAFE_Z_MM):
    """Finger (vertical tool) to xy at z_mm over the table: up to the hover height first if low, across, straight down."""
    tip = kin.fk_xyz(mv.q)
    if tip[2] < TZ + hover - 5:
        p_, e_ = down_line(tip, np.r_[tip[:2], TZ + hover], mv.q)
        if p_ is None:
            raise RuntimeError(f"no straight lift ({e_:.0f} mm)")
        mv.follow(np.vstack([mv.q, p_]), peak_deg_s=speed)
    hi = np.r_[xy, TZ + hover]
    q_hi, e = kin.ik(hi, mv.q, down=True)
    if e > 4:
        raise RuntimeError(f"no vertical pose above {np.round(xy).tolist()} ({e:.0f} mm)")
    mv.move(q_hi, settle_s=0.2)
    if z_mm < hover:
        p_, e_ = down_line(hi, np.r_[xy, TZ + z_mm], q_hi)
        if p_ is None:
            raise RuntimeError(f"no straight descent ({e_:.0f} mm)")
        mv.follow(np.vstack([mv.q, p_]), peak_deg_s=speed)


# ------------------------------------------------------------------------------------------------ 29 Nov option 2: lip grip
# User 29 Nov (option 2): the other arm GRIPS THE BOWL LIP and holds it through the pour (rule 5.8.1.104/105).
# Gripper straight down at the rim point facing that arm's base; jaws close ACROSS the wall: the FIXED finger (kin tip,
# tool +x side) outside the wall, the MOVING finger (tool -x side) inside the bowl (user fixed-jaw rule). The fixed face
# aims LIP_OUT_MM outside the outer wall, so an aim error toward the bowl never puts it on top of the rim.
LIP_GRIP_DEPTH_MM = 20.0        # fingertips this far below the rim top
LIP_OUT_MM = 8.0
LIP_OPEN_PCT = 50.0
LIP_HOVER_MM = 30.0             # hover this far above the rim before the straight descent
LIP_REACH_MM = (185.0, 360.0)   # fixed finger face distance from the holding arm's base
LIP_LEAN_DEG = 0.0              # 29 Nov user: back to the 03:16 behaviour (vertical; the 20 deg lean never gripped)             # 29 Nov user: the holding arm keeps OUT of the pour: gripper leans back (wrist outside the bowl)


def lip_poses(b_xy, rad, TZ, seed, v=None):
    """Vertical-tool poses (hover, grip) at a rim point (outward unit v; default: facing this arm's base), tool +x
    pointing radially OUT."""
    if v is None:
        v = -np.asarray(b_xy, float) / np.linalg.norm(b_xy)          # bowl centre -> this arm's base = outward here
    v = np.asarray(v, float) / np.linalg.norm(v)
    face = np.asarray(b_xy, float) + v * (rad + BOWL_WALL_MM + LIP_OUT_MM)
    if not LIP_REACH_MM[0] <= np.hypot(*face) <= LIP_REACH_MM[1]:   # never fold the arm into itself (Game 1: >= 175)
        return None
    z_g = TZ + A.bowl_h - LIP_GRIP_DEPTH_MM; z_h = TZ + A.bowl_h + LIP_HOVER_MM
    tl = np.radians(LIP_LEAN_DEG)
    axz = np.r_[-v * np.sin(tl), -np.cos(tl)]                         # wrist -> fingertips: down and slightly inward
    q0, e0 = kin.ik(np.r_[face, z_h], seed, down=False, axis=axz)
    if e0 > 4:
        return None
    lo_r, hi_r = np.rad2deg(kin.LIMITS["wrist_roll"]); best = None
    # 29 Nov live: +x outward needed a 176 deg wrist roll -> either finger may be the outside one (jaw axis along +-v),
    # whichever needs the smaller roll from the seed
    for want in (v, -v):
        for sgn in (1, -1):                                          # roll about the tool axis: +x -> want
            q1 = q0.copy()
            for _ in range(3):
                x = kin.fk(q1)[:3, 0][:2]; x = x / max(1e-6, np.linalg.norm(x))
                ang = np.degrees(np.arctan2(x[0] * want[1] - x[1] * want[0], x @ want))
                q1[4] += sgn * ang
                q1, _ = kin.ik(np.r_[face, z_h], q1, down=False, axis=axz)   # roll held, position re-solved
            x = kin.fk(q1)[:3, 0][:2]; x = x / max(1e-6, np.linalg.norm(x))
            if x @ want > 0.97 and lo_r + 3 <= q1[4] <= hi_r - 3 and np.linalg.norm(kin.fk_xyz(q1) - np.r_[face, z_h]) < 4:
                dr = abs(q1[4] - float(np.asarray(seed, float)[4]))
                if best is None or dr < best[1]:
                    best = (q1, dr, bool(want @ v > 0))
    if best is None:
        return None
    best, _, fixed_out = best
    if not fixed_out:                                                # fixed finger inside: its face LIP_OUT_MM inside the wall
        face = np.asarray(b_xy, float) + v * (rad - LIP_OUT_MM)
        best, e1 = kin.ik(np.r_[face, z_h], best, down=False, axis=axz)
        if e1 > 4:
            return None
    q_g, e = kin.ik(np.r_[face, z_g], best, down=False, axis=axz)
    if e > 4:
        return None
    return dict(q_hover=best, q_grip=q_g, face=face, v=v, z_g=z_g, z_h=z_h, axis=axz, fixed_out=fixed_out)


def wrist_wall(img):
    """Wrist image at the lip: pink fingers (left/right inner edges, tip row) and the bowl's wall position along the
    jaw axis at the fingertip row. The bowl = biggest grey (darker than the table, not pink) blob that is not a thin
    line. Returns dict(left_in, right_in, tip_y, wall_x_near, bowl_side, w_px) or None."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV); S_, V = hsv[..., 1].astype(np.float32), hsv[..., 2].astype(np.float32)
    pink = cv2.inRange(hsv, *perceive.PINK_HSV) > 0
    n, lab, st, cen = cv2.connectedComponentsWithStats(pink.astype(np.uint8))
    bl = sorted([i for i in range(1, n) if st[i][4] > 1500], key=lambda i: -st[i][4])[:2]
    if len(bl) < 2:
        return None
    bl = sorted(bl, key=lambda i: cen[i][0])
    ysL, xsL = np.nonzero(lab == bl[0]); ysR, xsR = np.nonzero(lab == bl[1])
    left_in, right_in = float(xsL.max()), float(xsR.min()); tip_y = float(min(ysL.min(), ysR.min()))
    bg = float(np.median(V[(S_ < 40) & ~pink])) if ((S_ < 40) & ~pink).any() else 200.0
    grey = ((V < bg - 30) & (S_ < 90) & ~pink).astype(np.uint8)
    grey = cv2.morphologyEx(grey, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n2, lab2, st2, _ = cv2.connectedComponentsWithStats(grey)
    best = None
    for i in range(1, n2):
        x, y, w, h, a = st2[i]
        if a < 4000:
            continue
        cs, _ = cv2.findContours((lab2 == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        c = max(cs, key=cv2.contourArea); hull = cv2.contourArea(cv2.convexHull(c))
        if cv2.contourArea(c) / max(hull, 1) < 0.45 or min(w, h) < 40:   # thin tape line
            continue
        if best is None or a > best[0]:
            best = (a, i, x, w)
    if best is None:
        return dict(left_in=left_in, right_in=right_in, tip_y=tip_y, wall_x_near=None)
    m = lab2 == best[1]
    band = m[int(max(0, tip_y - 40)): int(tip_y + 10)]
    cols = np.nonzero(band.any(0))[0]
    if len(cols) == 0:
        return dict(left_in=left_in, right_in=right_in, tip_y=tip_y, wall_x_near=None)
    mid = (left_in + right_in) / 2
    side = "right" if cols.mean() > mid else "left"
    wall = float(cols.min() if side == "right" else cols.max())      # the wall edge facing the jaws
    return dict(left_in=left_in, right_in=right_in, tip_y=tip_y, wall_x_near=wall, bowl_side=side, w_px=float(best[3]))


LIP_SEARCH = (0.0,)             # 29 Nov user: one try as at 03:16, then the finger rest (search never found the wall)
LIP_MM_PER_PX = 0.35            # wrist image scale at the rim (hover): bowl ~104 mm outer ~ 280-300 px
LIP_TARGET_FRAC = 0.30          # wall at 30 % of the finger gap from the OUTSIDE finger


def centre_lip(mo, P, cam, arm, say, gdir, tag, n_it=4):
    """Nudge along the tool x (jaw) axis until the bowl wall sits in the finger gap near the outside finger."""
    sgn = None; prev = None; log = []
    for it in range(n_it):
        mo.wait_arrival(tol=1.5, max_s=2.0); time.sleep(0.25)
        im = cam.fresh(f"{arm}_wrist", settle_frames=2); W = wrist_wall(im)
        cv2.imwrite(str(gdir / f"{tag}{it}_wrist.jpg"), im)
        if W is None or W.get("wall_x_near") is None:
            log.append({"it": it, "note": "wall/fingers not seen"}); say(f"lip centring {tag}{it}: wall not seen"); break
        gap = W["right_in"] - W["left_in"]
        # the outside finger is the one on the side AWAY from the bowl
        outside_x = W["left_in"] if W["bowl_side"] == "right" else W["right_in"]
        tgt = outside_x + (1 if W["bowl_side"] == "right" else -1) * LIP_TARGET_FRAC * gap
        e_px = W["wall_x_near"] - tgt; e_mm = e_px * LIP_MM_PER_PX
        log.append({"it": it, "wall": round(W["wall_x_near"]), "target": round(tgt), "e_mm": round(e_mm, 1), "side": W["bowl_side"]})
        say(f"lip centring {tag}{it}: wall {e_mm:+.1f} mm from the target in the gap ({W['bowl_side']} side)")
        if abs(e_mm) < 3.0:
            break
        if sgn is None:
            sgn = -1.0                                               # right arm look run: +x moves the image +x
        elif prev is not None and abs(e_mm) > abs(prev) + 1.0:
            sgn = -sgn                                               # got worse: the other way
        prev = e_mm
        T = kin.fk(mo.q); d = float(np.clip(sgn * 0.8 * e_mm, -20, 20))
        path, err = execute.line(T[:3, 3], T[:3, 3] + T[:3, 0] * d, mo.q, T[:3, 2], step_mm=3)
        if err > 4:
            log.append({"it": it, "note": "nudge not reachable"}); break
        mo.follow(np.vstack([mo.q, path]), peak_deg_s=10)
    return log


def lip_grip(mo, b_xy, rad, TZ, cam, arm, v, say, gdir):
    """Hover -> straight down beside the wall -> close (force cap). Returns dict(ok, poses, close)."""
    P = lip_poses(b_xy, rad, TZ, mo.q, v=v)
    if P is None:
        return dict(ok=False, why="no vertical lip pose with the fixed jaw outside")
    say(f"lip grip: hover over the rim at {np.round(P['face']).tolist()}")
    tip = kin.fk_xyz(mo.q)
    if tip[2] < P["z_h"] - 5:                                        # come from above
        up, _ = down_line(tip, np.r_[tip[:2], P["z_h"] + 20], mo.q)
        if up is not None:
            mo.follow(np.vstack([mo.q, up]), peak_deg_s=20)
    mo.move(P["q_hover"], grip=LIP_OPEN_PCT, settle_s=0.4)
    try:
        cv2.imwrite(str(gdir / "lip_hover_wrist.jpg"), cam.fresh(f"{arm}_wrist", settle_frames=2))
    except Exception:
        pass
    # 29 Nov live: the left arm came down 3-4 cm outside the wall (closed on air); wrist-image alignment is unreliable
    # here (fingertips 20 mm below the rim, far nearer the camera than the wall) -> TOUCH search: close; on air open,
    # rise above the rim, shift LIP_SEARCH_MM along the jaw axis (inward first: the observed miss), down, close again.
    clog = []; ff = None
    T0 = kin.fk(mo.q); x_in = -T0[:3, 0] if P.get("fixed_out", True) else T0[:3, 0]     # towards the bowl centre
    x_in = np.r_[x_in[:2], 0.0] / max(1e-6, np.linalg.norm(x_in[:2]))
    for k_, shift in enumerate(LIP_SEARCH):
        T_ = kin.fk(mo.q); a3 = T_[:3, 3]
        if shift:                                                    # above the rim: shift, then down again
            up3 = np.r_[a3[:2], P["z_h"]]
            path, err = execute.line(a3, up3, mo.q, T_[:3, 2], step_mm=3)
            if err > 4:
                break
            mo.gripper(LIP_OPEN_PCT, wait=0.4); mo.follow(np.vstack([mo.q, path]), peak_deg_s=12)
            path, err = execute.line(up3, up3 + x_in * shift, mo.q, T_[:3, 2], step_mm=3)
            if err > 4:
                clog.append({"try": k_, "note": "shift not reachable"}); continue
            mo.follow(np.vstack([mo.q, path]), grip=LIP_OPEN_PCT, peak_deg_s=10)
            T_ = kin.fk(mo.q); a3 = T_[:3, 3]
        path, err = execute.line(a3, np.r_[a3[:2], P["z_g"]], mo.q, T_[:3, 2], step_mm=3)
        if err > 4:
            clog.append({"try": k_, "note": "descent not reachable"}); continue
        say(f"lip grip try {k_ + 1}: straight down beside the wall" + (f" (shifted {shift:+.0f} mm towards the centre)" if shift else ""))
        mo.follow(np.vstack([mo.q, path]), grip=LIP_OPEN_PCT, peak_deg_s=10)
        try:
            cv2.imwrite(str(gdir / f"try{k_ + 1}_down_wrist.jpg"), cam.fresh(f"{arm}_wrist", settle_frames=2))
        except Exception:
            pass
        ff = mo.grasp_ff(execute.GRIP_CLOSED)
        clog.append({"try": k_ + 1, "shift": shift, "contact": ff.get("contact"), "pos": ff.get("pos"), "held": bool(ff["held"])})
        say(f"lip grip try {k_ + 1}: contact {ff['contact']} pos {ff['pos']} load {ff['load']} -> {'HOLDING the lip' if ff['held'] else 'closed on air'}")
        if ff["held"]:
            break
    if ff is None:
        return dict(ok=False, why="no reachable lip descent", centring=clog)
    out = dict(ok=bool(ff["held"]), centring=clog, poses={k_: (v_.tolist() if hasattr(v_, "tolist") else v_) for k_, v_ in P.items()},
               close={k_: ff.get(k_) for k_ in ("contact", "held", "pos", "load")})
    if not ff["held"]:                                               # wall not between the jaws: open, back up
        mo.gripper(LIP_OPEN_PCT, wait=0.4)
        up, _ = down_line(kin.fk_xyz(mo.q), np.r_[P["face"], P["z_h"]], mo.q)
        if up is not None:
            mo.follow(np.vstack([mo.q, up]), peak_deg_s=15)
        out["why"] = "closed on air"
    return out


def lip_release(mo, TZ):
    """Open, then STRAIGHT UP (fingers are inside the bowl: never sideways first)."""
    mo.gripper(LIP_OPEN_PCT, wait=0.5)
    T_ = kin.fk(mo.q); tip = T_[:3, 3]                                # straight up, keeping the lean
    up, e_ = execute.line(tip, np.r_[tip[:2], TZ + A.bowl_h + LIP_HOVER_MM + 20], mo.q, T_[:3, 2], step_mm=4)
    up = up if e_ <= 4 else None
    if up is not None:
        mo.follow(np.vstack([mo.q, up]), peak_deg_s=15)


LIP_OBST_R_MM = 20.0            # gripper at the lip: moving finger ~15 mm inside the wall, fixed finger outside, ~30 mm wide
LIP_OBST_OUT_MM = 5.0           # ... so the column is centred 5 mm OUTSIDE the wall (reaches ~15 mm into the bowl)


def set_hold_obstacle(b_other, rad, cal, tz, other, arm, v=None):
    """The holding arm's gripper as an obstacle for the pour sweep: a column of radius LIP_OBST_R_MM centred ON the
    bowl wall at the side facing the holding arm's base (29 Nov: the first version, 49 mm around a point outside the
    wall, reached 9 mm from the bowl centre and blocked every pour)."""
    v = (-np.asarray(b_other, float) / np.linalg.norm(b_other)) if v is None else np.asarray(v, float) / np.linalg.norm(v)
    wall = np.asarray(b_other, float) + v * (rad + BOWL_WALL_MM / 2 + LIP_OBST_OUT_MM)
    OBSTACLES.clear(); OBSTACLES.append((xy_to_other(wall, A.bowl_h, cal, tz, other, arm).tolist(), LIP_OBST_R_MM))
    return wall


HOLD_SIDE_OFFSETS = (0, 20, -20, 40, -40, 60, -60, 80, -80, 100, -100, 120, -120)


def choose_hold_side(b_l, b_r, rad, cal, tz, other, arm):
    """Rim point for the lip grip (outward unit v in the holding arm's frame): nearest to 'facing its base' that the
    holding arm can reach with the fixed jaw outside AND that leaves a valid pour (sweep clear of the gripper).
    Uses the library candidates cached by the last plan_upright. Returns (v, offset_deg) or (None, None)."""
    C = _LIB_CACHE.get(arm)
    if C is None:
        return None, None
    v0 = -np.asarray(b_l, float) / np.linalg.norm(b_l)
    for off in HOLD_SIDE_OFFSETS:
        a = np.radians(off); v = np.array([np.cos(a) * v0[0] - np.sin(a) * v0[1], np.sin(a) * v0[0] + np.cos(a) * v0[1]])
        if lip_poses(b_l, rad, tz[other], np.zeros(5), v=v) is None:
            continue
        set_hold_obstacle(b_l, rad, cal, tz, other, arm, v=v)
        ok = best_for_bowl(C["cands"], C["models"], np.asarray(b_r, float), rad, tz[arm]) is not None
        OBSTACLES.clear()
        if ok:
            return v, off
    return None, None


LIP_DRAG_DEG_S = 10.0


def choose_drag_side(b_l, t_l, t_r, rad, cal, tz, other, arm):
    """Option 2 grip-and-drag (29 Nov: the finger push slid the round bowl sideways): a rim point (outward v) whose lip
    grip is reachable with the bowl at its START (b_l) and at the TARGET (t_l), and that leaves a clear pour at the
    target. Returns (v, offset) or (None, None)."""
    C = _LIB_CACHE.get(arm)
    v0 = -np.asarray(t_l, float) / np.linalg.norm(t_l)
    for off in HOLD_SIDE_OFFSETS + (140, -140, 160, -160, 180):
        a = np.radians(off); v = np.array([np.cos(a) * v0[0] - np.sin(a) * v0[1], np.sin(a) * v0[0] + np.cos(a) * v0[1]])
        if lip_poses(b_l, rad, tz[other], np.zeros(5), v=v) is None or lip_poses(t_l, rad, tz[other], np.zeros(5), v=v) is None:
            continue
        if C is not None:
            set_hold_obstacle(t_l, rad, cal, tz, other, arm, v=v)
            ok = best_for_bowl(C["cands"], C["models"], np.asarray(t_r, float), rad, tz[arm]) is not None
            OBSTACLES.clear()
            if not ok:
                continue
        return v, off
    return None, None


def run_grip_drag_and_pour(Jd, cup, cal, tz, skill, cam, img0):
    """OPTION 2: the other arm grips the bowl lip, drags the bowl into the pour zone (if needed), holds it through the
    pour, releases after the cup is back."""
    import tkinter as tk
    arm = Jd["arm"]; other = "left" if arm == "right" else "right"
    rad = Jd["rad"]; b_r = np.array(Jd["bowl_centre"]); t_r = np.array(Jd["need_drag"])
    b_l = xy_to_other(b_r, A.bowl_h, cal, tz, arm, other); t_l = xy_to_other(t_r, A.bowl_h, cal, tz, arm, other)
    drag = t_l - b_l
    v, off = choose_drag_side(b_l, t_l, t_r, rad, cal, tz, other, arm)
    print(f"GRIP + DRAG ({other} arm frame): bowl {np.round(b_l).tolist()} -> {np.round(t_l).tolist()} "
          f"({np.linalg.norm(drag):.0f} mm); lip side " + (f"{off:+d} deg from facing the {other} base" if v is not None else "NONE"), flush=True)
    if v is None:
        print("STOP: no rim point reachable before AND after the drag with a clear pour"); return
    LP0 = lip_poses(b_l, rad, tz[other], np.zeros(5), v=v)
    print(f"  lip grip at {np.round(LP0['face']).tolist()} (r {np.hypot(*LP0['face']):.0f}), leaning back {LIP_LEAN_DEG:.0f} deg", flush=True)
    if A.dry:
        set_hold_obstacle(t_l, rad, cal, tz, other, arm, v=v)
        bwl, cp, _ = find_scene_geo(img0, cal, tz)
        if cp is not None:
            cp["bowl_fit"] = {arm: {"xy": t_r.tolist(), "d": 2 * rad}, other: {"xy": t_l.tolist(), "d": 2 * rad}}
            J2 = plan_upright(img0, img0.copy(), bwl, cp, cal, tz, skill)
            print("DRY: pour plan at the dragged bowl with the gripper as obstacle: " + ("OK: " + J2["what"] if J2 and "log" in J2 else "NONE"), flush=True)
        OBSTACLES.clear(); print("DRY: no motion"); return
    root = tk.Tk(); root.title("POUR option 2 (grip + drag + hold) - SPACE start, Q stop")
    lab = tk.Label(root, font=("Sans", 16), width=64, height=4); lab.pack()
    st = {"go": False, "quit": False, "end": False}
    root.protocol("WM_DELETE_WINDOW", lambda: st.update(end=True) if st["quit"] else st.update(quit=True))
    root.bind("<Key>", lambda ev: st.update(go=True) if ev.char == " " else (st.update(quit=True) if ev.char.lower() == "q" else None))
    while not st["go"] and not st["quit"]:
        try: lab.configure(text=f"SPACE = start: {other} grips the bowl lip, drags it {np.linalg.norm(drag):.0f} mm, holds; {arm} pours.  Q = quit"); root.update()
        except tk.TclError: st["quit"] = True
        time.sleep(0.05)
    if st["quit"]:
        return
    rests = json.loads((HERE / "rest_poses.json").read_text()) if (HERE / "rest_poses.json").exists() else {}
    fo = two_arm.connect(other); execute.boost_gripper(fo); execute.smooth_servos(fo)
    mo = execute.Mover(fo, lambda: st["quit"], name=other)
    rest_o = np.array(rests.get(other, mo.q), float); TZo = tz[other]
    res = {"drag_mm": float(np.linalg.norm(drag)), "side": off}
    gdir = OUT / f"lip_{time.strftime('%H%M%S')}"; gdir.mkdir(parents=True, exist_ok=True)

    def ui(text):
        try: lab.configure(text=text); root.update()
        except tk.TclError: st["quit"] = True
    say = lambda t_: (print(f"  [{other}] {t_}", flush=True), ui(f"{other}: {t_}"))
    try:
        qs = execute.stand_q(rest_o, cal[other])
        if qs is not None:
            mo.move(qs, grip=LIP_OPEN_PCT, settle_s=0.2)
        L_ = lip_grip(mo, b_l, rad, TZo, cam, other, v, say, gdir)
        res["lip"] = L_
        if not L_["ok"]:
            raise RuntimeError(f"lip grip failed: {L_.get('why')}")
        res["lip_held"] = True
        if np.linalg.norm(drag) > 3:
            say(f"dragging the bowl {np.linalg.norm(drag):.0f} mm (still gripping)")
            T_ = kin.fk(mo.q); a3 = T_[:3, 3]
            path, err = execute.line(a3, a3 + np.r_[drag, 0.0], mo.q, T_[:3, 2], step_mm=4)
            if err > 4:
                raise RuntimeError(f"drag line not reachable ({err:.0f} mm)")
            mo.follow(np.vstack([mo.q, path]), peak_deg_s=LIP_DRAG_DEG_S)
            still, pos, load, cur = mo.holding()
            say(f"after the drag: jaw {pos:.0f} % {'still gripping' if still else 'LOST the lip?'}")
        set_hold_obstacle(t_l, rad, cal, tz, other, arm, v=v)
        im = cam.fresh("top", settle_frames=3)
        bwl, cp, why = find_scene_geo(im, cal, tz)
        if cp is None:
            raise RuntimeError(f"cup not seen after the drag ({why})")
        cp["bowl_fit"] = {arm: {"xy": t_r.tolist(), "d": 2 * rad}, other: {"xy": t_l.tolist(), "d": 2 * rad}}   # moved with the grip
        J = plan_upright(im, im.copy(), bwl, cp, cal, tz, skill)
        if J is None or "log" not in J:
            raise RuntimeError("no pour plan with the bowl held at the target")
        say("holding the bowl -> right arm pours")
        st["go"] = True
        run_live(J, cam, ui=(root, lab, st))
    except Exception as ex:
        res["error"] = repr(ex); print(f"  [{other}] stopped: {ex}", flush=True)
    finally:
        OBSTACLES.clear()
        if not st["quit"]:
            ui(f"{other}: releasing the bowl, going home")
            try:
                if res.get("lip_held"):
                    lip_release(mo, TZo)
                execute.go_home_safe(mo, rest_o, cal[other])
            except Exception as ex:
                print(f"  [{other}] home failed: {ex}", flush=True)
        json.dump(res, open(OUT / f"option2_{time.strftime('%H%M%S')}.json", "w"), indent=1, default=str)
        try: fo.disconnect()
        except Exception: pass
        try: root.destroy()
        except Exception: pass


LEAN_AWAY_DEG = 25.0            # 29 Nov user: after gripping / touching the bowl, the holding arm leans its wrist + arm
LEAN_AWAY_STEPS = 5             # OUT (away from the bowl centre) while the fingertip stays on the same spot of the wall
LEAN_LOAD_MAX = 35.0            # stop leaning if any joint load passes this %


def lean_away(mo, v_out, say):
    """Tilt the tool about the fingertip: tip position fixed, tool axis (wrist -> tip) tilted so the WRIST moves along
    v_out (away from the bowl centre). Small steps, stops on a load rise. Returns the angle reached (deg)."""
    T0 = kin.fk(mo.q); tip = T0[:3, 3].copy(); a0 = T0[:3, 2] / np.linalg.norm(T0[:3, 2])
    v3 = np.r_[np.asarray(v_out, float) / np.linalg.norm(v_out), 0.0]
    reached = 0.0
    for k in range(1, LEAN_AWAY_STEPS + 1):
        t = np.radians(LEAN_AWAY_DEG * k / LEAN_AWAY_STEPS)
        ax = a0 * np.cos(t) - v3 * np.sin(t)                         # tip stays; wrist goes along +v_out
        ax /= np.linalg.norm(ax)
        q, e = kin.ik(tip, mo.q, down=False, axis=ax)
        if e > 3 or np.abs(q - mo.q).max() > 15:
            say(f"lean away: stop at {np.degrees(t) - LEAN_AWAY_DEG / LEAN_AWAY_STEPS:.0f} deg (IK {e:.1f} mm)"); break
        mo.move(q, settle_s=0.3)
        if np.abs(mo.load).max() > LEAN_LOAD_MAX:
            say(f"lean away: load {np.abs(mo.load).max():.0f} % -> stop at {np.degrees(t):.0f} deg"); reached = float(np.degrees(t)); break
        reached = float(np.degrees(t))
    say(f"leaning {reached:.0f} deg away from the bowl centre, still on the bowl")
    return reached


HOOK_Z_MM = 22.0                # finger tip inside the bowl, this high over the table (bowl floor ~3 mm, rim 50)
HOOK_HOVER_MM = 25.0            # hover this far above the rim before going in


def inside_stroke(b_l, t_l, rad, TZ):
    """29 Nov user (no fixed bowl spot, move it wherever it is): closed-jaw finger goes down INSIDE the bowl and drags it
    from inside - a finger in the concave wall stays seated (the push from behind slid off the convex outside).
    Finger enters at the bowl centre (shifted towards the target if needed), travels (rad - finger) to the inner wall
    on the target side, then the drag distance. Every pose checked straight-down. None = not reachable."""
    d = np.asarray(t_l) - np.asarray(b_l); dist = float(np.linalg.norm(d))
    if dist < 3:
        return None
    u = d / dist; stroke = min(dist, PUSH_MAX_STROKE)
    rad_dir = np.asarray(b_l, float) / np.linalg.norm(b_l)          # away from this arm's base
    for tilt in (0.0, 20.0, 40.0):                                  # 29 Nov: straight down reaches only ~320 mm
        ax = np.r_[rad_dir * np.sin(np.radians(tilt)), -np.cos(np.radians(tilt))]
        ok_ = lambda xy, z: kin.ik(np.r_[xy, z], np.zeros(5), down=False, axis=ax)[1] <= 4.0
        for k in (0.0, 15.0, 30.0, -15.0):                        # entry point inside the bowl
            s_ = np.asarray(b_l) + u * k
            e_ = np.asarray(b_l) + u * (rad - FINGER_R_MM - 2.0 + stroke)
            hov = TZ + A.bowl_h + HOOK_HOVER_MM
            if not (ok_(s_, hov) and ok_(s_, TZ + HOOK_Z_MM)):
                continue
            if not all(ok_(s_ + (e_ - s_) * f, TZ + HOOK_Z_MM) for f in (0.33, 0.66, 1.0)):
                continue
            return dict(s=s_, e=e_, u=u, dist=dist, stroke=stroke, hover=A.bowl_h + HOOK_HOVER_MM, inside=True,
                        tilt=tilt, axis=ax)
    return None


def do_inside_stroke(mo, sk, TZ):
    """Hover over the entry point -> straight down inside the bowl -> drag (finger meets the inner wall) -> straight up.
    The finger keeps the stroke's tilt (0/20/40 deg, leaning away from this arm's base) the whole time."""
    ax = sk["axis"]
    def line_(a3, b3):
        p_, e_ = execute.line(a3, b3, mo.q, ax, step_mm=4)
        if e_ > 4:
            raise RuntimeError(f"inside stroke line not reachable ({e_:.0f} mm)")
        mo.follow(np.vstack([mo.q, p_]), peak_deg_s=PUSH_DEG_S)
    tip = kin.fk_xyz(mo.q)
    hi = np.r_[sk["s"], TZ + sk["hover"]]
    if tip[2] < hi[2] - 5:                                           # come from above
        up, _ = down_line(tip, np.r_[tip[:2], hi[2] + 20], mo.q)
        if up is not None:
            mo.follow(np.vstack([mo.q, up]), peak_deg_s=15)
    q_hi, e = kin.ik(hi, mo.q, down=False, axis=ax)
    if e > 4:
        raise RuntimeError(f"no pose over the bowl ({e:.0f} mm)")
    mo.move(q_hi, settle_s=0.3)
    line_(hi, np.r_[sk["s"], TZ + HOOK_Z_MM])                        # straight down inside the bowl
    line_(np.r_[sk["s"], TZ + HOOK_Z_MM], np.r_[sk["e"], TZ + HOOK_Z_MM])   # drag
    tip = kin.fk_xyz(mo.q)
    line_(tip, np.r_[tip[:2], TZ + sk["hover"]])                     # straight up out of the bowl


def run_bowl_push_and_pour(Jd, cup, cal, tz, skill, cam, img0):
    """Two arms: the other arm pushes the bowl into the pour zone and holds it; the pouring arm pours."""
    import tkinter as tk
    arm = Jd["arm"]; other = "left" if arm == "right" else "right"
    rad = Jd["rad"]; zone = np.array(Jd["zone"])
    b_r = np.array(Jd["bowl_centre"]); t_r = np.array(Jd["need_drag"])
    b_l = xy_to_other(b_r, A.bowl_h, cal, tz, arm, other); t_l = xy_to_other(t_r, A.bowl_h, cal, tz, arm, other)
    st0 = inside_stroke(b_l, t_l, rad, tz[other]) or push_stroke(b_l, t_l, rad, tz[other])
    print(f"PUSH PLAN ({other} arm frame): bowl {np.round(b_l).tolist()} -> {np.round(t_l).tolist()} ({float(np.linalg.norm(t_l - b_l)):.0f} mm); "
          + ((f"stroke 1 {('INSIDE the bowl, finger tilt %.0f deg' % st0['tilt']) if st0.get('inside') else 'behind the bowl'} "
              f"from {np.round(st0['s']).tolist()} to {np.round(st0['e']).tolist()}") if st0 else "NO reachable stroke"), flush=True)
    vis = cv2.imread(str(OUT / "pour_plan.jpg"))
    if st0 is not None and vis is not None:
        P = np.asarray(cal[other]["P_mm_to_px"], float)
        pxz = lambda xy, z: tuple(int(round(v)) for v in (P @ [xy[0], xy[1], tz[other] + z, 1.0])[:2] / (P @ [xy[0], xy[1], tz[other] + z, 1.0])[2])
        cv2.arrowedLine(vis, pxz(st0["s"], PUSH_Z_MM), pxz(st0["e"], PUSH_Z_MM), (255, 0, 255), 2, tipLength=0.25)
        cv2.putText(vis, f"{other} finger push {st0['dist']:.0f} mm", (10, 450), 0, 0.5, (255, 0, 255), 2)
        cv2.imwrite(str(OUT / "pour_plan.jpg"), vis)
    no_push = float(np.linalg.norm(t_l - b_l)) < 5.0
    if st0 is None and not no_push:
        print("STOP: the bowl cannot be pushed from a reachable side"); return
    v_hold = None
    if A.option == 2:
        v_hold, off_ = choose_hold_side(b_l if no_push else t_l, b_r if no_push else t_r, rad, cal, tz, other, arm)
        print(f"HOLD SIDE: " + (f"{off_:+d} deg from facing the {other} base" if v_hold is not None else "none clear of the pour"), flush=True)
        LP = lip_poses(b_l if no_push else t_l, rad, tz[other], np.zeros(5), v=v_hold)
        print(f"LIP GRIP ({other} arm): " + (f"fixed finger face at {np.round(LP['face']).tolist()}, {A.bowl_h - LIP_GRIP_DEPTH_MM:.0f} mm "
              f"over the table, jaws across the wall (fixed outside)" if LP else "NO vertical lip pose (finger rest fallback)"), flush=True)
    if A.dry:
        if no_push:                                          # check the pour plan WITH the holding gripper as obstacle
            set_hold_obstacle(b_l, rad, cal, tz, other, arm, v=v_hold)
            bwl, cp, _ = find_scene_geo(img0, cal, tz)
            vis_ = img0.copy(); J2 = plan_upright(img0, vis_, bwl, cp, cal, tz, skill) if cp is not None else None
            print("DRY: pour plan with the holding gripper as obstacle: " + ("OK" if J2 and "log" in J2 else "NONE"), flush=True)
            OBSTACLES.clear()
        print("DRY: push + pour plan only, no motion. Picture: logs/pour/pour_plan.jpg"); return

    root = tk.Tk(); root.title("POUR (two arms) - SPACE start, Q stop"); lab = tk.Label(root, font=("Sans", 16), width=64, height=4); lab.pack()
    st = {"go": False, "quit": False, "end": False}
    root.protocol("WM_DELETE_WINDOW", lambda: st.update(end=True) if st["quit"] else st.update(quit=True))
    root.bind("<Key>", lambda ev: st.update(go=True) if ev.char == " " else (st.update(quit=True) if ev.char.lower() == "q" else None))
    while not st["go"] and not st["quit"]:
        try: lab.configure(text=(f"SPACE = start: {other} arm " + ("grips the bowl lip" if no_push else f"pushes the bowl {st0['dist']:.0f} mm")
                                + (" (option 2: lip grip)" if A.option == 2 else "") + f", then {arm} arm pours.  Q = quit")); root.update()
        except tk.TclError: st["quit"] = True
        time.sleep(0.05)
    if st["quit"]:
        return
    rests = json.loads((HERE / "rest_poses.json").read_text()) if (HERE / "rest_poses.json").exists() else {}
    fo = two_arm.connect(other); execute.boost_gripper(fo); execute.smooth_servos(fo)
    mo = execute.Mover(fo, lambda: st["quit"], name=other)
    rest_o = np.array(rests.get(other, mo.q), float); TZo = tz[other]
    res = {"strokes": []}
    hold_xy = None

    def ui(text):
        try: lab.configure(text=text); root.update()
        except tk.TclError: st["quit"] = True

    def home_other():
        try:
            tip = kin.fk_xyz(mo.q)
            if tip[2] < TZo + SAFE_Z_MM - 5:
                p_, _ = down_line(tip, np.r_[tip[:2], TZo + SAFE_Z_MM], mo.q)
                if p_ is not None:
                    mo.follow(np.vstack([mo.q, p_]), peak_deg_s=20)
            execute.go_home_safe(mo, rest_o, cal[other])
        except Exception as ex:
            print(f"  [{other}] home failed: {ex}", flush=True)

    def look():
        """Bowl centre now (both frames) from a fresh top frame, the pushing arm standing back."""
        for _ in range(3):
            im = cam.fresh("top", settle_frames=3)
            bwl, cp, why = find_scene_geo(im, cal, tz)
            if cp is not None:
                return np.array(cp["bowl_fit"][arm]["xy"]), np.array(cp["bowl_fit"][other]["xy"]), im
        return None, None, None
    try:
        ui(f"{other}: closing the jaws (finger), standing up"); mo.gripper(3, wait=0.6)
        qs = execute.stand_q(rest_o, cal[other])
        if qs is not None:
            mo.move(qs, settle_s=0.2)
        for k in range(PUSH_MAX_STROKES):
            if st["quit"]:
                raise RuntimeError("stopped by the user")
            b_r_, b_l_, im = look()
            if b_r_ is None:
                raise RuntimeError("bowl not seen")
            in_zone = len(zone) and np.linalg.norm(zone - b_r_, axis=1).min() <= 7.0
            print(f"  look {k}: bowl {np.round(b_r_).tolist()} ({arm} frame), {'IN the zone' if in_zone else 'outside'}", flush=True)
            if in_zone and k > 0:
                break
            if in_zone and k == 0:
                break
            t_l_ = xy_to_other(t_r, A.bowl_h, cal, tz, arm, other)
            sk_ = inside_stroke(b_l_, t_l_, rad, TZo)
            if sk_ is not None:                                  # 29 Nov: drag from INSIDE the bowl (no side slip)
                ui(f"{other}: drag {k + 1} from inside the bowl: {sk_['stroke']:.0f} mm")
                do_inside_stroke(mo, sk_, TZo)
                if qs is not None:
                    mo.move(qs, settle_s=0.2)                    # stand back so the camera sees the bowl
                res["strokes"].append({k_: (v.tolist() if hasattr(v, "tolist") else v) for k_, v in sk_.items()})
                continue
            sk_ = push_stroke(b_l_, t_l_, rad, TZo)
            if sk_ is None:
                raise RuntimeError("no reachable push stroke")
            ui(f"{other}: push {k + 1}: {min(sk_['dist'], PUSH_MAX_STROKE):.0f} mm")
            finger_to(mo, sk_["s"], TZo, PUSH_Z_MM, hover=sk_.get("hover", SAFE_Z_MM))
            path, err = down_line(np.r_[sk_["s"], TZo + PUSH_Z_MM], np.r_[sk_["e"], TZo + PUSH_Z_MM], mo.q)
            if path is None:
                raise RuntimeError(f"push line not reachable ({err:.0f} mm)")
            mo.follow(np.vstack([mo.q, path]), peak_deg_s=PUSH_DEG_S)
            back = sk_["e"] - sk_["u"] * 10.0
            p_, _ = down_line(np.r_[sk_["e"], TZo + PUSH_Z_MM], np.r_[back, TZo + PUSH_Z_MM], mo.q)
            if p_ is not None:
                mo.follow(np.vstack([mo.q, p_]), peak_deg_s=20)
            finger_to(mo, back, TZo, SAFE_Z_MM)
            if qs is not None:
                mo.move(qs, settle_s=0.2)                # stand back so the camera sees the bowl
            res["strokes"].append({k_: (v.tolist() if hasattr(v, "tolist") else v) for k_, v in sk_.items()})
        else:
            raise RuntimeError(f"bowl not in the zone after {PUSH_MAX_STROKES} strokes")
        # final bowl pose -> hold point on the side facing this arm's base (away from the pour)
        b_r_, b_l_, im = look()
        if b_r_ is None:
            raise RuntimeError("bowl not seen after pushing")
        v_h, off_h = choose_hold_side(b_l_, b_r_, rad, cal, tz, other, arm)
        v = v_h if v_h is not None else -b_l_ / np.linalg.norm(b_l_)
        print(f"  [{other}] hold side {off_h if off_h is not None else 'default'} deg from facing its base", flush=True)
        hold_xy = b_l_ + v * (rad + BOWL_WALL_MM + FINGER_R_MM - HOLD_IN_MM)
        if A.option == 2:                                    # the lip grip sits at the same side of the rim
            hold_xy = b_l_ + v * (rad + BOWL_WALL_MM + LIP_OUT_MM)
        set_hold_obstacle(b_l_, rad, cal, tz, other, arm, v=v)
        vis2 = im.copy()
        bowl_m, cup2, why = find_scene_geo(im, cal, tz)
        J = plan_upright(im, vis2, bowl_m, cup2, cal, tz, skill) if cup2 is not None else None
        if J is None or "need_drag" in J:
            raise RuntimeError("no pour plan after the push (see logs/pour/pour_plan.jpg)")
        ui(f"{other}: holding the bowl"); res["hold_xy"] = hold_xy.tolist()
        lip_ok = False
        if A.option == 2:                                    # 29 Nov option 2: GRIP the lip
            gdir = OUT / f"lip_{time.strftime('%H%M%S')}"; gdir.mkdir(parents=True, exist_ok=True)
            mo.gripper(LIP_OPEN_PCT, wait=0.4)
            L_ = lip_grip(mo, b_l_, rad, TZo, cam, other, v, lambda t_: (print(f"  [{other}] {t_}", flush=True), ui(f"{other}: {t_}")), gdir)
            res["lip"] = L_; lip_ok = L_["ok"]; res["lip_held"] = lip_ok
            if not lip_ok:
                print(f"  [{other}] lip grip failed ({L_.get('why')}) -> finger rest instead", flush=True)
                hold_xy = b_l_ + v * (rad + BOWL_WALL_MM + FINGER_R_MM - HOLD_IN_MM)
                mo.gripper(3, wait=0.5)
        if not lip_ok:
            finger_to(mo, hold_xy + v * 8.0, TZo, PUSH_Z_MM + 10)       # beside the wall, then in to light contact
            p_, _ = down_line(np.r_[hold_xy + v * 8.0, TZo + PUSH_Z_MM + 10], np.r_[hold_xy, TZo + PUSH_Z_MM + 10], mo.q)
            if p_ is not None:
                mo.follow(np.vstack([mo.q, p_]), peak_deg_s=10)
        print(f"  [{other}] {'GRIPPING the bowl lip' if lip_ok else 'finger on the bowl wall'} at {np.round(hold_xy).tolist()} -> {arm} arm pours", flush=True)
        if A.option == 2:                                    # 29 Nov user: lean away from the bowl centre, still on it
            res["lean_deg"] = lean_away(mo, v, lambda t_: (print(f"  [{other}] {t_}", flush=True), ui(f"{other}: {t_}")))
        run_live(J, cam, ui=(root, lab, st))
    except Exception as ex:
        res["error"] = repr(ex); print(f"  [{other}] stopped: {ex}", flush=True)
    finally:
        if not st["quit"]:
            ui(f"{other}: leaving the bowl, going home")
            if res.get("lip_held"):
                try:
                    lip_release(mo, TZo)
                except Exception as ex:
                    print(f"  [{other}] lip release: {ex}", flush=True)
            elif hold_xy is not None:
                try:
                    v = -np.asarray(hold_xy) / np.linalg.norm(hold_xy)
                    p_, _ = down_line(kin.fk_xyz(mo.q), np.r_[hold_xy + v * 10.0, kin.fk_xyz(mo.q)[2]], mo.q)
                    if p_ is not None:
                        mo.follow(np.vstack([mo.q, p_]), peak_deg_s=15)
                except Exception:
                    pass
            home_other()
        OBSTACLES.clear()
        json.dump(res, open(OUT / f"push_{time.strftime('%H%M%S')}.json", "w"), indent=1, default=str)
        try: fo.disconnect()
        except Exception: pass
        try: root.destroy()
        except Exception: pass


# ------------------------------------------------------------------------------------------------ 29 Nov --look
def look_mode(cup, cal, tz, skill, cam):
    """LOOK ONLY (user 29 Nov): wrist pictures of the grey cylinder from the side-grasp stand-off pose, to build the
    wrist-camera centring (Game 1's recipe) for this grasp. Jaws stay open (CENTRE_OPEN %), never close."""
    import tkinter as tk
    arm = A.arm or "right"; c_, TZ = cal[arm], tz[arm]
    cxy = np.array(cup["fit"][arm]["xy"], float); grip_h = min(max(20.0, GRIP_FRAC * A.cup_h), A.cup_h - 20.0)
    sk = json.loads(json.dumps(skill)); sk["gripper"]["open"] = max(sk["gripper"]["open"], JAW_OPEN_FOR_CUP)
    plan = grasp_for(A.look_tilt, cxy, c_, sk, A.cup_d, grip_h)
    p_pre, p_g = kin.fk_xyz(plan["q_pre"]), kin.fk_xyz(plan["q_grasp"])
    Tg = kin.fk(plan["q_grasp"]); xax = Tg[:3, 0]
    print(f"LOOK: cup {np.round(cxy).tolist()}, tilt {A.look_tilt:.0f}; stand-off {np.round(p_pre).tolist()} -> grasp "
          f"{np.round(p_g).tolist()} ({np.linalg.norm(p_g - p_pre):.0f} mm along the approach); jaw axis {np.round(xax, 2).tolist()}", flush=True)
    if A.dry:
        print("DRY: look plan only"); return
    root = tk.Tk(); root.title("POUR LOOK (jaws never close) - SPACE start, Q stop"); lab = tk.Label(root, font=("Sans", 16), width=60, height=3); lab.pack()
    st = {"go": False, "quit": False}
    root.protocol("WM_DELETE_WINDOW", lambda: st.update(quit=True))
    root.bind("<Key>", lambda ev: st.update(go=True) if ev.char == " " else (st.update(quit=True) if ev.char.lower() == "q" else None))
    while not st["go"] and not st["quit"]:
        try: lab.configure(text="SPACE = start the LOOK run (right arm, no grasp), Q = quit"); root.update()
        except tk.TclError: st["quit"] = True
        time.sleep(0.05)
    if st["quit"]:
        return
    out = OUT / f"look_{time.strftime('%Y%m%d_%H%M%S')}"; out.mkdir(parents=True, exist_ok=True)
    f = two_arm.connect(arm); execute.boost_gripper(f); execute.smooth_servos(f)
    mv = execute.Mover(f, lambda: st["quit"], name=arm)
    rests = json.loads((HERE / "rest_poses.json").read_text()) if (HERE / "rest_poses.json").exists() else {}
    rest_q = np.array(rests.get(arm, mv.q), float)
    shots = []

    def ui(t):
        try: lab.configure(text=t); root.update()
        except tk.TclError: st["quit"] = True

    def shoot(tag):
        mv.wait_arrival(tol=1.5, max_s=2.0) if hasattr(mv, "wait_arrival") else time.sleep(0.6)
        time.sleep(0.3)
        w = cam.fresh(f"{arm}_wrist", settle_frames=3); t_ = cam.fresh("top", settle_frames=1)
        cv2.imwrite(str(out / f"{tag}_wrist.jpg"), w); cv2.imwrite(str(out / f"{tag}_top.jpg"), t_)
        q = mv.read() if hasattr(mv, "read") else mv.q
        shots.append({"tag": tag, "q": np.round(q, 2).tolist(), "tip": np.round(kin.fk_xyz(q), 1).tolist()})
        print(f"  photo {tag}: tip {np.round(kin.fk_xyz(q)).tolist()}", flush=True)
    g_look = execute.CENTRE_OPEN if execute.CENTRE_OPEN > 0 else 45.0
    hp_ = None
    try:
        ui("standing up"); qs = execute.stand_q(rest_q, c_)
        if qs is not None:
            mv.move(qs, grip=g_look, settle_s=0.2)
        ui("approach (high, then down) to the stand-off pose")
        hp_ = execute.approach_high(mv.q, plan)
        if hp_ is not None:
            if hp_["lift"] is not None:
                mv.follow(hp_["lift"][1:], grip=g_look, peak_deg_s=25)
            mv.move(hp_["q_hi"], grip=g_look); mv.follow(hp_["down"][1:], grip=g_look, peak_deg_s=25)
        mv.move(plan["q_pre"], grip=g_look, settle_s=0.5)
        shoot("pre_centre")
        for dx in (10.0, -10.0):
            ui(f"side step {dx:+.0f} mm along the jaw axis")
            tgt = p_pre + xax * dx
            path, err = execute.line(p_pre, tgt, plan["q_pre"], Tg[:3, 2], step_mm=4)
            if err <= 4:
                mv.follow(path[1:], grip=g_look, peak_deg_s=10); shoot(f"pre_side{dx:+.0f}")
                back, _ = execute.line(tgt, p_pre, mv.q, Tg[:3, 2], step_mm=4); mv.follow(back[1:], grip=g_look, peak_deg_s=10)
        ui("1/3 of the way in")
        third = plan["descend"][: max(2, len(plan["descend"]) // 3)]
        mv.follow(third[1:], grip=g_look, peak_deg_s=10); shoot("in_third")
        mv.follow(third[::-1][1:], grip=g_look, peak_deg_s=10); mv.move(plan["q_pre"], grip=g_look, settle_s=0.3)
    except Exception as ex:
        print(f"  look stopped: {ex}", flush=True)
    finally:
        if not st["quit"]:
            ui("back out + home")
            try:
                if hp_ is not None:
                    mv.follow(hp_["down"][::-1][1:], grip=g_look, peak_deg_s=25)
                execute.go_home_safe(mv, rest_q, c_)
            except Exception as ex:
                print(f"  home failed: {ex}", flush=True)
        json.dump({"cup_xy": cxy.tolist(), "tilt": A.look_tilt, "q_pre": np.round(plan["q_pre"], 2).tolist(),
                   "q_grasp": np.round(plan["q_grasp"], 2).tolist(), "jaw_axis": xax.tolist(), "shots": shots},
                  open(out / "look.json", "w"), indent=1)
        print(f"LOOK DONE: {len(shots)} photos in {out}", flush=True)
        try: f.disconnect()
        except Exception: pass
        try: root.destroy()
        except Exception: pass


# ------------------------------------------------------------------------------------------------ 29 Nov centred grasp
# Game 1's recipe (wrist-camera centring before closing: 88 % vs 35 %) for the grey cylinder side grasp.
# Targets from the user's OWN successful teleop grasps (demo_015428, demo_014931, wrist frame at the moment of closing):
# cylinder centre (xc - 320) / width = 0.33..0.40 (depth independent), width 220..235 px (= ~100 mm from the camera).
# Look run 030118: +10 mm along the tool x (jaw) axis moves the cylinder +25 px in the wrist image.
WR_CX = 320.0
WR_TARGET_RATIO = 0.365
WR_TARGET_W = 228.0
WR_CENTRE_TOL_MM = 2.5
WR_STEP_MAX_MM = 12.0
WR_ADVANCE_STEP_MM = 8.0
WR_ADVANCE_EXTRA_MM = 25.0      # never more than this past the planned grasp depth
WR_TIP_MIN_Z = 12.0             # fingertip never lower than this over the table
CUP_HELD_MIN_POS = 15.0         # gripper % after closing on the 50 mm cup: below = edge pinch / air (demos held ~27)


def wrist_cylinder(img):
    """Grey cylinder in the wrist image: biggest dark low-saturation blob (not pink, not a thin line). Returns
    dict(xc, w, ratio=(xc-320)/w, mask) measured on the lower part of the visible body (near the grip height)."""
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


def centred_grasp(mv, plan, cam, arm, TZ, skill, say, quit_fn, gdir):
    """Stand-off -> centre across the jaws -> advance (re-centring) until the cylinder is as big as in the user's
    grasps -> open -> close (force cap) -> check the jaw position -> lift 30 mm straight up -> hold check.
    Returns dict(ok, plan=actual {q_grasp, lift, descend}, log)."""
    g_c = execute.CENTRE_OPEN if execute.CENTRE_OPEN > 0 else 45.0
    g_open = max(skill["gripper"]["open"] + 8, JAW_OPEN_FOR_CUP + 8)
    log = []
    n_shot = [0]

    def shot(tag, im, c):
        n_shot[0] += 1
        v = im.copy()
        if c is not None:
            v[c["mask"]] = (0.6 * v[c["mask"]] + (0, 0, 100)).astype(np.uint8)
            cv2.line(v, (int(c["xc"]), 0), (int(c["xc"]), 479), (0, 0, 255), 2)
        tx = int(WR_CX + WR_TARGET_RATIO * (c["w"] if c else WR_TARGET_W))
        cv2.line(v, (tx, 0), (tx, 479), (0, 255, 0), 1)
        cv2.putText(v, tag, (5, 20), 0, 0.6, (0, 0, 255), 2)
        cv2.imwrite(str(gdir / f"{n_shot[0]:02d}_{tag}.jpg"), v)

    def measure(tag):
        mv.wait_arrival(tol=1.5, max_s=2.0); time.sleep(0.25)
        im = cam.fresh(f"{arm}_wrist", settle_frames=2); c = wrist_cylinder(im); shot(tag, im, c)
        return c

    def move_tip(delta, axis, deg_s=10.0):
        T = kin.fk(mv.q); a3 = T[:3, 3]; b3 = a3 + np.asarray(delta, float)
        if b3[2] < TZ + WR_TIP_MIN_Z:
            b3[2] = TZ + WR_TIP_MIN_Z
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
            e_mm = (c["ratio"] - WR_TARGET_RATIO) * A.cup_d
            log.append({"step": f"{tag}{it}", "xc": round(c["xc"]), "w": round(c["w"]), "ratio": round(c["ratio"], 3), "e_mm": round(e_mm, 1)})
            say(f"centring {tag}{it}: cylinder {e_mm:+.1f} mm across the jaws, width {c['w']:.0f} px")
            if abs(e_mm) < WR_CENTRE_TOL_MM:
                break
            T = kin.fk(mv.q)
            d = float(np.clip(-0.8 * e_mm, -WR_STEP_MAX_MM, WR_STEP_MAX_MM))      # +x(jaw axis) moves the image +x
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
        # advance along the approach (tool z), re-centring, until the cylinder is as big as in the user's grasps
        p_plan = kin.fk_xyz(plan["q_grasp"]); p0 = kin.fk_xyz(mv.q)
        planned = float(np.linalg.norm(p_plan - kin.fk_xyz(plan["q_pre"])))
        adv = 0.0
        while c is not None and c["w"] < WR_TARGET_W - 4 and adv < planned + WR_ADVANCE_EXTRA_MM and not quit_fn():
            T = kin.fk(mv.q); ax = T[:3, 2]
            # step size from the width: w ~ 1/d -> distance still to go = d (1 - w/W_target), d = f*50/w (f ~450)
            d_now = 450.0 * A.cup_d / max(c["w"], 1.0); togo = max(2.0, d_now * (1 - c["w"] / WR_TARGET_W))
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
        q_g = mv.q.copy()
        advance_path = np.array([q_start + (q_g - q_start) * t for t in np.linspace(0, 1, 12)])
        say(f"close (advanced {adv:.0f} mm, planned {planned:.0f}, width {c['w']:.0f} px)")
        mv.gripper(g_open, wait=0.35)
        ff = mv.grasp_ff(execute.GRIP_CLOSED, force_pct=A.grip_force)
        log.append({"close": {k_: ff.get(k_) for k_ in ("contact", "held", "pos", "load")}})
        im = cam.fresh(f"{arm}_wrist", settle_frames=2); shot("closed", im, wrist_cylinder(im))
        if ff["held"] and ff["pos"] >= CUP_HELD_MIN_POS:
            T = kin.fk(mv.q); up = T[:3, 3] + [0, 0, 30.0]
            lift, err = execute.line(T[:3, 3], up, mv.q, T[:3, 2], step_mm=4)
            if err > 4:
                return dict(ok=False, why="no straight lift", log=log)
            mv.follow(np.vstack([mv.q, lift]), peak_deg_s=12)
            still, pos, load, cur = mv.holding()
            time.sleep(1.0)                                          # 150 g cup: a slow slip shows after a second
            still2, pos2, load2, _ = mv.holding()
            log.append({"after_lift": {"still": bool(still), "pos": pos, "load": load},
                        "after_1s": {"still": bool(still2), "pos": pos2, "load": load2}})
            still = still and still2 and abs(pos2 - pos) < 3.0; pos = min(pos, pos2)
            im = cam.fresh(f"{arm}_wrist", settle_frames=2); shot("lifted", im, wrist_cylinder(im))
            if still and pos >= CUP_HELD_MIN_POS:
                say(f"HOLDING the cylinder (jaw {pos:.0f} %)")
                return dict(ok=True, plan={"q_grasp": q_g, "lift": np.vstack([q_g, lift]), "descend": advance_path}, log=log)
            say(f"slipped after lift (jaw {pos:.0f} %) -> put down, retry")
            mv.follow(np.vstack([mv.q, lift[::-1]]), peak_deg_s=10)
        else:
            say(f"bad close (jaw {ff['pos']:.0f} %, contact {ff['contact']}) -> open, back out, retry")
        mv.gripper(g_open, wait=0.4)
        mv.follow(np.vstack([mv.q, advance_path[::-1]]), grip=g_c, peak_deg_s=10)
    return dict(ok=False, why="2 attempts failed", log=log)


def run_live(J, cam, ui=None):
    arm, plan, skill = J["arm"], J["plan"], J["skill"]
    if A.dry:
        print("DRY: plan OK, no motion. Picture: logs/pour/pour_plan.jpg"); return
    import tkinter as tk
    if ui is not None:                                    # two-arm run: same window, already started
        root, lab, st = ui
    else:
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
        mv_.follow(np.vstack([q_l, rise]), peak_deg_s=CARRY_DEG_S)   # straight up above the pick spot
        mv_.follow(np.vstack([rise[-1], across]), peak_deg_s=CARRY_DEG_S)   # level line at pour height over the rim
        mv_.move(q_over, settle_s=0.3)
        tp_ = J.get("tilt_pour")
        print(f"  POUR: {J['what']}", flush=True); mv_.follow(path, peak_deg_s=TILT_FAST_DEG_S if tp_ else POUR_ROLL_DEG_S)
        dp_ = J.get("dump_path")
        if dp_ is not None:                                   # 29 Nov user: slowly on = empty it
            print("  dump: slow", flush=True); mv_.follow(dp_, peak_deg_s=TILT_SLOW_DEG_S if tp_ else POUR_DUMP_DEG_S)
        time.sleep(A.hold_s)
        print("  level again", flush=True)
        if dp_ is not None:
            mv_.follow(dp_[::-1], peak_deg_s=POUR_ROLL_DEG_S)
        mv_.follow(path[::-1], peak_deg_s=POUR_ROLL_DEG_S)
        mv_.follow(np.vstack([q_over, across[::-1], rise[::-1]]), peak_deg_s=CARRY_DEG_S); mv_.move(q_l, settle_s=0.2)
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
            if J["log"].get("pose") == "upright" and not A.plain_grasp:     # 29 Nov: wrist-camera centred grasp
                gdir = OUT / f"grasp_{time.strftime('%H%M%S')}"; gdir.mkdir(parents=True, exist_ok=True)
                say = lambda t_: (print(f"  [{arm}] {t_}", flush=True))
                qs = execute.stand_q(rest_q, cal_all[arm])
                if qs is not None:
                    mv.move(qs, settle_s=0.2)
                hp_ = execute.approach_high(mv.q, plan)
                if hp_ is not None:
                    if hp_["lift"] is not None:
                        mv.follow(hp_["lift"][1:], peak_deg_s=25)
                    mv.move(hp_["q_hi"]); mv.follow(hp_["down"][1:], peak_deg_s=25)
                g = centred_grasp(mv, plan, cam, arm, execute.table_z(cal_all[arm]), skill, say, lambda: st["quit"], gdir)
                json.dump(g["log"], open(gdir / "grasp_log.json", "w"), indent=1, default=str)
                res.update(lifted=g["ok"], grasp=g.get("why", "ok"))
                if g["ok"]:
                    pour(mv, g["plan"])
                else:
                    print(f"  [{arm}] NO POUR: {g.get('why')} (photos {gdir.name})", flush=True)
                    if hp_ is not None:
                        mv.follow(np.vstack([mv.q, plan["q_pre"]]), peak_deg_s=15)
                        mv.follow(hp_["down"][::-1], peak_deg_s=25)
            else:
                res.update(execute.pick_place(mv, plan, skill, step=lambda s_: print(f"  [{arm}] {s_}", flush=True), place=pour))
        except Exception as ex:
            res["error"] = repr(ex); print(f"  [{arm}] stopped: {ex}", flush=True)
        finally:
            # 2026-11-23: after a miss pick_place left the arm down next to the object -> always end at rest
            if not st["quit"] and np.abs(mv.q - rest_q).max() > 5:
                try:
                    if J["put_back"] == "backout" and not log.get("poured") and not A.plain_grasp:
                        # 29 Nov centred grasp: wherever it stopped -> open, straight back along the tool axis while low
                        mv.gripper(skill["gripper"]["open"] + 8, wait=0.3)
                        T_ = kin.fk(mv.q); tz_ = execute.table_z(cal_all[arm])
                        if T_[2, 3] < tz_ + 110:
                            p_, e_ = execute.line(T_[:3, 3], T_[:3, 3] - T_[:3, 2] * 40.0, mv.q, T_[:3, 2], step_mm=4)
                            if e_ <= 4:
                                mv.follow(np.vstack([mv.q, p_]), peak_deg_s=15)
                    elif J["put_back"] == "backout" and not log.get("poured"):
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
