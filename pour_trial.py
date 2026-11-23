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
A = ap.parse_args()

BOWL_PROMPT = {"bowl": 0.30}
CUP_PROMPTS = {"cup": 0.30, "cylinder": 0.30, "container": 0.30, perceive.G1_PROMPT: 0.25}
BOWL_MIN_PX, CUP_AREA_PX = 8000, (1200, 15000)
UPRIGHT_ASPECT = 1.3            # top view of an upright cylinder is a circle; a lying one is ~2:1
POUR_IN_MM = 55.0               # pour point this far inside the rim, towards the bowl centre
CLEAR_MM = 45.0                 # the held object's lowest point stays this far above the rim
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


def main():
    cal = {"right": json.loads((HERE / "calib.json").read_text()), "left": json.loads((HERE / "calib_left.json").read_text())}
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
    print(f"container: '{cup['prompt']}' score {cup['score']} at px ({cup['u']:.0f},{cup['v']:.0f}), aspect {cup['aspect']} -> {cup['pose'].upper()}", flush=True)
    if cup["pose"] == "upright":
        cv2.imwrite(str(OUT / "pour_plan.jpg"), vis)
        print("STOP: upright container = the competition case; its side grasp + roll pour is not built yet"); return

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
    log = {"arm": arm, "plan": {"src": src.tolist(), "pour_xy": pour_xy.tolist(), "z_over": z_over, "tilt": sgn * A.tilt}}

    def pour(mv_, plan_):
        """Called by pick_place after a good lift: over the bowl, tip, hold, level, back, put down, open."""
        q_l = mv_.q.copy()
        print("  up to pour height, then level over the rim", flush=True)
        mv_.follow(np.vstack([q_l, rise]), peak_deg_s=20)            # straight up above the pick spot
        mv_.follow(np.vstack([rise[-1], across]), peak_deg_s=20)     # level line at pour height over the rim
        mv_.move(q_over, settle_s=0.3)
        path = np.array([q_over + (q_tip - q_over) * s for s in np.linspace(0, 1, 12)])
        print(f"  POUR: tipping {sgn * A.tilt:+.0f} deg", flush=True); mv_.follow(path, peak_deg_s=30)
        time.sleep(A.hold_s)
        print("  level again", flush=True); mv_.follow(path[::-1], peak_deg_s=30)
        mv_.follow(np.vstack([q_over, across[::-1], rise[::-1]]), peak_deg_s=20); mv_.move(q_l, settle_s=0.2)
        print("  put it back", flush=True); mv_.follow(plan_["lift"][::-1][1:], peak_deg_s=15)
        mv_.move(plan_["q_grasp"], settle_s=0.3)
        mv_.gripper(skill["gripper"]["open"] + 8, wait=0.5)
        mv_.follow(plan_["lift"][1:], peak_deg_s=25)
        log["poured"] = True

    res = {}
    def run():
        try:
            res.update(execute.pick_place(mv, plan, skill, step=lambda s_: print(f"  [{arm}] {s_}", flush=True), place=pour))
        except Exception as ex:
            res["error"] = repr(ex); print(f"  [{arm}] stopped: {ex}", flush=True)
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
