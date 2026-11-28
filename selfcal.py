"""Self-calibration of the top camera for one arm: the arm places a red cube at ~10 spots by itself.

  python selfcal.py --arm right|left [--n 10]

1. Take every other red object off the table. Put ONE red cube between the open jaws, press SPACE (it grips with
   force feedback).
2. For each spot (spread over the arm's painted workspace): put the cube down exactly where a pick would grasp it,
   open, back off out of the camera view, the top camera finds the cube (pixel), pick it up again from the same
   spot (also a pick test), next spot.
3. Fit pixel -> arm mm (affine, leave-one-out error) and write calib.json / calib_left.json (old file kept as
   *_before_selfcal.json). Same meaning as the touch calibration: the pixel of a resting cube <-> its top centre.
--heights (2026-11-22): after each re-pick the arm also LIFTS the cube straight up and stops at +70/+120/+170 mm;
the camera finds the held cube each time -> 3D points -> a full projective camera P_mm_to_px (perceive.fit_dlt) is
written next to the flat A_px_to_mm. Fixes the height error of the flat calibration (~3 cm at drop height).
Keys: SPACE start / continue, Q stop (puts the cube down and goes to rest).
"""
import json, sys, time
import cv2
from pathlib import Path
import numpy as np
import tkinter as tk
import kin, perceive, execute, cams
from execute import Mover

HERE = Path(__file__).parent
ARM = "left" if "--arm" in sys.argv and sys.argv[sys.argv.index("--arm") + 1] == "left" else "right"
N = int(sys.argv[sys.argv.index("--n") + 1]) if "--n" in sys.argv else 10
NEWCAM = "--oldcam" not in sys.argv     # 2026-11-20 rig: new top camera, arms at the top of the image, 4 bins
CALIB = HERE / {"right": "calib.json", "left": "calib_left.json"}[ARM]
R_MIN, R_MAX = 185.0, 360.0     # 185: spots at ~150 mm folded the arm into itself (rubbing, inaccurate placements)
HEIGHTS = "--heights" in sys.argv
LIFTS_MM = (40.0, 80.0, 120.0)    # cube held this far above where it rested (straight up, same tool orientation);
                                  # run 1 (+70/120/170) lost the cube out of the top of the image above +70
HELD_MIN = 15                     # --heights: keep placing until this many lifted points (~5 spots)
CAM_H = float(sys.argv[sys.argv.index("--cam-height-mm") + 1]) if "--cam-height-mm" in sys.argv else None   # lens above table
KEEP = "--keep" in sys.argv       # start from the points in selfcal_points_<arm>.json with r >= R_MIN (same camera)


def pick_spots(skill, calib, n):
    """Farthest-point sampling over the painted workspace (arm mm, camera-independent), only spots a grasp can plan,
    away from the bin."""
    pts = np.array([p[:2] for p in json.loads((HERE / f"workspace_{ARM}.json").read_text())["points_mm_xyh"]], float)
    r = np.hypot(pts[:, 0], pts[:, 1])
    pts = pts[(r > R_MIN) & (r < R_MAX)]
    if NEWCAM:          # no old-view filter: spots the top camera can't see are simply skipped (px None)
        pts = pts[np.abs(np.arctan2(pts[:, 1], pts[:, 0])) < np.deg2rad(50)]     # in front of the arm, away from side bins / other arm
        # the camera sees the table between the arms: right arm (top-left in the image) -> its +y side; left arm -> -y
        pts = pts[pts[:, 1] > -30] if ARM == "right" else pts[pts[:, 1] < 30]
        return _spread(pts, n * 2, skill, calib)          # spare spots: skipped ones are replaced
    # keep spots that were inside the OLD camera view between the old tape lines = surely on the table
    oc = json.loads((HERE / {"right": "calib_oldcam.json", "left": "calib_left_oldcam.json"}[ARM]).read_text())
    ow = json.loads((HERE / "work_area_oldcam.json").read_text())
    A = np.vstack([np.asarray(oc["A_px_to_mm"], float), [0, 0, 1]]); Ai = np.linalg.inv(A)
    uv = (Ai @ np.c_[pts, np.ones(len(pts))].T).T[:, :2]
    (a, b0), (c, d) = ow["top_line"], ow["bottom_line"]
    on_table = (uv[:, 0] > 15) & (uv[:, 0] < 625) & (uv[:, 1] > a * uv[:, 0] + b0 + 25) & (uv[:, 1] < c * uv[:, 0] + d - 25)
    on_table &= ~((uv[:, 0] > 440) & (uv[:, 1] < 230))          # old bin corner
    pts = pts[on_table]
    if ARM == "right":
        b = kin.fk_xyz(execute.bin_drop_q(skill))[:2]
        pts = pts[np.hypot(pts[:, 0] - b[0], pts[:, 1] - b[1]) > 120]
    return _spread(pts, n, skill, calib)


def _spread(pts, n, skill, calib):
    chosen = [pts[np.argmin(np.hypot(*(pts - pts.mean(0)).T))]]
    while len(chosen) < n * 3 and len(chosen) < len(pts):
        d = np.min([np.hypot(*(pts - c).T) for c in chosen], axis=0)
        chosen.append(pts[np.argmax(d)])
    ok = []
    for c in chosen:
        try:
            execute.plan_pick({"x_mm": float(c[0]), "y_mm": float(c[1])}, skill, calib)
            ok.append(c)
        except ValueError:
            pass
        if len(ok) == n:
            break
    return ok


CUBE_V_MAX = 180   # 27 Nov: the pink fingertips pass red_mask (H 172-176) but are BRIGHT (V 210-231) vs the dark red cube
                   # (V ~111). The higher camera puts the parked grips below G1_ARM_ZONE_V -> selfcal locked onto the
                   # other arm's fingertips at every spot (logs/calib_BAD_selfcal_20261127_2039.json). Drop bright pixels.


def cube_mask(img):
    """red_mask without bright (pink fingertip) pixels."""
    import cv2
    m = perceive.red_mask(img)
    m[cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[..., 2] > CUBE_V_MAX] = 0
    return cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))


def find_held_cube(img, prior_px, radius=110):
    """The calibration cube while the arm HOLDS it in the air: the red blob nearest prior_px (the flat calibration's
    guess, off by up to ~40 px at height). Small blobs (pink tape, specks) and the red bin are ignored."""
    import cv2
    m = cube_mask(img)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    red_bin = perceive.detect_bins(img).get("red")
    best = None
    for c in cs:
        a = cv2.contourArea(c)
        if a < 150 or a > 6000:
            continue
        mo = cv2.moments(c); cx, cy = mo["m10"] / mo["m00"], mo["m01"] / mo["m00"]
        if red_bin is not None and cv2.pointPolygonTest(red_bin["contour"], (float(cx), float(cy)), False) >= 0:
            continue
        d = np.hypot(cx - prior_px[0], cy - prior_px[1])
        if d < radius and (best is None or d < best[0]):
            best = (d, cx, cy, a)
    return None if best is None else (round(best[1], 1), round(best[2], 1), int(best[3]))


def find_cube(img, static=None, predict=None, min_area=None):
    """Largest red blob outside the bin box, anywhere in the image (the calibration cube is the only one).
    28 Nov (camera raised: cube ~half the pixels, half a red bin + other red things at the image edges):
    static = bool mask of red that did NOT move between earlier rest photos (bin edges, props) -> ignored;
    predict = (u, v) from the provisional fit -> the blob NEAREST to it wins instead of the largest."""
    m = cube_mask(img)
    import cv2
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    x0, y0, x1, y1 = perceive.bin_roi() if not NEWCAM else (-1, -1, -1, -1)
    red_bin = perceive.detect_bins(img).get("red") if NEWCAM else None
    best = None
    for c in cs:
        a = cv2.contourArea(c)
        if a < (perceive.MIN_AREA if min_area is None else min_area):
            continue
        if static is not None:
            blob = np.zeros(m.shape, np.uint8); cv2.drawContours(blob, [c], -1, 1, -1)
            if (static & (blob > 0)).sum() > 0.5 * max(1, (blob > 0).sum()):
                continue                               # red that was already there with the cube elsewhere
        if predict is not None:
            mo = cv2.moments(c)
            a = -float(np.hypot(mo["m10"] / mo["m00"] - predict[0], mo["m01"] / mo["m00"] - predict[1]))   # nearest wins
        (cx, cy), _, _ = cv2.minAreaRect(c)
        if x0 <= cx <= x1 and y0 <= cy <= y1:
            continue
        if red_bin is not None and cv2.pointPolygonTest(red_bin["contour"], (float(cx), float(cy)), False) >= 0:
            continue                                   # the red bin
        if NEWCAM and (cy < perceive.G1_ARM_ZONE_V or cv2.contourArea(c) > 4000):
            continue                                   # arm zone (top of the image) / not a cube
        if best is None or a > best[0]:
            best = (a, cx, cy)
    return None if best is None else (round(best[1], 1), round(best[2], 1))


def obstacle_mask(img):
    """Pixels to keep the cube away from: any saturated colour blob (bins, objects) or dark blob (black box),
    except the red calibration cube itself, grown by ~60 px (~70 mm)."""
    import cv2
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = (((hsv[..., 1] > 60) & (hsv[..., 2] > 30)) | (hsv[..., 2] < 50)).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    cube = find_cube(img)
    if cube is not None:              # remove the whole blob(s) touching the cube (cube + its shadow), not just a circle
        n, lab = cv2.connectedComponents(m)
        hit = set(np.unique(lab[max(0, int(cube[1]) - 20):int(cube[1]) + 20, max(0, int(cube[0]) - 20):int(cube[0]) + 20])) - {0}
        for k in hit:
            m[lab == k] = 0
    m[:perceive.G1_ARM_ZONE_V] = 0                       # the arms themselves at the top of the image
    return cv2.dilate(m, np.ones((121, 121), np.uint8)) > 0


def fit_affine(px, mm):
    A = np.linalg.lstsq(np.c_[px, np.ones(len(px))], mm, rcond=None)[0].T
    err = np.linalg.norm(np.c_[px, np.ones(len(px))] @ A.T - mm, axis=1)
    loo = []
    for i in range(len(px)):
        k = np.arange(len(px)) != i
        Ai = np.linalg.lstsq(np.c_[px[k], np.ones(k.sum())], mm[k], rcond=None)[0].T
        loo.append(float(np.linalg.norm(np.r_[px[i], 1] @ Ai.T - mm[i])))
    return A, err, np.array(loo)


def robust_affine(px, mm, min_keep=6):
    """28 Nov: one bad point (cube slipped / wrong blob) dragged the 27 Nov fits to LOO max 38-42 mm. Drop the worst
    leave-one-out point while it is > max(10 mm, 3x median) and > min_keep points remain. Returns A, err, loo, kept idx."""
    idx = np.arange(len(px))
    while True:
        A, err, loo = fit_affine(px[idx], mm[idx])
        w = int(np.argmax(loo))
        if len(idx) <= min_keep or loo[w] <= max(10.0, 3.0 * float(np.median(loo))):
            return A, err, loo, idx
        print(f"  OUTLIER dropped: px {px[idx[w]].round(0).tolist()} <-> mm {mm[idx[w]].round(0).tolist()} "
              f"(leave-one-out {loo[w]:.1f} mm, median {np.median(loo):.1f})", flush=True)
        idx = np.delete(idx, w)


def main():
    skill = json.loads((HERE / "skill.json").read_text())
    calib = json.loads(CALIB.read_text())                  # only rock_top_z_mm is used for planning (camera-independent)
    g = skill["gripper"]; g_open = g["open"] + 8
    spots = pick_spots(skill, calib, N)
    print(f"{ARM}: {len(spots)} spots (arm mm): {np.round(spots).tolist()}", flush=True)
    cam = cams.Cams.start(("top",))
    import two_arm
    f = two_arm.connect(ARM); execute.boost_gripper(f); print("servo ramps:", execute.smooth_servos(f), flush=True)       # refuses a port <-> calibration mismatch
    root = tk.Tk(); root.title(f"chand self-calibration: {ARM.upper()} arm")
    lab = tk.Label(root, font=("Sans", 15), width=70, height=6, justify="left"); lab.pack()
    st = {"go": False, "quit": False}
    def key(e):
        if e.char == " ": st["go"] = True
        if e.char and e.char.lower() == "q": st["quit"] = True
    root.bind("<Key>", key); root.protocol("WM_DELETE_WINDOW", lambda: st.update(quit=True))
    def say(t):
        lab.configure(text=t); root.update()
    def wait_space(t):
        st["go"] = False
        while not st["go"]:
            if st["quit"]: raise KeyboardInterrupt
            say(t); time.sleep(0.05)
    def hold():
        root.update()
        if st["quit"]: raise KeyboardInterrupt
        return False
    mv = Mover(f, hold, name=ARM); rest = mv.q.copy()
    points = []
    rest_img = [None]
    stopped = [False]
    if KEEP and (HERE / f"selfcal_points_{ARM}.json").exists():
        points = [p for p in json.loads((HERE / f"selfcal_points_{ARM}.json").read_text())
                  if np.hypot(*p["xyz_mm"][:2]) >= R_MIN and not p.get("hand")]
        print(f"kept {len(points)} earlier points (r >= {R_MIN:.0f} mm, not hand-placed)", flush=True)
    try:
        mv.gripper(g_open, wait=0.5)
        while True:
            wait_space(f"{ARM.upper()} arm: take every other red object off the table.\n"
                       f"Put ONE red cube between the open jaws (middle of the fingers), then press SPACE.")
            ff = mv.grasp_ff(execute.GRIP_CLOSED)
            if ff["held"]:
                break
            mv.gripper(g_open, wait=0.4)
        hand_gripped = True                     # the first grip is by hand: that placement is not exact
        # 28 Nov: red that stays put while the cube moves (bin edges, props at the image edge) is never 'the cube'.
        # Start: the photo with the cube in the jaws at rest; then AND with every rest photo (cube elsewhere each time)
        static_red = cube_mask(cam.fresh("top", settle_frames=4)) > 0
        flat_pt = None
        for i, c in enumerate(spots):
            n_flat = sum(not p.get("held") for p in points); n_held = sum(bool(p.get("held")) for p in points)
            if n_flat >= N and (not HEIGHTS or n_held >= HELD_MIN):
                break                    # (2026-11-22: held points no longer count toward N; --heights needs HELD_MIN)
            if any(np.hypot(c[0] - p["xyz_mm"][0], c[1] - p["xyz_mm"][1]) < 40 for p in points):
                continue                                   # already have a point here
            # guard (user 13:45: the first run pushed a bin): after 4 placements, fit a provisional px<->mm map and
            # skip spots that would land within ~70 mm of anything the camera sees (bins, boxes, other objects)
            # 2026-11-23: only PLACED (table-height) points, never the lifted ones (same xy, other px -> with 2 spots
            # the fit was degenerate and every spot was 'off-image'); too few / too clustered -> the current calibration
            good = [p for p in points if not p.get("held")]
            mm_g = np.array([p["xyz_mm"][:2] for p in good], float).reshape(-1, 2)
            spread_ok = len(good) >= 4 and np.linalg.svd(mm_g - mm_g.mean(0), compute_uv=False)[-1] > 40.0
            A_ = (fit_affine(np.array([p["px"] for p in good], float), mm_g)[0] if spread_ok
                  else np.asarray(calib["A_px_to_mm"], float))
            if True:
                Ai = np.linalg.inv(np.vstack([A_, [0, 0, 1]]))
                u, v = (Ai @ [c[0], c[1], 1.0])[:2]
                busy = obstacle_mask(rest_img[0]) if rest_img[0] is not None else np.zeros((480, 640), bool)
                ui, vi = int(round(u)), int(round(v))
                if not (0 <= ui < 640 and 0 <= vi < 480) or busy[vi, ui]:
                    print(f"  spot {i + 1}: px ({u:.0f},{v:.0f}) is near a bin/object or off-image -> skipped", flush=True)
                    continue
            plan = execute.plan_pick({"x_mm": float(c[0]), "y_mm": float(c[1])}, skill, calib)
            say(f"spot {i + 1}/{len(spots)}: putting the cube down at {np.round(c).tolist()} mm")
            mv.move(plan["q_lift"])
            # 2026-11-23 (user: "after the cube touches the table the arm still forces it down"): lower by FEEL and
            # stop at the first touch; the touch height is the real table here (vs the model)
            touch = execute.place_by_feel(mv, plan, say=lambda m_: print(f"    {m_}", flush=True))
            print(f"    placed: touch at {touch if touch is None else f'{touch:+.0f}'} mm vs the planned height", flush=True)
            mv.gripper(g_open, wait=0.4)
            mv.follow(plan["descend"][::-1][1:], peak_deg_s=25)         # back off along the approach line
            mv.move(rest)                                               # out of the camera view
            time.sleep(0.3)
            img_rest = cam.fresh("top", settle_frames=4)
            pred = (float(u), float(v)) if spread_ok else None       # where the provisional fit expects the cube
            stat_ = cv2.dilate(static_red.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
            px = find_cube(img_rest, static=stat_, predict=pred, min_area=150)
            static_red &= cube_mask(img_rest) > 0
            if px is not None and pred is not None and np.hypot(px[0] - pred[0], px[1] - pred[1]) > 40:
                print(f"    CHECK: cube found {np.hypot(px[0] - pred[0], px[1] - pred[1]):.0f} px from where the fit "
                      f"expects it {np.round(pred).tolist()} (slipped cube / wrong blob?) -> the robust fit decides", flush=True)
            rest_img[0] = img_rest            # arm at rest: the obstacle guard uses THIS view (not one with the arm over the table)
            say(f"spot {i + 1}/{len(spots)}: camera sees the cube at px {px}")
            if px is not None:
                z_top = calib["rock_top_z_mm"] + (touch + 1.0 if touch is not None else 0.0)   # where the cube really sits
                flat_pt = {"px": list(px), "xyz_mm": [round(float(c[0]), 1), round(float(c[1]), 1), round(z_top, 1)],
                           "hand": bool(hand_gripped), "touch_mm": touch, "pred_px": None if pred is None else np.round(pred, 1).tolist()}
                points.append(flat_pt)
                json.dump(points, open(HERE / f"selfcal_points_{ARM}.json", "w"), indent=1)
                print(f"  spot {i + 1}: mm {np.round(c, 1).tolist()} <- px {px}", flush=True)
            # pick it up again from where we put it (no camera needed: we know where it is)
            mv.move(plan["q_pre"], grip=g_open)
            mv.follow(plan["descend"][1:], grip=g_open, peak_deg_s=25); mv.move(plan["q_grasp"], grip=g_open, settle_s=1.0)
            ff = mv.grasp_ff(execute.GRIP_CLOSED)
            hand_gripped = not ff["held"]
            if flat_pt is not None and px is not None:
                flat_pt["repick"] = bool(ff["held"])
                json.dump(points, open(HERE / f"selfcal_points_{ARM}.json", "w"), indent=1)
            print(f"    re-pick: {'OK' if ff['held'] else 'MISSED'} (contact {ff['contact']})", flush=True)
            mv.follow(plan["lift"][1:], peak_deg_s=25)
            if HEIGHTS and ff["held"] and px is not None:
                for dz in LIFTS_MM:
                    tip = np.asarray(plan["tip"], float)
                    path, e = execute.line(kin.fk_xyz(mv.q), tip + [0, 0, dz], mv.q, plan["axis"], step_mm=8)
                    if e > 6:
                        print(f"    lift +{dz:.0f}: no straight line (err {e:.1f}) -> stop lifting here", flush=True)
                        break
                    if len(path) > 1:
                        mv.follow(path[1:], peak_deg_s=20)
                    time.sleep(0.5)
                    img_h = cam.fresh("top", settle_frames=4)
                    hp = find_held_cube(img_h, px)
                    if hp is None:
                        print(f"    lift +{dz:.0f} mm: cube NOT seen", flush=True)
                        continue
                    pt = {"px": [hp[0], hp[1]], "xyz_mm": [round(float(c[0]), 1), round(float(c[1]), 1), round(calib["rock_top_z_mm"] + dz, 1)],
                          "hand": False, "held": True, "blob_px": hp[2]}
                    points.append(pt)
                    json.dump(points, open(HERE / f"selfcal_points_{ARM}.json", "w"), indent=1)
                    print(f"    lift +{dz:.0f} mm: held cube at px ({hp[0]}, {hp[1]}) (blob {hp[2]} px; resting px {px})", flush=True)
            if not ff["held"]:
                mv.gripper(g_open, wait=0.3)
                wait_space(f"re-pick missed at spot {i + 1}. Put the cube back between the open jaws, press SPACE.")
                ff = mv.grasp_ff(execute.GRIP_CLOSED)
        # end: put the cube down at the first spot, go to rest
        plan = execute.plan_pick({"x_mm": float(spots[0][0]), "y_mm": float(spots[0][1])}, skill, calib)
        mv.move(plan["q_lift"]); mv.follow(plan["lift"][::-1][1:], peak_deg_s=20); mv.gripper(g_open, wait=0.4)
        mv.follow(plan["descend"][::-1][1:], peak_deg_s=25)
    except KeyboardInterrupt:
        print("stopped by user -> calibration NOT written (points kept in selfcal_points file)", flush=True)
        stopped[0] = True
        try: mv.gripper(g_open, wait=0.3)
        except Exception: pass
    except execute.Contact as e:                       # GUARD: arm blocked -> frozen; back out, then rest
        print(f"CONTACT STOP: {e} -> backing off, then rest", flush=True)
        try: mv.back_off()
        except execute.Contact as e2: print("blocked again:", e2, flush=True)
    finally:
        try:
            mv.hold = None; mv.move(rest)
        except Exception as e:
            print("rest move failed:", e)
        try: root.destroy()
        except Exception: pass
        f.disconnect(); cam.stop()
    if stopped[0]:
        pass                             # a stopped run never overwrites the calibration (2026-11-22)
    elif len(points) >= 5:
        held_pts = [p for p in points if p.get("held")]
        points_flat = [p for p in points if not p.get("held")]
        use = [p for p in points_flat if not p.get("hand") and p.get("repick", True)]   # hand-gripped placements are not exact;
        if len(use) < 8:                                               # 28 Nov: re-pick missed = cube not where the arm thinks
            use = [p for p in points_flat if p.get("repick", True)]
            use = use if len(use) >= 6 else points_flat
        px = np.array([p["px"] for p in use], float); mm = np.array([p["xyz_mm"][:2] for p in use], float)
        A, err, loo, kept = robust_affine(px, mm)
        bad_xy = [tuple(use[i]["xyz_mm"][:2]) for i in range(len(use)) if i not in set(kept.tolist())]
        bad_xy += [tuple(p["xyz_mm"][:2]) for p in points_flat if p not in use]
        points = [p for p in points if not (p.get("held") and tuple(p["xyz_mm"][:2]) in bad_xy)]
        held_pts = [p for p in points if p.get("held")]
        A_old = np.asarray(calib["A_px_to_mm"], float)
        e_old = np.linalg.norm(np.c_[px[kept], np.ones(len(kept))] @ A_old.T - mm[kept], axis=1)
        print(f"FLAT FIT: {len(kept)}/{len(use)} points kept; new leave-one-out mean {np.mean(loo):.1f} max {np.max(loo):.1f} mm | "
              f"the CURRENT {CALIB.name} on these points: mean {e_old.mean():.1f} max {e_old.max():.1f} mm", flush=True)
        for i_, k_ in enumerate(kept):
            print(f"   mm {mm[k_].round(0).tolist()} px {px[k_].round(0).tolist()} fit {err[i_]:.1f} loo {loo[i_]:.1f}", flush=True)
        if np.mean(loo) >= e_old.mean() and "--force" not in sys.argv:
            print(f"NOT better than the current {CALIB.name} -> NOT written (points kept; --force to write anyway)", flush=True)
            return
        old = CALIB.with_name(CALIB.stem + "_before_selfcal.json"); old.write_text(CALIB.read_text())
        calib.update({"A_px_to_mm": A.tolist(), "n": len(points), "fit_err_mm": err.round(1).tolist(), "loo_err_mm": loo.round(1).tolist(),
                      "method": "selfcal (arm places cube, camera finds it)", "t": time.strftime("%Y-%m-%d %H:%M:%S")})
        # REAL TABLE HEIGHT from the feel-placements (2026-11-23): the model was a fixed number per arm
        touches = [(p["xyz_mm"][:2], p["touch_mm"]) for p in points_flat if p.get("touch_mm") is not None]
        if len(touches) >= 3:
            corr = float(np.median([t_[1] for t_ in touches])) + 1.0
            calib["rock_top_z_mm"] = round(float(calib["rock_top_z_mm"]) + corr, 1)
            calib["table_touch"] = {"t": time.strftime("%Y-%m-%d %H:%M"), "corr_mm": round(corr, 1),
                                    "points": [[round(float(x), 0), round(float(y), 0), t_] for (x, y), t_ in touches]}
            for p in held_pts:
                p["xyz_mm"][2] = round(p["xyz_mm"][2] + corr, 1)
            print(f"TABLE HEIGHT: {len(touches)} touches {[t_[1] for t_ in touches]} mm vs the model -> rock_top_z_mm "
                  f"{calib['rock_top_z_mm'] - corr:.1f} -> {calib['rock_top_z_mm']:.1f}", flush=True)
        else:
            print(f"TABLE HEIGHT: only {len(touches)} placements felt the table -> height model unchanged", flush=True)
        if len(held_pts) >= 3:                                         # CAMERA-CENTRE model (3 unknowns), both arms
            z0 = calib["rock_top_z_mm"]; tzz = z0 - calib.get("rock_height_mm", 30.0)
            cam_z = None if CAM_H is None else tzz + CAM_H
            Fh = [perceive.to_mm(*p["px"], calib) for p in held_pts]; Xh = [p["xyz_mm"] for p in held_pts]
            Cc = perceive.fit_camera_centre(Fh, Xh, z0, cam_z)
            err_c = [float(np.hypot(*(np.array(perceive.camera_correct(f, x[2], Cc, z0)) - x[:2]))) for f, x in zip(Fh, Xh)]
            err_f = [float(np.hypot(*(np.array(f) - x[:2]))) for f, x in zip(Fh, Xh)]
            loo_c = []
            for i in range(len(Xh)):
                k = [j for j in range(len(Xh)) if j != i]
                if len(k) >= (1 if cam_z is not None else 2):
                    Ci = perceive.fit_camera_centre([Fh[j] for j in k], [Xh[j] for j in k], z0, cam_z)
                    loo_c.append(float(np.hypot(*(np.array(perceive.camera_correct(Fh[i], Xh[i][2], Ci, z0)) - Xh[i][:2]))))
            print(f"CAMERA CENTRE ({'height given' if cam_z is not None else 'height fitted'}): {np.round(Cc, 0).tolist()} mm "
                  f"({Cc[2] - tzz:.0f} mm above the table); lifted points: flat error {np.mean(err_f):.0f} mm -> {np.mean(err_c):.1f} mm, "
                  f"leave-one-out {np.mean(loo_c) if loo_c else float('nan'):.1f} mm (max {max(loo_c) if loo_c else float('nan'):.1f})", flush=True)
            enough = len(Xh) >= (3 if cam_z is not None else 6)     # 3 lifted points gave an unstable free fit (run 2)
            ok_c = enough and loo_c and max(loo_c) < 0.6 * np.mean(err_f) and 150 < Cc[2] - tzz < 2500
            oc = None
            if ok_c:
                calib.update({"camera_mm": Cc, "camera_fit": {"n": len(Xh), "loo_mm": np.round(loo_c, 1).tolist(),
                              "flat_err_mm": round(float(np.mean(err_f)), 1), "cam_height_given": CAM_H, "t": time.strftime("%Y-%m-%d %H:%M:%S")}})
                # the other arm sees the same camera: move C through px space into its frame (plane z0 point), same height
                other = HERE / {"right": "calib_left.json", "left": "calib.json"}[ARM]
                oc = json.loads(other.read_text())
                ocf = oc.get("camera_fit") or {}
                today = time.strftime("%Y-%m-%d")      # 28 Nov: the left run overwrote the right's fresh (DLT-only) calibration
                if (ocf and not ocf.get("from_arm") and str(ocf.get("t", "")).startswith(today)) or str(oc.get("t", "")).startswith(today):
                    print(f"  {other.name} was calibrated today -> its camera model is not overwritten", flush=True)
                    oc = None
            if ok_c and oc is not None:
                Ai = np.linalg.inv(np.vstack([np.asarray(calib["A_px_to_mm"], float), [0, 0, 1]]))
                uv = (Ai @ [Cc[0], Cc[1], 1.0])[:2]
                oxy = perceive.to_mm(*uv, oc)
                oz = oc["rock_top_z_mm"] - oc.get("rock_height_mm", 30.0) + (Cc[2] - tzz)
                oc.update({"camera_mm": [oxy[0], oxy[1], oz], "camera_fit": {"from_arm": ARM, "t": time.strftime("%Y-%m-%d %H:%M:%S")}})
                other.with_name(other.stem + "_before_camfit.json").write_text(other.read_text())
                other.write_text(json.dumps(oc, indent=1))
                print(f"  camera centre also written to {other.name} (its frame: {np.round([oxy[0], oxy[1], oz], 0).tolist()})", flush=True)
            elif not ok_c:
                print("  camera centre NOT used (not clearly better than flat, or implausible height)", flush=True)
                # 27 Nov: drop a camera centre left over from an EARLIER calibration (perceive.to_mm_z_base prefers
                # camera_mm over the new P_mm_to_px -> a moved camera's old centre silently won)
                for k_ in ("camera_mm", "camera_fit"):
                    if calib.pop(k_, None) is not None:
                        print(f"  removed stale {k_} from the previous calibration", flush=True)
        if len(held_pts) < 12:                                         # 28 Nov: a 3D model of the OLD camera position must not survive
            for k_ in ("P_mm_to_px", "P_n", "P_reproj_px_mean", "P_loo_mm", "P_loo_mm_mean"):
                if calib.pop(k_, None) is not None and k_ == "P_mm_to_px":
                    print("  removed stale P_mm_to_px (3D camera) from the previous calibration", flush=True)
        if len(held_pts) >= 12:                                        # full DLT only with plenty of lifted points
            P3 = [p for p in points if not p.get("hand") and p.get("repick", True)]   # 28 Nov: missed re-pick = cube not where the arm thinks
            X = np.array([p["xyz_mm"] for p in P3], float); U = np.array([p["px"] for p in P3], float)
            P, rep = perceive.fit_dlt(X, U)
            loo = []
            for i in range(len(X)):
                k = np.arange(len(X)) != i
                Pi, _ = perceive.fit_dlt(X[k], U[k])
                loo.append(float(np.linalg.norm(np.array(perceive.to_mm_z(*U[i], X[i, 2], {"P_mm_to_px": Pi.tolist()})) - X[i, :2])))
            calib.update({"P_mm_to_px": P.tolist(), "P_n": len(X), "P_reproj_px_mean": round(float(rep.mean()), 2),
                          "P_loo_mm": np.round(loo, 1).tolist(), "P_loo_mm_mean": round(float(np.mean(loo)), 1)})
            print(f"3D CAMERA: n={len(X)} ({len(held_pts)} held), reprojection {rep.mean():.2f} px, leave-one-out "
                  f"{np.mean(loo):.1f} mm (max {np.max(loo):.1f})", flush=True)
        CALIB.write_text(json.dumps(calib, indent=1))
        print(f"WROTE {CALIB.name}: n={len(points)} flat fit mean {np.mean(err):.1f} mm (3D model: {calib.get('P_loo_mm_mean', 'none')} mm LOO)", flush=True)
    else:
        print(f"only {len(points)} points: calibration NOT written", flush=True)


# ------------------------------------------------------------------------------------------------ --hover (2026-11-22)
# HANDS-FREE re-calibration (user: "I'm not moving objects"): no cube needed. The arm hovers its CLOSED gripper,
# tool straight down, over FREE white-table spots (>= 70 px from every object / bin) at tip 60 mm; the top camera
# finds the pink finger grips; their pixel -> arm mm with the CURRENT model (at the grips' height) vs the FK jaw centre
# = the error of the current calibration. A 2D affine correction C (arm mm -> arm mm) is fitted (LOO error reported)
# and composed into A_px_to_mm + camera_mm only if it clearly helps. Vertical tool -> the finger column has the same
# xy at every height, so the grips' exact height matters little. Old file kept as *_before_hover.json.
HOVER_H = 60.0          # tip height over the table (objects are <= 45 mm)
TRANSIT_H = 110.0         # vertical tool reaches <= ~110 mm over most of the area (150 failed IK)
PINK_LO, PINK_HI = (150, 90, 110), (179, 255, 255)        # OpenCV HSV, the grip sleeves


def _pink_px(img, near, r=110):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, PINK_LO, PINK_HI)
    win = np.zeros_like(m); cv2.circle(win, (int(near[0]), int(near[1])), r, 255, -1)
    m = cv2.morphologyEx(m & win, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab_, stats, cent = cv2.connectedComponentsWithStats(m)
    blobs = [(stats[i, cv2.CC_STAT_AREA], cent[i]) for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= 60]
    if not blobs:
        return None, 0
    a = np.array([b[0] for b in blobs], float); c = np.array([b[1] for b in blobs])
    return (a[:, None] * c).sum(0) / a.sum(), int(a.sum())


PROBE_ABOVE, PROBE_BELOW, PROBE_STEP = 30.0, 8.0, 2.0      # mm around the modelled table
PROBE_BELOW_MAX = 8.0        # 27 Nov 21:45: hard cap. The -24 probe pressed ~26 mm INTO the table (user saw no gap):
                             # the real touch was a lag step of only ~+0.5 deg at model +4..-4 mm on every spot
PROBE_LAG_TOUCH = 0.35       # deg over the FROZEN free-air lag (first 3 steps) on 2 steps in a row = touch
PROBE_REPEAT_MM = 10.0       # after a touch: retract this far and feel down again (repeatability)
PROBE_REPEAT_OK = 3.0        # repeats of one spot must agree within this (mm) or the spot is not used
PROBE_LINK_CLEAR = 30.0      # every joint origin must stay this far above the fingertip (gripper-down probe)


def _arg(name, default, cast=float):
    return cast(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


def _joint_points(q_deg):
    """Origins of every chain frame (mm, base frame) for clearance checks."""
    q = np.deg2rad(np.asarray(q_deg, float)); R, p, out = np.eye(3), np.zeros(3), []
    for To, i, K, KK in kin._PRE:
        p = p + R @ To[:3, 3]; R = R @ To[:3, :3]
        if i is not None:
            R = R @ (np.eye(3) + np.sin(q[i]) * K + (1 - np.cos(q[i])) * KK)
        out.append(p * 1000.0)
    return np.array(out)


def _validate_probe_path(p, TZ, below, seed):
    """IK, joint limits and link clearance for every step of one spot's guarded descent. -> (ok, why, max_ik_err)."""
    q, worst = seed.copy(), 0.0
    zs = [PROBE_ABOVE + 40] + list(np.arange(PROBE_ABOVE, -below - 1e-6, -PROBE_STEP)) + [PROBE_ABOVE + 40]
    for z in zs:
        q, e = kin.ik(np.array([p[0], p[1], TZ + z]), q, down=True)
        worst = max(worst, float(e))
        if e > 3:
            return False, f"no IK at z {z:+.0f} ({e:.1f} mm)", worst
        for j, jn in enumerate(kin.JOINTS[:4]):
            lo, hi = kin.LIMITS.get(jn, (-np.inf, np.inf))       # radians (URDF + measured stretch test - margin)
            if not lo <= np.radians(q[j]) <= hi:
                return False, f"{jn} {q[j]:.1f} deg outside limits at z {z:+.0f}", worst
        pts = _joint_points(q); tip = kin.fk_xyz(q)
        low = pts[2:-1, 2].min()                      # moving joints (elbow, wrist_flex, wrist_roll) vs the fingertip
        if low < tip[2] + PROBE_LINK_CLEAR:
            return False, f"arm link only {low - tip[2]:.0f} mm above the fingertip at z {z:+.0f}", worst
    return True, "ok", worst


def _load_strict(mv):
    """One Present_Load read of joints 1-3; None on ANY bus error (the Mover's own reader keeps the last value)."""
    try:
        r = mv.f.bus.sync_read("Present_Load", kin.JOINTS, normalize=False)
        return np.array([r[j] / 10.0 for j in kin.JOINTS])[1:4]
    except Exception as e:
        print(f"    telemetry read failed: {e}", flush=True)
        return None


class _ProbeAbort(Exception):
    pass


def _feel_down(mv, p, TZ, z_start, z_stop, say):
    """Guarded descent at spot p from z_start down to z_stop (mm vs the model table), 2 mm steps. Touch = joint load or
    lag off its free-air value on 2 steps, or a hard jump (unchanged 23 Nov rule). -> (contact z or None, kind).
    kind 'lag' / 'hard-lag' = a MEASUREMENT (lag-confirmed). 'load-only' / 'hard-load' = the descent STOPPED for safety
    but it is NOT a touch measurement (27 Nov: load drift after a retract gave false touches 6-10 mm up). None = free."""
    hist, lags0, hits, lag_hits, z = [], [], 0, 0, z_start
    while z >= z_stop - 1e-6:
        q, e = kin.ik(np.array([p[0], p[1], TZ + z]), mv.q, down=True)
        if e > 3:
            raise _ProbeAbort(f"IK failed during descent at z {z:+.0f}")
        mv.move(q, settle_s=0.3)
        qm = mv.read()
        lds = [_load_strict(mv) for _ in range(5)]
        if any(l_ is None for l_ in lds) or not np.all(np.isfinite(qm)):
            raise _ProbeAbort("invalid telemetry")
        ld = np.mean(lds, axis=0); lag = float(np.abs(q - qm)[1:4].max())
        if len(hist) < 3:
            hist.append((ld, lag)); lags0.append(lag); z -= PROBE_STEP; continue
        # LOAD reference ROLLS (the arm's own weight shifts smoothly with the pose: 27 Nov 21:39 a frozen load reference
        # crossed 6 % ~8 mm ABOVE the table at every spot = false touches). LAG reference is FROZEN (the first 3 steps:
        # a rolling one swallowed the real +0.5 deg touch step at 21:25).
        base = np.mean([h[0] for h in hist], axis=0); noise = float(np.std([h[0] for h in hist], axis=0).max())
        lag0 = float(np.mean(lags0))
        dl = float(np.abs(ld - base).max()); dlag = lag - lag0
        hard = dl > 15.0 or dlag > 4.0
        lag_hit = dlag >= PROBE_LAG_TOUCH
        hit = hard or dl > max(6.0, 3 * noise) or lag_hit
        hits = hits + 1 if hit else 0
        lag_hits = lag_hits + 1 if lag_hit else 0
        say(f"    z {z:+.0f}: load {dl:.1f}% lag +{dlag:.1f}{' <- touch' if hit else ''}{' HARD' if hard else ''}")
        if hard or hits >= 2:
            if lag_hits >= 2:
                return z + PROBE_STEP * (lag_hits - 1), "lag"
            if hard and lag_hit:
                return z, "hard-lag"
            say(f"    STOP at z {z:+.0f}: {'hard ' if hard else ''}load change WITHOUT a lag step -> not a touch measurement")
            return None, ("hard-load" if hard else "load-only")
        if not hit:
            hist = hist[1:] + [(ld, lag)]
        z -= PROBE_STEP
    return None, None


def _table_spots(calib, TZ, below, radii=(210.0, 230.0, 250.0, 270.0, 290.0), az_step=10):
    """Validated probe/gauge spots: this arm's table side, bare white table in the top camera, >= 60 mm from
    objects/bins, every descent step passes IK/limits/link clearance. -> (cam, valid, Ai_, n_cand, seed)."""
    cam = cams.Cams.start(("top",))
    img = cam.fresh("top", settle_frames=4)
    img = cv2.resize(img, (640, int(img.shape[0] * 640 / img.shape[1]))) if img.shape[1] > 640 else img
    objs, bins = perceive.segment_g1(img)
    obst = [np.array(perceive.to_mm_z(o["u"], o["v"], TZ + 40.0, calib)) for o in objs]
    for b in bins.values():
        cnt = np.asarray(b["contour"], float).reshape(-1, 2)
        obst += [np.array(perceive.to_mm_z(u, v, TZ + 60.0, calib)) for u, v in cnt[:: max(1, len(cnt) // 40)]]
    # 27 Nov: candidates only on this arm's table side (as pick_spots: right +y, left -y), only where the top camera sees
    # bare WHITE table inside the field (not off-image / border / arm zone), then spread (farthest point) - the old
    # order took the first 4 at r 210 on the arm's OUTER side
    A_ = np.vstack([np.asarray(calib["A_px_to_mm"], float), [0, 0, 1]]); Ai_ = np.linalg.inv(A_)
    hsv_ = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    def on_white_table(p):
        u, v = (Ai_ @ [p[0], p[1], 1.0])[:2]; ui, vi = int(round(u)), int(round(v))
        if not (30 <= ui < 610 and perceive.G1_ARM_ZONE_V + 50 <= vi < 450):
            return False
        patch = hsv_[vi - 12:vi + 13, ui - 12:ui + 13].reshape(-1, 3)
        return bool(np.mean((patch[:, 1] < 45) & (patch[:, 2] > 140)) > 0.95)
    seed = np.array(json.loads((HERE / "skill.json").read_text())["grasp"]["q_deg"], float)
    cand = []
    for r in radii:
        for az in np.radians(np.arange(-60, 61, az_step)):
            p = np.array([r * np.cos(az), r * np.sin(az)])
            if (p[1] > -30 if ARM == "right" else p[1] < 30) and \
               min((np.linalg.norm(p - q) for q in obst), default=1e9) > 60 and on_white_table(p):
                cand.append(p)
    valid = []
    for p in cand:
        sd = seed.copy(); sd[0] = -np.degrees(np.arctan2(p[1], p[0]))
        ok, why, e = _validate_probe_path(p, TZ, below, sd)
        if ok:
            valid.append(p)
    return cam, valid, Ai_, len(cand), seed


def probe_main():
    """TABLE PROBE (2026-11-23, improved 27 Nov): jaws CLOSED and empty, the arm feels down onto bare table at a few free
    spots (2 mm steps from +30 to -BELOW mm around the modelled table; touch = joint load/lag off its free-air value on 2
    steps, or a hard stop on a big jump), measures where the table really is and corrects rock_top_z_mm (median, only if
    the spots agree and each spot repeats).
      --below MM     search depth below the model (default and hard cap 8 since 27 Nov 21:45)
      --repeat N     feel each touched spot N times (retract 10 mm between; default 3)
      --plan         validate every step (IK, joint limits, link clearance) and print the spots: NO motion
      --hold Z       measurement pose: spot 1 only, guarded descent to model+Z, hold 60 s for a ruler, retract
    Spots: this arm's table side, bare white table in the top camera, spread out. Any telemetry/bus/IK error -> stop + home."""
    below = min(_arg("--below", PROBE_BELOW), PROBE_BELOW_MAX); n_rep = int(_arg("--repeat", 3, int))
    hold_z = _arg("--hold", None)
    calib = json.loads(CALIB.read_text()); TZ = execute.table_z(calib)
    cam, valid, Ai_, n_cand, seed = _table_spots(calib, TZ, below)
    spots = []
    if valid:
        spots = [min(valid, key=lambda p: abs(np.hypot(*p) - 250.0))]
        while len(spots) < 5 and len(spots) < len(valid):
            spots.append(max(valid, key=lambda p: min(np.linalg.norm(p - q) for q in spots)))
    if hold_z is not None:
        spots = spots[:1]
    print(f"{ARM}: model table z {TZ:.1f} mm (rock_top_z_mm {calib['rock_top_z_mm']:.1f}); search +{PROBE_ABOVE:.0f} .. "
          f"-{below:.0f} mm; {n_cand} table spots, {len(valid)} pass IK/limits/clearance; using {len(spots)}", flush=True)
    for p in spots:
        sd = seed.copy(); sd[0] = -np.degrees(np.arctan2(p[1], p[0]))
        ok, why, e = _validate_probe_path(p, TZ, below, sd)
        print(f"  spot {np.round(p).tolist()} mm (r {np.hypot(*p):.0f}) px {np.round((Ai_ @ [p[0], p[1], 1.0])[:2]).tolist()}: "
              f"path {why}, worst IK {e:.1f} mm", flush=True)
    if len(spots) < (1 if hold_z is not None else 2):
        print(f"TABLE PROBE {ARM}: only {len(spots)} validated spots -> not running", flush=True); cam.stop(); return
    if "--plan" in sys.argv:                                      # validate only, no motion
        cam.stop(); return
    import two_arm                                                # 27 Nov: was missing (NameError before connecting)
    f = two_arm.connect(ARM); execute.smooth_servos(f)          # refuses a port <-> calibration mismatch
    mv = Mover(f, lambda: False, name=ARM); rest = mv.q.copy()
    mv.gripper(0.0, wait=0.6)                                     # jaws closed: the fingertips touch first
    mv.bias_limit = 0.0
    found, say = [], (lambda m: print(m, flush=True))
    try:
        for p in spots:
            sd = seed.copy(); sd[0] = -np.degrees(np.arctan2(p[1], p[0]))
            q, e = kin.ik(np.array([p[0], p[1], TZ + PROBE_ABOVE + 40]), sd, down=True)
            mv.move(q, settle_s=0.4)
            if hold_z is not None:                                # ruler pose (guarded the same way on the way down)
                c, kind = _feel_down(mv, p, TZ, PROBE_ABOVE, max(hold_z, -below), say)
                if kind is not None:
                    say(f"  HOLD: stopped ({kind}) at {c} before reaching {hold_z:+.0f} -> retracting, nothing held")
                else:
                    say(f"  HOLD at model {hold_z:+.0f} mm (spot {np.round(p).tolist()}). MEASURE the gap fingertips -> table now (120 s)")
                    time.sleep(120.0)
            else:
                reps = []
                c, kind = _feel_down(mv, p, TZ, PROBE_ABOVE, -below, say)
                if c is not None:
                    reps.append(c)
                    for k in range(n_rep - 1):
                        # 27 Nov 22:05: a repeat from 10 mm above the touch started with wound-up load (false touches
                        # +6..+10). Now every repeat = back to the validated approach height, settle 2 s, full descent.
                        up, _ = kin.ik(np.array([p[0], p[1], TZ + PROBE_ABOVE + 40]), mv.q, down=True); mv.move(up, settle_s=2.0)
                        c2, kind2 = _feel_down(mv, p, TZ, PROBE_ABOVE, -below, say)
                        say(f"    repeat {k + 2}: {c2 if c2 is None else f'{c2:+.0f}'} mm")
                        if c2 is None:
                            break
                        reps.append(c2)
                rep_ok = len(reps) == n_rep and (max(reps) - min(reps)) <= PROBE_REPEAT_OK
                say(f"  spot {np.round(p).tolist()}: table at {reps if reps else None} mm vs the model"
                    f"{'' if rep_ok or not reps else f' -> NOT repeatable (need {n_rep} within {PROBE_REPEAT_OK:.0f} mm), not used'}")
                if rep_ok:
                    found.append((p.tolist(), float(np.median(reps)), reps))
            up, _ = kin.ik(np.array([p[0], p[1], TZ + PROBE_ABOVE + 40]), mv.q, down=True); mv.move(up, settle_s=0.2)
    except _ProbeAbort as ex:
        say(f"  PROBE STOPPED: {ex}")
        found = []
    finally:
        try:
            execute.go_home_safe(mv, rest, calib)
        except Exception as ex:
            print("  home failed:", ex, flush=True)
        f.disconnect(); cam.stop()
    if hold_z is not None:
        return
    if len(found) >= 2:
        zs = np.array([c for _, c, _r in found]); spread = float(zs.max() - zs.min())
        plane = None
        if len(found) >= 3:                                       # fitted plane z = a + b x + c y (report; not used)
            X = np.c_[np.ones(len(found)), [p[0] for p, _, _r in found], [p[1] for p, _, _r in found]]
            co, *_ = np.linalg.lstsq(X, zs, rcond=None); res = zs - X @ co
            plane = {"a": round(float(co[0]), 2), "b_mm_per_100": round(float(co[1]) * 100, 2),
                     "c_mm_per_100": round(float(co[2]) * 100, 2), "resid_mm": np.round(res, 1).tolist()}
            print(f"  plane fit: tilt x {plane['b_mm_per_100']:+.1f} / y {plane['c_mm_per_100']:+.1f} mm per 100 mm, "
                  f"residuals {plane['resid_mm']} mm", flush=True)
        print(f"  measured: {zs.tolist()} mm vs model -> median {np.median(zs):+.1f}, spread {spread:.1f} mm", flush=True)
        if spread <= 8.0:
            corr = float(np.median(zs))
            CALIB.with_name(CALIB.stem + "_before_probe.json").write_text(CALIB.read_text())
            calib["rock_top_z_mm"] = round(float(calib["rock_top_z_mm"]) + corr, 1)
            calib["table_probe"] = {"t": time.strftime("%Y-%m-%d %H:%M"), "points": [(p, c, r) for p, c, r in found],
                                    "corr_mm": round(corr, 1), "plane": plane}
            CALIB.write_text(json.dumps(calib, indent=1))
            print(f"TABLE PROBE {ARM}: rock_top_z_mm corrected by {corr:+.1f} mm -> {calib['rock_top_z_mm']:.1f} "
                  f"(table z {calib['rock_top_z_mm'] - calib.get('rock_height_mm', 30.0):.1f}; old kept as {CALIB.stem}_before_probe.json)", flush=True)
        else:
            print(f"TABLE PROBE {ARM}: spots disagree by {spread:.0f} mm {zs.tolist()} -> NOT written", flush=True)
    else:
        print(f"TABLE PROBE {ARM}: only {len(found)} repeatable touches -> NOT written", flush=True)


# ---------------------------------------------------------------------------------------------------------------------
# GAUGE + Z-FIT (user 27 Nov 22:15, "three-layer robust calibration", methods 1 + 2).
# Method 1 = independent PHYSICAL Z truth: the arm hovers its closed jaws (tool vertical) a few mm over bare table, the
# user measures the gap lowest fingertip (the WHITE tip, ~8 mm past the pink sleeve) -> table with a gauge while NOTHING
# moves, then confirms hands clear. Every spot logs commanded/measured joints, FK of both, load, lag, the gap and
# (optionally) the automatic lag-touch at the same spot = a check of the contact detector against the truth.
# Method 2 = --fit-z: constant / table plane / radial models (robust Huber IRLS, LOO + held-out spots, mean AND max),
# both arms separately, valid region = measured reach/azimuth only. Truth is FK(MEASURED joints) - gap: the sag
# integral already removes joint lag during grasps, so the fit only holds the kinematic part (no double compensation).
# Nothing here changes calib*.json or any grasp/motion path; --fit-z --save stores the fit as calib['z_fit'] (inactive).
GAUGE_HOVER = 14.0          # mm over the model table (all touches seen 27 Nov were at <= +6 -> >= 8 mm real gap)
GAUGE_N, GAUGE_VAL = 12, 3  # spots per arm, of which held-out validation spots
GAUGE_RADII = (190.0, 210.0, 230.0, 250.0, 270.0, 290.0, 305.0)
GAUGE_LOG = lambda: HERE / "logs" / f"gauge_{ARM}.jsonl"
GAUGE_CMD = lambda: HERE / "logs" / f"gauge_cmd_{ARM}.txt"


def _gauge_ask(prompt):
    """Operator input: the terminal if there is one, else a one-line file logs/gauge_cmd_<arm>.txt (written for the
    user from chat). Waits as long as needed: the arm only ever HOLDS while waiting."""
    print(f"\n>>> {prompt}", flush=True)
    if sys.stdin.isatty():
        return input(">>> ").strip()
    f, t0 = GAUGE_CMD(), time.time()
    print(f"    (waiting for {f})", flush=True)
    while not f.exists():
        time.sleep(0.3)
        if time.time() - t0 > 60:
            print(f"    ... still waiting: {prompt}", flush=True); t0 = time.time()
    v = f.read_text().strip(); f.unlink()
    print(f"    got: {v!r}", flush=True)
    return v


def _hands_clear(what):
    while True:
        a = _gauge_ask(f"HANDS CLEAR of the arm? type 'go' to {what}  ('q' = stop and go home)").lower()
        if a in ("go", "q"):
            return a == "go"


def _telemetry(mv, n=8):
    qs, lds = [], []
    for _ in range(n):
        qm = mv.read(); ld = _load_strict(mv)
        if ld is None or not np.all(np.isfinite(qm)):
            raise _ProbeAbort("invalid telemetry at the gauge pose")
        qs.append(np.asarray(qm, float)); lds.append(ld); time.sleep(0.05)
    return np.median(qs, axis=0), np.mean(lds, axis=0)


def _gauge_pick(valid, n, n_val):
    """Spread over reach AND azimuth (farthest point in (r, az*200 mm) space); every 4th pick is a held-out spot."""
    if not valid:
        return []
    feat = lambda p: np.array([np.hypot(*p), np.arctan2(p[1], p[0]) * 200.0])
    out = [min(valid, key=lambda p: abs(np.hypot(*p) - 250.0))]
    while len(out) < min(n, len(valid)):
        out.append(max(valid, key=lambda p: min(np.linalg.norm(feat(p) - feat(q)) for q in out)))
    roles = ["val" if (k % 4 == 3 and sum(1 for j in range(k) if j % 4 == 3) < n_val) else "fit" for k in range(len(out))]
    return list(zip(out, roles))


def gauge_main():
    """--gauge [--n 12] [--hover 14] [--no-touch] [--plan] [--start K]: supervised physical Z measurement (method 1)."""
    below = PROBE_BELOW; H = float(_arg("--hover", GAUGE_HOVER)); n = int(_arg("--n", GAUGE_N, int))
    k0 = int(_arg("--start", 1, int)); do_touch = "--no-touch" not in sys.argv
    calib = json.loads(CALIB.read_text()); TZ = execute.table_z(calib)
    cam, valid, Ai_, n_cand, seed = _table_spots(calib, TZ, below, radii=GAUGE_RADII)
    spots = _gauge_pick(valid, n, GAUGE_VAL)
    run = time.strftime("%Y%m%d_%H%M%S")
    print(f"GAUGE {ARM} run {run}: model table z {TZ:.1f} mm, hover +{H:.0f}; {n_cand} spots, {len(valid)} valid, using "
          f"{len(spots)} ({sum(r == 'val' for _, r in spots)} held out); auto touch {'ON' if do_touch else 'off'}", flush=True)
    for k, (p, role) in enumerate(spots, 1):
        print(f"  {k:2d} {role:3s} [{p[0]:6.1f}, {p[1]:6.1f}] r {np.hypot(*p):5.1f} az {np.degrees(np.arctan2(p[1], p[0])):+5.1f}"
              f"  px {np.round((Ai_ @ [p[0], p[1], 1.0])[:2]).tolist()}", flush=True)
    if "--plan" in sys.argv or len(spots) < 4:
        cam.stop(); print("plan only / too few spots -> no motion", flush=True); return
    if not _hands_clear("CONNECT and start (the arm moves to spot 1)"):
        cam.stop(); return
    import two_arm
    f = two_arm.connect(ARM); execute.smooth_servos(f)
    mv = Mover(f, lambda: False, name=ARM); rest = mv.q.copy()
    say = lambda m: print(m, flush=True)
    rest_skill = np.array(json.loads((HERE / "skill.json").read_text())["rest_q_deg"], float)
    if np.abs(rest[:4] - rest_skill[:4]).max() > 15:          # 27 Nov: USB pulled mid-run -> arm left out on the table
        say(f"  arm NOT at rest at connect (q {np.round(rest, 1).tolist()}) -> home = skill rest {rest_skill.round(1).tolist()}")
        rest = rest_skill
    mv.gripper(0.0, wait=0.6); mv.bias_limit = 0.0
    try:
        for k, (p, role) in enumerate(spots, 1):
            if k < k0:
                continue
            sd = seed.copy(); sd[0] = -np.degrees(np.arctan2(p[1], p[0]))
            q, e = kin.ik(np.array([p[0], p[1], TZ + PROBE_ABOVE + 40]), sd, down=True); mv.move(q, settle_s=2.0)
            say(f"\n=== spot {k}/{len(spots)} ({role}) [{p[0]:.0f}, {p[1]:.0f}] r {np.hypot(*p):.0f}: guarded descent to +{H:.0f}")
            c, kind = _feel_down(mv, p, TZ, max(PROBE_ABOVE, H), H, say)   # hover above +30: one step straight to it
            rec = {"t": time.strftime("%Y-%m-%d %H:%M:%S"), "run": run, "arm": ARM, "k": k, "role": role,
                   "p": [round(float(v), 1) for v in p], "TZ": TZ, "rock_top_z_mm": calib["rock_top_z_mm"], "hover": H,
                   "camera_fp": calib.get("A_px_to_mm")}
            if kind is not None:
                say(f"  stopped ({kind}) at {c} BEFORE the hover height -> no gauge reading here")
                rec.update(gap_mm=None, note=f"stopped before hover: {kind} at {c}")
            else:
                q_cmd = np.asarray(mv.q, float).copy()
                time.sleep(1.5)
                q_meas, load = _telemetry(mv)
                fk_c, fk_m = kin.fk_xyz(q_cmd), kin.fk_xyz(q_meas)
                say(f"  HOLDING. model tip z {fk_c[2] - TZ:+.1f} (cmd) / {fk_m[2] - TZ:+.1f} (measured joints) mm vs the "
                    f"model table; lag {np.round(q_cmd - q_meas, 2)[:4].tolist()} deg; load {np.round(load, 1).tolist()} %")
                while True:
                    a = _gauge_ask("MEASURE the gap: lowest WHITE fingertip -> table, in mm (e.g. 7.5). "
                                   "'t' = touching, 's' = skip, 'q' = stop. Nothing moves now.").lower()
                    try:
                        gap = float(a); break
                    except ValueError:
                        if a in ("t", "s", "q"):
                            gap = a; break
                if gap == "q":
                    raise _ProbeAbort("operator stop")
                rec.update(q_cmd=np.round(q_cmd, 3).tolist(), q_meas=np.round(q_meas, 3).tolist(),
                           fk_cmd=np.round(fk_c, 2).tolist(), fk_meas=np.round(fk_m, 2).tolist(),
                           lag_deg=np.round(q_cmd - q_meas, 3).tolist(), load_pct=np.round(load, 2).tolist(),
                           gap_mm=gap if isinstance(gap, float) else None,
                           note={"t": "TOUCHING at hover (no gap)", "s": "skipped"}.get(gap, ""))
                if isinstance(gap, float):
                    rec["table_vs_model_mm"] = round(float(fk_m[2] - gap - TZ), 2)
                    say(f"  -> table at {rec['table_vs_model_mm']:+.1f} mm vs the model (truth)")
                if not _hands_clear("continue (retract" + (" + automatic touch check)" if do_touch else ")")):
                    raise _ProbeAbort("operator stop")
                if do_touch and gap not in ("t",):
                    up, _ = kin.ik(np.array([p[0], p[1], TZ + PROBE_ABOVE + 40]), mv.q, down=True); mv.move(up, settle_s=2.0)
                    ca, ka = _feel_down(mv, p, TZ, PROBE_ABOVE, -below, say)
                    rec.update(auto_touch=ca, auto_kind=ka)
                    if "table_vs_model_mm" in rec and ca is not None:
                        say(f"  auto touch {ca:+.0f} ({ka}) vs truth {rec['table_vs_model_mm']:+.1f} -> detector error "
                            f"{ca - rec['table_vs_model_mm']:+.1f} mm")
            with open(GAUGE_LOG(), "a") as fh:
                fh.write(json.dumps(rec) + "\n")
            up, _ = kin.ik(np.array([p[0], p[1], TZ + PROBE_ABOVE + 40]), mv.q, down=True); mv.move(up, settle_s=0.5)
    except _ProbeAbort as ex:
        say(f"  GAUGE STOPPED: {ex}")
    finally:
        try:
            if _hands_clear("let the arm go HOME"):
                execute.go_home_safe(mv, rest, calib)
            else:
                say("  NOT homing (operator): the arm holds; torque stays on")
        except Exception as ex:
            print("  home failed:", ex, flush=True)
        f.disconnect()
        cam.stop()
    print(f"GAUGE {ARM}: readings appended to {GAUGE_LOG()}. Next: python selfcal.py --arm {ARM} --fit-z", flush=True)


def _huber_fit(X, y, delta=1.5, iters=30):
    w = np.ones(len(y))
    for _ in range(iters):
        W = np.sqrt(w); co, *_ = np.linalg.lstsq(X * W[:, None], y * W, rcond=None)
        r = np.abs(y - X @ co); w = np.where(r <= delta, 1.0, delta / np.maximum(r, 1e-9))
    return co


Z_MODELS = {"constant": lambda x, y: np.c_[np.ones(len(x))],
            "plane":    lambda x, y: np.c_[np.ones(len(x)), x, y],
            "radial":   lambda x, y: np.c_[np.ones(len(x)), np.hypot(x, y)]}


def zfit_main():
    """--fit-z [--run RUNID] [--save]: method 2 on the gauge truth (no motion). Reports every model's fit / LOO /
    held-out mean+max, the auto-touch detector error, and a joint-offset diagnostic."""
    rows = [json.loads(l) for l in GAUGE_LOG().read_text().splitlines() if l.strip()] if GAUGE_LOG().exists() else []
    run = _arg("--run", None, str)
    rows = [r for r in rows if r.get("table_vs_model_mm") is not None and (run is None or r["run"] == run)]
    if run is None and rows:                                      # default: the newest run only (same calib/TZ)
        run = rows[-1]["run"]; rows = [r for r in rows if r["run"] == run]
    fit = [r for r in rows if r["role"] == "fit"]; val = [r for r in rows if r["role"] == "val"]
    print(f"Z-FIT {ARM} run {run}: {len(fit)} fit + {len(val)} held-out gauge readings", flush=True)
    if len(fit) < 4:
        print("  need >= 4 fit readings", flush=True); return
    P = lambda R: (np.array([r["fk_meas"][0] for r in R]), np.array([r["fk_meas"][1] for r in R]),
                   np.array([r["table_vs_model_mm"] for r in R]))
    xf, yf, zf = P(fit)
    for r in rows:
        print(f"   {r['k']:2d} {r['role']:3s} r {np.hypot(*r['fk_meas'][:2]):5.1f} az {np.degrees(np.arctan2(r['fk_meas'][1], r['fk_meas'][0])):+5.1f}"
              f"  gap {r['gap_mm']:5.1f}  table {r['table_vs_model_mm']:+6.1f}  lag {np.round(r['lag_deg'][1:4], 2).tolist()}"
              f"  auto {r.get('auto_touch')} ({r.get('auto_kind')})", flush=True)
    rmin, rmax = float(np.hypot(xf, yf).min()), float(np.hypot(xf, yf).max())
    amin, amax = [float(np.degrees(f_(np.arctan2(yf, xf)))) for f_ in (np.min, np.max)]
    res = {}
    for name, F in Z_MODELS.items():
        co = _huber_fit(F(xf, yf), zf); e_fit = zf - F(xf, yf) @ co
        loo = []
        for i in range(len(zf)):
            m = np.arange(len(zf)) != i
            if m.sum() < F(xf[:1], yf[:1]).shape[1] + 1:
                break
            c_ = _huber_fit(F(xf[m], yf[m]), zf[m]); loo.append(float(zf[i] - (F(xf[i:i + 1], yf[i:i + 1]) @ c_)[0]))
        ev = []
        if val:
            xv, yv, zv = P(val); ev = (zv - F(xv, yv) @ co).tolist()
        st = lambda a: (float(np.mean(np.abs(a))), float(np.max(np.abs(a)))) if len(a) else (None, None)
        res[name] = {"coef": np.round(co, 5).tolist(), "fit": st(e_fit), "loo": st(loo), "val": st(ev)}
        f2 = lambda t: "  -  " if t[0] is None else f"{t[0]:4.1f}/{t[1]:4.1f}"
        print(f"  {name:8s} coef {np.round(co, 4).tolist()}  |err| mean/max  fit {f2(res[name]['fit'])}  "
              f"LOO {f2(res[name]['loo'])}  held-out {f2(res[name]['val'])} mm", flush=True)
    # pick: lowest LOO mean; a simpler model wins if within 0.3 mm of it
    order = list(Z_MODELS); best = min(order, key=lambda m: res[m]["loo"][0])
    for m in order:
        if res[m]["loo"][0] <= res[best]["loo"][0] + 0.3:
            best = m; break
    print(f"  -> recommended: {best} (valid r {rmin:.0f}-{rmax:.0f} mm, az {amin:+.0f}..{amax:+.0f} deg; outside = no extrapolation)", flush=True)
    if "plane" in res:
        a_, b_ = res["plane"]["coef"][1:3]
        print(f"  plane tilt: {a_ * 100:+.1f} mm/100 mm along x, {b_ * 100:+.1f} along y (a real table tilt would show the "
              f"same on BOTH arms in table coordinates; arm sag shows as radial on each arm)", flush=True)
    au = [(r["auto_touch"] - r["table_vs_model_mm"]) for r in rows if r.get("auto_touch") is not None]
    rej = [r.get("auto_kind") for r in rows if r.get("auto_kind") in ("load-only", "hard-load")]
    if au:
        print(f"  auto lag-touch vs truth: n {len(au)}, mean {np.mean(au):+.1f}, |max| {np.max(np.abs(au)):.1f} mm; "
              f"load-only stops rejected: {len(rej)}", flush=True)
    # joint-offset diagnostic (NOT for deployment: it would also move XY and invalidate the camera calibration)
    Q = np.array([r["q_meas"] for r in fit + val], float); G = np.array([r["gap_mm"] for r in fit + val], float)
    TZ = float(rows[0].get("TZ", execute.table_z(json.loads(CALIB.read_text()))))
    d = np.zeros(4)                                              # lift, elbow, wrist_flex offsets (deg) + table z
    def resid(d):
        return np.array([kin.fk_xyz(q + np.r_[0, d[0], d[1], d[2], 0])[2] for q in Q]) - G - (TZ + d[3])
    for _ in range(25):
        r0 = resid(d); J = np.zeros((len(r0), 4))
        for j in range(4):
            dd = d.copy(); dd[j] += 0.05; J[:, j] = (resid(dd) - r0) / 0.05
        JtJ = J.T @ J + np.diag([0.5, 0.5, 0.5, 0.0]); d = d - np.linalg.solve(JtJ, J.T @ r0)
    rr = resid(d)
    print(f"  joint-offset diagnostic: lift {d[0]:+.2f} elbow {d[1]:+.2f} wrist_flex {d[2]:+.2f} deg, table {d[3]:+.1f} mm "
          f"-> |resid| mean {np.mean(np.abs(rr)):.1f} max {np.max(np.abs(rr)):.1f} mm (diagnostic only)", flush=True)
    hv = res[best]["val"][1] if res[best]["val"][1] is not None else res[best]["loo"][1]
    print(f"  acceptance (independent max <= 3 mm): {'PASS' if hv <= 3.0 else 'FAIL'} ({hv:.1f} mm)", flush=True)
    out = {"t": time.strftime("%Y-%m-%d %H:%M"), "run": run, "TZ": TZ, "models": res, "recommended": best,
           "valid": {"r_mm": [round(rmin, 1), round(rmax, 1)], "az_deg": [round(amin, 1), round(amax, 1)]},
           "basis": "table_vs_model_mm = FK(measured joints).z - gap - TZ", "active": False,
           "joint_offset_diag_deg": np.round(d[:3], 2).tolist()}
    (HERE / "logs" / f"zfit_{ARM}_{run}.json").write_text(json.dumps(out, indent=1))
    print(f"  saved logs/zfit_{ARM}_{run}.json", flush=True)
    if "--save" in sys.argv:
        cal = json.loads(CALIB.read_text()); cal["z_fit"] = out; CALIB.write_text(json.dumps(cal, indent=1))
        print(f"  stored as {CALIB.name}['z_fit'] with active=False (nothing in grasp/motion reads it yet)", flush=True)


def zactivate_main(on):
    """--z-activate / --z-deactivate: switch the stored gauge fit on/off for grasp tips + nudges (execute.table_z(xy)).
    Activation refused if the recommended model's held-out (else LOO) MAX error > 3 mm, or in competition mode."""
    import os
    if os.environ.get("CHAND_COMPETITION") == "1":
        print("competition freeze is ON -> calibration not changed", flush=True); return
    cal = json.loads(CALIB.read_text()); zf = cal.get("z_fit")
    if not zf:
        print(f"{CALIB.name}: no z_fit stored (run --fit-z --save first)", flush=True); return
    m = zf["models"][zf["recommended"]]; hv = m["val"][1] if m["val"][1] is not None else m["loo"][1]
    if on and hv > 3.0 and "--force" not in sys.argv:
        print(f"REFUSED: {zf['recommended']} independent max error {hv:.1f} mm > 3 mm", flush=True); return
    bk = HERE / "logs" / f"{CALIB.stem}_before_zfit_{'on' if on else 'off'}_{time.strftime('%Y%m%d_%H%M%S')}.json"
    bk.write_text(CALIB.read_text())
    zf["active"] = bool(on); cal["z_fit"] = zf; CALIB.write_text(json.dumps(cal, indent=1))
    for r_ in (190, 230, 270, 305):
        print(f"  r {r_}: table {execute.table_z(cal, (r_ * 0.94, r_ * 0.34)):+.1f} vs constant {execute.table_z(cal):+.1f} mm", flush=True)
    print(f"{CALIB.name}: z_fit {zf['recommended']} active={zf['active']} (backup {bk.name})", flush=True)


def hover_main():
    import two_arm
    skill = json.loads((HERE / "skill.json").read_text())
    calib = json.loads(CALIB.read_text())
    tz = execute.table_z(calib)
    cam = cams.Cams.start(("top",))
    img0 = cam.fresh("top", settle_frames=3)
    img0 = cv2.resize(img0, (640, int(img0.shape[0] * 640 / img0.shape[1]))) if img0.shape[1] > 640 else img0
    objs, bins = perceive.segment_g1(img0)
    A = np.vstack([np.asarray(calib["A_px_to_mm"], float), [0, 0, 1]]); Ainv = np.linalg.inv(A)
    px_of = lambda x, y: (Ainv @ [x, y, 1.0])[:2]
    blockers = [np.array([o["u"], o["v"]]) for o in objs]
    def free(x, y):
        p = px_of(x, y)
        if not (40 <= p[0] <= 600 and 60 <= p[1] <= 450):
            return False
        if any(np.hypot(*(p - b)) < 50 for b in blockers):
            return False
        return not any(cv2.pointPolygonTest(bn["contour"].astype(np.float32), (float(p[0]), float(p[1])), True) > -30
                       for bn in bins.values())
    cand = [s_ for s_ in pick_spots(skill, calib, 120) if free(*s_[:2])]
    # spread: farthest-point pick of up to N
    spots = []
    for s_ in sorted(cand, key=lambda s_: -np.hypot(*s_[:2])):
        if all(np.hypot(*(np.array(s_[:2]) - t[:2])) > 35 for t in spots):
            spots.append(np.array(s_[:2], float))
        if len(spots) >= N:
            break
    print(f"{ARM} hover calibration: {len(spots)} free spots {np.round(spots).tolist()} (objects {len(objs)}, bins {list(bins)})", flush=True)
    if len(spots) < 5:
        print("fewer than 5 free spots -> not running", flush=True); return
    f = two_arm.connect(ARM); print("servo ramps:", execute.smooth_servos(f), flush=True)
    mv = Mover(f, None, name=ARM); rest = mv.q.copy()
    down = np.array([0, 0, -1.0]); pts = []
    q = mv.q.copy()
    try:
        prev = None
        for k, (x, y) in enumerate(spots):
            top = np.array([x, y, tz + TRANSIT_H]); low = np.array([x, y, tz + HOVER_H])
            q_top, e = kin.ik(top, np.array(skill["grasp"]["q_deg"], float), down=True)   # rest-pose seed diverged
            if e > 3:
                print(f"  spot {k}: no IK ({e:.1f} mm), skipped", flush=True); continue
            if prev is None:
                mv.move(q_top, grip=GRIP)
            else:
                path, e2 = execute.line(prev, top, mv.q, down)
                if e2 > 4:
                    print(f"  spot {k}: no straight transit, skipped", flush=True); continue
                mv.follow(path[1:], grip=GRIP, peak_deg_s=30)
            path, e3 = execute.line(top, low, mv.q, down)
            mv.follow(path[1:], grip=GRIP, peak_deg_s=20); mv.move(path[-1], grip=GRIP, settle_s=1.0)
            T_ = kin.fk(mv.read()); jaw = T_[:3, 3] - 5.0 * T_[:3, 0]          # closed jaws: centre ~5 mm off the face
            obs = []
            for _ in range(3):
                im = cam.fresh("top", settle_frames=1)
                im = cv2.resize(im, (640, int(im.shape[0] * 640 / im.shape[1]))) if im.shape[1] > 640 else im
                c, area = _pink_px(im, px_of(*jaw[:2]))
                if c is not None:
                    obs.append(c)
            if len(obs) >= 2:
                c = np.median(obs, 0)
                mxy = np.array(perceive.to_mm_z(c[0], c[1], jaw[2] + 15.0, calib))
                pts.append({"px": c.round(1).tolist(), "fk_xyz": jaw.round(1).tolist(), "model_xy": mxy.round(1).tolist()})
                print(f"  spot {k}: px {c.round(0).tolist()} model {mxy.round(0).tolist()} fk {jaw[:2].round(0).tolist()} "
                      f"err {np.hypot(*(mxy - jaw[:2])):.1f} mm", flush=True)
                cv2.imwrite(str(HERE / "logs" / f"hover_{ARM}_{k}.jpg"), im)
            else:
                print(f"  spot {k}: grips not found", flush=True)
            path, _ = execute.line(low, top, mv.q, down); mv.follow(path[1:], grip=GRIP, peak_deg_s=20)
            prev = top
    finally:
        try:
            execute.go_home_safe(mv, rest, calib)
        finally:
            f.disconnect()
    (HERE / f"hover_points_{ARM}.json").write_text(json.dumps(pts, indent=1))
    if len(pts) < 5:
        print(f"only {len(pts)} points: calibration NOT changed", flush=True); return
    M = np.array([p["model_xy"] for p in pts]); F = np.array([np.array(p["fk_xyz"][:2]) for p in pts])
    before = np.hypot(*(M - F).T)
    def fit(Mi, Fi):
        X = np.c_[Mi, np.ones(len(Mi))]
        if len(Mi) >= 6:
            C, *_ = np.linalg.lstsq(X, Fi, rcond=None); return C.T                       # 2x3 affine
        mt = Mi.mean(0); ft = Fi.mean(0); return np.c_[np.eye(2), ft - mt]           # translation only
    loo = []
    for i in range(len(M)):
        keep = np.arange(len(M)) != i
        C = fit(M[keep], F[keep]); loo.append(np.hypot(*(C @ [*M[i], 1] - F[i])))
    C = fit(M, F)
    print(f"current model error: mean {before.mean():.1f} max {before.max():.1f} mm | corrected (leave-one-out): "
          f"mean {np.mean(loo):.1f} max {np.max(loo):.1f} mm | mean shift {np.round((F - M).mean(0), 1).tolist()} mm", flush=True)
    if np.mean(loo) < before.mean() - 2.0 and np.mean(loo) < 10.0:
        old = dict(calib)
        (HERE / CALIB.name.replace(".json", "_before_hover.json")).write_text(json.dumps(old, indent=1))
        A2 = np.asarray(calib["A_px_to_mm"], float)
        calib["A_px_to_mm"] = (C[:, :2] @ A2 + np.c_[np.zeros((2, 2)), C[:, 2]]).tolist()
        if calib.get("camera_mm") is not None:
            cm = np.asarray(calib["camera_mm"], float); calib["camera_mm"] = [*(C @ [cm[0], cm[1], 1]).round(1).tolist(), cm[2]]
        calib["hover_fix"] = {"t": time.strftime("%Y-%m-%d %H:%M"), "n": len(pts), "before_mm": round(float(before.mean()), 1),
                              "loo_mm": round(float(np.mean(loo)), 1), "C": np.round(C, 5).tolist()}
        CALIB.write_text(json.dumps(calib, indent=1))
        print(f"WROTE {CALIB.name} (old kept as {CALIB.name.replace('.json', '_before_hover.json')})", flush=True)
    else:
        print("correction does not clearly help -> calibration NOT changed", flush=True)


GRIP = 2.0


if __name__ == "__main__":
    if "--gauge" in sys.argv:
        gauge_main()
    elif "--fit-z" in sys.argv:
        zfit_main()
    elif "--z-activate" in sys.argv or "--z-deactivate" in sys.argv:
        zactivate_main("--z-activate" in sys.argv)
    else:
        probe_main() if "--probe" in sys.argv else (hover_main() if "--hover" in sys.argv else main())
