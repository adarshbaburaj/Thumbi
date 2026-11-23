"""Final (Tower Construction Duel, rulebook v0.8 5.8.4) trial: stack the cubes on the table into ONE tower (2026-11-23).

Rules that shape the plan: 5 points per block of STABLE height (5 s), +10 for an aligned, balanced tower; blocks are the
official cubes; throwing only once the own tower is >= 6 high (not here).
Reach (kin check): a vertical gripper places only up to ~120 mm (4 small cubes). Tilted 45 deg outward it reaches
260-310 mm at r 230-260 mm -> every cube is PICKED and PLACED with the SAME tilt (cube stays level: the tilt is about
the jaw axis), gripped above its middle so its bottom face is free.
  * one BUILDER arm, one tower spot -> every cube gets the same yaw (aligned tower)
  * tower spot: free table (>= SPOT_FREE_MM from any object) at r SPOT_R from the builder, reachable at the planned top
  * order: large cubes first (stable base), then small; nearest first
  * place by FEEL (execute.place_by_feel): down in 2 mm steps onto the tower top, release at the first touch
  * open slowly, back out along the tool axis, park out of the camera view
  * after each cube the top camera finds the top block; the next cube aims at THAT centre (no drift build-up);
    top moved > LEAN_MM -> stop (leaning / fell)
  python stack_trial.py --dry            # plan + picture logs/stack/stack_plan.jpg, no motion
  python stack_trial.py [--arm right]    # live: SPACE starts, Q freezes, close the window twice = end
"""
import argparse, atexit, json, sys, time, threading
from pathlib import Path
import numpy as np
import cv2
import kin, execute, perceive, cams, two_arm

HERE = Path(__file__).parent
OUT = HERE / "logs" / "stack"; OUT.mkdir(parents=True, exist_ok=True)
ap = argparse.ArgumentParser()
ap.add_argument("--dry", action="store_true")
ap.add_argument("--arm", choices=("right", "left"), default="right")
ap.add_argument("--tilt", type=float, default=0.0, help="0 = pick and place from the TOP (user 2026-11-23, safer); 45 = side")
ap.add_argument("--max-blocks", type=int, default=5)
A = ap.parse_args()

SIZE_MM = {"small": 30.0, "large": 45.0}
TOP = True                # set from --tilt in main
SPOT_R = (210.0, 260.0)
SPOT_FREE_MM = 70.0
EDGE_PX = 50              # keep the tower this far inside the top image
AZ_PREF = -25.0           # right arm: face the table middle (the left arm: +25, set in main)
GRIP_FRAC = 0.60          # fingertips at 60 % of the cube height: the bottom face stays free for stacking
CLEAR_MM = 35.0           # carry height above the tower top
LEAN_MM = 25.0
BACK_MM = 40.0            # back out along the tool axis after releasing


def tool_axis(xy, tilt):
    u = np.asarray(xy, float) / np.linalg.norm(xy); t = np.radians(tilt)
    return np.array([u[0] * np.sin(t), u[1] * np.sin(t), -np.cos(t)])


def ik_level(p, seed, ax):
    """IK with the jaws level (closing across the approach, like the low/tilted grasp)."""
    s = np.array(seed, float)
    u = p[:2] / np.linalg.norm(p[:2])
    s[4] = execute.roll_for_close(s, [-u[1], u[0]])
    q, e = kin.ik(p, s, down=False, axis=ax)
    q2 = q.copy(); q2[4] = execute.roll_for_close(q, [-u[1], u[0]])
    return kin.ik(p, q2, down=False, axis=ax)


def main():
    cal = json.loads((HERE / {"right": "calib.json", "left": "calib_left.json"}[A.arm]).read_text())
    TZ = execute.table_z(cal)
    global AZ_PREF, TOP
    TOP = A.tilt < 1.0
    AZ_PREF = -25.0 if A.arm == "right" else 25.0
    skill = json.loads((HERE / "skill.json").read_text())
    cam = cams.Cams.start(("top",) if A.dry else ("top", f"{A.arm}_wrist")); atexit.register(cam.stop)

    def look():
        img = cam.fresh("top", settle_frames=3)
        img = cv2.resize(img, (640, int(img.shape[0] * 640 / img.shape[1]))) if img.shape[1] > 640 else img
        objs, bins = perceive.segment_g1(img)
        return img, objs, bins

    img, objs, bins = look()
    cubes = []
    for o in objs:
        H = SIZE_MM[o["size"]]
        xy = np.array(perceive.to_mm_z(o["u"], o["v"], TZ + H, cal))
        r = float(np.hypot(*xy))
        if execute.REACH_MM[0] <= r <= execute.REACH_MM[1]:
            cubes.append({**o, "xy": xy, "H": H, "r": r, "id": f"{o['colour']}_{o['size']}_{len(cubes)}"})
    if not cubes:
        print("STOP: no cubes within the builder's reach"); return
    cubes.sort(key=lambda c: (-c["H"], c["r"]))
    pool = list(cubes)                                       # every reachable cube (swap-in for boxed-in ones)
    cubes = cubes[:A.max_blocks]
    # ACCESS ORDER: the tilted grasp sweeps a corridor from the builder's side; pick, at each step, the largest cube
    # whose corridor is clear of the cubes still on the table (taking cubes away frees the others)
    def corridor_clear(c, rest_):
        u_ = c["xy"] / np.linalg.norm(c["xy"]); n_ = np.array([-u_[1], u_[0]])
        for o_ in rest_:
            d_ = o_["xy"] - c["xy"]; along, across = float(d_ @ u_), float(d_ @ n_)
            if -75.0 < along < 10.0 and abs(across) < 37.5 + o_["H"] / 2:
                return False
        return True
    order, left_ = [], list(cubes)
    while left_:
        Hmax = max(c["H"] for c in left_)                    # size first (never a large cube on a small one) ...
        same = [c for c in left_ if c["H"] == Hmax]
        ok_ = [c for c in same if corridor_clear(c, [o_ for o_ in left_ if o_ is not c])]   # ... then a clear approach
        nxt = min(ok_ or same, key=lambda c: c["r"])
        if not ok_:
            print(f"  note: {nxt['colour']} {nxt['size']} cube has a neighbour in its approach corridor", flush=True)
        order.append(nxt); left_.remove(nxt)
    cubes = order
    top_h = sum(c["H"] for c in cubes)
    A_ = np.vstack([np.asarray(cal["A_px_to_mm"], float), [0, 0, 1]])
    def px_fast(xy):                                         # mm (table) -> px, flat calibration inverse
        return np.linalg.solve(A_, [xy[0], xy[1], 1.0])[:2]
    # tower spot: free, reachable with the tilt up to the planned top (+ grip and clearance)
    best = None
    all_xy = [np.array(perceive.to_mm_z(o["u"], o["v"], TZ + SIZE_MM[o["size"]], cal)) for o in objs]
    for b in bins.values():                                  # bins are obstacles too (first plan put the tower between two)
        cnt = np.asarray(b["contour"], float).reshape(-1, 2)
        all_xy += [np.array(perceive.to_mm_z(u, v, TZ + 60.0, cal)) for u, v in cnt[:: max(1, len(cnt) // 40)]]
    seed0 = np.array(skill["grasp"]["q_deg"], float)
    for r in np.arange(SPOT_R[0], SPOT_R[1] + 1, 10):
        for az in np.radians(np.arange(-40, 41, 5)):
            p = np.array([r * np.cos(az), r * np.sin(az)])
            if min((np.linalg.norm(p - q) for q in all_xy), default=1e9) < SPOT_FREE_MM:
                continue
            pu, pv = px_fast(p)
            if not (EDGE_PX <= pu <= 640 - EDGE_PX and EDGE_PX <= pv <= 480 - EDGE_PX):
                continue                                     # the top camera must see the whole tower
            sd = seed0.copy(); sd[0] = -np.degrees(az)
            if TOP:                                          # straight down: how many blocks fit under the reach?
                hh, fit = 0.0, 0
                for c_ in cubes:
                    q, e = kin.ik(np.array([p[0], p[1], TZ + hh + c_["H"] - 10.0]), sd, down=True)
                    if e > 3.0:
                        break
                    hh += c_["H"]; fit += 1
                if fit < 2:
                    continue
                e = 0.0
            else:
                fit = len(cubes)
                z_need = TZ + top_h + CLEAR_MM + GRIP_FRAC * 45.0
                q, e = ik_level(np.array([p[0], p[1], z_need]), sd, tool_axis(p, A.tilt))
            q0, e0 = ik_level(np.array([p[0], p[1], TZ + GRIP_FRAC * 45.0]), sd, tool_axis(p, A.tilt))
            if e > 3.0 or e0 > 3.0:
                continue
            score = -100.0 * fit + abs(np.degrees(az) - AZ_PREF) + 0.2 * abs(r - 235)   # most blocks first
            if best is None or score < best[0]:
                best = (score, p, fit)
    if best is None:
        print(f"STOP: no free tower spot (>= {SPOT_FREE_MM:.0f} mm from every object) reachable up to {top_h:.0f} mm"); return
    tower = best[1]
    if best[2] < len(cubes):
        print(f"  reach: {best[2]} of {len(cubes)} blocks fit at this spot (straight-down placing tops out ~120 mm)", flush=True)
        cubes = cubes[:best[2]]; top_h = sum(c["H"] for c in cubes)
    # ---- SPREAD (user 2026-11-23: "if it's too close, have a function to spread it out") -------------------------
    # A top grasp needs room for BOTH fingertips beside the cube (pads ~W/2 + 12 mm out, 22 x 28 mm, like the mission's
    # vertical footprint). If every grasp direction has a neighbour (object, bin or the tower) under a pad, the cube is
    # PUSHED (execute.nudge_object: closed jaws, tool straight down, 12 mm over the table) ~50 mm to the reachable
    # direction that gives it the most room. Checks run in a 1 mm table raster in the builder's arm frame:
    #   pusher start (45 mm behind the cube) free, the cube's path free (after the first 15 mm), end inside reach and
    #   the top-camera view, never toward the tower / bins, and the room must grow by >= 8 mm, else no push.
    GX0, GY0, GW, GH = -150, -450, 700, 900
    A2 = np.asarray(cal["A_px_to_mm"], float)[:, :2]
    SPREAD_D_MM, SPREAD_MAX, TOWER_KEEP_MM = 50.0, 2, 40.0

    def to_g(xy):
        return np.round(np.asarray(xy, float).reshape(-1, 2) - [GX0, GY0]).astype(np.int32)

    def dt_at(dt, xy):
        g = to_g(xy)[0]
        return float(dt[np.clip(g[1], 0, GH - 1), np.clip(g[0], 0, GW - 1)])

    def obj_mm_poly(o):
        """Object outline in arm mm at its top height (or None: then a disc of 0.6 x size)."""
        cnt = np.asarray(o["contour"], float).reshape(-1, 2) if o.get("contour") is not None else None
        if cnt is None or len(cnt) < 3:
            return None
        cnt = cnt[:: max(1, len(cnt) // 60)]
        Ho = SIZE_MM.get(o.get("size"), 30.0)
        return np.array([perceive.to_mm_z(u, v, TZ + Ho, cal) for u, v in cnt])

    def is_self(c, o):
        return c is not None and np.hypot(o["u"] - c["u"], o["v"] - c["v"]) < 4

    def obstacles(c, objs_, bins_, tower_xy, moved=None):
        """1 mm raster (arm frame, table) of everything except cube c: other objects (outline at their top height),
        bins, and a disc around the tower spot. moved: {index in objs_: (dx, dy) mm} = simulate a pushed neighbour."""
        m = np.zeros((GH, GW), np.uint8)
        for i_, o in enumerate(objs_):
            if is_self(c, o):
                continue                                           # the cube itself
            sh = np.asarray((moved or {}).get(i_, (0.0, 0.0)), float)
            poly = obj_mm_poly(o)
            if poly is None:
                Ho = SIZE_MM.get(o.get("size"), 30.0)
                cv2.circle(m, tuple(int(x) for x in to_g(np.array(perceive.to_mm_z(o["u"], o["v"], TZ + Ho, cal)) + sh)[0]),
                           int(Ho * 0.6), 1, -1)
            else:
                cv2.fillPoly(m, [to_g(poly + sh)], 1)
        for b in bins_.values():
            cnt = np.asarray(b["contour"], float).reshape(-1, 2); cnt = cnt[:: max(1, len(cnt) // 60)]
            cv2.fillPoly(m, [to_g([perceive.to_mm_z(u, v, TZ + 60.0, cal) for u, v in cnt])], 1)
        cv2.circle(m, tuple(int(x) for x in to_g(tower_xy)[0]), int(TOWER_KEEP_MM), 1, -1)
        return m

    def clear_grasps(c, obst, dbg=None):
        """(all grasp-predictor candidates, those whose two fingertip pads land on free table (dilated 4 mm))."""
        if c.get("contour") is None:
            return [], []
        gs = perceive.grasp_candidates(c["contour"])
        ob = cv2.dilate(obst, np.ones((9, 9), np.uint8))
        ok = []
        for g in gs:
            n_ = A2 @ np.array(g["close_dir_px"]); n_ /= max(1e-6, np.linalg.norm(n_)); t_ = np.array([-n_[1], n_[0]])
            cen = np.array(perceive.to_mm_z(g["u"], g["v"], TZ + c["H"], cal))
            fp = np.zeros_like(obst)
            for s_ in (-1, 1):
                pc = cen + s_ * (c["H"] / 2 + 12.0) * n_
                poly = [pc + a_ * 11.0 * n_ + b_ * 14.0 * t_ for a_, b_ in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
                cv2.fillPoly(fp, [to_g(poly)], 1)
            if int((fp & ob).sum()) <= 15:
                ok.append(g)
            if dbg is not None:
                dbg.append(fp)
        return gs, ok

    def spread_options(c, obst, why=None):
        """All safe pushes of object c (dict with xy, H), most room at the end first. The pusher reaches o + (push_mm
        - 30) d and the object's near face sits W/2 (+ ~5 mm finger) behind -> push_mm = D + 30 - W/2 - 5 moves it ~D."""
        dt = cv2.distanceTransform((obst == 0).astype(np.uint8), cv2.DIST_L2, 5)
        o = np.asarray(c["xy"], float); W = c["H"]; room0 = dt_at(dt, o)
        need_path = 0.62 * W + 3.0                                 # cube corner + margin (it may turn while pushed)
        seed = np.array(skill["grasp"]["q_deg"], float); down = np.array([0, 0, -1.0])
        opts = []
        for ang in np.radians(np.arange(0, 360, 15)):
            d = np.array([np.cos(ang), np.sin(ang)]); end = o + SPREAD_D_MM * d; s = o - 45.0 * d
            bad = None
            r_max = max(execute.REACH_MM[1] - 15, min(np.hypot(*o) + 5, execute.REACH_MM[1] - 2))   # edge cube: sideways OK
            if not (execute.REACH_MM[0] + 10 <= np.hypot(*end) <= r_max):
                bad = "end out of reach"
            elif not (40 <= px_fast(end)[0] <= 600 and 40 <= px_fast(end)[1] <= 440):
                bad = "end out of view"
            elif dt_at(dt, s) < 18.0:                              # room for the closed jaws behind the object
                bad = "no room behind"
            elif min(dt_at(dt, o + t * d) for t in np.arange(15.0, SPREAD_D_MM + 1, 5.0)) < need_path:
                bad = "path blocked"
            if bad:
                if why is not None:
                    why[bad] = why.get(bad, 0) + 1
                continue
            sd = seed.copy(); sd[0] = -np.degrees(np.arctan2(s[1], s[0]))
            _, e1 = kin.ik(np.r_[s, TZ + 45.0], sd, down=False, axis=down)
            _, e2 = kin.ik(np.r_[end, TZ + 12.0], sd, down=False, axis=down)
            if max(e1, e2) > 5.0:                                  # e.g. at the reach edge: the pusher can't get behind
                if why is not None:
                    why["pusher IK"] = why.get("pusher IK", 0) + 1
                continue
            opts.append({"d": d, "end": end, "push_mm": SPREAD_D_MM + 30.0 - W / 2 - 5.0, "room0": room0,
                         "room": min(dt_at(dt, end), 80.0)})
        return sorted(opts, key=lambda p_: -p_["room"])

    def spread_plan(c, objs_, bins_, tower_xy):
        """How to give cube c room for the fingers: push c itself (most room, must grow >= 8 mm), else push the
        NEIGHBOUR that blocks it (nearest first; the push must give c a clear grasp in the simulated scene).
        Returns {..., "who": object dict pushed, "self": bool} or None."""
        obst = obstacles(c, objs_, bins_, tower_xy)
        why = {}; own = spread_options(c, obst, why)
        print(f"    spread {c['colour']} {c['size']}: own pushes {len(own)} (best room {own[0]['room']:.0f} vs now {own[0]['room0']:.0f})"
              if own else f"    spread {c['colour']} {c['size']}: no own push {why}", flush=True)
        if own and own[0]["room"] >= own[0]["room0"] + 8.0:
            return {**own[0], "who": c, "self": True}
        nbs = []
        for i_, o in enumerate(objs_):
            if is_self(c, o):
                continue
            Ho = SIZE_MM.get(o.get("size"), 30.0)
            xy = np.array(perceive.to_mm_z(o["u"], o["v"], TZ + Ho, cal))
            dd = float(np.linalg.norm(xy - c["xy"]))
            if dd < c["H"] / 2 + 23.0 + Ho * 0.75 + 6.0 and np.linalg.norm(xy - tower_xy) > TOWER_KEEP_MM + 25:
                nbs.append((dd, i_, {**o, "xy": xy, "H": Ho}))
        for dd, i_, nb in sorted(nbs, key=lambda t_: t_[0]):
            why = {}; op_ = spread_options(nb, obstacles(nb, objs_, bins_, tower_xy), why)
            print(f"    neighbour {nb['colour']} {nb['size']} ({dd:.0f} mm, r {np.hypot(*nb['xy']):.0f}): {len(op_)} pushes {why}", flush=True)
            for p_ in op_[:8]:
                moved = {i_: p_["end"] - nb["xy"]}
                if clear_grasps(c, obstacles(c, objs_, bins_, tower_xy, moved))[1]:
                    return {**p_, "who": nb, "self": False}
        return None

    if TOP:                                                  # a cube with no room for the fingers that can't be spread
        boxed = []                                           # (itself or a neighbour) is swapped for a free cube
        for c in list(cubes):
            gs_, ok_ = clear_grasps(c, obstacles(c, objs, bins, tower))
            if gs_ and not ok_ and spread_plan(c, objs, bins, tower) is None:
                boxed.append(c)
        for c in boxed:
            spare = [c2 for c2 in pool if c2 not in cubes and c2 not in boxed and c2["H"] <= c["H"]
                     and clear_grasps(c2, obstacles(c2, objs, bins, tower))[1]]
            i_ = cubes.index(c)
            if spare:
                s2 = max(spare, key=lambda c2: (c2["H"], -c2["r"]))
                print(f"  swap: {c['colour']} {c['size']} is boxed in (no room for the fingers, no safe push) -> "
                      f"{s2['colour']} {s2['size']} instead", flush=True)
                cubes[i_] = s2
            else:
                print(f"  note: {c['colour']} {c['size']} is boxed in and there is no free spare cube -> best grasp anyway", flush=True)
        cubes.sort(key=lambda c: -c["H"])                     # never a large cube on a small one (stable sort keeps access order)
        top_h = sum(c["H"] for c in cubes)

    vis = img.copy()

    def px(xy, z):
        b_ = None
        for step in (16, 4, 1):
            us = range(0, 640, step) if b_ is None else range(b_[1] - 2 * step, b_[1] + 2 * step + 1, step)
            vs = range(0, 480, step) if b_ is None else range(b_[2] - 2 * step, b_[2] + 2 * step + 1, step)
            for u in us:
                for v in vs:
                    d = np.hypot(*(np.array(perceive.to_mm_z(u, v, TZ + z, cal)) - xy))
                    if b_ is None or d < b_[0]:
                        b_ = (d, u, v)
        return b_[1], b_[2]
    tp = px(tower, 0.0)
    cv2.circle(vis, tp, 22, (255, 0, 255), 3)
    for i, c in enumerate(cubes):
        cv2.putText(vis, str(i + 1), (int(c["u"]) - 6, int(c["v"]) + 6), 0, 0.7, (0, 0, 0), 2)
    if TOP:                                                  # crowding check on the planned cubes (as they lie now)
        for i, c in enumerate(cubes):
            dbg_ = []; ob_ = obstacles(c, objs, bins, tower)
            gs_, ok_ = clear_grasps(c, ob_, dbg_)
            pic = cv2.cvtColor(ob_ * 120, cv2.COLOR_GRAY2BGR)         # debug map (arm frame, 1 mm/px): grey = obstacles
            for k_, fp_ in enumerate(dbg_):
                pic[fp_ > 0] = ((0, 200, 0) if gs_[k_] in ok_ else (0, 0, 255))
            cv2.imwrite(str(OUT / f"spread_map_{i + 1}.png"), pic)
            if ok_ or not gs_:
                print(f"  cube {i + 1} {c['colour']} {c['size']}: room for the fingers ({len(ok_)}/{len(gs_)} grasps clear)", flush=True)
                continue
            sp = spread_plan(c, objs, bins, tower)
            if sp is None:
                print(f"  cube {i + 1} {c['colour']} {c['size']}: TOO CLOSE, no safe push of it or a neighbour (will try the best grasp)", flush=True)
                continue
            w_ = sp["who"]
            print(f"  cube {i + 1} {c['colour']} {c['size']}: TOO CLOSE -> spread: push "
                  f"{'it' if sp['self'] else 'the neighbour ' + w_['colour'] + ' ' + w_['size']} toward "
                  f"{np.round(sp['end']).tolist()} mm (push {sp['push_mm']:.0f} mm)", flush=True)
            a_ = tuple(int(x) for x in px_fast(w_["xy"])); b_ = tuple(int(x) for x in px_fast(sp["end"]))
            cv2.arrowedLine(vis, a_, b_, (255, 0, 255), 2, tipLength=0.3)
    cv2.putText(vis, f"{A.arm} builds {len(cubes)} cubes ({top_h:.0f} mm), tilt {A.tilt:.0f}", (10, 470), 0, 0.55, (0, 0, 0), 2)
    cv2.imwrite(str(OUT / "stack_plan.jpg"), vis)
    print(f"STACK PLAN: {A.arm} arm, tower at {np.round(tower).tolist()} mm (r {np.hypot(*tower):.0f}, px {tp}); "
          f"{len(cubes)} cubes, {top_h:.0f} mm: " + ", ".join(f"{c['colour']} {c['size']}" for c in cubes), flush=True)
    if A.dry:
        print("DRY: plan OK, no motion. Picture: logs/stack/stack_plan.jpg"); return

    import tkinter as tk
    root = tk.Tk(); root.title("STACK TRIAL - SPACE start, Q stop"); lab = tk.Label(root, font=("Sans", 16), width=60, height=4); lab.pack()
    st = {"go": False, "quit": False, "end": False, "msg": "SPACE = start stacking, Q = quit"}
    root.protocol("WM_DELETE_WINDOW", lambda: st.update(end=True) if st["quit"] else st.update(quit=True))
    root.bind("<Key>", lambda ev: st.update(go=True) if ev.char == " " else (st.update(quit=True) if ev.char.lower() == "q" else None))
    while not st["go"] and not st["quit"]:
        try: lab.configure(text=st["msg"]); root.update()
        except tk.TclError: st["quit"] = True
        time.sleep(0.05)
    if st["quit"]:
        return
    f = two_arm.connect(A.arm); execute.boost_gripper(f); execute.smooth_servos(f)
    mv = execute.Mover(f, lambda: st["quit"], name=A.arm)
    rests = json.loads((HERE / "rest_poses.json").read_text()) if (HERE / "rest_poses.json").exists() else {}
    rest = np.array(rests.get(A.arm, mv.q), float)
    log = {"arm": A.arm, "tower": tower.tolist(), "tilt": A.tilt, "blocks": []}
    state = {"h": 0.0, "n": 0, "tower": tower.copy(), "tower_px": tp, "objs": objs, "bins": bins}

    def say(m):
        print("  " + m, flush=True); st["msg"] = m

    def refresh(c):
        """Fresh top-camera position of this cube (same colour + size, nearest to where it was): the user may have
        spread the cubes after the plan, and picking moves the others a little."""
        _, objs_, bins_ = look()
        state["objs"], state["bins"] = objs_, bins_
        same =[o for o in objs_ if o["colour"] == c["colour"] and o["size"] == c["size"]
                and np.hypot(o["u"] - state["tower_px"][0], o["v"] - state["tower_px"][1]) > 45]
        if not same:
            return False
        o = min(same, key=lambda o: np.hypot(o["u"] - c["u"], o["v"] - c["v"]))
        c.update(u=o["u"], v=o["v"], contour=o.get("contour"), xy=np.array(perceive.to_mm_z(o["u"], o["v"], TZ + c["H"], cal)))
        c["r"] = float(np.hypot(*c["xy"]))
        return True

    def place_one(c):
        if not refresh(c):
            say(f"the {c['colour']} {c['size']} cube is not on the table any more: skipped"); return False
        H = c["H"]
        if TOP:                                              # straight down, jaws across two opposite faces
            for k_sp in range(SPREAD_MAX + 1):               # too close to a neighbour -> SPREAD (push it out) first
                obst = obstacles(c, state["objs"], state["bins"], state["tower"])
                gs, ok_ = clear_grasps(c, obst)
                if ok_ or not gs:
                    gs = ok_ or gs; break
                sp = spread_plan(c, state["objs"], state["bins"], state["tower"]) if k_sp < SPREAD_MAX else None
                if sp is None:
                    say(f"cube {state['n'] + 1}: {c['colour']} {c['size']} too close to a neighbour, no safe push -> best grasp anyway")
                    break
                w_ = sp["who"]; what = "it" if sp["self"] else f"the {w_['colour']} {w_['size']} neighbour"
                say(f"cube {state['n'] + 1}: {c['colour']} {c['size']} too close -> pushing {what} out of the way")
                try:
                    execute.nudge_object(mv, cal, w_["xy"], sp["end"], push_mm=sp["push_mm"], step=lambda n_: print("    " + n_, flush=True))
                except ValueError as ex:
                    say(f"push not possible ({ex}) -> best grasp anyway"); break
                execute.go_home_safe(mv, rest, cal, park=True)                   # out of the view for the re-look
                new_px = [float(x) for x in px_fast(sp["end"])]                 # where the pushed object should be now
                for c2 in cubes:                                                 # a pushed neighbour may be a later block
                    if np.hypot(c2["u"] - w_["u"], c2["v"] - w_["v"]) < 4:
                        c2["u"], c2["v"] = new_px
                if not refresh(c):
                    say(f"the {c['colour']} {c['size']} cube is gone after the push: skipped"); return False
                log.setdefault("spreads", []).append({"for": c["id"], "pushed": "self" if sp["self"] else f"{w_['colour']}_{w_['size']}",
                                                      "end_mm": np.round(sp["end"], 1).tolist()})
            rock = {"x_mm": float(c["xy"][0]), "y_mm": float(c["xy"][1]), "size": c["size"], "shape": "cube", "id": c["id"],
                    "width_mm": H}
            if gs:
                g = gs[0]; n_ = A2 @ np.array(g["close_dir_px"])
                rock["x_mm"], rock["y_mm"] = perceive.to_mm_z(g["u"], g["v"], TZ + H, cal)
                rock["close_dir_mm"] = (n_ / np.linalg.norm(n_)).tolist()
        else:
            rock = {"x_mm": float(c["xy"][0]), "y_mm": float(c["xy"][1]), "size": c["size"], "shape": "cube", "id": c["id"],
                    "approach_tilt_deg": A.tilt, "grip_h_mm": GRIP_FRAC * H, "width_mm": H}
        plan = execute.plan_pick(rock, skill, cal)
        ax_g = np.asarray(plan["axis"], float); tilt_used = float(np.degrees(np.arccos(np.clip(-ax_g[2], -1, 1))))
        g_open = skill["gripper"]["open"] + 8
        say(f"cube {state['n'] + 1}: picking the {c['colour']} {c['size']} cube (tilt {tilt_used:.0f})")
        q_tr = execute.transit_waypoint(mv.q, plan)          # like Game 1: never swing low over the table to q_pre
        if q_tr is not None:
            mv.move(q_tr, grip=g_open)
        mv.move(plan["q_pre"], grip=g_open)
        mv.follow(plan["descend"][1:], grip=g_open, peak_deg_s=20); mv.move(plan["q_grasp"], grip=g_open, settle_s=0.6)
        # the user's DOT check (perceive.grasp_zone): close only when the cube's centre is between the fingertips
        z_ = perceive.grasp_zone(cam.fresh(f"{A.arm}_wrist", settle_frames=1), c["colour"],
                                 OUT / f"zone_{time.strftime('%H%M%S')}_{c['id']}.jpg")
        say(f"cube {state['n'] + 1}: grasp zone {z_['why']}")
        if not z_["ok"]:
            mv.follow(plan["descend"][::-1][1:], grip=g_open, peak_deg_s=20)      # back out the way it came, re-look
            return False
        ff = mv.grasp_ff(execute.GRIP_CLOSED)
        say(f"cube {state['n'] + 1}: closed: contact {ff.get('contact')} jaw {ff.get('pos')}")
        if ff["pos"] < execute.GRIP_CLOSED + 2.0:
            say("missed (jaws closed on air)"); mv.gripper(g_open, wait=0.3); mv.follow(plan["lift"][1:], peak_deg_s=25)
            return False
        mv.follow(plan["lift"][1:], peak_deg_s=20)
        pos, load, cur = mv.grip_sense()                       # still holding after the lift? (run 2: lost it, carried air)
        # held = the jaws are clearly stopped by the cube (empty jaws close to ~0.7; the red cube held at 19.9 with only
        # 2.8 % load, the gentle grip) or a smaller gap that still pushes back
        if not (pos > execute.GRIP_CLOSED + 5.0 or (pos > execute.GRIP_CLOSED + 2.0 and execute.pushback(load, cur))):
            say(f"cube {state['n'] + 1}: NOT held after the lift (jaw {pos:.1f}, load {load}) -> retry")
            mv.gripper(g_open, wait=0.3)
            return False
        # cube centre in the tool frame (rigid grasp) -> the tip that puts it on the tower top
        Tg = kin.fk(plan["q_grasp"]); cen_g = np.array([c["xy"][0], c["xy"][1], TZ + H / 2])
        off_t = Tg[:3, :3].T @ (cen_g - Tg[:3, 3])
        ax_p = np.array([0.0, 0.0, -1.0]) if TOP else tool_axis(state["tower"], tilt_used)
        cen_p = np.array([state["tower"][0], state["tower"][1], TZ + state["h"] + H / 2])
        q = mv.q.copy(); tip = cen_p.copy()
        if TOP:
            jaw_g = Tg[:3, 0][:2] / max(1e-6, np.linalg.norm(Tg[:3, 0][:2]))    # jaws close across two faces
            if state.get("yaw") is None:
                state["yaw"] = None                                              # set by the first block (below)
        for _ in range(3):
            if TOP:
                q, e = kin.ik(tip, q, down=False, axis=ax_p)
                if state.get("yaw") is not None:                                 # ALIGN with the first block (mod 90 deg)
                    y0 = np.asarray(state["yaw"]); y90 = np.array([-y0[1], y0[0]])
                    cands_ = [execute.roll_for_close(q, d_) for d_ in (y0, y90)]
                    q[4] = min(cands_, key=lambda r_: abs(r_ - q[4]))
            else:
                q, e = ik_level(tip, q, ax_p)
            Tp = kin.fk(q); tip = cen_p - Tp[:3, :3] @ off_t
        q_touch, e = (kin.ik(tip, q, down=False, axis=ax_p) if TOP else ik_level(tip, q, ax_p))
        if e > 3.0:
            say(f"no reach to place at {state['h']:.0f} mm"); return None
        z_safe = TZ + state["h"] + H + CLEAR_MM + GRIP_FRAC * H
        here = kin.fk_xyz(mv.q)
        up, e1 = execute.line(here, [here[0], here[1], max(here[2], z_safe)], mv.q, ax_g)
        over, e2 = execute.line([here[0], here[1], max(here[2], z_safe)], [tip[0], tip[1], max(here[2], z_safe)], up[-1], ax_p)
        lift_p, e3 = execute.line(tip, tip + [0, 0, 60.0], q_touch, ax_p)
        if max(e1, e2, e3) > 6.0:
            say(f"no straight carry path (IK {max(e1, e2, e3):.0f} mm)"); return None
        say(f"cube {state['n'] + 1}: carrying over the tower (top {state['h']:.0f} mm)")
        mv.follow(up, peak_deg_s=20); mv.follow(over, peak_deg_s=20)
        touch = execute.place_by_feel(mv, {"tip": tip.tolist(), "axis": ax_p, "lift": lift_p}, say=lambda m_: print("    " + m_, flush=True))
        mv.gripper(g_open, wait=0.6, deg_s=20)                                   # open slowly: no flick
        back, e4 = execute.line(kin.fk_xyz(mv.q), kin.fk_xyz(mv.q) - BACK_MM * ax_p, mv.q, ax_p)
        if e4 <= 6.0:
            mv.follow(back, peak_deg_s=15)
        if TOP and state.get("yaw") is None:                     # the tower's face direction = the first block's
            xj = kin.fk(mv.q)[:3, 0][:2]; state["yaw"] = (xj / max(1e-6, np.linalg.norm(xj))).tolist()
        log["blocks"].append({"id": c["id"], "size": c["size"], "H": H, "h_bottom": state["h"], "touch_mm": touch, "tilt": tilt_used})
        state["h"] += H; state["n"] += 1
        say(f"cube {state['n']} placed (touch {touch}); tower {state['h']:.0f} mm")
        return True

    def run():
        try:
            for c in cubes:
                if st["quit"]:
                    break
                ok = None
                for k in range(2):
                    if k:                                    # 2026-11-23: the retry re-looked with the arm over the
                        execute.go_home_safe(mv, rest, cal, park=True)   # cube -> 'not on the table' -> park first
                    ok = place_one(c)
                    if ok is not False:
                        break
                execute.go_home_safe(mv, rest, cal, park=True)                    # out of the camera view
                if not ok:
                    continue
                img_, objs_, _ = look()
                exp_px = np.array(px(state["tower"], state["h"]))
                near = [o for o in objs_ if np.hypot(o["u"] - exp_px[0], o["v"] - exp_px[1]) < 70]
                if not near:
                    say("top block not seen near the tower -> it may have fallen: STOP"); break
                o = min(near, key=lambda o: np.hypot(o["u"] - exp_px[0], o["v"] - exp_px[1]))
                top = np.array(perceive.to_mm_z(o["u"], o["v"], TZ + state["h"], cal))
                dev = float(np.linalg.norm(top - state["tower"]))
                log["blocks"][-1]["top_seen_mm"] = top.round(1).tolist(); log["blocks"][-1]["dev_mm"] = round(dev, 1)
                say(f"top block seen {dev:.0f} mm from the tower axis")
                if dev > LEAN_MM:
                    say("tower leaning / fell: STOP"); break
                state["tower"] = top                                              # aim the next cube at the real top
        except Exception as ex:
            say(f"stopped: {ex}")
        finally:
            try:
                execute.go_home_safe(mv, rest, cal)
            except Exception as ex:
                print("  home failed:", ex, flush=True)

    t = threading.Thread(target=run, daemon=True); t.start()
    while t.is_alive() and not st["end"]:
        try: lab.configure(text=st["msg"] if not st["quit"] else "FROZEN - close the window to end"); root.update()
        except tk.TclError: st["quit"] = True
        time.sleep(0.05)
    tag = time.strftime("%H%M%S")
    cv2.imwrite(str(OUT / f"stack_after_{tag}.jpg"), cam.fresh("top", settle_frames=3))
    log["result"] = {"blocks": state["n"], "height_mm": state["h"]}
    json.dump(log, open(OUT / f"stack_{tag}.json", "w"), indent=1, default=str)
    print(f"STACK TRIAL DONE: {state['n']} blocks, {state['h']:.0f} mm (photo logs/stack/stack_after_{tag}.jpg)", flush=True)
    try: f.disconnect()
    except Exception: pass


if __name__ == "__main__":
    main()
