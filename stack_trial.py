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
    state = {"h": 0.0, "n": 0, "tower": tower.copy(), "tower_px": tp}

    def say(m):
        print("  " + m, flush=True); st["msg"] = m

    def refresh(c):
        """Fresh top-camera position of this cube (same colour + size, nearest to where it was): the user may have
        spread the cubes after the plan, and picking moves the others a little."""
        _, objs_, _ = look()
        same = [o for o in objs_ if o["colour"] == c["colour"] and o["size"] == c["size"]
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
            gs = perceive.grasp_candidates(c["contour"]) if c.get("contour") is not None else []
            A2 = np.asarray(cal["A_px_to_mm"], float)[:, :2]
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
