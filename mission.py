"""Chand Moon mode: look -> think -> move -> verify, until no red ore is left.

  python mission.py [--backend meta_api|glimmer_local|rule] [--step] [--offline] [--max-picks N]

--step     pause before every phase (SPACE = next). Without it, SPACE pauses/resumes.
--offline  no network at all except 127.0.0.1 (for the unplugged-ethernet shot)
--no-judge skip the TypeSafe Jev camera checks (target? aimed? held?)
Keys in the window: SPACE pause/next, Q abort (finishes the current safe move, then goes home).
"""
import json, sys, time, socket
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent
ARGS = sys.argv[1:]
BACKEND = ARGS[ARGS.index("--backend") + 1] if "--backend" in ARGS else "meta_api"
STEP = "--step" in ARGS
JUDGE = "--no-judge" not in ARGS and "--offline" not in ARGS
TWO_ARM = "--one-arm" not in ARGS and (HERE / "calib_left.json").exists() and Path("/dev/ttyFollowerLeft").exists()
MAX_PICKS = int(ARGS[ARGS.index("--max-picks") + 1]) if "--max-picks" in ARGS else 8

if "--offline" in ARGS:
    import os
    os.environ["HF_HUB_OFFLINE"] = "1"; os.environ["TRANSFORMERS_OFFLINE"] = "1"
    _connect = socket.socket.connect
    def _guard(self, addr):
        if isinstance(addr, tuple) and addr[0] not in ("127.0.0.1", "localhost", "::1"):
            raise ConnectionRefusedError(f"OFFLINE: blocked {addr}")
        return _connect(self, addr)
    socket.socket.connect = _guard

import cv2
import kin, perceive, brain, execute, judge, cams, viz, two_arm, assist, cost, autotune, autocal
from execute import Mover
from ros_round1 import DeliveryFault

FOLLOWER_PORT, ARM_ID = two_arm.RIGHT_PORT, two_arm.RIGHT_ID


def _fails(r, history):
    return sum(1 for h in history if h["result"] != "mined" and np.hypot(h["at"][0] - r["x_mm"], h["at"][1] - r["y_mm"]) < 30)


_ORDER = []   # positions (mm) of the objects in the order Spark planned; ids change between frames, positions don't


def _match(pos, rocks, allowed):
    for r in rocks:
        if r["id"] in allowed and np.hypot(r["x_mm"] - pos[0], r["y_mm"] - pos[1]) < 30:
            return r
    return None


def plan_next(rule, rocks, history):
    """Brain. Muse Spark plans the ORDER of all target objects once (one ~5-10 s call per mission instead of one per
    pick); the plan is reused while picks succeed and asked again after a failure or a surprise.
    Strict JSON check, one retry, then the plain rule. Failed-twice / not-a-target objects are never offered."""
    global _ORDER
    allowed = [r["id"] for r in rocks if r["colour"] == rule["pick"]["colour"] and _fails(r, history) < 2
               and not any(h["result"].startswith("not a target") and np.hypot(h["at"][0] - r["x_mm"], h["at"][1] - r["y_mm"]) < 30 for h in history)]
    if not allowed:
        return {"skill": "done", "why": "no target colour left"}, "rule"
    last_ok = not history or history[-1]["result"] == "mined"
    if BACKEND != "rule" and last_ok:
        while _ORDER:
            r = _match(_ORDER[0], rocks, allowed)
            if r is not None:
                return {"skill": "pick", "obj": r["id"], "why": "next in Spark's plan"}, "plan (cached)"
            _ORDER.pop(0)                                   # already mined or moved: drop it
    if len(allowed) == 1:                                    # nothing to decide: skip the 5-9 s Spark call
        return {"skill": "pick", "obj": allowed[0], "why": "only one target left"}, "rule (single)"
    if BACKEND == "rule":
        r = min((r for r in rocks if r["id"] in allowed), key=lambda r: np.hypot(r["x_mm"], r["y_mm"]))
        return {"skill": "pick", "obj": r["id"], "why": "nearest first"}, "rule"
    sys_p = ("You are the planner of a mining rover arm. Rule from the operator: " + rule["rule_text"] +
             ' Reply with ONLY one JSON object: {"skill":"plan","order":["<id>", ...],"why":"<short>"} listing EVERY '
             'object the rule says to pick, best first, or {"skill":"done","why":"<short>"}. Put easy, safe, well-'
             "reachable objects first; shapes with more past failures later. After a failed attempt, start with a "
             "different object than the one that failed.")
    mem = {}
    try:
        mem = json.loads((HERE / "grasp_memory.json").read_text())
    except Exception:
        pass
    user = json.dumps({"objects_on_table_mm": [{k: r.get(k) for k in ("id", "colour", "shape", "x_mm", "y_mm", "arm")} for r in rocks if r["id"] in allowed],
                       "arms": "two arms. 'arm' says who can reach each object: right = picks straight into the bin; "
                               "left = the left arm first moves it next to the right arm, then the right arm bins it "
                               "(slower, so put left-only objects last).",
                       "arm_base_at": [0, 0], "reach_mm": execute.REACH_MM, "bin": "red_bin",
                       "grasp_record_by_shape": {k: {"ok": v["ok"], "fail": v["fail"]} for k, v in mem.items()},
                       "already_tried": history[-4:]})
    for attempt in range(2):
        try:
            t0 = time.time()
            reply = brain.chat([{"role": "system", "content": sys_p}, {"role": "user", "content": user}],
                               backend=BACKEND, tag="plan", reasoning_effort="low")
            d = brain.parse_json(reply)
            if d.get("skill") == "done":
                return d, f"{BACKEND} {time.time() - t0:.1f}s"
            order = [o for o in d.get("order", []) if o in allowed]
            if d.get("skill") == "plan" and order:
                by_id = {r["id"]: r for r in rocks}
                _ORDER = [(by_id[o]["x_mm"], by_id[o]["y_mm"]) for o in order]
                return ({"skill": "pick", "obj": order[0], "why": d.get("why", ""), "plan": order},
                        f"{BACKEND} {time.time() - t0:.1f}s")
            print("  brain gave an invalid plan:", d, flush=True)
        except Exception as e:
            print("  brain error:", e, flush=True)
    r = min((r for r in rocks if r["id"] in allowed), key=lambda r: np.hypot(r["x_mm"], r["y_mm"]))
    return {"skill": "pick", "obj": r["id"], "why": "fallback: nearest"}, "rule-fallback"


# ============================================================================ parallel two-arm mission
# Main thread: Tk window + DISPATCHER (look -> who is free -> give it a job), ~4 looks per second.
# Each arm runs its job in its own thread (separate serial buses, so they really move at the same time).
#   right arm: picks objects it can reach straight into the bin; after a drop it stays ABOVE THE BIN (scan pose) and
#              the camera looks from there; only when nothing is left inside the black lines for IDLE_REST_S does it
#              go to rest (so the camera sees the whole table) and keeps watching.
#   left arm : picks objects ONLY it can reach and puts them on the handoff spot next to the right arm.
# Shared area (both reach maps overlap): one arm at a time (ZONE lock).
# A red blob near a busy arm's gripper (an object being carried) is never taken as a new target.
import threading  # noqa: E402

IDLE_REST_S = 5.0
LEFT_EXTRA_DEPTH_MM = 30.0   # runs 12-13: left wrist cam showed the object a full width beyond the tips
HOME_WATCH_WRIST_FLEX = 20.0      # deg: wrist camera looks out over the table (tool axis ~13° below horizontal)
CARRY_IGNORE_PX = 80
_order_lock = threading.Lock()


def _tip_px(arm, q):
    t = kin.fk_xyz(q)
    return two_arm.arm_to_px(arm, t[0], t[1])


def main():
    import tkinter as tk
    skill = json.load(open(HERE / "skill.json")); rule = skill["rule"]
    calib = perceive.load_calib()
    root = tk.Tk(); root.title("chand mission (two arms)")
    lab = tk.Label(root, font=("Sans", 14), width=100, height=11, justify="left"); lab.pack()
    st = {"pause": True, "quit": False}
    def key(e):
        if e.char == " ": st["pause"] = not st["pause"]
        if e.char and e.char.lower() == "q": st["quit"] = True; st["pause"] = False
    root.bind("<Key>", key)
    root.protocol("WM_DELETE_WINDOW", lambda: (st.update(quit=True, pause=False)))

    if "--no-viz" not in ARGS:
        viz.start()
    cam = cams.Cams.start(); viz.stream(cam)
    print("cameras on:", list(cam.cams), flush=True)
    if perceive.USE_SAM3:                       # load + warm up SAM 3 now (first call ~13 s), not during the first look
        t0 = time.time(); perceive.detect(cam.fresh("top")); print(f"object detector: {perceive.LAST_SOURCE['detector']} (warm-up {time.time() - t0:.0f} s)", flush=True)
    fR = two_arm.connect("right")                    # refuses a port <-> calibration mismatch; gripper clip exempt
    execute.boost_gripper(fR)
    hold = lambda: st["pause"]                       # workers never touch Tk
    arms = {"right": {"mv": Mover(fR, hold, name="right")}}
    arms["right"]["rest"] = arms["right"]["mv"].q.copy()
    if TWO_ARM:
        try:
            fL = two_arm.connect("left")
            execute.boost_gripper(fL)
            arms["left"] = {"mv": Mover(fL, hold, name="left")}; arms["left"]["rest"] = arms["left"]["mv"].q.copy()
        except Exception as e:
            print("left arm OFF:", e, flush=True)
    for a in arms.values():
        a.update(job=None, status="idle (rest)", at_rest=True, lock=threading.Lock())
    spot = two_arm.handoff_spot(skill) if "left" in arms else None
    # right arm "home" between picks (user, 03:55): shoulder/elbow/pan at rest, but the wrist NOT folded back and the
    # roll not turned back, so the wrist camera keeps looking out over the taped work area.
    home_watch = arms["right"]["rest"].copy()
    home_watch[3] = HOME_WATCH_WRIST_FLEX
    home_watch[4] = execute.bin_drop_q(skill)[4]
    mR, mL = two_arm.mask("right"), two_arm.mask("left")
    overlap = (mR > 0) & (mL > 0) if mR is not None and mL is not None else None
    ZONE = threading.Lock()
    scan_pose = None
    blacklist, history, log = [], [], []
    pending_spot = []                               # objects the left arm put on the handoff spot
    reach_cache = {}
    info = {"mined": 0, "handed": 0, "t0": None, "last_seen": time.time(), "brain": "", "order": []}

    def ui(extra=""):
        el = 0 if info["t0"] is None else time.time() - info["t0"]
        lines = [f"CHAND two-arm  {'PAUSED (SPACE)' if st['pause'] else 'running'}   mined {info['mined']}   handed over {info['handed']}   t {el:5.1f}s"]
        for n, a in arms.items():
            lines.append(f"{n.upper():5s}: {a['status']}")
        if info["t0"] is not None and time.time() - info.get("cost_t", 0) > 2:    # live AI cost of this run
            info["cost_t"] = time.time(); info["cost"] = cost.fmt(cost.since(info["t0"]))
        lines += [f"brain: {info['brain']}", f"autotune: {info.get('autotune', 'watching')}", f"cost so far: {info.get('cost', '$0')}",
                  extra, "SPACE pause   Q stop (arms go home)"]
        try:
            lab.configure(text="\n".join(lines)); root.update()
        except tk.TclError:
            st["quit"] = True

    def make_step(arm):
        def step(name):
            if st["quit"]:
                raise KeyboardInterrupt("stopped by user")
            arms[arm]["status"] = f"{arms[arm]['job_name']}: {name}"
            viz.text(f"{arm}: {name}")
        return step

    def reach(r):
        k = (r["u"] // 8, r["v"] // 8)
        if k not in reach_cache:
            if two_arm.can_pick("right", r["u"], r["v"], skill)[0]:
                reach_cache[k] = "right"
            elif "left" in arms and two_arm.can_pick("left", r["u"], r["v"], skill)[0]:
                reach_cache[k] = "left"
            else:
                reach_cache[k] = "none"
        return reach_cache[k]

    def near(r, pts_mm, mm=30):
        return any(np.hypot(r["x_mm"] - p[0], r["y_mm"] - p[1]) < mm for p in pts_mm)

    def record(arm, rock, result, res=None):
        history.append({"obj": rock["id"], "at": [rock["x_mm"], rock["y_mm"]], "result": result})
        if result != "mined" and not result.startswith("handed") and _fails(rock, history) >= 2:
            blacklist.append((rock["x_mm"], rock["y_mm"]))
        log.append({"arm": arm, "rock": {k: rock.get(k) for k in ("id", "shape", "x_mm", "y_mm", "u", "v")}, "result": result,
                    "grasps": (res or {}).get("grasps"), "at_drop": (res or {}).get("at_drop"),
                    "t": round(time.time() - info["t0"], 1)})
        print(f"  [{arm}] {rock['id']} {rock.get('shape')} ({rock['x_mm']},{rock['y_mm']}) -> {result}", flush=True)
        viz.text(f"{arm}: {result}", "INFO" if result in ("mined",) or result.startswith("handed") else "WARN")

    # ------------------------------------------------------------------ jobs (run in arm threads)
    def spot_rock(src):
        """The object the left arm just put on the handoff spot: known position, no camera needed."""
        x, y = two_arm.px_to_arm("right", *spot)
        return {"id": f"{src.get('id', 'obj')}@spot", "u": int(spot[0]), "v": int(spot[1]), "x_mm": round(x), "y_mm": round(y),
                "shape": src.get("shape"), "colour": "red"}

    def spot_free():
        f = cam.fresh("top"); objs, _ = perceive.detect(f)
        return not any(np.hypot(o["u"] - spot[0], o["v"] - spot[1]) < 40 for o in objs)

    def left_carry_to_spot(rock, status="hand over"):
        """Left arm: pick `rock` (top-cam px) and put it on the handoff spot. Caller holds arms['left']['lock'].
        Returns the pick_place result. Releases the shared-zone lock once the left arm is back at rest."""
        mv = arms["left"]["mv"]; arms["left"]["job_name"] = status
        step = make_step("left")
        rt, rt_src = execute.memory_get(rock.get("shape", "_other"), arm="left")
        if rt_src == "default":
            rt = (rt[0] + LEFT_EXTRA_DEPTH_MM, rt[1])  # left arm comes up short (selfcal, runs 12-13): start deeper
        xL, yL = two_arm.px_to_arm("left", rock["u"], rock["v"])
        extra = {"shape": rock.get("shape"), "axis_px": rock.get("axis_px")}
        vis = (execute.Vision(skill, two_arm.calib("left"), {"x_mm": xL, "y_mm": yL, **extra}, lambda: cam.fresh("left_wrist"),
                              lambda d: None, arm="left") if JUDGE and "left_wrist" in cam.cams else None)
        if vis is not None: vis.peek = lambda: cam.latest("left_wrist")
        held_zone = {}
        try:
            res = two_arm.left_handoff(mv, (rock["u"], rock["v"]), skill, spot, step, vis=vis, shift_rt=rt,
                                       zone=ZONE, spot_free=spot_free, held_zone=held_zone, extra=extra)
        except ValueError as e:
            res = {"held": False, "reason": f"cannot plan: {e}"}
        finally:
            if held_zone.get("yes"): ZONE.release()
            arms["left"]["status"] = "idle (rest)"
        if res.get("shift_rt") is not None and res.get("reason") is None:
            execute.memory_put(rock.get("shape", "_other"), res["shift_rt"], bool(res.get("held")), arm="left")
        return res

    def right_attempt(rock, allow_assist=True, check_target=None):
        """One right-arm pick of `rock` into the bin, ending above the bin (scan pose). If two grasps miss, the right
        arm backs off a few cm, the LEFT arm (if free and in reach) carries the object to the handoff spot, and the
        right arm picks it there straight away."""
        nonlocal scan_pose
        mv = arms["right"]["mv"]; base_step = make_step("right")
        if JUDGE and check_target is not None:
            try:
                p = judge.is_target(check_target, rock, rule["rule_text"])
                if p < judge.SURE_NO:
                    blacklist.append((rock["x_mm"], rock["y_mm"])); record("right", rock, f"not a target (jev {p:.2f})"); return
            except Exception as e:
                print("  jev target check failed (ignored):", e, flush=True)
        rt, _ = execute.memory_get(rock.get("shape", "_other"))
        try:
            plan = execute.plan_pick(rock, skill, calib, shift=execute.rt_to_world(rt, np.arctan2(rock["y_mm"], rock["x_mm"])))
        except ValueError as e:
            blacklist.append((rock["x_mm"], rock["y_mm"])); record("right", rock, f"cannot plan: {e}"); return
        scan_pose = home_watch            # after the drop: body to rest, wrist kept up so the wrist camera watches the table
        in_zone = overlap is not None and overlap[min(479, max(0, int(rock["v"]))), min(639, max(0, int(rock["u"])))]
        zone_held = {"yes": False}
        def step(name):
            if name == "approach" and in_zone and not zone_held["yes"]:
                arms["right"]["status"] = "waiting for the shared area"
                while not ZONE.acquire(timeout=0.3):
                    if st["quit"]: raise KeyboardInterrupt
                zone_held["yes"] = True
            if (name in ("carry", "home") or name.startswith("waiting: LEFT")) and zone_held["yes"]:
                ZONE.release(); zone_held["yes"] = False          # never hold the shared area while the left works
            base_step(name)
        vis = execute.Vision(skill, calib, rock, lambda: cam.fresh("right_wrist"), lambda d: None, arm="right") if JUDGE else None
        if vis is not None: vis.peek = lambda: cam.latest("right_wrist")       # servo uses the newest frame, never waits
        def assist_left(plan_r):
            if not allow_assist or "left" not in arms or spot is None:
                return False
            if not two_arm.can_pick("left", rock["u"], rock["v"], skill)[0]:
                print("  assist: left arm can't reach this object", flush=True); return False
            if not arms["left"]["lock"].acquire(timeout=0.5):
                print("  assist: left arm busy", flush=True); return False
            try:
                print("  ASSIST: right backed off, LEFT arm takes the object to the handoff spot", flush=True)
                viz.text("assist: left arm takes the object to the handoff spot")
                res_l = left_carry_to_spot(rock, "assist the right arm")
                print(f"  assist: left {'put it on the handoff spot' if res_l.get('held') else 'missed too'}", flush=True)
                return bool(res_l.get("held"))
            finally:
                arms["left"]["lock"].release()
        try:
            res = execute.pick_place(mv, plan, skill, step, vis=vis, assist=assist_left, end_pose=scan_pose)
        finally:
            if zone_held["yes"]: ZONE.release()
        if res.get("reason") == "assisted":
            record("right", rock, "handed to the left arm (assist)", res)
            info["handed"] += 1
            return right_attempt(spot_rock(rock), allow_assist=False)     # pick it at the spot right away
        ok = bool(res.get("held")) and (res.get("at_drop") or {}).get("held", False)
        if res.get("reason") != "object lost":
            execute.memory_put(rock.get("shape", "_other"), res.get("shift_rt", rt), ok)
        info["mined"] += int(ok)
        record("right", rock, "mined" if ok else (res.get("reason") or ("missed grasp" if not res.get("held") else "dropped on the way")), res)
        viz.value("mission/mined", info["mined"])

    def right_pick(rock, frame):
        right_attempt(rock, allow_assist=True, check_target=frame)

    def right_pick_spot(src):
        right_attempt(spot_rock(src), allow_assist=False)

    def left_handoff(rock, frame):
        res = left_carry_to_spot(rock)
        if res.get("held"):
            info["handed"] += 1
            pending_spot.append(rock)              # right arm: pick it at the spot as soon as it is free
        record("left", rock, "handed to the right arm" if res.get("held") else ("left: " + (res.get("reason") or "missed grasp")), res)

    def go_rest(arm):
        arms[arm]["mv"].move(home_watch if arm == "right" else arms[arm]["rest"]); arms[arm]["at_rest"] = True

    def run_job(arm, name, fn, *a):
        def wrap():
            with arms[arm]["lock"]:
                arms[arm]["job_name"] = name
                try:
                    fn(*a)
                except KeyboardInterrupt:
                    print(f"  [{arm}] stopped: opening gripper, going to rest", flush=True)
                    mv = arms[arm]["mv"]
                    try:
                        mv.gripper(skill["gripper"]["open"] + 8, wait=0.3)
                        if np.abs(mv.q - arms[arm]["rest"]).max() > 10:
                            up = mv.q.copy(); up[1] = max(up[1] - 15, arms[arm]["rest"][1]); mv.move(up)
                        mv.move(arms[arm]["rest"])
                    except Exception as e:
                        print(f"  [{arm}] abort move failed: {e}", flush=True)
                except Exception as e:
                    import traceback; traceback.print_exc()
                    print(f"  [{arm}] job error: {e}", flush=True)
                finally:
                    arms[arm]["status"] = "idle (rest)" if arms[arm]["at_rest"] else "idle (home, wrist camera watching)" if arm == "right" else "idle"
                    arms[arm]["job"] = None
        if arm == "right" and name != "rest": arms[arm]["at_rest"] = False
        if arm == "left": arms[arm]["at_rest"] = name == "rest"
        t = threading.Thread(target=wrap, daemon=True); arms[arm]["job"] = t; t.start()

    def ask_spark(rocks):    # background: Spark orders the right arm's targets (dispatcher never waits for it)
        def go():
            try:
                d, src = plan_next(rule, rocks, list(history))
                info["brain"] = f"{src}: {d.get('why', '')} {d.get('plan', '')}"
            except Exception as e:
                info["brain"] = f"spark error: {e}"
        threading.Thread(target=go, daemon=True).start()

    # auto-tuning (Spark + jitter smoothing) is OFF by default (user, 05:05: keep it simple and fast); --autotune turns it on
    tuner = autotune.AutoTuner(arms, use_spark=BACKEND == "meta_api", status=info)
    if "--autotune" in ARGS:
        tuner.start()
    # ------------------------------------------------------------------ dispatcher
    ui("SPACE to start")
    while st["pause"] and not st["quit"]:
        ui("SPACE to start"); time.sleep(0.05)
    info["t0"] = time.time(); n_targets_seen = 0
    try:
        while not st["quit"]:
            ui()
            if st["pause"]:
                time.sleep(0.05); continue
            frame = cam.fresh("top")
            rocks, _ = perceive.scene(frame, calib)
            busy_tips = [_tip_px(n, getattr(a["mv"], "q_cmd", a["mv"].q)) for n, a in arms.items()
                         if a["job"] is not None or a["lock"].locked()]          # (the left can be busy assisting)
            cand = []
            for r in rocks:
                if any(np.hypot(r["u"] - t[0], r["v"] - t[1]) < CARRY_IGNORE_PX for t in busy_tips):
                    continue                    # being carried / worked on right now
                if near(r, blacklist):
                    continue
                r["arm"] = reach(r)
                if r["arm"] != "none":
                    cand.append(r)
            workable = [r for r in rocks if not near(r, blacklist)]   # red objects someone can still do something about
            if workable or pending_spot or ("left" in arms and (arms["left"]["job"] is not None or arms["left"]["lock"].locked())):
                info["last_seen"] = time.time()       # any red object left (even one being carried) = no rest
            if len(cand) > n_targets_seen and BACKEND != "rule":
                ask_spark(cand)                 # new objects appeared: let Spark (re)order them in the background
            n_targets_seen = len(cand)
            right_t = [r for r in cand if r["arm"] == "right"]
            left_t = [r for r in cand if r["arm"] == "left"]
            if arms["right"]["job"] is None and pending_spot:
                src = pending_spot.pop(0)
                run_job("right", f"pick {src.get('id')} from the handoff spot", right_pick_spot, src)
            elif arms["right"]["job"] is None and right_t:
                at_spot = [r for r in right_t if spot is not None and np.hypot(r["u"] - spot[0], r["v"] - spot[1]) < 40]
                pick = at_spot[0] if at_spot else None
                if at_spot:
                    pending_spot.clear()               # taking it now via the camera
                if pick is None and _ORDER:
                    with _order_lock:
                        for pos in list(_ORDER):
                            pick = next((r for r in right_t if np.hypot(r["x_mm"] - pos[0], r["y_mm"] - pos[1]) < 30), None)
                            if pick: break
                pick = pick or min(right_t, key=lambda r: np.hypot(r["x_mm"], r["y_mm"]))
                run_job("right", f"pick {pick['id']} {pick.get('shape')}", right_pick, pick, frame)
            if "left" in arms and arms["left"]["job"] is None and left_t:
                pick = min(left_t, key=lambda r: np.hypot(*two_arm.px_to_arm("left", r["u"], r["v"])))
                run_job("left", f"hand over {pick['id']} {pick.get('shape')}", left_handoff, pick, frame)
            # nothing to do for a while: right arm leaves the bin and rests so the camera sees the whole table
            if (not cand and arms["right"]["job"] is None and not arms["right"]["at_rest"]
                    and time.time() - info["last_seen"] > IDLE_REST_S):
                arms["right"]["at_rest"] = True
                run_job("right", "rest", go_rest, "right")
            if not cand and all(a["job"] is None for a in arms.values()) and arms["right"]["at_rest"]:
                ui("table clear inside the black lines: watching for new objects ...")
            time.sleep(0.15)
    finally:
        st["quit"] = True
        tuner.running = False
        for n, a in arms.items():
            if a["job"] is not None: a["job"].join(timeout=60)
        for n, a in arms.items():
            try:
                if np.abs(a["mv"].read() - a["rest"]).max() > 3:
                    st["pause"] = False; a["mv"].hold = None; a["mv"].move(a["rest"])
            except Exception as e:
                print(f"{n} final rest move failed: {e}", flush=True)
        c = cost.since(info["t0"] or time.time())
        json.dump({"picks": log, "mined": info["mined"], "handed": info["handed"],
                   "cost": {"usd": round(c["usd"], 5), "calls": c["calls"], "by_model": c["by_model"], "text": cost.fmt(c)}},
                  open(HERE / "logs" / time.strftime("mission_%H%M%S.json"), "w"), indent=1)
        print(f"MISSION END: mined {info['mined']}, handed over {info['handed']} in {time.time() - (info['t0'] or time.time()):.0f}s", flush=True)
        print(f"RUN COST: {cost.fmt(c)}" + (f"  = ${c['usd'] / info['mined']:.4f} per mined object" if info["mined"] else ""), flush=True)
        try: root.destroy()
        except Exception: pass
        for a in arms.values():
            try: a["mv"].f.disconnect()
            except Exception: pass
        cam.stop()


# ============================================================================ GAME 1 (IEEE Malta, rulebook v0.7 §5.8.1)
#   python mission.py --g1 --round 1|2|3 [--one-arm] [--dry] [--no-viz]
# Round 1 colour -> same-colour bin. Rounds 2/3 shape -> bin (cube red, cylinder blue, dodecahedron green,
# pentagonal prism ["hexagonal prism" in the rulebook] yellow). Round 3: the judge moves bins/objects while we work.
# Wrong bin = negative points -> in shape rounds an object is only CARRIED once its shape is verified by two
# differently-worded VLM answers (perceive.G1World); "other"/unsure objects are left alone.
# Perception never blocks the arms: G1World runs SAM 3 (~1 Hz) + the VLM pool in the background; the dispatcher
# reads snapshots. Each arm thread: plan (IK, ~0.3-1 s) -> pick -> carry to the bin's live position -> release ->
# stays above the bin -> next object. Two arms: an arm whose object or bin lies near/over the midline between the
# two bases holds the ZONE lock for that whole job; claims keep the arms >= CLAIM_PX apart.
# --dry: no motors; plans are computed, and a "pick" just waits SIM_PICK_S and removes the object (logic test).
SHAPE_BIN = {"cube": "red", "cylinder": "blue", "dodecahedron": "green", "pentagonal prism": "yellow"}
CLAIM_PX = 90          # ~110 mm: arms never work closer than this to each other's object / bin
# GRASP ZONE (user 2026-11-23: "only close when the object's centre dot is on the gripper's dot"). Measured on 91 wrist
# photos taken at the close moment: successful grabs have the object centre ON the midpoint of the pink grips across the
# jaws (median 0.00 grip gaps) and at the fingertip line, and look big (close to the camera = fingertips at its height).
# This gate passes 12/16 successful grabs and stops 34/40 misses (22 off across, 10 off along, 15 not in view at all).
GRASP_ZONE = True
# TEST MATRIX (user 2026-11-28, ~/so101_daily/test_matrix_20261128.md): CHAND_LEVEL = smart (default, unchanged) | okay
# (no grasp brain: fixed style order, no nudges, no handoffs, 2 tries) | dumb (plain first permitted top grasp, 1 try,
# no grasp-zone gate, no wrist centring). Contact guard, clearance checks and the golden grip stay ON at every level.
LEVEL = __import__("os").environ.get("CHAND_LEVEL", "smart")
ALONG_NUDGE = __import__("os").environ.get("CHAND_ALONG_NUDGE") == "1"     # tests 28 Nov: closed-loop along-the-fingers nudge
TRY_CLOSE = __import__("os").environ.get("CHAND_TRY_CLOSE") == "1"    # user 06:30: off the dot -> close anyway, force decides
# user 28 Nov 08:40 FIXED-JAW GRASP: top grasps put the FIXED finger right against the object's side (wrist camera, at the
# grasp height, slides the hand across until the fixed pad is ~1 mm from the object), the MOVING finger closes it against
# the fixed one. Above the object the jaws stay centred (most room on both sides while descending). Off = golden centring.
FIXED_JAW = __import__("os").environ.get("CHAND_FIXED_JAW") == "1"
FIXED_JAW_GAP_MM = float(__import__("os").environ.get("CHAND_FIXED_JAW_GAP_MM") or 1.0)   # target fixed pad -> object gap
FIXED_JAW_STEPS = int(__import__("os").environ.get("CHAND_FIXED_JAW_STEPS") or 0)   # user 09:10: the pre-descent shift
# was good, the grasp-height slides (reading +14 mm when it was ~3) overshot into the cube -> 0 = measure + 'on top' check only
FIXED_JAW_STEP_MAX_MM = 12.0     # one slide at most this far (a wrong measurement only pushes the object a little)
FIXED_JAW_ON_TOP_MM = 8.0        # fixed pad overlaps the object by more than this = the fingertip is ON it -> no close
FIXED_JAW_DESC_MM = float(__import__("os").environ.get("CHAND_FIXED_JAW_DESC_MM") or 8.0)   # user 08:55: set the fixed pad
# this close to the object's side ABOVE it (after centring), then descend straight -> the fixed jaw slides DOWN the face
FIXED_JAW_SLIDE_OVER_MM = 3.0
# user 09:24: "don't aim for the perfect side - come WIDE, then slowly bring the arm in until we touch the item, then grasp".
# Default now: no shift above the object (centred, jaws opened wider), then at the grasp height a slow TOUCH slide of
# the fixed jaw toward the object in small steps until the joint load shows contact (or the measured gap is used up).
FIXED_JAW_PRESHIFT = __import__("os").environ.get("CHAND_FIXED_JAW_PRESHIFT", "1") == "1"   # user 10:40: shift above ON again
# (8 mm margin, see FIXED_JAW_DESC_MM) so the wide-open MOVING finger is on the free side, not centred over a bin rim
FIXED_JAW_WIDE_GAP_MM = 90.0     # fingertip gap at FIXED_JAW_OPEN_PCT (58 %); conservative (contacts: 70-90 mm)
FIXED_JAW_OPEN_PCT = 58.0        # come wide: jaw opening during the descent (golden retry width)
FIXED_JAW_TOUCH_STEP_MM = 2.5    # touch slide step
FIXED_JAW_TOUCH_LOAD = 6.0       # contact = a joint's |load| rises this many % over its value before the slide
FIXED_JAW_TOUCH_ERR_DEG = 1.2    # ... or the base joint stays this far behind its command (the object pushes back)    # at the grasp height only slide when the gap is > target + this (small slides = noise)
# user 08:55 BIN REACH: the right arm stopped at a far bin's near rim. Aim at the (predicted) bin centre up to
# execute.BIN_REACH_MAX_MM (kin: 460 mm reachable at drop height, tool tilted out), release deeper, straight up after.
BIN_REACH = __import__("os").environ.get("CHAND_BIN_REACH") == "1"
BIN_LINE = __import__("os").environ.get("CHAND_BIN_LINE") == "1"      # user 06:30: split line between the 4 bins (2 + 2); no
                                                                        # shared-zone waiting unless a job CROSSES the line
PICK_RULES = __import__("os").environ.get("CHAND_PICK_RULES") == "1"   # user 07:25: 4 colours only, nearest first,
                                                                        # 3 tries (normal / side / again) then next object
IGNORE_NEIGHBOURS = __import__("os").environ.get("CHAND_IGNORE_NEIGHBOURS") == "1"
TOP_TILT_DEG = 30.0 if __import__("os").environ.get("CHAND_PICK_RULES") == "1" else 12.0   # 6I: 12 deg idled far objects
ORIENT_TOL_DEG = 15.0 if __import__("os").environ.get("CHAND_PICK_RULES") == "1" else 5.0   # 6G: 5 deg idled the right arm
BIN_KEEP_PX = 20                                                        # jaws stay this far from every bin outline (px)   # user 07:15: just grab it
SPEED_RAMP = __import__("os").environ.get("CHAND_SPEED_RAMP") == "1"      # user 07:05: start at 60 deg/s travel, +20 per
SPEED_START, SPEED_STEP_UP, SPEED_STEP_DOWN, SPEED_MAX = 60.0, 20.0, 30.0, 150.0   # carried delivery, -30 on a carry loss
if execute.FAST_TRAVEL:                                                 # user 28 Nov: launcher speed level (execute.SPEED_LEVELS)
    SPEED_START, SPEED_MAX = execute.SPEED_LEVELS[execute.SPEED_LEVEL][:2]   # ramp floor = start, +20 per delivery
# 28 Nov 11:40 cleanup (4 audits of the 10:35-11:09 runs; user chose: golden grasp + fixes, keep the 10:55 depth).
_E = __import__("os").environ.get
NO_MEMORY_SHIFT = _E("CHAND_NO_MEMORY_SHIFT") == "1"   # learned grasp shifts (12-24 mm, old camera/arm) -> 0
SAFE_CENTRE = _E("CHAND_SAFE_CENTRE") == "1"           # wrist photo only once the arm stopped; <= 12 mm; must converge
ROS_LADDER = _E("CHAND_ROS_LADDER") == "1"             # golden in-place retry (58 %) also in ROS mode
HELD_COLOUR = _E("CHAND_HELD_COLOUR") == "1"           # after the lift: colour between the jaws must match
NO_BLIND_DROP = _E("CHAND_NO_BLIND_DROP") == "1"       # a bin not seen at the job start = no job (no last-seen position)
INDEPENDENT = _E("CHAND_INDEPENDENT") == "1"           # arms never wait for each other; handovers = normal jobs
FAST_CHECKS = _E("CHAND_FAST_CHECKS") == "1"           # user 12:00 'too slow': checks after the drop run in the background,
                                                       # no release-zone SAM when the colour was verified after the lift,
                                                       # wrist centring max 2 looks
ALONG_SIGN0 = float(_E("CHAND_ALONG_SIGN") or 1.0)     # 12:00: along nudges went the WRONG way 2/2 with +1 (R 11:00, L 11:09)
NEAR_PX = 100                                          # INDEPENDENT: object vs the other arm's object / hand (13:10: 150 starved the centre)
BIN_LOCK = _E("CHAND_BIN_LOCK") == "1"                 # user 11:52: Rounds 1+2 bins never move -> lock them, carry FAST
BIN_LOCK_MOVED_PX, BIN_LOCK_LOOKS = 30, 3              # re-lock a bin only if it is seen >30 px away 3 looks running
FAST_CARRY_DEG_S = 50.0                                # carry base with locked bins (x 35/25 = 70 deg/s); 13:02: 70 (98 deg/s) flung a large prism
BIN_FALLBACK = __import__("os").environ.get("CHAND_BIN_FALLBACK") == "1"   # user 06:50: bin not seen -> drop at its
BIN_MEM = {}                                                            # last-seen position, never freeze
FRONT_FIRST = __import__("os").environ.get("CHAND_FRONT_FIRST") == "1"   # user 06:45: nearest-to-the-arm objects first
ISOLATED_FIRST = __import__("os").environ.get("CHAND_ISOLATED_FIRST") == "1"
# DECLUSTER (user 28 Nov 09:25): "if a lot of items are scattered together, find a way to break it first, before the
# items that are alone are dropped to the bins". Opt-in CHAND_DECLUSTER=1: an idle arm first breaks up clusters (outline
# gaps < perceive.DECLUSTER_GAP_MM) on ITS side with one short, low, slow straight push (execute.push_object), re-looks,
# then picks as usual. CHAND_DECLUSTER_ORDER=first (default: pushes before picks) | last (only when nothing is pickable).
DECLUSTER = __import__("os").environ.get("CHAND_DECLUSTER") == "1"
DECLUSTER_ORDER = __import__("os").environ.get("CHAND_DECLUSTER_ORDER") or "first"
DECLUSTER_PUSH_MM = min(50.0, max(30.0, float(__import__("os").environ.get("CHAND_DECLUSTER_PUSH_MM") or 40.0)))
DECLUSTER_MAX = 8            # pushes per round (both arms together)
DECLUSTER_TRIES = 2          # pushes on the same (unchanged) cluster before giving up on it
DECLUSTER_MID_KEEP_PX = 10   # every push point stays at least this far on the arm's own side of the midline
assert DECLUSTER_ORDER in ("first", "last", "staged"), f"CHAND_DECLUSTER_ORDER must be first|last|staged, not {DECLUSTER_ORDER!r}"
# 'staged' (user 10:45): 1) lone objects (not near a bin) for this arm, nearest first; 2) break the clusters on this
# arm's side; 3) everything else, objects next to a bin LAST
PROX_WATCH = __import__("os").environ.get("CHAND_PROX_WATCH") == "1"   # user 07:35: proximity watch instead of the line
PROX_PX = 110.0                                                         # ~13 cm in the top image
FREE_FIRST = __import__("os").environ.get("CHAND_FREE_FIRST", "1") != "0"   # 18:55 user (crowded tables): live 13-18 h, 139 jobs:
                                # target TOUCHING a neighbour (< 3 px) 76 jobs, held 39 % of closes / binned 16 % vs 3-35 px gap 55-60 % /
                                # 21-27 %; 15-30 px from a bin held 22 %. -> within a points tier: clear > tight > touching (onion = tie-break)
CROSS_TICKET = __import__("os").environ.get("CHAND_CROSS_TICKET", "1") != "0"   # 18:35 user: every crossing into the other
                                # arm's half gets a numbered TICKET (log + ROS event); a crossing without one is logged. INFO ONLY.
LINE_TOL_PX = 25.0                                                      # fingertips this far past the line = 'crossed'
ALONG_TARGET = -0.15                                                        # middle of the user's teleop grasps (-0.06..-0.24)
# 16:50 WRIST SERVO (user: build the one with the highest assurance): 138 live closes 27-28 Nov - inside this DEMO-LIKE window
# (object centred and DEEP between the jaws, like the user's hand grasps) 29/33 grasped (88 %), the old 'ON' outside it 18/52
# (35 %). At the grasp height: step across/along (measured response per step), then down (touch-stop), until inside the window.
# The close decision itself stays the old one (no regression): servo only moves the jaws toward the better spot.
SERVO = __import__("os").environ.get("CHAND_SERVO", "1") != "0"
HIGH_SIDE_RETRY = __import__("os").environ.get("CHAND_HIGH_SIDE_RETRY", "1") != "0"   # 17:35 user: prism/dodeca top failed -> side next, not the back
# 17:55 user: crowded (objects on all sides) -> search EVERY stable wrist angle for a clear finger slot (not only the best
# 2 = vertical_1/2; 78 "crowded: no permitted grasp style" skips 13-17 h); a LYING pentagonal prism (rectangle outline) is
# gripped on its two flat pentagon END faces (along its length), not across the slanted side faces
BEST_GRASP = __import__("os").environ.get("CHAND_BEST_GRASP", "1") != "0"
LYING_PRISM = __import__("os").environ.get("CHAND_LYING_PRISM", "1") != "0"
LYING_CYL_TOP = __import__("os").environ.get("CHAND_LYING_CYL_TOP", "1") != "0"   # 17:50 user: lying cylinder from the TOP,
                                # jaws across the ROLLING body (never on the flat round ends); beats CHAND_LYING_LOW
LYING_PRISM_FILL = 0.85        # contour area / min-area-rectangle area: rectangle ~0.95, standing pentagon ~0.69
RELOOK = __import__("os").environ.get("CHAND_RELOOK", "1") != "0"   # 17:30: closed on air -> re-open to 45 %, re-look + servo, close again in place (ROS)
SERVO_WIN_E, SERVO_WIN_F, SERVO_WIN_W = 0.08, (-0.30, -0.05), 0.42
SERVO_TGT_F = -0.17                 # middle of the window = the user's demos (along median ~ -0.17, w ~0.5)
SERVO_STEPS = int(__import__("os").environ.get("CHAND_SERVO_STEPS") or 5)
SERVO_STEP_MM, SERVO_DOWN_STEP_MM, SERVO_DOWN_MAX_MM = 10.0, 2.5, 5.0   # 17:05: step 6 -> 10 mm (old along nudge used 15)   # down: never more than 5 mm below the plan
assert LEVEL in ("smart", "okay", "dumb"), f"CHAND_LEVEL must be smart|okay|dumb, not {LEVEL!r}"
if LEVEL == "dumb":
    GRASP_ZONE = False
MAX_CORR_TILT_DEG, MAX_CORR_JAW_DEG = 8.0, 10.0   # a camera correction may translate the hand, not re-orient it
UI_HZ = 5.0                     # status board redraws per second (it flickered when redrawn every loop)
from perceive import ZONE_E, ZONE_F, ZONE_W_MIN, ZONE_NUDGE_MAX, ZONE_NUDGES, grasp_zone   # shared (perceive.py)


LOW_SIDE_MIN_R_MM = 225.0   # low side grasp only plannable this far out (offline IK check 2026-11-22)
APPROACH_CLEAR_MM = {"tilted": 70.0, "low_side": 100.0}   # corridor length the hand sweeps low, from the arm's side
JAW_SPAN_MM = 75.0                                        # open jaws incl. fingers, across the approach
# SHAPE STYLE (user 2026-11-28, opt-in CHAND_SHAPE_STYLE=1): every shape from the TOP (vertical_1/2, cubes keep the demo
# grasp when CHAND_DEMO_GRASP=1), except the pentagonal prism: picked LAST, from DOWN (low_side; vertical if low_side
# is not permitted there). Off = unchanged behaviour (golden grasp).
SHAPE_STYLE = __import__("os").environ.get("CHAND_SHAPE_STYLE") == "1"
PRISM = "pentagonal prism"
LOW_SIDE_MAX_R_MM = 350.0   # smoke test 28 Nov: prism at r 362 -> low_side rock at 376 mm = outside REACH_MM -> top instead


def _lying(o):
    """Elongated in the top view (min-area rectangle sides > 1.5:1) = a cylinder lying on its side."""
    c = o.get("contour")
    if c is None:
        return False
    w, h = cv2.minAreaRect(np.asarray(c, np.float32).reshape(-1, 1, 2))[1]
    return max(w, h) > 1.5 * max(1.0, min(w, h))


LYING_LOW = __import__("os").environ.get("CHAND_LYING_LOW") == "1"     # 13:10 user: a LYING cylinder low from the side first
CENTRE_FIRST = __import__("os").environ.get("CHAND_CENTRE_FIRST") == "1"
ONION = __import__("os").environ.get("CHAND_ONION", "1") != "0"      # 13:35 user: peel the pile from the OUTSIDE in
CENTRE_PX = float(__import__("os").environ.get("CHAND_CENTRE_PX") or 80)   # 13:35 user: objects this close to the centre
                                                                        # line LAST, one arm at a time (centre token)


def onion_layers(pts):
    """Onion peeling: layer 0 = objects on the convex hull of all object centres (outer ring), remove, repeat.
    pts {tid: (u, v)} -> {tid: layer}. Points within 4 px of a hull edge count as on the hull."""
    import cv2 as _cv2
    left, out, k = dict(pts), {}, 0
    while left:
        ids = list(left); P = np.array([left[i] for i in ids], np.float32)
        if len(ids) < 4:
            out.update({i: k for i in ids}); break
        hull = _cv2.convexHull(P)
        ring = [i for i, p_ in zip(ids, P) if _cv2.pointPolygonTest(hull, (float(p_[0]), float(p_[1])), True) <= 4.0]
        out.update({i: k for i in ring}); [left.pop(i) for i in ring]; k += 1
    return out
EASY_FIRST = __import__("os").environ.get("CHAND_EASY_FIRST", "1") != "0"   # 13:20 user: easiest object first (prisms 8-14 % today)   # 13:10 user: centre objects were left untried


def shape_styles(shape, allowed, lying=False):
    """CHAND_SHAPE_STYLE: preferred styles by shape, in order; never adds a style the clearance checks removed.
    User 28 Nov 06:15 (replaces the earlier prism-from-down rule): ROUND shapes (cylinders: no sharp corners) from the
    SIDE (low_side, then tilted) across the round surface; shapes WITH sharp corners (cube, prisms) from the TOP."""
    top = [s for s in allowed if s.startswith("vertical")]
    side = [s for s in ("tilted", "low_side") if s in allowed]    # user 07:00: a SLIGHT side grasp (tilted) first
    pref = (side + top) if shape and "cylinder" in str(shape) else (top + side)
    if LYING_LOW and lying and shape and "cylinder" in str(shape):
        pref = [s for s in ("low_side", "tilted") if s in allowed] + top    # lying: low across the round side first
    if LYING_CYL_TOP and lying and shape and "cylinder" in str(shape):
        pref = top + [s for s in ("tilted", "low_side") if s in allowed]    # 17:50 user: lying -> TOP across the body first
    return pref or list(allowed)


NEAR_BIN_PX = 45       # objects this close to a bin outline: no tilted (side) grasp
NEAR_TIP_PX = 8        # planned fingertips this close to / inside a bin outline: do not descend
MID_MARGIN_PX = 100    # jobs within this distance of the midline (or across it) need the shared-zone lock (70 -> 100,
                       # user 2026-11-22: imaginary border; an arm near it also holds the lock while it goes home)
BIN_INSET_PX = 38      # release point: this far inside the bin outline, on the side facing the arm
BIN_MOVED_MM = 25.0    # Round 3 only: re-aim over the bin if it moved more than this. (2026-11-22: re-aiming in EVERY round
                       # at 10 mm made the arm slide sideways over the bin - its own hand hides the bin from the top cam)
ASSIST_AFTER = int(__import__("os").environ.get("CHAND_ASSIST_AFTER") or 3)   # 15:30 user: handovers only after N own binned (0 = off); 17:05 user: 2 -> 6; 19:50 user (competition): 3
ASSIST_IDLE_UNLOCK = __import__("os").environ.get("CHAND_ASSIST_IDLE_UNLOCK", "1") != "0"   # 16:10 early help when nothing own left; 17:15 off; 19:25 user "arm not sitting": ON again
# 17:05 user: higher-point shapes first. Live 27-28 Nov points per attempt (held/attempt x points): prism S .87, dodeca S .86, dodeca L .82 |
# prism L .62, cube L .52 | cyl S .35, cyl L .25, cube S .20 -> 3 tiers, ahead of the onion ring (ring order kept inside a tier)
POINTS_FIRST = __import__("os").environ.get("CHAND_POINTS_FIRST", "1") != "0"
POINT_TIER = {("pentagonal prism", "small"): 0, ("dodecahedron", "small"): 0, ("dodecahedron", "large"): 0,
              ("pentagonal prism", "large"): 1, ("cube", "large"): 1,
              ("cylinder", "small"): 2, ("cylinder", "large"): 2, ("cube", "small"): 2}
BIN_TIP_TRY = __import__("os").environ.get("CHAND_BIN_TIP_TRY", "1") != "0"   # 16:20: ROS fingertip-on-bin refusal counts as a try
# 15:55 user: manual drop nudge per arm + bin, mm in that arm's frame: CHAND_DROP_OFFSET="right:green:0,10;left:yellow:-5,0"
DROP_OFFSETS = {(t_.split(":")[0], t_.split(":")[1]): tuple(float(v_) for v_ in t_.split(":")[2].split(","))
                for t_ in (__import__("os").environ.get("CHAND_DROP_OFFSET") or "").split(";") if t_.count(":") == 2}
FINE_CENTRE = __import__("os").environ.get("CHAND_FINE_CENTRE", "1") != "0"   # 15:45 user: slow, minute wrist adjustments
JUST_DROP = __import__("os").environ.get("CHAND_JUST_DROP", "1") != "0"   # 15:25 user: over the bin = drop, no stop
SKIP_OFF = __import__("os").environ.get("CHAND_SKIP_OFF", "1") != "0"   # 14:50 user: object not under the grasp -> next one
SHAPE_WAIT_S = float(__import__("os").environ.get("CHAND_SHAPE_WAIT_S") or 15.0)   # 20:30 user: never wait > 15 s for a shape:
                                # R2/R3 object pickable when verified OR seen >= 15 s with a known shape (0 = old: verified only)
CENTRE_NEAR_OWNER_PX = 150.0    # 20:30 (R2 20:12: right idle 83 s, its handovers near the centre line blocked while the left held the
                                # centre token for one 78 s job): the token only blocks candidates near the OWNER's object / drop spot
R3_PAUSE = __import__("os").environ.get("CHAND_R3_PAUSE", "1") != "0"   # 14:05 user: Round 3 pause-look-go before the drop
R3_STILL_PX = 8                 # bin 'stopped' = < 8 px between looks
# 20:40 user (R3: be ready for moving bins, but FAST): moving-bin wait 6 -> 4 s, out of reach -> handover after 8 -> 5 s, cap 25 -> 18 s
R3_STILL_S = float(__import__("os").environ.get("CHAND_R3_STILL_S") or 4.0)
R3_FAR_S = float(__import__("os").environ.get("CHAND_R3_FAR_S") or 5.0)
R3_MAX_S = float(__import__("os").environ.get("CHAND_R3_MAX_S") or 18.0)
OBJ_MOVED_PX = 12      # Round 3: object moved more than this before the descent -> abort and re-plan
SIM_PICK_S = 6.0


class _JobAbort(Exception):
    pass


def _plan_worker(args):
    """Runs in a planner PROCESS (pool of 4: IK is pure numpy/Python, so threads would fight the 50 Hz motor loops
    for the GIL). Returns (key, plan or None, error)."""
    key, rock, skill, calib, shift, dz, bin_xy = args
    try:
        return key, execute.plan_pick(rock, skill, calib, shift=shift, dz=dz, bin_xy=bin_xy), None
    except ValueError as e:
        return key, None, str(e)


def _dest(o, rnd):
    if rnd == 1:
        return o["colour"]
    return SHAPE_BIN.get(o.get("shape"))


G1_DROP_REACH_MM = 360.0   # the release pose (tip ~135 mm over the table) reaches this far reliably
if BIN_REACH:
    G1_DROP_REACH_MM = execute.BIN_REACH_MAX_MM - 10.0   # user 08:55: extend fully toward the bin centre


def _bin_point(bin_, base_px, r_mm=None):
    """Release pixel: the bin CENTRE (user 14:10: a drop near the rim of the green bin) if the arm reaches it;
    otherwise the first point from the centre toward the arm base that is within G1_DROP_REACH_MM, while staying at
    least BIN_INSET_PX inside the outline. r_mm(u, v) -> distance from this arm's base in mm."""
    c = bin_["contour"].reshape(-1, 2).astype(np.float32)
    cu, cv_ = float(bin_["u"]), float(bin_["v"])
    if r_mm is None or r_mm(cu, cv_) <= G1_DROP_REACH_MM:
        return cu, cv_
    d = np.array([base_px[0] - cu, base_px[1] - cv_]); n = np.linalg.norm(d)
    if n < 1:
        return cu, cv_
    d /= n
    best = (cu, cv_)
    for t in range(0, 400, 3):
        p = (cu + d[0] * t, cv_ + d[1] * t)
        if cv2.pointPolygonTest(c, p, True) < BIN_INSET_PX:
            break
        best = p
        if r_mm(*p) <= G1_DROP_REACH_MM:
            break
    return best


def decluster_plans(objs, bins, cal_a, own, seed, push_mm=DECLUSTER_PUSH_MM, has3d=False, skip=(), avoid=(),
                    obj_top_mm=None, first_only=True, img_wh=(640, 480)):
    """CHAND_DECLUSTER: feasible pushes for ONE arm (pure: no camera, no motors; runs in a planner process or offline).
    objs/bins: top-image objects (u, v, box, contour[, tid, size]) and bins; cal_a: that arm's calibration; own(u, v):
    True on this arm's side of the midline; seed: grasp-like joints for the IK; skip: cluster keys (frozenset of tids)
    to leave alone; avoid: (u, v, r_px) circles (the other arm's claim) no cluster member / push point may enter.
    Clusters biggest first; per cluster the perceive.plan_cluster_push candidates are tried in order until one has a
    straight IK path (execute.plan_push). Returns a list of dicts (one per pushable cluster; only the first if
    first_only): key, members, cand (px plan), start_mm, end_mm, push (joint paths), push_mm, gap_after_mm."""
    obj_top_mm = obj_top_mm or {"small": 30.0, "large": 45.0}
    tz_ = execute.table_z(cal_a)
    A2 = np.asarray(cal_a["A_px_to_mm"], float)[:, :2]
    mmpp = float(np.sqrt(abs(np.linalg.det(A2))))

    def to_mm(u, v, z):
        return np.asarray(perceive.to_mm_z(u, v, tz_ + z, cal_a) if has3d else perceive.to_mm(u, v, cal_a), float)[:2]

    def reach(u, v):
        return execute.REACH_MM[0] + 10 <= float(np.hypot(*to_mm(u, v, 30.0))) <= execute.REACH_MM[1]   # IK has the last word

    def free(u, v):
        return all(np.hypot(u - cu, v - cv_) >= r_ for cu, cv_, r_ in avoid)
    out = []
    for cl in perceive.find_clusters(objs, perceive.DECLUSTER_GAP_MM / mmpp):
        key = frozenset(o.get("tid", o.get("id", id(o))) for o in cl)
        if key in skip or not any(own(o["u"], o["v"]) for o in cl) or not all(free(o["u"], o["v"]) for o in cl):
            continue
        rules = {}
        cands = perceive.plan_cluster_push(cl, objs, bins, mmpp, own=own, reach=reach, push_mm=push_mm, img_wh=img_wh, top=6,
                                           why=rules)
        why = ("no legal push: " + ", ".join(f"{k_} {n_}" for k_, n_ in sorted(rules.items(), key=lambda kv: -kv[1]))) if not cands else None
        for cd in cands:
            if not (free(*cd["start_px"]) and free(*cd["end_px"]) and free(*cd["obj_end_px"])):
                why = "next to the other arm's work"; continue
            z_ = obj_top_mm.get(cd["obj"].get("size"), 30.0)
            s_mm, e_mm = to_mm(*cd["start_px"], z_), to_mm(*cd["end_px"], z_)
            try:
                pp = execute.plan_push(seed, cal_a, s_mm, e_mm)
            except ValueError as e:
                why = f"IK: {e}"; continue
            out.append({"key": key, "members": [o.get("id", o.get("tid")) for o in cl], "cand": cd,
                        "start_mm": s_mm.round(1).tolist(), "end_mm": e_mm.round(1).tolist(), "push": pp,
                        "push_mm": round(float(np.linalg.norm(e_mm - s_mm)) - perceive.DECLUSTER_START_GAP_MM, 1),
                        "gap_after_mm": cd["gap_after_mm"]})
            why = None
            break
        if why is not None:
            out.append({"key": key, "members": [o.get("id", o.get("tid")) for o in cl], "cand": None, "why": why})
        elif first_only:
            break
    return out


def _decluster_worker(args):
    """Planner PROCESS wrapper for decluster_plans (geometry + IK are pure Python: kept off the motor threads' GIL)."""
    key, objs, bins, cal_a, mid, nrm, sgn, seed, has3d, skip, avoid = args
    own = (lambda u, v: True) if mid is None else \
        (lambda u, v: float(np.dot(np.array([u, v]) - mid, nrm)) * sgn >= DECLUSTER_MID_KEEP_PX)
    try:
        return key, decluster_plans(objs, bins, cal_a, own, seed, has3d=has3d, skip=skip, avoid=avoid), None
    except Exception as e:
        return key, None, f"{type(e).__name__}: {e}"


def g1_main():
    import os, threading
    import tkinter as tk
    os.environ["HF_HUB_OFFLINE"] = "1"; os.environ["TRANSFORMERS_OFFLINE"] = "1"   # rules: no cloud during runs
    rnd = int(ARGS[ARGS.index("--round") + 1]) if "--round" in ARGS else 1
    DRY = "--dry" in ARGS
    ros_round = os.environ.get("CHAND_ROS_R1") == "1"
    if ros_round:
        import ros_round1 as ros
        import grasp_inspect
        # test matrix 28 Nov (user): ROS may drive BOTH arms (round_server arms:=both); still Round 1 + guard on
        if (rnd != 1 and os.environ.get("CHAND_ROS_SHAPE_VLM") != "1") or (execute.NEAR_DROP and not BIN_FALLBACK) or execute.GUARD_MODE != "on":
            # user 09:20: Rounds 2/3 (shape -> bin) run in the ROS worker too when shapes come from the VLM   # tests: near drop = put it down short of a far bin
            raise ValueError("ROS worker requires Round 1, near-drop disabled, and guard on")
    # test matrix: the runtime checker (System 2 VLM + Laya System 1, advisory) also reads Python runs: phase/hold
    # events as THUMBI_EVENT lines on stdout + wrist frames in /dev/shm. Off unless CHAND_CHECK_EVENTS=1.
    check_events = ros_round or os.environ.get("CHAND_CHECK_EVENTS") == "1"
    if check_events and not ros_round:
        import ros_round1 as ros
    names = ["right"] if "--one-arm" in ARGS else ["right", "left"]
    skill = json.load(open(HERE / "skill.json"))
    cal = {a: two_arm.calib(a) for a in names}
    A_inv = {a: np.linalg.inv(np.vstack([np.asarray(cal[a]["A_px_to_mm"], float), [0, 0, 1]])) for a in names}
    # pixel -> arm mm. With a 3D camera model (selfcal --heights) at the right HEIGHT: an object's pixel is its top
    # (like the calibration cube), a bin's pixel (SAM mask centre: rim + walls) sits ~mid-wall. Without one: flat.
    OBJ_TOP_MM = {"small": 30.0, "large": 45.0}
    BIN_PX_Z_MM = 60.0
    tz = {a: execute.table_z(cal[a]) for a in names}
    has3d = {a: ("camera_mm" in cal[a] or "P_mm_to_px" in cal[a]) for a in names}
    print("3D camera model:", {a: (f"camera centre {np.round(cal[a]['camera_mm'], 0).tolist()}" if "camera_mm" in cal[a]
                                   else ("DLT" if has3d[a] else "no (flat calibration)")) for a in names}, flush=True)

    def to_mm(a, u, v, z_above_table=None):
        if z_above_table is None or not has3d[a]:
            return perceive.to_mm(u, v, cal[a])
        return perceive.to_mm_z(u, v, tz[a] + z_above_table, cal[a])
    to_px = lambda a, x, y: (A_inv[a] @ [x, y, 1.0])[:2]
    base_px = {a: to_px(a, 0, 0) for a in names}
    if len(names) == 2:                         # midline between the two bases (perpendicular bisector), in px
        b0, b1 = base_px["right"], base_px["left"]
        mid, nrm = (b0 + b1) / 2, (b1 - b0) / np.linalg.norm(b1 - b0)
        mid0 = mid.copy()
        side = lambda a, u, v: float(np.dot(np.array([u, v]) - mid, nrm)) * (-1 if a == "right" else 1)  # >0: own side

        def set_bin_line(bins):
            """CHAND_BIN_LINE: move the split line (same direction) to halfway between the 2nd and 3rd bin -> 2 bins per arm."""
            if not BIN_LINE or len(bins) < 4:
                return
            pr = sorted(float(np.dot(np.array([b["u"], b["v"]], float) - mid0, nrm)) for b in bins.values())
            mid[:] = mid0 + 0.5 * (pr[1] + pr[2]) * nrm
            print(f"BIN LINE: split between the bins at px {np.round(mid).tolist()} (moved {0.5 * (pr[1] + pr[2]):+.0f} px "
                  f"from the bases' midline); own bins: " + str({a_: [c for c, b in bins.items() if side(a_, b['u'], b['v']) >= 0] for a_ in names}), flush=True)
    else:
        side = lambda a, u, v: 1e9
        set_bin_line = lambda bins: None

    # ---------------------------------------------------------------- planner pool (plans are computed AHEAD)
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    planner = ProcessPoolExecutor(4, mp_context=mp.get_context("fork"))
    list(planner.map(time.sleep, [0.2] * 4))          # fork the 4 workers NOW, before CUDA/SAM 3 is initialised
    plans, plan_futs = {}, {}                         # key -> (plan|None, err)

    JAW_MAX_MM = 55.0                                  # widest object the open jaws take (with slack)
    # USER DEMOS (2026-11-22, learn_demos.py on thumbi_r1_right_v4): one grasp skill per teleop demo, stored relative to
    # where OUR perception saw that object, + the user's drop height/offset per bin. An arm with demos grasps like the
    # user: the 3 most similar demos (shape, size, position) are tries 1-3. Arms without demos keep the predictor.
    import grasp_brain
    BRAIN = grasp_brain.GraspBrain()
    if SPEED_RAMP or execute.FAST_TRAVEL:
        execute.TRAVEL_DEG_S = SPEED_START
    print(f"grasp brain: {len(BRAIN.tries)} tries in memory | SPEED LEVEL {execute.SPEED_LEVEL} carry {execute.CARRY_DEG_S:.0f} | TEST LEVEL {LEVEL} ALONG_NUDGE {ALONG_NUDGE} | SPEED_RAMP {SPEED_RAMP} start {execute.TRAVEL_DEG_S or 'tune.json'} | VLM {perceive.VLM_URL} fast {perceive.FAST_URL}",
          flush=True)
    autocal.banner(lambda m_: print(m_, flush=True))   # profile (competition freeze?) + calibration fingerprints
    DEMOS = {}
    for a_ in names:
        f_ = HERE / f"demo_skills_{a_}.json"
        if f_.exists():
            DEMOS[a_] = json.loads(f_.read_text())
    # user 2026-11-22 (live 4): the left arm's level-jaw predictor grasp was right, the right arm's demo grasps all stopped
    # short -> demo GRASPS are opt-in (CHAND_DEMO_GRASP=1); the demo DROP style stays on
    DEMO_GRASP = os.environ.get("CHAND_DEMO_GRASP") == "1"
    if SHAPE_STYLE:
        print("shape style ON (user 28 Nov 06:15): CYLINDERS from the SIDE (low_side, then tilted), sharp-cornered shapes from the TOP", flush=True)
    print("demo grasps:", ({a_: len(d_["demos"]) for a_, d_ in DEMOS.items()} or "none") if DEMO_GRASP else "off (predictor)",
          "| demo drop style:", {a_: sorted(d_.get("drop_style", {})) for a_, d_ in DEMOS.items()}, flush=True)

    def demo_rank(a, o):
        d = DEMOS.get(a)
        if not d:
            return []
        x, y = to_mm(a, o["u"], o["v"], OBJ_TOP_MM.get(o["size"], 30.0))
        def cost(dm):
            c = np.hypot(x - dm["picked"]["x_mm"], y - dm["picked"]["y_mm"])
            c += 0 if dm.get("shape") == o.get("shape") else (150 if o.get("shape") else 60)
            c += 0 if dm.get("size") == o.get("size") else 100
            return c
        return sorted(d["demos"], key=cost)[:3]

    def skill_for(rock):
        dm = rock.get("demo")
        if dm is None:
            return skill
        sk = json.loads(json.dumps(skill))
        sk["picked"].update(dm["picked"]); sk["grasp"].update(dm["grasp"])
        sk["gripper"]["open"] = max(15.0, dm["gripper_open"] - 8.0)     # pick_place opens to open + 8 (= the user's)
        return sk

    def mm_to_px(a, xy):
        """Arm mm (table height) -> top-image px: inverse of the flat calibration (+ the auto correction)."""
        c_ = cal[a]; p_ = np.array([xy[0], xy[1], 1.0])
        if c_.get("auto_corr") is not None:
            C_ = np.vstack([np.asarray(c_["auto_corr"], float), [0, 0, 1]]); p_ = np.linalg.solve(C_, p_)
        A_ = np.vstack([np.asarray(c_["A_px_to_mm"], float), [0, 0, 1]])
        return np.linalg.solve(A_, p_)[:2]

    def footprint_mm(a, o, style, close_dir=None, width_mm=None):
        """Where the gripper goes for this grasp style (arm mm, table height): polygons. width_mm: the object's width
        along close_dir for this grasp (17:55: lying prism gripped at its ends = its length), else the size default."""
        x_, y_ = to_mm(a, o["u"], o["v"], OBJ_TOP_MM.get(o["size"], 30.0))
        c_ = np.array([x_, y_]); u_ = c_ / max(1e-6, np.linalg.norm(c_)); t_ = np.array([-u_[1], u_[0]])
        def rect(cen, ax, half_len, half_wid):
            n_ = np.array([-ax[1], ax[0]])
            return [cen + sx * half_len * ax + sy * half_wid * n_ for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        if style in ("tilted", "low_side"):          # comes in low from the arm's side: a corridor towards the base
            L_ = APPROACH_CLEAR_MM[style]
            return [rect(c_ - u_ * (L_ / 2 - 8), u_, L_ / 2, JAW_SPAN_MM / 2)]
        n_ = np.asarray(close_dir if close_dir is not None else t_, float); n_ /= max(1e-6, np.linalg.norm(n_))
        h_ = (width_mm or OBJ_W_MM.get(o["size"], 30.0)) / 2 + 12.0  # the two fingertips land beside the object
        return [rect(c_ + s_ * h_ * n_, n_, 11.0, 14.0) for s_ in (-1, 1)]

    def _polys_hit(a, o, polys, objects=True):
        """First bin (dilated BIN_KEEP_PX) or object (unless IGNORE_NEIGHBOURS) that these arm-mm polygons touch."""
        objs_, bins_ = world.snapshot()
        fp = np.zeros((480, 640), np.uint8)
        for poly in polys:
            cv2.fillPoly(fp, [np.round([mm_to_px(a, q) for q in poly]).astype(np.int32)], 1)
        for cb, bn in bins_.items():
            m2 = np.zeros_like(fp); cv2.drawContours(m2, [np.asarray(bn["contour"], np.int32)], -1, 1, -1)
            m2 = cv2.dilate(m2, np.ones((2 * BIN_KEEP_PX + 1, 2 * BIN_KEEP_PX + 1), np.uint8))
            if (m2 & fp).sum() > 15:
                return f"{cb} bin"
        if objects and not IGNORE_NEIGHBOURS:
            for o2 in objs_:
                if o2.get("tid") == o.get("tid") or o2.get("contour") is None:
                    continue
                m2 = np.zeros_like(fp); cv2.drawContours(m2, [np.asarray(o2["contour"], np.int32)], -1, 1, -1)
                if (cv2.dilate(m2, np.ones((7, 7), np.uint8)) & fp).sum() > 15:
                    return o2.get("id", "object")
        return None

    def fixed_jaw_side(a, o, n, w_mm):
        """(fixed-finger side unit vector or None, wide opening OK). Side f: fixed finger rect at w/2+DESC+5 mm on
        side f, the moving finger and its sweep out to GAP-(w/2+DESC) on the other side. Prefer the side whose fixed
        finger faces the NEAREST bin (moving finger works away from bins)."""
        x_, y_ = to_mm(a, o["u"], o["v"], OBJ_TOP_MM.get(o["size"], 30.0)); c_ = np.array([x_, y_])
        n = n / max(1e-6, np.linalg.norm(n)); m_ = np.array([-n[1], n[0]])
        def rect(cen, half_len, half_wid):
            return [cen + sx * half_len * n + sy * half_wid * m_ for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        _, bins_ = world.snapshot()
        def bin_dist(f):                      # distance from the object to the nearest bin pixel on side f (px proxy)
            d_ = []
            for bn in bins_.values():
                for q_ in (c_ + f * 40.0, c_ + f * 80.0):
                    pq = mm_to_px(a, q_)
                    d_.append(-cv2.pointPolygonTest(np.asarray(bn["contour"], np.float32), (float(pq[0]), float(pq[1])), True))
            return min(d_) if d_ else 1e9
        cands = []
        for f in (n, -n):
            fixed_c = c_ + f * (w_mm / 2 + FIXED_JAW_DESC_MM + 5.0)
            mov_in = FIXED_JAW_WIDE_GAP_MM - (w_mm / 2 + FIXED_JAW_DESC_MM)
            sweep = rect(c_ - f * (w_mm / 2 + mov_in) / 2, (mov_in - w_mm / 2) / 2 + 5.0, 12.0)   # moving finger + sweep
            hit = _polys_hit(a, o, [rect(fixed_c, 5.0, 12.0), sweep], objects=False)
            cands.append((hit is None, -bin_dist(f), f, hit))
        ok = [c for c in cands if c[0]]
        if ok:
            best = max(ok, key=lambda c: c[1])    # fixed finger toward the nearer bin
            return best[2], True
        near = max(cands, key=lambda c: c[1])
        print(f"  [{a}] {o['id']}: wide jaws would hit {[c[3] for c in cands]} -> normal opening", flush=True)
        return near[2], False

    def approach_clear(a, o, style, close_dir=None, width_mm=None):
        """(clear?, what it would hit): the style's footprint vs every OTHER object and bin in the top view."""
        objs_, bins_ = world.snapshot()
        fp = np.zeros((480, 640), np.uint8)
        for poly in footprint_mm(a, o, style, close_dir, width_mm):
            cv2.fillPoly(fp, [np.round([mm_to_px(a, q) for q in poly]).astype(np.int32)], 1)
        for o2 in ([] if IGNORE_NEIGHBOURS else objs_):   # user 07:15: neighbours may be touched; bins never
            if o2.get("tid") == o.get("tid") or o2.get("contour") is None:
                continue
            m2 = np.zeros_like(fp); cv2.drawContours(m2, [np.asarray(o2["contour"], np.int32)], -1, 1, -1)
            if (cv2.dilate(m2, np.ones((7, 7), np.uint8)) & fp).sum() > 15:
                return False, o2.get("id", "object")
        for cb, bn in bins_.items():
            m2 = np.zeros_like(fp); cv2.drawContours(m2, [np.asarray(bn["contour"], np.int32)], -1, 1, -1)
            if BIN_FALLBACK:                         # 6C 07:15: jaws closed on a prism AND the yellow bin wall -> keep the
                m2 = cv2.dilate(m2, np.ones((2 * BIN_KEEP_PX + 1, 2 * BIN_KEEP_PX + 1), np.uint8))   # jaws ~2 cm off every bin
            if (m2 & fp).sum() > 15:
                return False, f"{cb} bin"
        return True, None

    def overlap_of(a, o, style, close_dir=None, width_mm=None):
        """(pixels of other objects, pixels INSIDE a bin outline) under the style's footprint (crowded ranking)."""
        objs_, bins_ = world.snapshot()
        fp = np.zeros((480, 640), np.uint8)
        for poly in footprint_mm(a, o, style, close_dir, width_mm):
            cv2.fillPoly(fp, [np.round([mm_to_px(a, q) for q in poly]).astype(np.int32)], 1)
        ob = 0
        for o2 in objs_:
            if o2.get("tid") == o.get("tid") or o2.get("contour") is None:
                continue
            m2 = np.zeros_like(fp); cv2.drawContours(m2, [np.asarray(o2["contour"], np.int32)], -1, 1, -1)
            ob += int((m2 & fp).sum())
        bn = 0
        for bn_ in bins_.values():
            m2 = np.zeros_like(fp); cv2.drawContours(m2, [np.asarray(bn_["contour"], np.int32)], -1, 1, -1)
            bn += int((m2 & fp).sum())
        return ob, bn

    def ext_grasps(a, o):
        """Grasp candidates that fit the jaws. 17:55 (BEST_GRASP): + every other STABLE wrist angle (score >= 60 % of the
        best) so a crowded object can be taken through a gap; LYING_PRISM: rectangle-like prism outline -> the grasp
        across its LENGTH (jaws on the flat pentagon ends) goes first, if it fits the jaws."""
        A2_ = np.asarray(cal[a]["A_px_to_mm"], float)[:, :2]
        wmm = lambda g: float(np.linalg.norm(A2_ @ (np.array(g["close_dir_px"]) * g["width_px"])))
        base = [dict(g) for g in (o.get("grasps") or [])]
        c_ = o.get("contour")
        if (BEST_GRASP or LYING_PRISM) and c_ is not None:
            try:
                more = perceive.grasp_candidates(c_, top=8)
            except Exception:
                more = []
            best_ = max([g["score"] for g in base + more] or [0.0])
            for g in more:
                if g["stable"] and g["score"] >= 0.6 * best_ and all(
                        min(abs(g["angle_deg"] - b["angle_deg"]), 180 - abs(g["angle_deg"] - b["angle_deg"])) >= 10 for b in base):
                    base.append(dict(g))
        gs = [g for g in base if wmm(g) <= JAW_MAX_MM]
        for g in gs:
            g["width_mm"] = round(wmm(g), 1)
        if LYING_CYL_TOP and c_ is not None and gs and "cylinder" in str(o.get("shape") or "") and _lying(o):
            cc = np.asarray(c_, np.float32).reshape(-1, 1, 2); bp_ = cv2.boxPoints(cv2.minAreaRect(cc))
            ed_ = [bp_[(i + 1) % 4] - bp_[i] for i in range(4)]; lv_ = max(ed_, key=lambda v: float(np.hypot(*v)))
            sa_ = (float(np.degrees(np.arctan2(lv_[1], lv_[0]))) + 90.0) % 180.0       # closing across = perpendicular to the length
            adiff = lambda g: min(abs(g["angle_deg"] - sa_), 180.0 - abs(g["angle_deg"] - sa_))
            body = sorted([g for g in gs if adiff(g) <= 15.0], key=adiff)
            if body:
                for g in body:
                    g["lying_body"] = True
                gs = body                                     # only across the rolling body: never the round ends
                if info.setdefault("lying_said", {}).get(o["tid"]) is None:
                    info["lying_said"][o["tid"]] = True
                    print(f"  [{a}] {o['id']}: LYING cylinder -> from the TOP, jaws across the rolling body "
                          f"({body[0]['width_mm']:.0f} mm, angle {body[0]['angle_deg']} deg)", flush=True)
        if LYING_PRISM and o.get("shape") == PRISM and c_ is not None and gs:
            cc = np.asarray(c_, np.float32).reshape(-1, 1, 2); rr_ = cv2.minAreaRect(cc); (rw, rh) = rr_[1]
            fill = float(cv2.contourArea(cc)) / max(1.0, rw * rh)
            if fill >= LYING_PRISM_FILL and max(rw, rh) > 1.15 * min(rw, rh):
                bp_ = cv2.boxPoints(rr_); ed_ = [bp_[(i + 1) % 4] - bp_[i] for i in range(4)]
                lv_ = max(ed_, key=lambda v: float(np.hypot(*v)))           # the long side = the prism's length
                la_ = float(np.degrees(np.arctan2(lv_[1], lv_[0]))) % 180.0
                adiff = lambda g: min(abs(g["angle_deg"] - la_), 180.0 - abs(g["angle_deg"] - la_))
                ends = [g for g in gs if g["stable"] and adiff(g) <= 15.0]   # closing ALONG the length (not the diagonal)
                if ends:
                    e_ = min(ends, key=adiff)                                # jaws on the two flat pentagon ends
                    if e_["width_mm"] > 1.15 * min(g["width_mm"] for g in gs):
                        e_["lying_ends"] = True
                        gs = [e_] + [g for g in gs if g is not e_]
                        if info.setdefault("lying_said", {}).get(o["tid"]) is None:
                            info["lying_said"][o["tid"]] = True
                            print(f"  [{a}] {o['id']}: LYING prism (fill {fill:.2f}) -> jaws on the pentagon ENDS, "
                                  f"{e_['width_mm']:.0f} mm across, angle {e_['angle_deg']} deg", flush=True)
        return gs

    def g_rock(a, o):
        """Rock for the planner from the grasp predictor (perceive.grasp_candidates): try #k = number of failed tries
        on this object, so a miss is retried with the next-best grasp angle/point. Falls back to the mask centre."""
        dms = demo_rank(a, o) if not ros_round and DEMO_GRASP and (not SHAPE_STYLE or o.get("shape") == "cube") else []
        if dms:                                                   # grasp like the user: k-th most similar demo
            k = info["failed"].get(o["tid"], 0) % len(dms)
            rock = {"shape": o.get("shape"), "id": o["id"], "grasp_rank": k, "demo": dms[k],
                    "grasp": {"demo_episode": dms[k]["episode"], "demo_shape": dms[k].get("shape")}}
            rock["x_mm"], rock["y_mm"] = to_mm(a, o["u"], o["v"], OBJ_TOP_MM.get(o["size"], 30.0))
            return rock
        # GRASP BRAIN (2026-11-22): the style of this try is chosen from the rewards of all earlier tries
        n_f = info["failed"].get(o["tid"], 0)
        key_ = (a, o["tid"], n_f)
        if key_ not in info["style_pick"]:
            _, bins_ = world.snapshot()
            near_bin = any(cv2.pointPolygonTest(bn["contour"].astype(np.float32), (float(o["u"]), float(o["v"])), True) > -NEAR_BIN_PX
                           for bn in bins_.values())
            r_o = float(np.hypot(*to_mm(a, o["u"], o["v"], OBJ_TOP_MM.get(o["size"], 30.0))))
            # CLEARANCE (user 2026-11-23: "a lower-angle grasp might hit other objects"): drop every style whose
            # gripper footprint in the top view overlaps another object or a bin; none clear -> a failed try
            A2_ = np.asarray(cal[a]["A_px_to_mm"], float)[:, :2]
            gs_ = ext_grasps(a, o) if (BEST_GRASP or LYING_PRISM) else \
                [g for g in (o.get("grasps") or []) if np.linalg.norm(A2_ @ (np.array(g["close_dir_px"]) * g["width_px"])) <= JAW_MAX_MM]
            info.setdefault("gs_pick", {})[key_] = gs_
            vk_ = {"vertical_1": 0, "vertical_2": 1}
            wd_ = lambda k: gs_[k].get("width_mm") if len(gs_) > k else None
            def cd_(k):
                if len(gs_) > k:
                    n_ = A2_ @ np.array(gs_[k]["close_dir_px"]); return n_ / max(1e-6, np.linalg.norm(n_))
                return None
            blocked = {}
            for st in grasp_brain.STYLES:
                ok_, hit_ = (approach_clear(a, o, st, cd_(vk_[st]), wd_(vk_[st])) if st.startswith("vertical")
                             else approach_clear(a, o, st, None))
                if not ok_:
                    blocked[st] = hit_
            if BEST_GRASP and len(gs_) > 2:                      # 17:55: try the other stable wrist angles for a clear gap
                for st in ("vertical_1", "vertical_2"):
                    if st not in blocked:
                        continue
                    for k in range(2, len(gs_)):
                        if k in vk_.values():
                            continue
                        if approach_clear(a, o, st, cd_(k), wd_(k))[0]:
                            print(f"  [{a}] {o['id']}: {st} blocked ({blocked[st]}) -> clear wrist angle {gs_[k]['angle_deg']} deg "
                                  f"(candidate {k + 1}/{len(gs_)})", flush=True)
                            vk_[st] = k; blocked.pop(st); break
            if BEST_GRASP and "vertical_1" not in blocked and gs_:
                # 17:55 user ('objects on all sides'): neighbours never BLOCK (CHAND_IGNORE_NEIGHBOURS) but they decide the
                # wrist angle: the stable top angle whose fingers overlap neighbours least (lying-prism ends kept unless they
                # overlap and another angle is clear); every top angle overlaps + the side corridor is clear -> side first
                ovs_ = {k: overlap_of(a, o, "vertical_1", cd_(k), wd_(k)) for k in range(len(gs_))}
                ok_k = [k for k, (ob_, bn_) in ovs_.items() if bn_ == 0]
                k0 = vk_["vertical_1"]
                if ok_k and ovs_[k0][0] > 0:
                    kb = min(ok_k, key=lambda k: (ovs_[k][0], k))
                    if ovs_[kb][0] < ovs_[k0][0] and not (gs_[k0].get("lying_ends") and ovs_[kb][0] > 0):
                        print(f"  [{a}] {o['id']}: neighbours under the fingers at {gs_[k0]['angle_deg']} deg ({ovs_[k0][0]} px) -> "
                              f"wrist angle {gs_[kb]['angle_deg']} deg ({ovs_[kb][0]} px)", flush=True)
                        if vk_.get("vertical_2") == kb:
                            vk_["vertical_2"] = k0
                        vk_["vertical_1"] = kb
                top_min_ = min([ovs_[k][0] for k in ok_k] or [0])
                side_ok_ = [st for st in ("tilted", "low_side") if st not in blocked and overlap_of(a, o, st, None) == (0, 0)]
                if top_min_ > 0 and side_ok_:
                    info.setdefault("side_first", {})[key_] = side_ok_
                    print(f"  [{a}] {o['id']}: every top angle touches a neighbour (min {top_min_} px), side corridor clear "
                          f"-> {side_ok_[0]} first", flush=True)
            info.setdefault("vk_pick", {})[key_] = dict(vk_)
            if blocked:
                print(f"  [{a}] {o['id']}: styles blocked {blocked}", flush=True)
            if len(blocked) == len(grasp_brain.STYLES) and PICK_RULES:
                # user 07:35: crowded -> still grab, with the style that has the best chance (least footprint overlap);
                # never a style whose jaws would go INTO a bin outline
                ov_ = {st: (overlap_of(a, o, st, cd_(vk_[st]), wd_(vk_[st])) if st.startswith("vertical") else overlap_of(a, o, st, None))
                       for st in grasp_brain.STYLES}
                if BEST_GRASP:                                   # 17:55: least-overlap TOP angle among all stable ones
                    for k in range(len(gs_)):
                        ob_k = overlap_of(a, o, "vertical_1", cd_(k), wd_(k))
                        if ob_k[1] == 0 and (ov_["vertical_1"][1] > 0 or ob_k[0] < ov_["vertical_1"][0]):
                            ov_["vertical_1"] = ob_k; vk_["vertical_1"] = k
                    info["vk_pick"][key_] = dict(vk_)
                ok_st = [st for st, (ob_, bn_) in ov_.items() if bn_ == 0]
                if ok_st:
                    best_ = min(ok_st, key=lambda st: ov_[st][0])
                    print(f"  [{a}] {o['id']}: crowded -> best chance '{best_}' (overlap {ov_[best_][0]} px)", flush=True)
                    blocked = {st: v for st, v in blocked.items() if st != best_}
            if len(blocked) == len(grasp_brain.STYLES):
                raise ValueError(f"crowded: every grasp style would hit something {blocked}")
            allowed = [st for st in grasp_brain.STYLES if st not in blocked and not (near_bin and st in ("tilted", "low_side"))   # live 12: a side grasp
                       and not (st == "low_side" and r_o < LOW_SIDE_MIN_R_MM)]   # low grasp folds the arm closer in
            if not allowed:    # 27 Nov: blocked + near-bin/low-side exclusions left nothing -> same 'crowded' path (3 s re-check)
                raise ValueError(f"crowded: no permitted grasp style (blocked {blocked}, near bin {near_bin}, r {r_o:.0f} mm)")
            if ros_round:
                allowed = [style for style in allowed if
                           (style not in ("vertical_1", "vertical_2") or len(gs_) > (style == "vertical_2"))
                           and (style != "low_side" or r_o <= LOW_SIDE_MAX_R_MM)]
                if SHAPE_STYLE:                                  # tests 28 Nov: shape rule in ROS too (cylinder -> side)
                    pref_ = shape_styles(o.get("shape"), allowed, _lying(o))
                    sf_ = info.get("side_first", {}).get(key_) if BEST_GRASP else None
                    if sf_:                                      # 17:55: crowded on top, clear from the side
                        pref_ = [st for st in sf_ if st in pref_] + [st for st in pref_ if st not in sf_]
                    tried_ = info["styles"].get(o["tid"], {})
                    if PICK_RULES and n_f == 1 and pref_:        # user 07:25: 2nd try = the other family (side <-> top)
                        fam_ = (lambda st: st.startswith("vertical"))
                        other_ = [st for st in pref_ if fam_(st) != fam_(pref_[0])]
                        pref_ = other_ + [st for st in pref_ if st not in other_]
                    if not pref_ and PICK_RULES and allowed:    # user 09:12 (left idle): top blocked by a bin -> other style
                        pref_ = list(allowed)
                    selection = min(pref_, key=lambda st: (tried_.get(st, 0), pref_.index(st))) if pref_ else None
                else:
                    selection = ros.select_style(allowed, n_f, info["styles"].get(o["tid"], {}))
                if selection is None:
                    raise ValueError("no feasible grasp style for this attempt tier")
                info["style_pick"][key_] = selection
            elif SHAPE_STYLE:
                allowed = shape_styles(o.get("shape"), [st for st in allowed if not (st == "low_side" and r_o > LOW_SIDE_MAX_R_MM)], _lying(o))
            if LEVEL == "dumb":                                  # test matrix: always the first permitted style
                info["style_pick"][key_] = allowed[0]
            elif LEVEL == "okay" and not ros_round:              # test matrix: fixed order, no grasp brain
                info["style_pick"][key_] = allowed[min(n_f, len(allowed) - 1)]
            elif not ros_round:
                info["style_pick"][key_] = BRAIN.choose(a, o.get("shape"), o["size"],              # next to the green bin
                                                    tried=info["styles"].get(o["tid"], {}), allowed=allowed)   # landed on it
        style = info["style_pick"][key_]
        if style == "low_side":                                  # low, almost flat approach (execute.plan_pick)
            rock = {"shape": o.get("shape"), "id": o["id"], "grasp_rank": -1, "style": style, "grasp": {"style": style},
                    "size": o["size"], "approach_tilt_deg": 70.0}
            rock["x_mm"], rock["y_mm"] = to_mm(a, o["u"], o["v"], OBJ_TOP_MM.get(o["size"], 30.0) / 2)
            return rock
        if style == "tilted":                                    # user-demo style: tilted tool, no wrist turn, centre
            rock = {"shape": o.get("shape"), "id": o["id"], "grasp_rank": -1, "style": style, "grasp": {"style": style}, "size": o["size"]}
            rock["x_mm"], rock["y_mm"] = to_mm(a, o["u"], o["v"], OBJ_TOP_MM.get(o["size"], 30.0))
            return rock
        A2 = np.asarray(cal[a]["A_px_to_mm"], float)[:, :2]
        n_f_ = info["failed"].get(o["tid"], 0); kk_ = (a, o["tid"], n_f_)
        gs = info.get("gs_pick", {}).get(kk_) if (BEST_GRASP or LYING_PRISM) else None
        if gs is None:
            gs = [g for g in (o.get("grasps") or []) if np.linalg.norm(A2 @ (np.array(g["close_dir_px"]) * g["width_px"])) <= JAW_MAX_MM]
        k = (1 if style == "vertical_2" and len(gs) > 1 else 0) if gs else -1
        vk_ = info.get("vk_pick", {}).get(kk_)
        if vk_ and gs and style in vk_ and vk_[style] < len(gs):
            k = vk_[style]                                       # 17:55: the clear (or lying-prism ends) wrist angle
        rock = {"shape": o.get("shape"), "id": o["id"], "grasp_rank": k, "style": style, "size": o["size"]}
        if k < 0:
            rock["x_mm"], rock["y_mm"] = to_mm(a, o["u"], o["v"], OBJ_TOP_MM.get(o["size"], 30.0))
            return rock
        g = gs[k]
        rock["x_mm"], rock["y_mm"] = to_mm(a, g["u"], g["v"], OBJ_TOP_MM.get(o["size"], 30.0))
        n = A2 @ np.array(g["close_dir_px"]); rock["width_mm"] = float(np.linalg.norm(A2 @ (np.array(g["close_dir_px"]) * g["width_px"])))
        rock["grasp"] = {kk: g[kk] for kk in ("angle_deg", "score", "stable")} | {"round": g.get("round", False), "style": style,
                                                                                    "lying_ends": bool(g.get("lying_ends")), "cand": k}
        if g.get("lying_ends"):
            rock["open_pct"] = max(float(rock.get("open_pct") or 0.0), execute.G1_OPEN_LARGE)   # length between the jaws: open wide
        # (tried 2026-11-22: 'cylinder + aspect < 1.5 = standing' -> standing small 1.46-1.56 vs lying large 1.50:
        #  the top view cannot tell them apart; across the narrow width is right for both, so no special case)
        if ros_round or not rock["grasp"]["round"]:   # round outline (standing cylinder): every angle is equal -> keep the natural
            rock["close_dir_mm"] = (n / np.linalg.norm(n)).tolist()      # wrist angle, no pointless wrist turn
        if FIXED_JAW and rock.get("close_dir_mm") is not None:
            # user 10:40 (the wide-open jaw came down on the green bin rim): choose which side the FIXED finger takes
            # (toward the nearer bin/neighbour), check the REAL wide footprint (fixed finger DESC mm off the object,
            # moving finger FIXED_JAW_WIDE_GAP_MM away) against bins (+ objects); none clear -> normal golden opening
            f_, wide_ = fixed_jaw_side(a, o, np.asarray(rock["close_dir_mm"], float), rock.get("width_mm") or OBJ_W_MM.get(o["size"], 30.0))
            if f_ is not None:
                rock["fixed_toward_mm"] = f_.tolist()
            if wide_:
                rock["open_pct"] = FIXED_JAW_OPEN_PCT
            rock["fj_wide"] = bool(wide_)
        return rock

    def drop_target(a, dest, bx, by, rock):
        """User's drop style for this bin colour (demo median): tip height + offset from the bin centre (radial =
        away from this arm's base)."""
        if ros_round:
            rock["drop_h_mm"] = execute.G1_BIN_RIM_MM + (execute.BIN_REACH_CLEAR_MM if BIN_REACH else execute.G1_DROP_CLEAR_MM)
            if BIN_REACH and (world.snapshot()[1].get(dest) or {}).get("predicted"):
                rock["drop_h_mm"] = execute.G1_BIN_RIM_MM + 50.0   # user 09:12: a bin cut by the image edge = centre is a
            return bx, by                                            # guess -> release above the rim, not deep
        st_ = (DEMOS.get(a) or {}).get("drop_style", {}).get(dest)
        if not st_:
            return bx, by
        u = np.array([bx, by]) / max(1e-6, np.hypot(bx, by)); t = np.array([-u[1], u[0]])
        p = np.array([bx, by]) + st_["radial_mm"] * u + st_["tangential_mm"] * t
        rock["drop_h_mm"] = min(st_["tip_height_mm"], execute.G1_DROP_INTO_MM)     # always deep into the bin
        return float(p[0]), float(p[1])

    PLACE_H_MM = {"small": 28.0, "large": 40.0}
    OBJ_W_MM = {"small": 30.0, "large": 45.0}       # object width for the wrist-camera mm/px scale     # handoff: release the object just above the table (tip height)

    def target_mm(a, o, bp, rock, dest):
        """Where to release: the bin (user drop style) or, for a handoff, ON the table at the handoff spot."""
        if info["handoff"].get((a, o["tid"])) is not None:
            hx, hy = to_mm(a, *bp, OBJ_TOP_MM.get(o["size"], 30.0))
            rock["drop_h_mm"] = PLACE_H_MM.get(o["size"], 30.0); rock["handoff"] = True
            return hx, hy
        bx, by = to_mm(a, *bp, BIN_PX_Z_MM)
        bx, by = drop_target(a, dest, bx, by, rock)
        off_ = DROP_OFFSETS.get((a, dest))                 # 15:55 user: manual per-arm/bin drop nudge (mm, arm frame)
        return (bx + off_[0], by + off_[1]) if off_ else (bx, by)

    def plan_key(a, o, bp):
        return (a, o["tid"], round(o["u"] / 4), round(o["v"] / 4), _dest(o, rnd), round(bp[0] / 6), round(bp[1] / 6), o["size"],
                info["failed"].get(o["tid"], 0), info["style_pick"].get((a, o["tid"], info["failed"].get(o["tid"], 0))))

    SEARCH_TANG_MM = (0.0,)       # user: no hard-coded search -> the wrist camera measures the offset (wrist_centre)

    def rt_for(a, o):
        """LIVE ADJUST (user 2026-11-22): learned (radial, tangential) grasp shift for this arm + shape, plus a SEARCH
        offset across the jaws for the n-th retry on this object (a missed side grasp = the object sat under one finger:
        try 12 mm to one side, then the other, then 24). A binned grasp stores its shift -> later grasps start there."""
        rt, _ = execute.memory_get(o.get("shape") or "_other", arm=a)
        if NO_MEMORY_SHIFT:
            rt = (0.0, 0.0)
        n = info["failed"].get(o["tid"], 0)
        return (float(rt[0]), float(rt[1]) + SEARCH_TANG_MM[min(n, len(SEARCH_TANG_MM) - 1)])

    crowded_t = {}

    def request_plan(a, o, bp):
        k = plan_key(a, o, bp)
        if k in crowded_t and time.time() - crowded_t[k] > 3.0:   # neighbours move / get binned: look again
            plans.pop(k, None); crowded_t.pop(k, None)
        if k in plans or k in plan_futs:
            return k
        try:
            rock = g_rock(a, o)
        except ValueError as e:           # 'crowded: every grasp style would hit something' -> unplannable for now
            plans[k] = (None, str(e))     # (raised in the main loop before 24 Nov and killed the whole mission)
            crowded_t[k] = time.time()
            return k
        x, y = rock["x_mm"], rock["y_mm"]
        bx, by = target_mm(a, o, bp, rock, _dest(o, rnd))
        rt = rt_for(a, o)
        demo = rock.get("demo") is not None                 # demo grasps already carry height + offset: no memory/dz
        args = (k, rock, skill_for(rock), cal[a], (0.0, 0.0) if demo else execute.rt_to_world(rt, np.arctan2(y, x)),
                0.0 if demo else execute.G1_DZ.get(o["size"], 0.0), (bx, by))
        plan_futs[k] = planner.submit(_plan_worker, args)
        return k

    def collect_plans():
        for k in [k for k, f in plan_futs.items() if f.done()]:
            f = plan_futs.pop(k)
            try:
                _, pl, err = f.result()
            except Exception as e:
                pl, err = None, f"planner crashed: {e}"
            if ros_round and pl is not None:
                checks, _ = grasp_inspect.plan_checks(pl, deliver=True, max_orientation_error_deg=ORIENT_TOL_DEG)
                if pl["rock"]["style"].startswith("vertical"):
                    checks["vertical"] = kin.fk(pl["q_grasp"])[2, 2] <= -np.cos(np.radians(TOP_TILT_DEG))
                if not all(checks.values()):
                    pl, err = None, f"ROS plan rejected: {checks}"
            plans[k] = (pl, err)

    # ---------------------------------------------------------------- hardware
    if ros_round:
        held_ = ros.busy_devices([cams.PATHS["top"]] + ([] if DRY else [cams.PATHS[f"{x}_wrist"] for x in names]
                                                         + [two_arm.PORTS[x][0] for x in names]))
        if held_:
            planner.shutdown(wait=False, cancel_futures=True)
            raise SystemExit(f"ROS worker: devices already open in another process {held_} -> not starting")
    cam = cams.Cams.start(("top",) if DRY else ("top",) + tuple(f"{x}_wrist" for x in names) if ros_round
                          else ("top", "right_wrist", "left_wrist"))
    missing_ = [f"{x}_wrist" for x in names if not DRY and f"{x}_wrist" not in cam.cams]
    if missing_:            # test matrix 28 Nov: 2A/2B ran with the right wrist camera unplugged, silently ("centring skipped")
        cam.stop()
        planner.shutdown(wait=False, cancel_futures=True)
        raise SystemExit(f"wrist camera(s) missing: {missing_} -> replug the USB, run so101_daily_check.sh, then start again")
    if ros_round:
        try:
            cam.fresh("top", settle_frames=0)
            if not DRY:
                for x in names:
                    cam.fresh(f"{x}_wrist", settle_frames=0)
            import sam3_detect
            if not sam3_detect.available():
                raise RuntimeError("SAM unavailable")
            sam3_detect.warm_up(cam.fresh("top"), perceive.G1_PROMPT)
        except BaseException:
            cam.stop()
            planner.shutdown(wait=False, cancel_futures=True)
            raise
    arms = {}
    if not DRY:
        for a in names:
            f = two_arm.connect(a)           # refuses a port <-> calibration mismatch
            execute.boost_gripper(f); print(f"{a} servos (accel, torque cap):", execute.smooth_servos(f), flush=True)
            arms[a] = {"mv": Mover(f, None, name=a)}
    else:
        class _Sim:
            def __init__(self, q): self.q = np.array(q, float); self.q_cmd = self.q
        for a in names:
            arms[a] = {"mv": _Sim(skill["rest_q_deg"])}
    for a in names:
        arms[a].update(rest=arms[a]["mv"].q.copy(), job=None, status="idle (rest)", claim=None, at_rest=True, bad_bins=set())

    # ---------------------------------------------------------------- perception (background)
    def tip_px(a):
        mv = arms[a]["mv"]
        t = kin.fk_xyz(getattr(mv, "q_cmd", mv.q))
        return to_px(a, t[0], t[1])

    def near_busy_tip(u, v, r=CARRY_IGNORE_PX):
        return any(arms[a]["job"] is not None and np.hypot(*(tip_px(a) - [u, v])) < r for a in names)

    if not ros_round:
        import sam3_detect
        t0 = time.time(); sam3_detect.warm_up(cam.fresh("top"), perceive.G1_PROMPT)
        print(f"SAM 3 ready ({time.time() - t0:.0f} s); VLM {'up' if perceive.vlm_up() else 'DOWN (shapes from outline geometry!)'}", flush=True)
    sim_gone = []          # --dry: "binned" objects are still on the real table -> ignore them from then on
    from concurrent.futures import ThreadPoolExecutor as _TPE
    checker = _TPE(2)                                  # fast-VLM checks of the objects being picked
    world = perceive.G1World(lambda: cam.fresh_full("top", settle_frames=0), vote=rnd > 1,
                             occluded=lambda u, v: near_busy_tip(u, v, 110),
                             ignore=lambda u, v: near_busy_tip(u, v) or any(np.hypot(u - g[0], v - g[1]) < 15 for g in sim_gone))
    if ros_round and os.environ.get("CHAND_ROS_SHAPE_VLM") != "1":
        world.vlm_ok = False                    # Round 1 routing uses colour; keep optional shape inference off the hot path.
    world.look()                                # first look now (shapes start in the background)

    # ---------------------------------------------------------------- UI
    root = None if ros_round else tk.Tk()
    if root is not None: root.title(f"chand GAME 1 round {rnd}")
    if root is not None:
        lab = tk.Label(root, font=("Sans", 14), width=110, height=12, justify="left"); lab.pack()
    st = {"pause": "--autostart" not in ARGS, "quit": False}       # --autostart only for --dry tests
    max_s = float(ARGS[ARGS.index("--max-s") + 1]) if "--max-s" in ARGS else 1e9
    max_jobs = int(ARGS[ARGS.index("--max-jobs") + 1]) if ros_round and "--max-jobs" in ARGS else 0
    MAX_PER_ARM = int(__import__("os").environ.get("CHAND_MAX_JOBS_PER_ARM") or 0)   # 11:15 test: 1 pick per arm
    n_jobs = lambda a_: sum(1 for r_ in info["log"] if r_.get("arm") == a_)
    def key(e):
        if e.char == " ": st["pause"] = not st["pause"]
        if e.char and e.char.lower() == "q": st["quit"] = True; st["pause"] = False
    if root is not None:
        root.bind("<Key>", key)
        root.protocol("WM_DELETE_WINDOW", lambda: st.update(quit=True, pause=False))
    if ros_round:
        import signal
        def stop_round(*_):
            st.update(quit=True, pause=False)
            if any(arm["job"] is not None for arm in arms.values()):
                st["preserve_pose"] = True

        signal.signal(signal.SIGINT, stop_round)
        signal.signal(signal.SIGTERM, stop_round)
    for a in names:
        if not DRY: arms[a]["mv"].hold = lambda: st["pause"]
    if ros_round and os.environ.get("CHAND_ROS_STDIN") == "1":
        ros.start_control(st, lambda: stop_round())
    if ros_round:
        def plan_rows(a):
            """What the arm would do now per object: first CLEAR top grasp in executor order (vertical_1 = grasp 0,
            vertical_2 = grasp 1, same jaw filter + same clearance test as g_rock)."""
            objs_, _ = world.snapshot()
            busy = {arms[x]["claim"]["tid"] for x in names if arms[x].get("claim")}
            rows, n_top = [], 0
            for o_ in objs_:
                gs_ = ros.top_grasps(o_, cal[a], JAW_MAX_MM)
                pick, why = None, "no top grasp fits the jaws"
                for k_, st_ in ((0, "vertical_1"), (1, "vertical_2")):
                    if len(gs_) > k_:
                        ok_, hit_ = approach_clear(a, o_, st_, ros.close_dir_mm(gs_[k_], cal[a]))
                        if ok_:
                            pick, why = gs_[k_], st_
                            break
                        why = f"blocked by {hit_}"
                n_top += pick is not None
                rows.append({"tid": o_["tid"], "u": o_["u"], "v": o_["v"], "grasp": pick, "note": why,
                             "colour": o_.get("colour"), "active": o_["tid"] in busy})
            return rows, n_top

        def plan_publisher():
            last_t = None
            path = os.environ.get("CHAND_ROS_PLAN_JPG", "/dev/shm/thumbi_grasp_plan.jpg")
            while not st["quit"]:
                ft = getattr(world, "frame_t", None)
                if ft is not None and ft != last_t and world.frame is not None:
                    last_t = ft
                    try:
                        t_ = time.time()
                        rows, n_top = plan_rows(names[0])
                        _, bins_ = world.snapshot()
                        banner = (f"{'DRY ' if DRY else ''}{'WAITING FOR GO' if st['pause'] else 'RUNNING'}  "
                                  f"{len(rows)} objects, {n_top} clear top grasps  |  {arms[names[0]]['status'][:60]}")
                        ros.write_jpeg(path, ros.draw_plan(world.frame, rows, bins_, banner))
                        ros.event("plan_image", path=path, frame_time=ft, render_s=round(time.time() - t_, 3),
                                  objects=len(rows), top_grasps=n_top,
                                  rows=[{k_: r[k_] for k_ in ("tid", "colour", "note")} for r in rows])
                    except Exception as e_:
                        print("  plan image failed:", e_, flush=True)
                time.sleep(0.2)

        def frame_writer():
            """Latest wrist + top frames for the separate runtime checker (2 Hz, non-blocking, never the arm bus)."""
            while not st["quit"]:
                for cam_name in [f"{x}_wrist" for x in names] + ["top"]:     # test matrix: both wrists when 2 arms
                    try:
                        img_ = cam.latest(cam_name)
                        if img_ is not None:
                            ros.write_jpeg(f"/dev/shm/thumbi_{cam_name}.jpg", cv2.resize(img_, (320, 240)), 80)
                    except Exception:
                        pass
                time.sleep(0.5)

        threading.Thread(target=plan_publisher, daemon=True, name="ros-plan").start()
        if not DRY:
            threading.Thread(target=frame_writer, daemon=True, name="ros-frames").start()
    if check_events and not ros_round and not DRY:
        def frame_writer_py():
            """Test matrix: latest wrist frames for the advisory checker (2 Hz; never touches the arm bus)."""
            while not st["quit"]:
                for x in names:
                    try:
                        img_ = cam.latest(f"{x}_wrist")
                        if img_ is not None:
                            ros.write_jpeg(f"/dev/shm/thumbi_{x}_wrist.jpg", cv2.resize(img_, (320, 240)), 80)
                    except Exception:
                        pass
                time.sleep(0.5)
        threading.Thread(target=frame_writer_py, daemon=True, name="check-frames").start()
    info = {"t0": None, "points": 0, "binned": [], "failed": {}, "log": [], "done_t": None, "style_pick": {}, "styles": {},
            "handoff": {}, "assist": None, "assist_req": None, "assist_since": {}, "cross": {}}
    ASSIST_WAIT_S = 30.0          # a handover that can't start within this long stops blocking the other arm
    # ASSIST RULE (user 2026-11-22): an object whose bin is on the other arm's side is handed over; while the giver
    # crosses the border to put it down, the OTHER arm must be resting at home (only one arm across at a time).
    # assist_req = giver waiting for the receiver to get home; assist = giver busy with the handover (incl. its way home)
    ZONE = threading.Lock()
    lock = threading.Lock()

    ui_last = {"t": 0.0, "text": None}

    def ui(extra=""):
        # 2026-11-23 (user: "the board was flickering"): the main loop called this hundreds of times a second and
        # re-set the label every time -> redraw at most UI_HZ and only when the text changed; keys are polled always
        now = time.time()
        if ros_round:
            if now - ui_last["t"] >= 0.5:
                ui_last["t"] = now
                objects, bins = world.snapshot()
                ros.event("scene", frame_time=getattr(world, "frame_t", None), perception=world.stats.copy(), dry=DRY,
                          objects=[{k: obj.get(k) for k in ("tid", "id", "colour", "shape", "u", "v", "seen")} for obj in objects],
                          bins={c: {k: b.get(k) for k in ("u", "v", "box")} for c, b in bins.items()},
                          status=arms["right"]["status"] if len(names) == 1
                          else " | ".join(f"{x}: {arms[x]['status']}" for x in names))
            return
        if now - ui_last["t"] < 1.0 / UI_HZ and not extra:
            try: root.update()
            except tk.TclError: st["quit"] = True
            return
        ui_last["t"] = now
        el = 0 if info["t0"] is None else time.time() - info["t0"]
        objs, bins = world.snapshot()
        lines = [f"GAME 1 ROUND {rnd}  {'PAUSED (SPACE)' if st['pause'] else 'RUNNING'}   t {el:5.1f} s / 300   "
                 f"binned {len(info['binned'])}   points (if all correct) {info['points']}",
                 f"seen: {len(objs)} objects, shapes verified {sum(o['verified'] for o in objs)}, bins {sorted(bins)}, "
                 f"look {world.stats['look_s']} s, VLM calls {world.stats['vlm_calls']}"]
        for a in names:
            lines.append(f"{a.upper():5s}: {arms[a]['status']}")
        lines += [extra, "SPACE pause/resume    Q stop (arms go to rest)"]
        text = "\n".join(lines)
        try:
            if text != ui_last["text"]:
                lab.configure(text=text); ui_last["text"] = text
            root.update()
        except tk.TclError:
            st["quit"] = True

    # ---------------------------------------------------------------- choosing work
    MAX_TRIES, HARD_EXTRA = 3, 2     # user 2026-11-23: 3 failed tries -> the object goes to the BACK of the queue (HARD:
                                     # skipped while anything else is left; at the end HARD_EXTRA more tries)
                                     # (was 5: 2026-11-22 grasp #1 x2, #2 x2, push, #1 again)
    if ros_round: MAX_TRIES, HARD_EXTRA = 2, 1
    if PICK_RULES: MAX_TRIES, HARD_EXTRA = 3, 0          # user 07:25: 3 tries (normal, side, again) then a new object
    if LEVEL == "okay": MAX_TRIES, HARD_EXTRA = 2, 0      # test matrix
    if LEVEL == "dumb": MAX_TRIES, HARD_EXTRA = 1, 0
    NUDGE_AFTER = 3                  # on the 3rd miss the arm pushes the object to an easier spot for its later tries

    def eligible(o, allow_hard=False):
        if rnd > 1 and not (o["shape"] in SHAPE_BIN and (o["verified"] or (SHAPE_WAIT_S > 0 and
                                                                           time.time() - o.get("born", time.time()) >= SHAPE_WAIT_S))):
            return False
        n = info["failed"].get(o["tid"], 0)
        if ros_round and o["tid"] in info.get("unsafe_tracks", set()):
            return False
        if n >= MAX_TRIES and not allow_hard:
            return False
        return n < MAX_TRIES + HARD_EXTRA and _dest(o, rnd) is not None

    def needs_zone(a, pts):
        return len(names) == 2 and any(side(a, u, v) < (0.0 if BIN_LINE else MID_MARGIN_PX) for u, v in pts)

    def home(a):
        """Safe way home (execute.go_home_safe); while this arm's hand is near the border it holds the shared zone so
        the other arm waits instead of meeting it there."""
        if DRY:
            return
        mv = arms[a]["mv"]
        mv.cap = None                                # travel home at full speed (only grasp / carry / drop are capped)
        near = needs_zone(a, [tuple(tip_px(a))]) and not INDEPENDENT
        if near:
            while not ZONE.acquire(timeout=0.2):
                if st["quit"]:
                    return                           # review 28 Nov: never move, then release a lock the other arm holds
        try:
            def hstep(n):                            # speed test: travel clip only for the high retraction / fold
                arms[a].update(status=n)
                hi_ = n.startswith(("park:", "home: fold", "home: high"))
                mv.set_clip((execute.HOME_CLIP_DEG if execute.FAST_TRAVEL else execute.TRAVEL_CLIP_DEG) if hi_ else execute.BASE_CLIP_DEG)
                mv.arrive = False                    # 11:50: rest is a known pose; the next move starts from there anyway
            execute.go_home_safe(mv, arms[a]["rest"], cal[a], step=hstep, park=True)
        finally:
            mv.set_clip(execute.BASE_CLIP_DEG); mv.arrive = False
            if near:
                try: ZONE.release()
                except RuntimeError: pass

    HANDOFF_IN_PX = 45            # handoff spot: this far INTO the receiving arm's side of the midline

    def handoff_spot(a, b_arm, objs, bins):
        """Free white-table pixel just across the midline on b_arm's side that BOTH arms reach (user 2026-11-22: the
        right arm carried a blue object toward the left's blue bin -> give it to the left arm instead)."""
        if len(names) != 2 or LEVEL != "smart":      # test matrix: no handoffs below smart (other arm reaches over)
            return None
        perp =np.array([-nrm[1], nrm[0]]); perp = perp if perp[1] > 0 else -perp     # along the midline, away from the bases
        into = nrm if b_arm == "left" else -nrm                                       # nrm points right -> left base
        best = None
        r_max_ = min(execute.REACH_MM[1] - 15, 360)      # 13:55: a crowded R2 table had NO spot (right arm idle with 12 objects)
        # 19:55 (dry R2: right skipped 6 'no handover spot' with 11 own objects): normal clearance first, then a tighter pass
        for clr_obj, clr_bin in ((42, 40), (32, 28)):
            for t, d_in in [(t, d) for d in (HANDOFF_IN_PX, 70, 95, 125, 160) for t in range(40, 420, 15)]:
                p = mid + perp * t + into * d_in
                if not (20 <= p[0] <= 620 and perceive.G1_ARM_ZONE_V + 20 <= p[1] <= 460):
                    continue
                ra = np.hypot(*to_mm(a, *p, 30.0)); rb = np.hypot(*to_mm(b_arm, *p, 30.0))
                if not (execute.REACH_MM[0] + 10 <= ra <= r_max_ and execute.REACH_MM[0] + 10 <= rb <= r_max_):
                    continue
                if any(np.hypot(o_["u"] - p[0], o_["v"] - p[1]) < clr_obj for o_ in objs):
                    continue                                                            # keep clear of other objects
                if any(cv2.pointPolygonTest(bn["contour"].astype(np.float32), (float(p[0]), float(p[1])), True) > -clr_bin for bn in bins.values()):
                    continue                                                            # not in / next to a bin
                c = ra + rb + 2.0 * (d_in - HANDOFF_IN_PX)          # closest to the border preferred
                if best is None or c < best[0]:
                    best = (c, (float(p[0]), float(p[1])))
            if best is not None:
                break
        return None if best is None else best[1]

    if len(names) == 2:
        try:
            o_, b_ = world.snapshot()
            set_bin_line(b_)
            if PROX_WATCH:
                def prox_watch():
                    """user 07:35 (replaces the line watcher): log when the two grippers come close (top-image px)."""
                    last_ = 0.0
                    while not st["quit"]:
                        try:
                            tp_ = {x_: to_px(x_, *kin.fk_xyz(arms[x_]["mv"].q)[:2]) for x_ in names}
                            d_ = float(np.hypot(*(np.asarray(tp_["right"]) - np.asarray(tp_["left"]))))
                            if d_ < PROX_PX and time.time() - last_ > 2.0:
                                last_ = time.time()
                                print(f"  ARMS CLOSE: grippers {d_:.0f} px apart (< {PROX_PX:.0f})", flush=True)
                                if check_events:
                                    ros.event("arms_close", px=round(d_), right=[round(float(v)) for v in tp_["right"]],
                                              left=[round(float(v)) for v in tp_["left"]])
                        except Exception:
                            pass
                        time.sleep(0.3)
                threading.Thread(target=prox_watch, daemon=True).start()
            if CROSS_TICKET and not BIN_LINE:
                def ticket_watch():
                    """18:35 user: fingertips (FK -> top px) past the split line WITHOUT an open ticket -> logged + ROS event."""
                    last_ = {x_: 0.0 for x_ in names}
                    while not st["quit"]:
                        for x_ in names:
                            try:
                                tip_ = kin.fk_xyz(arms[x_]["mv"].q); uu, vv = to_px(x_, tip_[0], tip_[1]); s_ = side(x_, uu, vv)
                            except Exception:
                                continue
                            if s_ < -LINE_TOL_PX and not info.get("tickets", {}).get(x_) and time.time() - last_[x_] > 2.0:
                                last_[x_] = time.time()
                                print(f"  [{x_}] CROSSED WITHOUT TICKET: fingertips {-s_:.0f} px into the other arm's half "
                                      f"(status: {arms[x_].get('status')})", flush=True)
                                if check_events:
                                    ros.event("cross_no_ticket", arm=x_, past_px=round(-s_), tip_px=[round(float(uu)), round(float(vv))])
                        time.sleep(0.3)
                threading.Thread(target=ticket_watch, daemon=True).start()
            if BIN_LINE:
                def line_watch():
                    """user 06:30: no shared-zone waiting; instead watch both fingertips (FK -> top px) against the bin
                    split line; a crossing is logged + sent to the checker node (Gemma confirms on the top frame)."""
                    last_ = {x_: 0.0 for x_ in names}
                    while not st["quit"]:
                        for x_ in names:
                            try:
                                tip_ = kin.fk_xyz(arms[x_]["mv"].q); uu, vv = to_px(x_, tip_[0], tip_[1]); s_ = side(x_, uu, vv)
                            except Exception:
                                continue
                            if s_ < -LINE_TOL_PX and time.time() - last_[x_] > 2.0:
                                last_[x_] = time.time()
                                print(f"  [{x_}] LINE CROSSED: fingertips {-s_:.0f} px past the bin split line", flush=True)
                                if check_events:
                                    ros.event("line_cross", arm=x_, past_px=round(-s_), tip_px=[round(float(uu)), round(float(vv))],
                                              line_mid=[round(float(mid[0])), round(float(mid[1]))],
                                              line_dir=[round(float(-nrm[1]), 3), round(float(nrm[0]), 3)])
                        time.sleep(0.3)
                threading.Thread(target=line_watch, daemon=True).start()
            hs = {f"{a_}->{b2}": handoff_spot(a_, b2, o_, b_) for a_ in names for b2 in names if b2 != a_}
            print("handoff spots (px):", {k: (None if v is None else [round(v[0]), round(v[1])]) for k, v in hs.items()},
                  {k: (None if v is None else [round(float(np.hypot(*to_mm(a_, *v, 30.0)))) for a_ in names]) for k, v in hs.items()}, "mm from (right, left) base", flush=True)
        except Exception as e_:
            print("handoff spot check failed:", e_, flush=True)

    def lone_free(o, objs, bins):
        """User 10:45: a LONE object (no other object centre within 80 px) that is not next to a bin."""
        if any(o2["tid"] != o["tid"] and np.hypot(o2["u"] - o["u"], o2["v"] - o["v"]) < 80 for o2 in objs):
            return False
        return not near_bin_px(o, bins)

    def near_bin_px(o, bins):
        return any(bn.get("contour") is not None and cv2.pointPolygonTest(np.asarray(bn["contour"], np.float32),
                   (float(o["u"]), float(o["v"])), True) > -NEAR_BIN_PX for bn in bins.values())

    def lock_bins(bins):
        """User 11:52 (Rounds 1+2: bins never move): once all 4 bins are seen, use those positions for the round (no
        jitter, no 'bin not seen' waits) and carry fast. A bin is re-locked only if seen >30 px away 3 looks running."""
        if not (BIN_LOCK and rnd in (1, 2)):
            return bins
        L = info.setdefault("bin_lock", {}); n_ = info.setdefault("bin_moved", {})
        if not L:
            if len(bins) >= 4:
                L.update({c_: dict(b_) for c_, b_ in bins.items()})
                print("  BINS LOCKED: " + ", ".join(f"{c_} ({b_['u']},{b_['v']})" for c_, b_ in sorted(L.items())), flush=True)
                if execute.FAST_TRAVEL:
                    execute.CARRY_DEG_S = max(execute.CARRY_DEG_S, FAST_CARRY_DEG_S)
                    print(f"  carry to the locked bins: {execute.CARRY_DEG_S:.0f}", flush=True)
            return bins
        for c_, b_ in bins.items():
            if c_ not in L:
                L[c_] = dict(b_); continue
            if np.hypot(b_["u"] - L[c_]["u"], b_["v"] - L[c_]["v"]) > BIN_LOCK_MOVED_PX:
                n_[c_] = n_.get(c_, 0) + 1
                if n_[c_] >= BIN_LOCK_LOOKS:
                    print(f"  BIN {c_} really moved ({L[c_]['u']},{L[c_]['v']}) -> ({b_['u']},{b_['v']}): re-locked", flush=True)
                    L[c_] = dict(b_); n_[c_] = 0
            else:
                n_[c_] = 0
        return {**bins, **L}

    def choose(a, objs, bins, only=None):
        """Best object for arm a: most points first, then shortest (arm->object + object->bin), own side preferred."""
        if BIN_FALLBACK:                                 # remember every bin; a bin missing from this view = last seen
            BIN_MEM.update({c_: dict(b_) for c_, b_ in bins.items()})
            bins = {**BIN_MEM, **bins}
        if info["assist_req"] == a:
            info["assist_req"] = None                    # re-requested below only if this arm still wants a handover
        other = [arms[b]["claim"] for b in names if b != a and arms[b]["claim"] is not None]
        for k_ in [k_ for k_, t_ in crowded_t.items() if time.time() - t_ > 3.0]:   # 'crowded' expires: re-check it
            plans.pop(k_, None); crowded_t.pop(k_, None)   # (live 24 Nov: green L stayed skipped after its neighbour was binned)
        cands = []; want_assist = []; skip_ = {}; locked_ = []
        allow_hard = not any(eligible(o) for o in objs)     # hard objects only once nothing else is left
        for o in objs:
            if not eligible(o, allow_hard) or any(o["tid"] == c["tid"] for c in other):
                continue
            if only is not None and not only(o):
                continue
            if PICK_RULES and (o.get("colour") not in ("yellow", "green", "red", "blue")
                               or not (12 <= o["u"] <= 628 and 12 <= o["v"] <= 468)):
                continue                                 # user 07:25: only the 4 game colours, never edge blobs
            if any(k[0] == a and k[1] == o["tid"] and v[0] is None for k, v in plans.items() if
                   k[2:4] == (round(o["u"] / 4), round(o["v"] / 4))):
                continue                                 # this arm can't do it from here (planner said so)
            if ros_round and (time.time() - o.get("seen", 0) > 1.5 if not INDEPENDENT else
                              o.get("seen", 0) < getattr(world, "frame_t", 0) - 0.1 or time.time() - getattr(world, "frame_t", 0) > 5.0):
                continue                                 # INDEPENDENT: 'not in the LATEST look' (a look takes ~2.6 s)
            if _dest(o, rnd) in arms[a]["bad_bins"]:
                continue                                 # this arm found that bin out of its reach this round
            b = bins.get(_dest(o, rnd))
            if b is None:
                continue
            # BORDER RULES (user 2026-11-22): each object has ONE owner. Own side + own bin: normal. Own side, bin across:
            # HAND OVER (or, right next to the border, the other arm reaches over for it). Across the border, own bin:
            # only when it is near the border or the other arm can't reach it (cross pick). Any job that crosses the
            # border (handover / cross pick) waits until the other arm rests at home (assist rule).
            handoff = cross = False
            if len(names) == 2:
                b_arm = next(n_ for n_ in names if n_ != a)
                reach_b = execute.REACH_MM[0] <= np.hypot(*to_mm(b_arm, o["u"], o["v"], OBJ_TOP_MM.get(o["size"], 30.0))) <= execute.REACH_MM[1]
                s_o = side(a, o["u"], o["v"]); own_bin = side(a, b["u"], b["v"]) >= 0
                # SHADED BAND (user 2026-11-22): |distance to the line| < MID_MARGIN_PX is shared. Objects in the band go
                # straight to the arm whose bin they need (no handover); the ZONE lock makes an arm wait only while the
                # OTHER arm is in the band. Handovers only for objects deep in the other arm's area.
                if own_bin and s_o < 0:
                    if -s_o >= MID_MARGIN_PX:
                        if reach_b and handoff_spot(b_arm, a, objs, bins) is not None:
                            continue                           # deep on the other side: its owner hands it over
                        cross = True                           # the other arm can't reach it -> reach across (assist)
                elif not own_bin:
                    if s_o < 0 or arms[b_arm]["claim"] is not None and arms[b_arm]["claim"]["tid"] == o["tid"]:
                        continue
                    if s_o < MID_MARGIN_PX and reach_b:
                        continue                               # in the shaded band: the other arm picks it directly
                    hp = handoff_spot(a, b_arm, objs, bins)
                    if hp is None:
                        skip_["no handover spot"] = skip_.get("no handover spot", 0) + 1
                        continue                               # no free spot: the other arm reaches over for it
                    bp, handoff = hp, True
                if INDEPENDENT and cross:
                    continue                                   # never reach across: the band / handover rules cover it
                if not INDEPENDENT and (handoff or cross) and not (arms[b_arm]["job"] is None and arms[b_arm]["at_rest"]):
                    # live 14 (user): both arms must work in parallel -> a handover is only asked for once this arm
                    # has nothing on its own side left (decided after the loop)
                    t_req = info["assist_since"].setdefault(o["tid"], time.time())
                    if arms[a]["job"] is None and time.time() - t_req < ASSIST_WAIT_S + 240:
                        want_assist.append((o, handoff))
                    continue
            info["cross"][(a, o["tid"])] = cross
            if not handoff:
                bp = (ros.bin_centre(b) if ros_round and not BIN_FALLBACK      # 07:15: far bin -> nearest reachable point
                      else _bin_point(b, base_px[a], lambda u, v: np.hypot(*to_mm(a, u, v, BIN_PX_Z_MM))))   # inside it
            if any(np.hypot(o["u"] - c["u"], o["v"] - c["v"]) < CLAIM_PX or np.hypot(bp[0] - c["bu"], bp[1] - c["bv"]) < CLAIM_PX
                   for c in other):          # never both arms at the same spot or over the same bin
                continue
            if INDEPENDENT and len(names) == 2:
                # 12:00 (right waited 25 s for the middle band): no band lock; instead this job's object + drop point must
                # stay NEAR_PX from the other arm's object, drop point AND its hand right now (single dispatcher thread)
                b_ = next(n_ for n_ in names if n_ != a)
                theirs = [tuple(tip_px(b_))] if not arms[b_]["at_rest"] else []
                theirs += [(c["u"], c["v"]) for c in other]            # bins sit on each arm's own side: not compared
                if any(np.hypot(o["u"] - q_[0], o["v"] - q_[1]) < NEAR_PX for q_ in theirs):
                    skip_["near the other arm"] = skip_.get("near the other arm", 0) + 1
                    continue
            x, y = to_mm(a, o["u"], o["v"], OBJ_TOP_MM.get(o["size"], 30.0)); bx, by = to_mm(a, *bp, BIN_PX_Z_MM)
            r = np.hypot(x, y)
            info["handoff"][(a, o["tid"])] = (bp if handoff else None)
            if not execute.REACH_MM[0] <= r <= execute.REACH_MM[1] or (np.hypot(bx, by) > execute.REACH_MM[1] + 60 and not execute.NEAR_DROP):
                continue
            cost = r + np.hypot(bx - x, by - y) + (150 if side(a, o["u"], o["v"]) < 0 else 0)
            score = (o["points"] if rnd > 1 else (2 if o["size"] == "large" else 1)) * 1000 - cost
            if FRONT_FIRST:                            # user 06:45 (crowded table): FRONT first = nearest to this arm's
                score = (200 if o["size"] == "large" else 0) - 3.0 * r - 0.5 * np.hypot(bx - x, by - y)   # base, so the
                # objects behind are not knocked over / do not block the jaws; easy/hard shape tiers below still dominate
            if SHAPE_STYLE:                            # user 06:40: EASY first (cubes, standing cylinders), HARD last
                sh_ = str(o.get("shape") or "")         # (prisms, lying cylinders)
                if PICK_RULES:                         # user 07:40: TOP-graspable first (cubes, then prisms), anything
                    if "cylinder" in sh_:              # that needs a SIDE grasp (cylinders) LAST; nearest first in a tier
                        score -= 20000
                    elif sh_ == PRISM:
                        score -= 5000
                elif sh_ == PRISM or ("cylinder" in sh_ and _lying(o)):
                    score -= 20000
                elif not PICK_RULES and (sh_ == "cube" or (("cylinder" in sh_ or "dodecahedron" in sh_) and not _lying(o))):
                    score += 3000                      # (standing cylinders are often named 'dodecahedron': round top)
                                                       # PICK_RULES (07:25): NEAREST first among the non-hard shapes
            lock_ = bool((handoff or cross) and ASSIST_AFTER and info.get("own_binned", {}).get(a, 0) < ASSIST_AFTER)
            if lock_:                                  # 15:30 user STRICT: no handover/assist before 2 own drops binned ...
                skip_["assist locked (< %d own binned)" % ASSIST_AFTER] = skip_.get("assist locked (< %d own binned)" % ASSIST_AFTER, 0) + 1
            if handoff or cross:
                score -= 10000                         # own-side work first; handovers when nothing else is left
            (locked_ if lock_ else cands).append((score, o, bp))
        if not cands and locked_ and ASSIST_IDLE_UNLOCK:  # 16:10 (R2: right arm idle ~half the round, 5 cubes for the red
            cands = locked_                              # bin locked): ... unless it has NOTHING of its own left to try
            if info.setdefault("assist_unlock_said", {}).get(a) != len(locked_):
                info["assist_unlock_said"][a] = len(locked_)
                print(f"  [{a}] nothing of its own left -> handovers allowed before {ASSIST_AFTER} own binned ({len(locked_)})", flush=True)
        if not cands:                                    # say WHY an arm stands idle (live 2026-11-23: the right arm
            live_ = {o_["tid"]: o_["id"] for o_ in objs}  # rested 4 min: objects/bin out of its reach, nothing printed)
            fails = sorted({(k[1], str(v[1])[:80]) for k, v in plans.items() if k[0] == a and v[0] is None and k[1] in live_})
            if fails and info.setdefault("idle_why", {}).get(a) != fails:
                info["idle_why"][a] = fails
                print(f"  [{a}] IDLE - cannot plan: " + "; ".join(f"{live_[t]}: {e}" for t, e in fails), flush=True)
                viz.text(f"{a} idle: " + "; ".join(f"{live_[t]}: {e}" for t, e in fails)[:200])
            # 11:05 run: the left arm stood idle 70 s with nothing printed -> say which filter kept it out (every 10 s)
            if arms[a]["job"] is None and time.time() - info.setdefault("idle_tally_t", {}).get(a, 0) > 10:
                info["idle_tally_t"][a] = time.time()
                own_ = [o_ for o_ in objs if side(a, o_["u"], o_["v"]) >= 0]
                why_ = {"own side": len(own_), "not eligible (tries/no bin)": sum(not eligible(o_, allow_hard) for o_ in own_),
                        "stale view": sum(ros_round and (time.time() - o_.get("seen", 0) > 1.5 if not INDEPENDENT else o_.get("seen", 0) < getattr(world, "frame_t", 0) - 0.1) for o_ in own_),
                        "bad bins": sorted(arms[a]["bad_bins"]), "plans pending": sum(1 for k_ in plan_futs if k_[0] == a),
                        "planned ok": sum(1 for k_, v_ in plans.items() if k_[0] == a and v_[0] is not None),
                        "claimed by other": len(other), "skipped": dict(skip_)}
                print(f"  [{a}] IDLE (no candidate): {why_}", flush=True)
        if ONION and len(names) == 2 and cands:
            # 13:35 user: centre-line objects only when this arm has nothing else; never while the other arm holds the
            # centre token (it does its own other work meanwhile instead of waiting)
            owner_ = info.get("centre_owner")
            near_c = lambda o_: abs(side(a, o_["u"], o_["v"])) < CENTRE_PX
            if owner_ not in (None, a):
                oc_ = arms[owner_].get("claim")
                def tok_block(c_):                       # 20:30: only centre candidates near the owner's object / drop spot
                    if not near_c(c_[1]):
                        return False
                    if oc_ is None:
                        return True
                    pts_ = [(c_[1]["u"], c_[1]["v"]), (float(c_[2][0]), float(c_[2][1]))]
                    own_ = [(oc_["u"], oc_["v"]), (oc_["bu"], oc_["bv"])]
                    return any(np.hypot(p_[0] - q_[0], p_[1] - q_[1]) < CENTRE_NEAR_OWNER_PX for p_ in pts_ for q_ in own_)
                skip_["centre token held by the other arm"] = sum(tok_block(c_) for c_ in cands)
                cands = [c_ for c_ in cands if not tok_block(c_)]
            elif any(not near_c(c_[1]) for c_ in cands):
                cands = [c_ for c_ in cands if not near_c(c_[1])]
            # 14:40 user (onion did not show at 14:08: the global outer ring was blocked/other side): peel THIS arm's own
            # pile - objects on its side of the centre line (+ the centre band)
            own_ = {o_["tid"]: (o_["u"], o_["v"]) for o_ in objs if side(a, o_["u"], o_["v"]) > -CENTRE_PX}
            layers_ = onion_layers(own_) if own_ else {}
        if FREE_FIRST:
            # 18:55: gaps (px) target -> nearest other object / bin, from the outlines, once per camera look
            ft_ = getattr(world, "frame_t", 0)
            gc_ = info.get("gap_cache")
            if gc_ is None or gc_[0] != ft_:
                gaps_ = {}
                _, bins_g = world.snapshot()
                cts_ = {o_["tid"]: np.asarray(o_["contour"], np.float32).reshape(-1, 1, 2) for o_ in objs if o_.get("contour") is not None}
                def cgap(c1, c2):                        # outline-to-outline gap via the corners of both (0 = touching/overlap)
                    d1 = max(cv2.pointPolygonTest(c2, (float(p_[0][0]), float(p_[0][1])), True) for p_ in c1)
                    d2 = max(cv2.pointPolygonTest(c1, (float(p_[0][0]), float(p_[0][1])), True) for p_ in c2)
                    return max(0.0, -max(d1, d2))
                cen_ = {o_["tid"]: (float(o_["u"]), float(o_["v"])) for o_ in objs}
                for t1, c1 in cts_.items():
                    u1, v1 = cen_[t1]
                    go_ = min([cgap(c1, c2) for t2, c2 in cts_.items()
                               if t2 != t1 and np.hypot(cen_[t2][0] - u1, cen_[t2][1] - v1) < 140] or [999.0])
                    gb_ = min([cgap(c1, np.asarray(b_["contour"], np.float32).reshape(-1, 1, 2)) for b_ in bins_g.values()
                               if b_.get("contour") is not None] or [999.0])
                    gaps_[t1] = (go_, gb_)
                info["gap_cache"] = gc_ = (ft_, gaps_)
            def crowd_bucket(obj):
                go_, gb_ = gc_[1].get(obj["tid"], (999.0, 999.0))
                if go_ < 3.0 or gb_ < 15.0:
                    return 2                             # touching a neighbour / against a bin
                if go_ < 10.0 or gb_ < 30.0:
                    return 1                             # tight
                return 0                                 # clear
        if ISOLATED_FIRST:
            # Prefer fewer nearby objects; retain the existing score as the tiebreaker.
            def candidate_order(candidate):
                score, obj, _ = candidate
                neighbours = sum(1 for other_obj in objs if other_obj["tid"] != obj["tid"]
                                 and np.hypot(other_obj["u"] - obj["u"], other_obj["v"] - obj["v"]) < 80)
                if DECLUSTER_ORDER == "staged":          # user 10:45: objects next to a bin LAST
                    return near_bin_px(obj, bins), neighbours, -score
                if ONION and len(names) == 2:            # 13:35 user: outer ring first, then the next ring (easy rules inside)
                    tries_ = info["failed"].get(obj["tid"], 0) if SKIP_OFF else 0   # 14:50: skipped objects to the back
                    if HIGH_SIDE_RETRY and tries_ == 1 and obj.get("shape") in (PRISM, "dodecahedron"):
                        tries_ = 0          # 17:35 user: prisms/dodecas (high points) stay in front -> 2nd try = SIDE (PICK_RULES)
                    twin_ = any(other_obj["tid"] != obj["tid"] and other_obj.get("colour") == obj.get("colour")
                                and np.hypot(other_obj["u"] - obj["u"], other_obj["v"] - obj["v"]) < 130 for other_obj in objs)
                    # 15:00 user: PRISMS first (5 points) within each ring, then the rest by points; easy rules after
                    pts_ = 5 if obj.get("shape") == PRISM else perceive.POINTS.get((obj.get("shape"), obj.get("size")), 0)
                    tier_ = POINT_TIER.get((obj.get("shape"), obj.get("size")), 1) if POINTS_FIRST else 0   # 17:05 points first
                    crowd_ = crowd_bucket(obj) if FREE_FIRST else 0                     # 18:55: free space before rings
                    return tries_, tier_, crowd_, layers_.get(obj["tid"], 99), -pts_, neighbours > 0, twin_, -score
                if EASY_FIRST:                           # 13:20 user: the EASIER one first = alone, no same-colour object
                    centre_ = abs(side(a, obj["u"], obj["v"])) < MID_MARGIN_PX   # near (13:17 the wrist centring locked
                    twin_ = any(other_obj["tid"] != obj["tid"] and other_obj.get("colour") == obj.get("colour")   # onto a
                                and np.hypot(other_obj["u"] - obj["u"], other_obj["v"] - obj["v"]) < 130 for other_obj in objs)
                    return neighbours > 0, twin_, neighbours, obj.get("shape") == PRISM, not centre_, -score   # green twin)
                if CENTRE_FIRST:                         # 13:10: easy (<= 1 neighbour) first, CENTRE objects before others
                    centre_ = abs(side(a, obj["u"], obj["v"])) < MID_MARGIN_PX
                    return neighbours > 1, not centre_, neighbours, -score
                return neighbours, -score
            cands.sort(key=candidate_order)
        else:
            cands.sort(key=lambda c: -c[0])
        for score, o, bp in cands[:8]:                  # plans ahead for the 8 best, in the background
            request_plan(a, o, bp)
        pend_ring_ = None                                # 14:40 user: outer ring first - an outer plan still being
        for score, o, bp in cands:                       # computed is waited for (< 3 s), never jumped over
            got = plans.get(plan_key(a, o, bp))
            ring_ = layers_.get(o["tid"], 99) if ONION and len(names) == 2 and cands else 0
            if got is None and pend_ring_ is None and time.time() - info.setdefault("pend_t", {}).setdefault((a, o["tid"]), time.time()) < 3.0:
                pend_ring_ = ring_
            if pend_ring_ is not None and ring_ > pend_ring_:
                break
            if got is not None and got[0] is not None:
                if score < -5000 and want_assist:
                    break                              # a normal-priority handover is waiting: ask for it below
                if ONION and len(names) == 2 and layers_:
                    lo_ = layers_.get(o["tid"], 99); outer_ = [t_ for t_, l_ in layers_.items() if l_ < lo_]
                    if outer_ and info.setdefault("onion_said", {}).get(a) != (o["tid"], lo_):
                        info["onion_said"][a] = (o["tid"], lo_)
                        live_ = {o_["tid"]: o_ for o_ in objs}; in_c = {c_[1]["tid"] for c_ in cands}
                        why_ = {}
                        for t_ in outer_[:6]:
                            f_ = next((str(v_[1])[:40] for k_, v_ in plans.items() if k_[0] == a and k_[1] == t_ and v_[0] is None), None)
                            why_[live_[t_]["id"] if t_ in live_ else t_] = (f_ or ("plan not ready" if t_ in in_c else
                                                                                   "not allowed (bin side / handover / blocked / tries)"))
                        print(f"  [{a}] ONION: {o['id']} is ring {lo_}; outer ones skipped: {why_}", flush=True)
                return score, o, bp, got[0]
        normal_left = any(s_ > -5000 for s_, _, _ in cands)
        if want_assist and not normal_left and arms[a]["job"] is None:
            o_, ho_ = want_assist[0]
            if info.get("assist_said") != o_["tid"]:
                info["assist_said"] = o_["tid"]
                b_ = next(n_ for n_ in names if n_ != a)
                print(f"  ASSIST: {a} has only {o_['id']} left ({'handover' if ho_ else 'reach across'}) -> {b_} finishes, then waits at home", flush=True)
            info["assist_req"] = a
        return None

    # ---------------------------------------------------------------- one job (arm thread)
    def job(a, o, bp, plan=None):
        mv = arms[a]["mv"]
        dest = _dest(o, rnd)
        giving = info["handoff"].get((a, o["tid"])) is not None or info["cross"].get((a, o["tid"]), False)
        if giving and not INDEPENDENT:
            info["assist"] = a; info["assist_req"] = None
        zone_pts = [(o["u"], o["v"]), bp]
        zone = needs_zone(a, zone_pts) and not INDEPENDENT     # INDEPENDENT: distance rule in choose() instead
        dz = execute.G1_DZ.get(o["size"], 0.0)
        rock = g_rock(a, o); x, y = rock["x_mm"], rock["y_mm"]
        bx, by = target_mm(a, o, bp, rock, dest)
        if BIN_FALLBACK and np.hypot(bx, by) > G1_DROP_REACH_MM:      # 6C 07:20: the right arm sagged 28 mm at a 430 mm
            k_ = G1_DROP_REACH_MM / np.hypot(bx, by)                    # drop -> never release beyond the reliable reach;
            print(f"  [{a}] {dest} bin point at {np.hypot(bx, by):.0f} mm -> releasing at {G1_DROP_REACH_MM:.0f} mm (near edge)", flush=True)
            bx, by = bx * k_, by * k_                                   # the near edge of a far bin (or just short of it)
        sk = skill_for(rock)
        if rock.get("demo") is not None:
            dz = 0.0
        t_job = time.time()
        rec = {"arm": a, "obj": o["id"], "tid": o["tid"], "colour": o["colour"], "shape": o.get("shape"), "size": o["size"],
               "points": o["points"], "bin": dest, "u": o["u"], "v": o["v"], "t_start": round(t_job - info["t0"], 1),
               "grasp_rank": rock.get("grasp_rank"), "grasp": rock.get("grasp"), "width_mm": round(rock.get("width_mm", 0), 1)}
        # FAST CHECKER (user 2026-11-22): the small VLM re-checks the shape of THIS object while the arm moves; a
        # disagreement pauses the arm and 4 fresh answers (4B + 8B) decide. Before the grasp -> abort + re-plan;
        # holding it -> carry to the right bin if it is on this arm's side, else put it back (handover rule takes it).
        chk = {"fut": None, "crop": None, "done": False}; res_flags = {"returned": False}; servo_shift = np.zeros(2)
        if rnd > 1 and getattr(world, "full", None) is not None and not rock.get("handoff"):
            try:
                chk["crop"] = perceive._crop_for_vlm(world.frame, o["box"])
                chk["fut"] = checker.submit(perceive.fast_shape, chk["crop"])
            except Exception as e_:
                print("  fast check skipped:", e_, flush=True)

        def shape_check(stage, wait_s):
            """None = fine / unknown; else the corrected shape (majority of 4 fresh answers)."""
            if chk["done"] or chk["fut"] is None:
                return None
            try:
                fs = chk["fut"].result(timeout=wait_s)
            except Exception:
                return None                                     # not back yet: try again at the next stage
            chk["done"] = True
            rec["fast_shape"] = fs
            if fs is None or fs == o.get("shape"):
                return None
            arms[a]["status"] = f"PAUSE: fast VLM says {fs}, big says {o.get('shape')} -> confirming"
            print(f"  [{a}] {o['id']}: fast checker says {fs} at {stage} -> arm holds, asking both models again", flush=True)
            new, votes = perceive.confirm_shape(chk["crop"])
            rec["confirm"] = {"stage": stage, "votes": votes, "result": new}
            print(f"  [{a}] confirm votes {votes} -> {new}", flush=True)
            if new is None or new == o.get("shape"):
                return None
            with world.lock:                                    # teach the tracker the corrected shape
                t_ = world.tracks.get(o["tid"])
                if t_ is not None:
                    t_.update(shape=new, shape_src="corrected", verified=True, pending=False)
            return new

        try:
            if plan is None:
                arms[a]["status"] = f"plan {o['id']} -> {dest} bin"
                rt = rt_for(a, o)
                shift = (0.0, 0.0) if rock.get("demo") is not None else execute.rt_to_world(rt, np.arctan2(y, x))
                plan = execute.plan_pick(rock, sk, cal[a], shift=shift, dz=dz, bin_xy=(bx, by))
            rec["plan_s"] = round(time.time() - t_job, 2)
            if plan.get("near_drop"):
                rec["near_drop"] = plan["near_drop"]
                print(f"  [{a}] {o['id']}: bin out of reach -> NEAR DROP {plan['near_drop']['short_mm']:.0f} mm short of the bin point", flush=True)
            # SAFETY (live 12): never descend with the fingertips onto a bin - project the planned grasp tip into the
            # top image (inverse flat calibration) and check it against every bin outline (grown NEAR_TIP_PX)
            tip_ = kin.fk_xyz(plan["q_grasp"]); u_, v_ = to_px(a, tip_[0], tip_[1])
            _, bins_ = world.snapshot()
            hit = [c_ for c_, bn in bins_.items()
                   if cv2.pointPolygonTest(bn["contour"].astype(np.float32), (float(u_), float(v_)), True) > -NEAR_TIP_PX]
            rec["tip_px"] = [round(float(u_)), round(float(v_))]          # planned fingertips in the top image
            if hit and (not DRY or ros_round):
                raise ValueError(f"planned fingertips land on the {hit[0]} bin (px {u_:.0f},{v_:.0f}) - not descending")
            if zone:
                arms[a]["status"] = "waiting for the shared middle area"
                while not ZONE.acquire(timeout=0.2):
                    if st["quit"]: raise KeyboardInterrupt
            try:
                evidence_dir = HERE / "logs" / "ros2" / f"{time.time_ns()}_{a}_{o['tid']}"
                if ros_round:
                    evidence_dir.mkdir(parents=True, exist_ok=False)
                    rec["evidence_dir"] = str(evidence_dir)
                    initial_bin_frame = cam.fresh("top", settle_frames=0)
                    cv2.imwrite(str(evidence_dir / "before.jpg"), initial_bin_frame)
                    bin_before = perceive.detect_bins(initial_bin_frame).get(dest)
                    if dest in info.get("bin_lock", {}) and rnd in (1, 2):
                        if bin_before is None or np.hypot(bin_before["u"] - info["bin_lock"][dest]["u"],
                                                          bin_before["v"] - info["bin_lock"][dest]["v"]) > BIN_LOCK_MOVED_PX:
                            bin_before = info["bin_lock"][dest]       # fixed bins: the locked position (arm may hide it)
                    if bin_before is None and NO_BLIND_DROP:
                        raise ValueError("destination bin not seen at the job start (no blind drops)")
                    if bin_before is None and BIN_FALLBACK and dest in BIN_MEM:
                        bin_before = BIN_MEM[dest]
                        print(f"  [{a}] {dest} bin not seen now -> using its last-seen position", flush=True)
                    if bin_before is None:
                        arms[a]["bad_bins"].add(dest)
                        raise ValueError("pre-approach view lacks the destination bin")
                    top_pose = kin.fk(plan["drop"])
                    width = float(rock.get("width_mm") or OBJ_W_MM[o["size"]])
                    jaw_xy = (top_pose[:3, 3] - top_pose[:3, 0] * width / 2)[:2]
                    rim_z = tz[a] + execute.G1_BIN_RIM_MM
                    release = grasp_inspect.to_px([*jaw_xy, rim_z], cal[a])
                    if cv2.pointPolygonTest(bin_before["contour"].astype(np.float32),
                                            tuple(map(float, release)), True) < 12:
                        if not BIN_FALLBACK:
                            arms[a]["bad_bins"].add(dest)
                            raise ValueError("planned jaw centre misses the inset of the destination bin")
                        # 6G 07:19: the 360 mm reach limit puts a far bin's drop at its near edge -> this check idled both
                        # arms AND blacklisted the bin; the user wants the drop as close as reachable, never a freeze
                        print(f"  [{a}] {dest} drop at the bin's near edge / just short (reach limit) -> going ahead", flush=True)
                    preview = initial_bin_frame.copy()
                    cv2.drawContours(preview, [np.asarray(bin_before["contour"], np.int32)], -1, (0, 255, 255), 2)
                    for polygon in footprint_mm(a, o, rock["style"], rock.get("close_dir_mm")):
                        pixels = np.array([mm_to_px(a, point) for point in polygon], np.int32)
                        cv2.polylines(preview, [pixels], True, (255, 0, 255), 2)
                    cv2.circle(preview, tuple(np.rint(release).astype(int)), 8, (0, 255, 0), 2)
                    cv2.putText(preview, f"{o['id']} / {rock['style']} -> {dest}", (8, 20),
                                cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 0, 255), 2)
                    cv2.imwrite(str(evidence_dir / "preview.jpg"), preview)
                    grasp_inspect.save_json(evidence_dir / "plan.json", plan)
                if DRY:
                    arms[a]["status"] = f"(dry) picking {o['id']} -> {dest} bin"
                    time.sleep(SIM_PICK_S)
                    new_ = shape_check("carry", 2.0)              # dry: report what the fast checker would do
                    if new_ is not None:
                        print(f"  (dry) [{a}] {o['id']}: shape corrected to {new_} -> would reroute / put back", flush=True)
                        raise _JobAbort(f"(dry) shape corrected to {new_}")
                    res = {"held": True, "at_drop": {"held": True}}
                else:
                    def step(name):
                        if st["quit"]: raise KeyboardInterrupt
                        # user 06:35: travel fast, grasping + dropping at most 60 deg/s (execute.SLOW_CAP_DEG_S)
                        mv.cap = (execute.SLOW_CAP_DEG_S if name in ("descend", "lift", "drop", "release", "open")
                                  or name.startswith("close") or name.startswith("down into")     # review: the bin descent
                                  else execute.CARRY_CAP_DEG_S if name == "carry" else None)
                        # 11:15 speed test: bigger LeRobot clip ONLY for the high travel / carry phases, 5 everywhere
                        # else; travel moves wait until the arm has really arrived (wrist photos never mid-motion)
                        travel_ = name in ("approach", "home")
                        mv.set_clip(execute.TRAVEL_CLIP_DEG if travel_ else execute.CARRY_CLIP_DEG if name == "carry"
                                    else execute.BASE_CLIP_DEG)
                        mv.arrive = execute.FAST_TRAVEL and travel_
                        if check_events and not ros_round:          # test matrix: advisory checker input only
                            ros.event("phase", arm=a, phase=name, object=o["id"], bin=dest, style=rock.get("style"))
                            if name == "carry" and not DRY:
                                h_ = mv.holding()
                                ros.event("hold", arm=a, stage="post_lift", object=o["id"], colour=o.get("colour"),
                                          held=bool(h_[0]), pos=h_[1], load=h_[2], current=h_[3])
                        if ros_round:
                            ros.event("phase", arm=a, phase=name, object=o["id"], bin=dest, style=rock.get("style"))
                            if name == "drop" and not rock.get("handoff") and not res_flags["returned"]:
                                if JUST_DROP:          # 15:25 user: over the bin -> just drop it and go (no photos, no checks
                                    try:               # that can stop the round); release pixel from FK only, for the
                                        tool_ = kin.fk(mv.read())    # background 'was it binned' check
                                        jaw_ = tool_[:3, 3] - tool_[:3, 0] * float(rock.get("width_mm") or OBJ_W_MM[o["size"]]) / 2
                                        rec["release_pixel"] = grasp_inspect.to_px([jaw_[0], jaw_[1], tz[a] + execute.G1_BIN_RIM_MM], cal[a]).tolist()
                                    except Exception as e_:
                                        print(f"  [{a}] release pixel failed ({e_}) -> dropping anyway", flush=True)
                                else:
                                    verify_release()   # user 09:22: a HANDOVER puts it on the table for the other arm (no bin)
                            if name == "carry":
                                hold = mv.holding()
                                rec["post_lift_hold"] = list(hold)
                                ros.event("hold", arm=a, stage="post_lift", object=o["id"], colour=o.get("colour"), held=bool(hold[0]),
                                          pos=hold[1], load=hold[2], current=hold[3])
                                if not hold[0] or not np.isfinite(hold[1:]).all() or hold[3] < 0:
                                    raise DeliveryFault("hold evidence unavailable before carry")
                        arms[a]["status"] = f"{o['id']} -> {dest} bin: {name}"
                        if ros_round and name.startswith("close"):
                            rec["descent_completed"] = True
                        if name == "lift" and execute.CONTACT_LOG and not DRY:   # 13:15 user: the moment of CONTACT (jaws closed,
                            try:                                                    # still at grasp height, before the lift)
                                gdir = HERE / "logs" / "grasp_frames"; gdir.mkdir(parents=True, exist_ok=True)
                                tag = f"{time.strftime('%H%M%S')}_{a}_{o['id']}_try{info['failed'].get(o['tid'], 0) + 1}"
                                cv2.imwrite(str(gdir / f"{tag}_closed_wrist.jpg"), cam.fresh(f"{a}_wrist", settle_frames=1))
                                cv2.imwrite(str(gdir / f"{tag}_closed_top.jpg"), cam.fresh("top", settle_frames=0))
                                rec["contact_frame"] = tag; rec["contact_joints_deg"] = mv.read().tolist()
                            except Exception as e_:
                                print("  contact photo failed:", e_, flush=True)
                        if name.startswith("close"):        # 2026-11-22: photo of every grasp (where the object sits vs
                            try:                            # the fingers), to diagnose misses instead of guessing
                                gdir = HERE / "logs" / "grasp_frames"; gdir.mkdir(parents=True, exist_ok=True)
                                tag = f"{time.strftime('%H%M%S')}_{a}_{o['id']}_try{info['failed'].get(o['tid'], 0) + 1}"
                                w_img = cam.fresh(f"{a}_wrist", settle_frames=1)
                                cv2.imwrite(str(gdir / f"{tag}_wrist.jpg"), w_img)
                                cv2.imwrite(str(gdir / f"{tag}_top.jpg"), cam.fresh("top", settle_frames=0))
                                rec["grasp_frame"] = tag
                            except Exception as e_:
                                w_img = None
                                print("  grasp photo failed:", e_, flush=True)
                            if ros_round and w_img is None:
                                raise _JobAbort("grasp zone: wrist frame unavailable")
                            if GRASP_ZONE and w_img is not None:
                                z_ = grasp_zone(w_img, o.get("colour"), gdir / f"{tag}_zone.jpg")
                                if "not judged" in z_.get("why", "") and execute.CENTRE_OPEN > 0:
                                    z_ = dict(z_, ok=False)          # 14:25 user: blind is NOT ok (18 % vs 58 % when judged)
                                rec.setdefault("zone", []).append(z_)
                                if SKIP_OFF and not z_["ok"] and not (FINE_CENTRE and "e" in z_):   # 14:50 user: not under the
                                    print(f"  [{a}] grasp zone: {z_['why']} -> skip, next object", flush=True)   # grasp -> NEXT
                                    raise _JobAbort(f"grasp zone: {z_['why']} (skip)")   # (15:45: measurable offsets get nudges first)
                                print(f"  [{a}] grasp zone: {z_['why']}", flush=True)
                                if ros_round:
                                    rec["preclose_joints_deg"] = mv.read().tolist()
                                    if not TRY_CLOSE and ("e" not in z_ or (not z_.get("ok") and not ALONG_NUDGE and not FIXED_JAW)):   # tests: ROS nudges too
                                        raise _JobAbort(f"grasp zone: {z_['why']}")
                                servo_ran = bool(SERVO and not FIXED_JAW and LEVEL == "smart" and "f" in z_)
                                if servo_ran:
                                    z_ = servo_window(a, o, mv, z_, tag, gdir, rec)
                                for k_ in range(0 if servo_ran or (ros_round and not ALONG_NUDGE) or LEVEL != "smart" else ZONE_NUDGES + (2 if ALONG_NUDGE else 0)):
                                    if z_["ok"]:
                                        break
                                    # TESTS 28 Nov (CHAND_ALONG_NUDGE=1): the user's 8 teleop grasps sit at along -0.06..-0.24 (deeper),
                                    # the robot's at +0.06..+0.14 (near the tips). Nudge ALONG (perpendicular to the jaws, horizontal) to
                                    # f = -0.15, re-check; the sign is learned per arm (worse after a nudge -> flip).
                                    if (ALONG_NUDGE and not z_.get("across_only") and "f" in z_ and abs(z_["e"]) <= ZONE_NUDGE_MAX
                                            and z_["w"] >= ZONE_W_MIN and -0.8 <= z_["f"] <= 0.5
                                            and not ZONE_F[0] <= z_["f"] <= ZONE_F[1]):   # 5B: along AND across off -> along first, across next
                                        mm_per_gap = OBJ_W_MM.get(o["size"], 30.0) / max(z_["w"], 0.2)
                                        f_mm = (z_["f"] - ALONG_TARGET) * mm_per_gap
                                        Tq = kin.fk(mv.q); xh = Tq[:3, 0].copy(); xh[2] = 0.0; xh /= max(1e-6, np.linalg.norm(xh))
                                        yh = np.array([-xh[1], xh[0], 0.0])
                                        sg = arms[a].setdefault("along_sign", ALONG_SIGN0)
                                        if abs(f_mm) > 60.0:              # implausible (wrong object / bad width) -> give up
                                            break
                                        f_mm = float(np.clip(f_mm, -15.0, 15.0))   # Q1 28 Nov: estimates ran 30-40 mm -> step + re-check
                                        q_n, e_ik = kin.ik(Tq[:3, 3] + sg * f_mm * yh, mv.q, down=False, axis=Tq[:3, 2])
                                        if e_ik > 3.0:
                                            break
                                        print(f"  [{a}] grasp zone: nudge {f_mm:+.1f} mm ALONG (sign {sg:+.0f})", flush=True)
                                        f_before = z_["f"]
                                        mv.move(q_n, settle_s=0.3)
                                        w_img = cam.fresh(f"{a}_wrist", settle_frames=1)
                                        z_ = grasp_zone(w_img, o.get("colour"), gdir / f"{tag}_along{k_ + 1}.jpg")
                                        rec["zone"].append(z_)
                                        if "f" in z_ and abs(z_["f"] - ALONG_TARGET) > abs(f_before - ALONG_TARGET):
                                            arms[a]["along_sign"] = -sg
                                            print(f"  [{a}] along nudge went the wrong way -> sign flipped for this arm", flush=True)
                                        print(f"  [{a}] grasp zone after along nudge: {z_['why']}", flush=True)
                                        continue
                                    if FIXED_JAW or not z_.get("across_only"):   # fixed jaw: across = the slide below
                                        break
                                    # NUDGE at the grasp height: object width gives mm per gap; image-right grip = tool -x
                                    mm_per_gap = OBJ_W_MM.get(o["size"], 30.0) / max(z_["w"], 0.2)
                                    e_mm = z_["e"] * mm_per_gap
                                    Tq = kin.fk(mv.q); xh = Tq[:3, 0].copy(); xh[2] = 0.0; xh /= max(1e-6, np.linalg.norm(xh))
                                    d = -(arms[a].get("finger_sign") or 1.0) * e_mm * xh
                                    q_n, e_ik = kin.ik(Tq[:3, 3] + d, mv.q, down=False, axis=Tq[:3, 2])
                                    if e_ik > 3.0 or abs(e_mm) > 20.0:
                                        break
                                    print(f"  [{a}] grasp zone: nudge {e_mm:+.1f} mm across the jaws", flush=True)
                                    mv.move(q_n, settle_s=0.3)
                                    w_img = cam.fresh(f"{a}_wrist", settle_frames=1)
                                    z_ = grasp_zone(w_img, o.get("colour"), gdir / f"{tag}_zone{k_ + 1}.jpg")
                                    rec["zone"].append(z_)
                                    print(f"  [{a}] grasp zone after nudge: {z_['why']}", flush=True)
                                if (FIXED_JAW and "f" in z_ and arms[a].get("finger_sign") is not None
                                        and str(rock.get("style", "")).startswith("vertical") and rock.get("fj_wide")):
                                    # FIXED-JAW GRASP (user 08:40 / 09:24): at the grasp height first the 'pad ON the object' check,
                                    # then the TOUCH slide: the hand moves toward the fixed side (tool -x = toward the moving finger)
                                    # in small slow steps until a joint load / lag shows contact, at most the measured gap + 4 mm
                                    fj = perceive.fixed_jaw_gap(w_img, o.get("colour"), moving_right=arms[a]["finger_sign"] > 0,
                                                                obj_w_mm=OBJ_W_MM.get(o["size"], 30.0), save=gdir / f"{tag}_fixed0.jpg")
                                    rec.setdefault("fixed_jaw", []).append(fj)
                                    print(f"  [{a}] fixed jaw: {fj['why']}", flush=True)
                                    g_on = fj.get("gap_mm")
                                    if g_on is not None and g_on < -FIXED_JAW_ON_TOP_MM:
                                        raise _JobAbort(f"fixed jaw ON the object ({g_on:+.1f} mm): no close")
                                    g_est = rec.get("fj_pre_gap")
                                    if g_est is None or not 0.0 < g_est <= 30.0:
                                        g_est = g_on if g_on is not None and 0.0 < g_on <= 30.0 else 10.0
                                    budget = float(min(30.0, g_est + 4.0))
                                    if not DRY:
                                        base_ = np.mean([(mv.read(), np.abs(np.asarray(mv.load, float)).copy())[1] for _ in range(3)], axis=0)
                                        moved_, why_ = 0.0, "gap used up"
                                        while moved_ < budget - 0.1:
                                            s_mm = float(min(FIXED_JAW_TOUCH_STEP_MM, budget - moved_))
                                            Tq = kin.fk(mv.q); xh = Tq[:3, 0].copy(); xh[2] = 0.0; xh /= max(1e-6, np.linalg.norm(xh))
                                            q_n, e_ik = kin.ik(Tq[:3, 3] - s_mm * xh, mv.q, down=False, axis=Tq[:3, 2])
                                            if e_ik > 3.0:
                                                why_ = "no IK"; break
                                            mv.move(q_n, settle_s=0.15); moved_ += s_mm
                                            qm_ = mv.read(); ld_ = np.abs(np.asarray(mv.load, float))
                                            dl_ = float((ld_ - base_)[[0, 3, 4]].max()); lag_ = abs(float(q_n[0] - qm_[0]))
                                            if dl_ > FIXED_JAW_TOUCH_LOAD or lag_ > FIXED_JAW_TOUCH_ERR_DEG:
                                                why_ = f"TOUCH (load +{dl_:.0f} %, base lag {lag_:.1f} deg)"; break
                                        rec["fixed_jaw_touch"] = {"moved_mm": round(moved_, 1), "budget_mm": round(budget, 1), "why": why_}
                                        print(f"  [{a}] fixed jaw touch slide: {moved_:.1f} of {budget:.1f} mm -> {why_}", flush=True)
                                    fj = {"gap_mm": 0.0}           # touched / closed in: across is judged done
                                    g_ = (fj or {}).get("gap_mm")
                                    if g_ is not None and g_ < -FIXED_JAW_ON_TOP_MM:
                                        raise _JobAbort(f"fixed jaw ON the object ({g_:+.1f} mm): no close")
                                    if g_ is not None:      # across judged by the fixed jaw, along + height by the zone check
                                        z_ = dict(z_, ok=bool(ZONE_F[0] <= z_["f"] <= ZONE_F[1] and z_["w"] >= ZONE_W_MIN
                                                              and g_ <= FIXED_JAW_GAP_MM + 4.0),
                                                  why=f"fixed jaw {g_:+.1f} mm" + ("" if ZONE_F[0] <= z_["f"] <= ZONE_F[1] else f", {z_['f']:+.2f} gap along")
                                                      + ("" if z_["w"] >= ZONE_W_MIN else ", fingertips too high"))
                                        print(f"  [{a}] grasp zone (fixed jaw): {'OK' if z_['ok'] else z_['why']}", flush=True)
                                if ros_round:
                                    rec["preclose_joints_deg"] = mv.read().tolist()      # after any nudges
                                if not z_["ok"] and SKIP_OFF:        # 15:45: nudged and still off -> next object (no blind close)
                                    print(f"  [{a}] grasp zone after nudges: {z_['why']} -> skip, next object", flush=True)
                                    raise _JobAbort(f"grasp zone: {z_['why']} (skip)")
                                if not z_["ok"] and TRY_CLOSE:
                                    print(f"  [{a}] grasp zone says '{z_['why']}' -> closing anyway (try-close: the force sensor decides)", flush=True)
                                elif not z_["ok"]:
                                    raise _JobAbort(f"grasp zone: {z_['why']}")
                        if name == "descend" and shape_check("descend", 0.05) is not None:
                            raise _JobAbort("shape corrected before the grasp")
                        if name == "descend" and LEVEL != "dumb":
                            wrist_centre()
                            if rec.get("centre_skip"):          # 15:45 user: decide ABOVE the object, not after the descent
                                print(f"  [{a}] {rec['centre_skip']} -> skip before descending, next object", flush=True)
                                raise _JobAbort(f"grasp zone: {rec['centre_skip']} (skip)")
                            if ros_round:
                                checks, _ = grasp_inspect.plan_checks(plan, deliver=True, max_orientation_error_deg=ORIENT_TOL_DEG)
                                if not all(checks.values()):
                                    raise _JobAbort("grasp zone: corrected path rejected")
                                if rock.get("style", "").startswith("vertical"):
                                    tool_z = kin.fk(plan["q_grasp"])[:3, 2]
                                    if tool_z[2] > -np.cos(np.radians(TOP_TILT_DEG)):
                                        raise _JobAbort(f"grasp zone: top approach tilt exceeds {TOP_TILT_DEG:.0f} degrees")
                        if name == "carry" and HELD_COLOUR and not DRY:
                            try:
                                img_h = cam.fresh(f"{a}_wrist", settle_frames=1)
                                hc_ = perceive.held_colour(img_h); rec["held_colour"] = hc_
                                wrong_ = perceive.held_colour_wrong(hc_, o["colour"])
                                cv2.imwrite(str(HERE / "logs" / "grasp_frames" / f"{time.strftime('%H%M%S')}_{a}_{o['id']}_held.jpg"), img_h)
                                print(f"  [{a}] held colour: {hc_.get('colour')} (share {hc_.get('share')}, want {o['colour']})"
                                      + (f" -> WRONG OBJECT ({wrong_})" if wrong_ else ""), flush=True)
                                if wrong_:
                                    reroute_colour(wrong_)
                            except Exception as e_:
                                print(f"  [{a}] held-colour check failed: {e_}", flush=True)
                        if name == "carry":
                            new = shape_check("carry", 2.0)
                            if new is not None:
                                reroute(new)
                        if name == "descend" and rnd == 3:            # did the judge move it while we approached?
                            objs, _ = world.snapshot()
                            t = next((t for t in objs if t["tid"] == o["tid"]), None)
                            if t is not None and np.hypot(t["u"] - o["u"], t["v"] - o["v"]) > OBJ_MOVED_PX:
                                raise _JobAbort("object moved before the descent")
                    def wrist_centre():
                        """LIVE ADJUST with the wrist camera (user 2026-11-22): at the pre-grasp pose, measure where the
                        object sits between the pink grips (SAM 3 on the wrist image), move the hand across the jaws until
                        it is centred (<= 3 steps, <= 40 mm in total), then ask Qwen to confirm. Logged in rec['servo']."""
                        g_o = sk["gripper"]["open"] + 8
                        log = rec.setdefault("servo", [])
                        total = np.zeros(2)
                        try:
                            if arms[a].get("finger_sign") is None:       # which grip moves when the jaws open = -x side
                                im1 = cam.fresh(f"{a}_wrist", settle_frames=2); f1, _ = perceive.wrist_fingers(im1)
                                mv.gripper(g_o + 15, wait=0.3)
                                im2 = cam.fresh(f"{a}_wrist", settle_frames=2); f2, _ = perceive.wrist_fingers(im2)
                                mv.gripper(g_o, wait=0.3)
                                if f1 is not None and f2 is not None:
                                    dmv = [np.hypot(*(np.subtract(f2[i], f1[i]))) for i in (0, 1)]
                                    arms[a]["finger_sign"] = 1.0 if dmv[1] >= dmv[0] else -1.0    # +1: right grip moves
                                    print(f"  [{a}] wrist: moving grip = {'right' if dmv[1] >= dmv[0] else 'left'} in the image ({np.round(dmv, 1).tolist()} px)", flush=True)
                            sgn = arms[a].get("finger_sign") or 1.0
                            fj_pre = None
                            plan_c0, prev_e = dict(plan), None       # SAFE_CENTRE: undo a correction that did not help
                            n_it_ = 4 if (FIXED_JAW or FINE_CENTRE) else 2 if FAST_CHECKS else 3   # 15:45 user: minute adjustments
                            for it in range(n_it_):
                                if SAFE_CENTRE:
                                    mv.wait_arrival(tol=1.5, max_s=2.0)   # 11:09: photos were taken 5-74 deg mid-move
                                img_w = cam.fresh(f"{a}_wrist", settle_frames=2)
                                fg, pm = perceive.wrist_fingers(img_w)
                                if fg is None:
                                    log.append({"it": it, "note": "grips not seen"}); break
                                ob = perceive.wrist_object(img_w, o["colour"], fg, pm)
                                if ob is None:
                                    log.append({"it": it, "note": "object not seen"})
                                    if FINE_CENTRE and SKIP_OFF and it == 0:
                                        rec["centre_skip"] = "object not seen by the wrist camera from above"
                                    break
                                mmpp = float(np.clip(OBJ_W_MM.get(o["size"], 30.0) / max(ob["w_px"], 1.0), 0.05, 0.6))
                                e_mm = ob["e_px"] * mmpp
                                # 12:55: target = object FIXED_SHIFT_MM toward the moving grip (fixed finger that much out)
                                e_mm -= sgn * execute.FIXED_SHIFT_MM
                                log.append({"it": it, "e_px": round(ob["e_px"]), "e_mm": round(e_mm, 1), "mm_per_px": round(mmpp, 3)})
                                print(f"  [{a}] wrist centring {it}: object {e_mm:+.1f} mm across the jaws", flush=True)
                                if SAFE_CENTRE and prev_e is not None and abs(e_mm) >= 4.0 and abs(e_mm) > abs(prev_e) + 2.0:   # 13:15: only if WORSE (-6.5 -> -4.6 was reverted)
                                    # the reading did not halve after moving by it = it measures something else (a
                                    # neighbour, a grip shadow): go back to the uncorrected top-camera aim
                                    log.append({"it": it, "note": "not converging -> back to the top-camera aim"})
                                    print(f"  [{a}] wrist centring not converging ({prev_e:+.1f} -> {e_mm:+.1f} mm) -> back to the top-camera aim", flush=True)
                                    plan.clear(); plan.update(plan_c0); total = np.zeros(2)
                                    mv.move(plan["q_pre"], grip=g_o, settle_s=0.4)
                                    break
                                prev_e = e_mm
                                xh = kin.fk(mv.q)[:3, 0][:2]; xh = xh / max(1e-6, np.linalg.norm(xh))
                                if abs(e_mm) < (3.0 if FINE_CENTRE else 4.0) or it == n_it_ - 1:
                                    # user 08:55 FIXED JAW: centred -> one shift so the FIXED pad sits FIXED_JAW_DESC_MM from
                                    # the object's side; the straight descent then slides it down the face
                                    if not (FIXED_JAW and fj_pre is None and arms[a].get("finger_sign") is not None
                                            and str(rock.get("style", "")).startswith("vertical") and rock.get("fj_wide")):
                                        break
                                    fdir_ = HERE / "logs" / "grasp_frames"; fdir_.mkdir(parents=True, exist_ok=True)
                                    fj_pre = perceive.fixed_jaw_gap(img_w, o["colour"], moving_right=sgn > 0,
                                                                    obj_w_mm=OBJ_W_MM.get(o["size"], 30.0),
                                                                    save=fdir_ / f"{time.strftime('%H%M%S')}_{a}_{o['id']}_fixedpre.jpg")
                                    g_pre = fj_pre.get("gap_mm")
                                    log.append({"it": it, "fixed_jaw_pre": fj_pre})
                                    print(f"  [{a}] fixed jaw above the object: {fj_pre['why']}", flush=True)
                                    rec["fj_pre_gap"] = g_pre
                                    if not FIXED_JAW_PRESHIFT:            # 09:24: come down wide, the touch slide does the rest
                                        break
                                    if g_pre is None or not (FIXED_JAW_DESC_MM + 1.5 < g_pre <= 25.0):
                                        break
                                    d = -(g_pre - FIXED_JAW_DESC_MM) * xh     # tool -x = towards the moving finger
                                    print(f"  [{a}] fixed jaw: shift {g_pre - FIXED_JAW_DESC_MM:.1f} mm before the descent", flush=True)
                                else:
                                    d = -sgn * e_mm * xh               # image-right grip = moving finger = tool -x
                                if np.linalg.norm(total + d) > (25.0 if SAFE_CENTRE else 40.0):   # 13:15: left needed 24.7 mm, cap 12 cut it
                                    log.append({"it": it, "note": "correction too large, stop"}); break
                                sh = np.asarray(plan.get("shift") or (0.0, 0.0), float) + d
                                # re-plan the SAME grasp the hand is lined up for (plan['rock']): the job's fresh look can
                                # carry another predicted angle -> a 22-95 deg wrist spin at the object (24 Nov)
                                new = execute.plan_pick(plan.get("rock") or rock, sk, cal[a], shift=tuple(sh), tilt_min=plan.get("tilt_min", 0.0),
                                                        dz=plan.get("dz", 0.0), bin_xy=(bx, by), blend_only=plan.get("tilt_blend"))
                                tilt_, jaw_, mm_ = execute.pose_change(mv.q, new["q_pre"])
                                if tilt_ > MAX_CORR_TILT_DEG or jaw_ > MAX_CORR_JAW_DEG or mm_ > np.linalg.norm(d) + 10.0:
                                    # 24 Nov user: 'perfect point, then a strange spin' -> a correction only translates the hand
                                    why_ = f"tool tilt {tilt_:.0f} deg, jaw turn {jaw_:.0f} deg, tip {mm_:.0f} mm for a {np.linalg.norm(d):.0f} mm shift"
                                    log.append({"it": it, "note": "kept the pose: " + why_})
                                    print(f"  [{a}] wrist centring: would re-orient the gripper ({why_}) -> kept the pose", flush=True)
                                    break
                                if ros_round:
                                    checks, _ = grasp_inspect.plan_checks(new, deliver=True, max_orientation_error_deg=ORIENT_TOL_DEG)
                                    clear, _ = approach_clear(a, {**o, "u": o["u"] + (to_px(a, x + sh[0], y + sh[1]) - to_px(a, x, y))[0],
                                                                 "v": o["v"] + (to_px(a, x + sh[0], y + sh[1]) - to_px(a, x, y))[1]},
                                                              rock["style"], rock.get("close_dir_mm"))
                                    if not clear or not all(checks.values()):
                                        break
                                plan.update(new); total += d
                                mv.move(plan["q_pre"], grip=g_o, settle_s=0.4)
                                if fj_pre is not None:          # fixed-jaw shift done: do NOT re-centre afterwards
                                    break
                            if FINE_CENTRE and SKIP_OFF and log and "e_mm" in log[-1] and abs(log[-1]["e_mm"]) > 10.0 \
                                    and not any("not converging" in str(l_.get("note", "")) for l_ in log):
                                rec["centre_skip"] = f"still {log[-1]['e_mm']:+.0f} mm off after {len(log)} wrist looks"
                            if ros_round:
                                rec["servo_total_mm"] = np.round(total, 1).tolist()
                                return
                            img_w = cam.fresh(f"{a}_wrist", settle_frames=1)
                            ans = perceive.vlm_yesno(img_w, f"Is the {o['colour']} toy block between the two pink gripper fingers, "
                                                             f"in the middle? Answer yes or no.")
                            rec["servo_total_mm"] = np.round(total, 1).tolist(); rec["servo_vlm"] = ans
                            servo_shift[:] = total
                            print(f"  [{a}] wrist centring done: moved {np.round(total, 1).tolist()} mm; Qwen says centred: {ans}", flush=True)
                            if ans is True and not DRY:          # AUTOCAL point (works on misses too): where it really is
                                try:
                                    z_o = float(tz[a] + OBJ_TOP_MM.get(o["size"], 30.0))
                                    xy_cam = np.array(perceive.to_mm_z(o["u"], o["v"], z_o, cal[a]))
                                    autocal.log_point(a, "wrist", (o["u"], o["v"]), z_o, xy_cam + np.asarray(total, float),
                                                      shape=o.get("shape"), size=o["size"])
                                    info.setdefault("wrist_shifts", {}).setdefault(a, []).append(list(np.asarray(total, float)))
                                    if autocal.drifting(info["wrist_shifts"][a]):
                                        print(f"  [{a}] CALIBRATION DRIFT: the wrist camera keeps correcting > {autocal.DRIFT_MM:.0f} mm "
                                              f"-> auto refit at the end of the round", flush=True)
                                except Exception as e_:
                                    print("  autocal point failed:", e_, flush=True)
                        except execute.Contact:
                            raise
                        except Exception as e_:
                            print(f"  [{a}] wrist centring skipped: {e_}", flush=True)

                    def reroute(new):
                        """Holding the object, the shape was wrong: change the carry IN the running plan."""
                        nd = SHAPE_BIN.get(new); b = world.snapshot()[1].get(nd) if nd else None
                        q_now = mv.q.copy(); ex_ = execute.LARGE_CLEAR_MM if o["size"] == "large" else 0.0
                        if b is not None and side(a, b["u"], b["v"]) >= 0 and nd not in arms[a]["bad_bins"]:
                            bp2 = _bin_point(b, base_px[a], lambda u, v: np.hypot(*to_mm(a, u, v, BIN_PX_Z_MM)))
                            bx2, by2 = drop_target(a, nd, *to_mm(a, *bp2, BIN_PX_Z_MM), rock)
                            try:
                                plan.update(execute.plan_near_drop(cal[a], (bx2, by2), q_now, drop_h=rock.get("drop_h_mm"), extra_clear=ex_),
                                            bin_xy=[bx2, by2])
                                rec.update(bin=nd, rerouted=new); o["points"] = perceive.POINTS.get((new, o["size"]), 0)
                                print(f"  [{a}] REROUTE {o['id']}: really a {new} -> {nd} bin", flush=True)
                                return
                            except ValueError as e_:
                                print(f"  [{a}] reroute to {nd} failed ({e_}) -> putting it back", flush=True)
                        plan.update(execute.plan_bin_carry(cal[a], (x, y), q_now, drop_h=PLACE_H_MM.get(o["size"], 30.0), extra_clear=ex_))
                        rec.update(returned=new); res_flags["returned"] = True
                        print(f"  [{a}] {o['id']} is a {new}: its bin is not on this side -> putting it back down", flush=True)
                    def reroute_colour(c):
                        """Holding a WRONG-COLOUR object (a neighbour got into the jaws): its own bin if that bin is on
                        this arm's side and was seen, else put it back down where it was grasped."""
                        b = world.snapshot()[1].get(c)
                        q_now = mv.q.copy(); ex_ = execute.LARGE_CLEAR_MM if o["size"] == "large" else 0.0
                        if rnd == 1 and b is not None and side(a, b["u"], b["v"]) >= 0 and c not in arms[a]["bad_bins"]:
                            bp2 = _bin_point(b, base_px[a], lambda u, v: np.hypot(*to_mm(a, u, v, BIN_PX_Z_MM)))
                            bx2, by2 = drop_target(a, c, *to_mm(a, *bp2, BIN_PX_Z_MM), rock)
                            try:
                                plan.update(execute.plan_near_drop(cal[a], (bx2, by2), q_now, drop_h=rock.get("drop_h_mm"), extra_clear=ex_),
                                            bin_xy=[bx2, by2])
                                rec.update(bin=c, rerouted_colour=c)
                                print(f"  [{a}] WRONG OBJECT is {c} -> its own {c} bin (this side)", flush=True)
                                return
                            except ValueError as e_:
                                print(f"  [{a}] {c} bin not reachable ({e_}) -> putting it back", flush=True)
                        plan.update(execute.plan_bin_carry(cal[a], (x, y), q_now, drop_h=PLACE_H_MM.get(o["size"], 30.0), extra_clear=ex_))
                        rec.update(returned=f"wrong colour {c}"); res_flags["returned"] = True
                        print(f"  [{a}] WRONG OBJECT ({c}): putting it back down", flush=True)
                    def rebin(p):
                        if rnd != 3: return None                 # bins only move in Round 3
                        _, bins = world.snapshot(); b = bins.get(dest)
                        if b is None: return None
                        nb = to_mm(a, *_bin_point(b, base_px[a], lambda u, v: np.hypot(*to_mm(a, u, v, BIN_PX_Z_MM))), BIN_PX_Z_MM)
                        nb = drop_target(a, dest, nb[0], nb[1], {})     # same user drop offset as the plan
                        return nb if np.hypot(nb[0] - p["bin_xy"][0], nb[1] - p["bin_xy"][1]) > BIN_MOVED_MM else None
                    def bin_wait(mv_, p):
                        """ROUND 3 (user 14:05): object lifted -> PAUSE in the air, top camera finds where the bin is now;
                        go only when 2 looks ~0.5 s apart agree (bin stopped; max R3_STILL_S, then the latest position).
                        Bin unseen 1.5 s (the arm may hide it) -> pull back to the high standing pose and look again.
                        Bin out of this arm's reach -> wait in the air up to R3_FAR_S, then HAND IT OVER (handover spot
                        for the other arm). Returns a carry plan dict, or None = the originally planned bin."""
                        step("R3: pause - looking for the bin")
                        t0 = time.time(); last = None; pulled = False; far_t = None; stable_t = None
                        while time.time() - t0 < R3_MAX_S and not st["quit"]:
                            b_ = perceive.detect_bins(cam.fresh("top", settle_frames=1)).get(dest)
                            if b_ is None:
                                last = None
                                if not pulled and time.time() - t0 > 1.5:
                                    pulled = True
                                    qs_ = execute.stand_q(arms[a]["rest"], cal[a])
                                    P_ = None if qs_ is None else execute.fold_path(mv_.q, qs_, cal[a])
                                    if P_ is not None:
                                        step("R3: pull back to see the bin"); mv_.follow(P_, peak_deg_s=30); mv_.move(qs_, settle_s=0.2)
                                time.sleep(0.2); continue
                            moved_ = last is not None and np.hypot(b_["u"] - last["u"], b_["v"] - last["v"]) >= R3_STILL_PX
                            mem_ = BIN_MEM.get(dest)                 # 20:40: first look = where it was last seen -> still, go now
                            if last is None and mem_ is not None and np.hypot(b_["u"] - mem_["u"], b_["v"] - mem_["v"]) < R3_STILL_PX:
                                last = b_
                            elif last is None or moved_:
                                last = b_; stable_t = time.time(); time.sleep(0.5)
                                if time.time() - t0 < R3_STILL_S:
                                    continue                     # still moving (or first look): look again
                            # stopped (or waited long enough): can this arm drop into it from here?
                            nb = to_mm(a, *_bin_point(b_, base_px[a], lambda u, v: np.hypot(*to_mm(a, u, v, BIN_PX_Z_MM))), BIN_PX_Z_MM)
                            nb = drop_target(a, dest, nb[0], nb[1], dict(rock))
                            g1_ = None
                            if side(a, b_["u"], b_["v"]) > -40:
                                try:
                                    g1_ = execute.plan_near_drop(cal[a], nb, mv_.q, drop_h=rock.get("drop_h_mm"),
                                                                 extra_clear=execute.LARGE_CLEAR_MM if o["size"] == "large" else 0.0)
                                    if (g1_.get("near_drop") or {}).get("short_mm", 0) > 40:
                                        g1_ = None                # only the rim of a far bin: not really in reach
                                except ValueError:
                                    g1_ = None
                            if g1_ is not None:
                                BIN_MEM[dest] = dict(b_)
                                rec.setdefault("r3", []).append({"t": round(time.time() - t0, 1), "bin_px": [b_["u"], b_["v"]], "go": True})
                                print(f"  [{a}] R3: {dest} bin seen still at px ({b_['u']},{b_['v']}) after {time.time() - t0:.1f} s -> going", flush=True)
                                return {**g1_, "bin_xy": [float(nb[0]), float(nb[1])]}
                            far_t = far_t or time.time()
                            if time.time() - far_t < R3_FAR_S:
                                arms[a]["status"] = f"R3: {dest} bin out of reach - waiting in the air"
                                last = None; time.sleep(0.4); continue
                            # out of reach too long: hand it over to the other arm
                            objs_, bins_ = world.snapshot(); b_arm_ = next(n_ for n_ in names if n_ != a)
                            hp_ = (handoff_spot(a, b_arm_, objs_, bins_) if len(names) == 2 and not (ASSIST_AFTER and
                                   info.get("own_binned", {}).get(a, 0) < ASSIST_AFTER) else None)   # 15:30 assist rule
                            if hp_ is not None:
                                hx_, hy_ = to_mm(a, *hp_, OBJ_TOP_MM.get(o["size"], 30.0))
                                try:
                                    g1_ = execute.plan_bin_carry(cal[a], (hx_, hy_), mv_.q, drop_h=PLACE_H_MM.get(o["size"], 30.0))
                                except ValueError:
                                    g1_ = None
                                if g1_ is not None:
                                    res_flags["returned"] = True; rec["returned"] = f"R3 handover at px {[round(v) for v in hp_]}"
                                    rec.setdefault("r3", []).append({"t": round(time.time() - t0, 1), "handover_px": list(hp_)})
                                    print(f"  [{a}] R3: {dest} bin out of reach {R3_FAR_S:.0f} s -> HANDING OVER at px {[round(v) for v in hp_]}", flush=True)
                                    return {**g1_, "bin_xy": [float(hx_), float(hy_)], "r3_handoff": True}
                            far_t = None                         # no handover spot: keep waiting for the bin
                        print(f"  [{a}] R3: no usable bin view in {R3_MAX_S:.0f} s -> planned bin", flush=True)
                        return None

                    def verify_release():
                        frame = cam.fresh("top", settle_frames=1)
                        wrist = cam.fresh(f"{a}_wrist", settle_frames=1)
                        cv2.imwrite(str(evidence_dir / "pre_release_top.jpg"), frame)
                        cv2.imwrite(str(evidence_dir / "pre_release_wrist.jpg"), wrist)
                        bn = perceive.detect_bins(frame).get(dest)
                        if BIN_FALLBACK and not bn:
                            bn = bin_before                       # user: not seen -> drop at the expected position
                            print(f"  [{a}] {dest} bin not seen at release -> dropping at its expected position", flush=True)
                        elif not bn or np.hypot(bn["u"] - bin_before["u"], bn["v"] - bin_before["v"]) > 6:
                            if not BIN_FALLBACK:
                                raise ros.DeliveryFault("cannot verify the intended stationary bin")
                            print(f"  [{a}] {dest} bin moved/unclear at release -> dropping anyway", flush=True)
                        measured = mv.read()
                        held, pos, load, current = mv.holding()
                        rec["pre_release"] = dict(joints=measured.tolist(), held=bool(held), position=pos, load=load, current=current)
                        ros.event("hold", arm=a, stage="pre_release", object=o["id"], colour=o.get("colour"), held=bool(held),
                                  pos=pos, load=load, current=current)
                        hc0_ = rec.get("held_colour") or {}
                        if FAST_CHECKS and hc0_.get("colour") == o["colour"]:
                            zone_ = {"ok": True, "e": 0.0, "why": "colour verified after the lift"}   # no 2nd SAM look
                        else:
                            zone_ = grasp_zone(wrist, o["colour"], evidence_dir / "pre_release_zone.jpg")
                        rec["release_wrist"] = zone_
                        if not held and (TRY_CLOSE or BIN_FALLBACK) and np.isfinite([pos, load, current]).all():
                            # 6C 07:13: the force sensor says EMPTY over the bin = nothing to drop -> an ordinary miss
                            # (the round goes on); a faulty reading still stops for the operator below
                            print(f"  [{a}] force sensor: gripper EMPTY at the bin -> normal drop motion, counted as a miss", flush=True)
                            rec["empty_at_bin"] = True
                            return                            # no release-pixel -> no delivery verification -> not ok
                        if not held or not np.isfinite([pos, load, current]).all() or current < 0:
                            raise ros.DeliveryFault("held object cannot be verified in the release view")
                        if not zone_.get("ok") or "e" not in zone_:     # force sensor says held; the wrist view is
                            if not BIN_FALLBACK:                         # only a second opinion
                                raise ros.DeliveryFault("held object cannot be verified in the release view")
                            print(f"  [{a}] release view unclear ({zone_.get('why')}) but the gripper holds it -> dropping", flush=True)
                        tool = kin.fk(measured)
                        width = float(rock.get("width_mm") or OBJ_W_MM[o["size"]])
                        jaw = tool[:3, 3] - tool[:3, 0] * width / 2
                        rim_z = tz[a] + execute.G1_BIN_RIM_MM
                        pixel = grasp_inspect.to_px([jaw[0], jaw[1], rim_z], cal[a])
                        px, py = np.rint(pixel).astype(int)
                        interior = ros.interior_mask(frame, bn)
                        if BIN_FALLBACK and bin_before is not None and bn is not bin_before:   # 15:20: arm hides the bin
                            try:                                  # -> also accept the LOCKED / expected bin's interior
                                interior = interior | ros.interior_mask(frame, bin_before)
                            except Exception:
                                pass
                        if tool[2, 3] < rim_z + 15:
                            inside_ = (0 <= px < frame.shape[1] and 0 <= py < frame.shape[0] and interior[py, px])
                            if BIN_FALLBACK and not inside_ and tool[2, 3] < rim_z:   # 15:20 user 'why did it stop': it was
                                print(f"  [{a}] release below the rim but not inside the seen bin -> dropping anyway "     # deep
                                      f"(below the rim without a contact stop = inside a bin)", flush=True)        # in the bin
                            elif not BIN_REACH or (not inside_ and tool[2, 3] < rim_z):
                                raise ros.DeliveryFault("measured release is below the bin-rim clearance")
                            print(f"  [{a}] release {tool[2, 3] - tz[a]:.0f} mm over the table (rim {execute.G1_BIN_RIM_MM:.0f}): "
                                  f"{'inside the bin' if inside_ else 'over the rim line'} -> dropping (bin reach)", flush=True)
                        if not (0 <= px < frame.shape[1] and 0 <= py < frame.shape[0] and interior[py, px]):
                            if not BIN_FALLBACK:
                                raise ros.DeliveryFault("measured release is outside the inset bin area or below clearance")
                            print(f"  [{a}] release point not inside the seen bin area -> dropping anyway (expected bin position)", flush=True)
                        rec["release_pixel"] = pixel.tolist()

                    plan = dict(plan)                     # reroute() edits the carry in place: never touch the cached plan
                    res = execute.pick_place(mv, plan, sk, step, vis=None, end_pose="stay",
                                             rebin=None if rock.get("handoff") else rebin, ladder=("relook" if RELOOK else False) if ros_round and not ROS_LADDER else "g1",
                                             bin_wait=bin_wait if (rnd == 3 and R3_PAUSE and not DRY and not rock.get("handoff")) else None)
                    if FAST_CHECKS and not DRY:
                        def _after_checks(img_w_=cam.fresh(f"{a}_wrist", settle_frames=0) if res.get("held") else None,
                                          prior=bin_before if ros_round else None, ib_frame=initial_bin_frame if ros_round else None):
                            try:                                  # 12:00: off the arm's critical path
                                if img_w_ is not None:
                                    zw_ = grasp_zone(img_w_, o.get("colour"), HERE / "logs" / "grasp_frames" / f"{time.strftime('%H%M%S')}_{a}_{o['id']}_after_drop.jpg")
                                    rec["wrist_after_drop"] = zw_.get("why")
                                if ros_round and "release_pixel" in rec:
                                    time.sleep(1.5)                      # the arm has left the bin: unobstructed view
                                    frame = cam.fresh("top", settle_frames=1)
                                    cv2.imwrite(str(evidence_dir / "after.jpg"), frame)
                                    after = perceive.detect_bins(frame).get(dest)
                                    tol_ = BIN_LOCK_MOVED_PX if dest in info.get("bin_lock", {}) else 6
                                    if prior and after and np.hypot(after["u"] - prior["u"], after["v"] - prior["v"]) <= tol_:
                                        bo_ = ros.bin_objects(ib_frame, ros.interior_mask(ib_frame, prior), o["colour"])
                                        ao_ = ros.bin_objects(frame, ros.interior_mask(frame, after), o["colour"])
                                        rec["delivery_verified"] = ros.new_bin_object(bo_, ao_, rec["release_pixel"], window=70 if BIN_FALLBACK else 36)
                                    print(f"  [{a}] {o['id']}: delivery check (background): verified={rec.get('delivery_verified')}", flush=True)
                            except Exception as e_:
                                print(f"  [{a}] background delivery check failed: {e_}", flush=True)
                        threading.Thread(target=_after_checks, daemon=True).start()
                    if BIN_FALLBACK and res.get("held") and not FAST_CHECKS:        # user 07:15: did it REALLY leave the jaws? (wrist camera)
                        try:
                            zw_ = grasp_zone(cam.fresh(f"{a}_wrist", settle_frames=1), o.get("colour"),
                                              HERE / "logs" / "grasp_frames" / f"{time.strftime('%H%M%S')}_{a}_{o['id']}_after_drop.jpg")
                            rec["wrist_after_drop"] = zw_.get("why")
                            gone_ = zw_.get("why") == "object not in the wrist view"
                            print(f"  [{a}] wrist camera after the drop: {'jaws EMPTY (dropped)' if gone_ else 'CHECK: ' + str(zw_.get('why'))}", flush=True)
                        except Exception as e_:
                            print(f"  [{a}] wrist check after the drop failed: {e_}", flush=True)
                    if ros_round and "release_pixel" in rec and not FAST_CHECKS:
                        frame = cam.fresh("top", settle_frames=2)
                        cv2.imwrite(str(evidence_dir / "after.jpg"), frame)
                        prior = bin_before
                        after = perceive.detect_bins(frame).get(dest)
                        if prior and after and np.hypot(after["u"]-prior["u"], after["v"]-prior["v"]) <= 6:
                            before_objects = ros.bin_objects(initial_bin_frame, ros.interior_mask(initial_bin_frame, prior), o["colour"])
                            after_objects = ros.bin_objects(frame, ros.interior_mask(frame, after), o["colour"])   # R2/3: object colour != bin
                            rec["delivery_verified"] = ros.new_bin_object(before_objects, after_objects, rec["release_pixel"],
                                                                          window=70 if BIN_FALLBACK else 36)   # 6C: cube slid ~70 px in the bin
                if INDEPENDENT and zone and not DRY and needs_zone(a, [tuple(tip_px(a))]):
                    # the other arm may enter the middle band as soon as ZONE is free -> leave it first
                    arms[a]["status"] = "leaving the shared middle area"; mv.cap = None
                    execute.go_home_safe(mv, arms[a]["rest"], cal[a], step=lambda n: arms[a].update(status=n), park=True)
                    arms[a]["at_rest"] = True
            finally:
                if zone: ZONE.release()
            ok = bool(res.get("held")) and (res.get("at_drop") or {}).get("held", False)
            if SPEED_RAMP and not DRY:                   # user 07:05: earn speed with successful carries
                sp_ = execute.TRAVEL_DEG_S or SPEED_START
                if ok:
                    execute.TRAVEL_DEG_S = min(SPEED_MAX, sp_ + SPEED_STEP_UP)
                elif res.get("held") and not (res.get("at_drop") or {}).get("held", False):
                    execute.TRAVEL_DEG_S = max(SPEED_START, sp_ - SPEED_STEP_DOWN)   # lost on the way: slower
                    if execute.CARRY_DEG_S != execute.CARRY_DEG_S_SLOW:    # FAST_TRAVEL: dropped while carrying ->
                        execute.CARRY_DEG_S = execute.CARRY_DEG_S_SLOW     # carry slow again for the rest of the run
                        print("  FAST TRAVEL: object lost during carry -> carry back to the slow 15", flush=True)
                if execute.TRAVEL_DEG_S != sp_:
                    print(f"  SPEED RAMP: travel {sp_:.0f} -> {execute.TRAVEL_DEG_S:.0f} deg/s ({'carried to the bin' if ok else 'lost during carry'})", flush=True)
            if ros_round and not DRY and not rock.get("handoff") and not FAST_CHECKS:
                ok = ok and rec.get("delivery_verified") is True       # FAST_CHECKS: held to the bin = binned; check runs behind
            if res_flags["returned"] and ok:                # wrong shape, its bin across the border: put back down
                rec.update(result="put back (shape corrected)", grasps=res.get("grasps"))
                ok = False; res["returned"] = True
            elif rock.get("handoff") and ok:                 # placed for the other arm: not binned, the other arm takes it
                rec.update(result="handed over (placed for the other arm)", grasps=res.get("grasps"))
                print(f"  [{a}] {o['id']}: handed over at px {np.round(bp, 0).tolist()}", flush=True)
                ok = False; res["handed"] = True
            else:
              rec.update(result="binned" if ok else ("missed grasp" if not res.get("held") else "dropped on the way"),
                       grasps=res.get("grasps"), rebinned=res.get("rebinned"))
            if not DRY and res.get("held") and plan is not None:
                # AUTO-CALIBRATION (2026-11-22, no user needed): a grasp that held = the object was between the jaws ->
                # its top-camera pixel <-> the jaw centre from FK (fixed finger at the tip, object ~w/2 toward -x)
                try:
                    Tg = kin.fk(plan["q_grasp"]); w_ = float(rock.get("width_mm") or 30.0)
                    jc = Tg[:3, 3] - (w_ / 2) * Tg[:3, 0]
                    autocal.log_point(a, "held", (o["u"], o["v"]), float(tz[a] + OBJ_TOP_MM.get(o["size"], 30.0)), jc[:2],
                                      size=o["size"], shape=o.get("shape"), jaw_centre_mm=jc.round(1).tolist(),
                                      style=rock.get("style"), binned=bool(ok))
                except Exception as e_:
                    print("  auto-calib point failed:", e_, flush=True)
            if ok and not DRY and rock.get("demo") is None:
                try:
                    rt0 = np.asarray(rt_for(a, o), float) + np.asarray(execute.world_to_rt(tuple(servo_shift), np.arctan2(y, x)))
                    execute.memory_put(o.get("shape") or "_other", tuple(rt0), True, arm=a)   # remember what worked
                except Exception as e_:
                    print("  shift memory failed:", e_, flush=True)
            if ros_round and not DRY and "release_pixel" in rec and not ok:
                rec["result"] = "placement unverified"
                info["failed"][o["tid"]] = MAX_TRIES + HARD_EXTRA
            elif ok:
                with lock:
                    info["binned"].append(o["id"]); info["points"] += o["points"] if rnd > 1 else perceive.POINTS.get((o.get("shape"), o["size"]), 0)
                    if not rock.get("handoff"):        # own drop straight into a bin (assist rule counter)
                        ob_ = info.setdefault("own_binned", {}); ob_[a] = ob_.get(a, 0) + 1
                        if ASSIST_AFTER and ob_[a] == ASSIST_AFTER:
                            print(f"  [{a}] {ASSIST_AFTER} own objects binned -> handovers/assists now allowed", flush=True)
                world.forget(o["tid"])
                if DRY: sim_gone.append((o["u"], o["v"]))
                if not DRY and res.get("shift_rt") is not None:
                    execute.memory_put(o.get("shape") or "_other", res["shift_rt"], True, arm=a)
            elif res.get("returned"):
                pass                                       # the track now carries the corrected shape -> assist rule
            elif res.get("handed"):
                world.forget(o["tid"])                     # it is a new object at the handoff spot now (other arm's)
                if DRY: sim_gone.append((o["u"], o["v"]))
            else:
                info["failed"][o["tid"]] = info["failed"].get(o["tid"], 0) + 1
                if not ros_round and not DRY and info["failed"][o["tid"]] == NUDGE_AFTER:     # last option failed twice: move the object
                    try:
                        r_ = np.hypot(x, y); target = np.array([x, y]) * (240.0 / max(1.0, r_))
                        execute.nudge_object(mv, cal[a], (x, y), target, step=lambda n: arms[a].update(status=f"{o['id']}: {n}"))
                        rec["nudged"] = True
                    except (ValueError, execute.Contact) as e_:
                        rec["nudge_failed"] = str(e_)
                        if isinstance(e_, execute.Contact):
                            try: mv.back_off()
                            except execute.Contact: pass
                if not DRY:                                   # MISS: get out of the camera's way, then look again
                    arms[a]["status"] = f"{o['id']}: missed -> clearing the view, re-looking"
                    try:
                        home(a)
                    except execute.Contact:
                        pass
                    t_clear = time.time()
                    while time.time() - t_clear < 3.0 and getattr(world, "frame_t", 0) < t_clear + 0.2:
                        time.sleep(0.1)                       # a SAM look taken with the arm out of the view
                if info["failed"][o["tid"]] == MAX_TRIES:
                    print(f"  [{a}] {o['id']}: {MAX_TRIES} tries failed -> HARD, skipped until nothing else is left", flush=True)
        except DeliveryFault as e:
            rec["result"] = f"delivery requires operator: {e}"
            if BIN_FALLBACK and not DRY:             # 15:20 user: never stop the whole round for a delivery doubt -> let go
                print(f"  [{a}] delivery doubt ({e}) -> release, park, next object (round goes on)", flush=True)
                try:                                  # (the faults come at the drop over a bin, or before the carry)
                    g_ = skill["gripper"]; mv.gripper(g_["open"] + 8, wait=0.4); mv.gripper(g_["close_cmd"] + 6, wait=0.3)
                    home(a); arms[a]["at_rest"] = True
                except execute.Contact as e2:
                    print(f"  [{a}] park after the delivery doubt stopped by guard: {e2}", flush=True)
                info["failed"][o["tid"]] = info["failed"].get(o["tid"], 0) + 1
            else:
                st.update(quit=True, preserve_pose=True)
        except execute.Contact as e:                  # GUARD: arm blocked -> it is frozen; back out the way it came
            rec["result"] = f"contact stop: {e}"
            if SPEED_RAMP and not DRY:
                sp_ = execute.TRAVEL_DEG_S or SPEED_START
                execute.TRAVEL_DEG_S = max(SPEED_START, sp_ - SPEED_STEP_DOWN)
                print(f"  SPEED RAMP: travel {sp_:.0f} -> {execute.TRAVEL_DEG_S:.0f} deg/s (contact stop)", flush=True)
            arms[a]["status"] = f"CONTACT: {e} -> backing off"
            info["failed"][o["tid"]] = info["failed"].get(o["tid"], 0) + 1
            if ros_round:
                info.setdefault("unsafe_tracks", set()).add(o["tid"])
            try:
                mv.back_off()
            except execute.Contact as e2:            # blocked again while backing off -> stop everything, call the human
                rec["result"] += f"; blocked again backing off: {e2}"
                if ros_round:
                    st.update(quit=True, preserve_pose=True)
                else:
                    st["pause"] = True
                arms[a]["status"] = f"PAUSED: {a} arm blocked twice ({e2.joint}). Free it, then SPACE"
        except _JobAbort as e:
            rec["result"] = f"aborted: {e}"
            if not DRY:
                if ros_round and not rec.get("descent_completed"):
                    pass   # Still at the pre-grasp pose.
                else:
                    execute._retreat(mv, plan)
                if ros_round and not (SKIP_OFF and str(e).endswith("(skip)")):
                    home(a)
                    arms[a]["at_rest"] = True
                # (skip: stay up at the pre-grasp pose; the next approach lifts straight up first - no fold + stand up)
            if str(e).startswith("grasp zone"):           # jaws NOT closed (object off the dot): counts as a try
                info["failed"][o["tid"]] = info["failed"].get(o["tid"], 0) + 1
                if info["failed"][o["tid"]] == MAX_TRIES:
                    print(f"  [{a}] {o['id']}: {MAX_TRIES} tries failed -> back of the queue", flush=True)
        except ValueError as e:
            rec["result"] = f"cannot plan: {e}"
            if not ros_round or (BIN_TIP_TRY and "planned fingertips land on" in str(e)):
                info["failed"][o["tid"]] = info["failed"].get(o["tid"], 0) + 1   # next grasp may be reachable
                # 16:20 (live 15:44: left arm re-picked t20 63x in 23 s, each refused in 0.0 s - same plan, same bin hit;
                # ROS rounds never counted it as a try) -> counts now, MAX_TRIES -> back of the queue (CHAND_BIN_TIP_TRY=0 off)
            if "bin at" in str(e) and "out of reach" in str(e):   # live 7: right arm wasted 37 s on the left's blue bin
                arms[a]["bad_bins"].add(dest)
        rec["t_job"] = round(time.time() - t_job, 1)
        rec["style"] = rock.get("style")
        out_ = grasp_brain.outcome_of(rec.get("result"))
        if out_ and rock.get("style"):
            st_ = info["styles"].setdefault(o["tid"], {}); st_[rock["style"]] = st_.get(rock["style"], 0) + 1
            if not DRY:
                BRAIN.record(arm=a, shape=o.get("shape"), size=o["size"], colour=o["colour"], style=rock["style"],
                             outcome=out_, r_mm=round(float(np.hypot(x, y))), photo=rec.get("grasp_frame"),
                             note=str(rec.get("result"))[:90], run=time.strftime("%Y%m%d_%H%M"))
        info["log"].append(rec)
        if check_events: ros.event("attempt", **{"arm": a, **rec})
        print(f"  [{a}] {rec['obj']} -> {dest}: {rec['result']} ({rec['t_job']} s)", flush=True)
        if giving:                                     # back over the border to home BEFORE the receiver moves
            try:
                if not DRY and not st["quit"]:
                    arms[a]["status"] = "handover done -> home"; home(a); arms[a]["at_rest"] = True
            except execute.Contact:
                pass
            finally:
                info["assist"] = None

    def servo_window(a, o, mv, z_, tag, gdir, rec):
        """16:50 WRIST SERVO at the grasp height: move the jaws until the object sits in the demo-like window
        (|e| <= 0.08, -0.30 <= f <= -0.05, w >= 0.42 -> 29/33 grasped live). Across + along first (one combined
        horizontal step <= 6 mm; the size/sign of each axis is re-measured from the image after every step), then DOWN
        in 2.5 mm steps (<= 5 mm below the plan) with a touch stop: a joint load / lag rise -> back up, no more down.
        Returns the last zone dict (the caller keeps the old close/skip rule)."""
        in_win = lambda z: ("f" in z and abs(z["e"]) <= SERVO_WIN_E and SERVO_WIN_F[0] <= z["f"] <= SERVO_WIN_F[1]
                            and z["w"] >= SERVO_WIN_W)
        log_ = rec.setdefault("servo", [])
        sc = arms[a].setdefault("servo_scale", {"e": 1.0, "f": 1.0})      # measured: real response / predicted, per arm
        down_mm, down_ok, base_ = 0.0, True, None
        # 17:35 (live 17:18 left t26: step 1 took f +0.55 -> +0.03 = old 'ON', step 2 read +0.44 (w 0.53 -> 0.72 = a bad
        # look), the sign flipped on that ONE reading and 3 more steps wandered off -> skipped): remember the BEST pose
        # (old-ON first, then distance to the window); a step that makes it clearly worse -> back to the best pose, stop.
        # A sign flips only after 2 wrong-way readings in a row.
        def dist_(z):
            if "f" not in z:
                return 9.0
            return (0.0 if z.get("ok") else 1.0) + max(0.0, abs(z["e"]) - SERVO_WIN_E) * 4 + max(0.0, SERVO_WIN_F[0] - z["f"], z["f"] - SERVO_WIN_F[1]) * 2 \
                + max(0.0, SERVO_WIN_W - z["w"]) * 2
        best_ = (dist_(z_), np.asarray(mv.q, float).copy(), z_)
        confirmed_ = {"e": False, "f": False}       # this axis already moved the RIGHT way in this grasp
        for k in range(min(SERVO_STEPS, 3) if rnd == 3 else SERVO_STEPS):   # 20:30 user: Round 3 faster -> max 3 steps
            if "f" not in z_ or in_win(z_):
                break
            mm_per_gap = OBJ_W_MM.get(o["size"], 30.0) / max(z_["w"], 0.2)
            Tq = kin.fk(mv.q); xh = Tq[:3, 0].copy(); xh[2] = 0.0; xh /= max(1e-6, np.linalg.norm(xh))
            yh = np.array([-xh[1], xh[0], 0.0])
            sg = arms[a].setdefault("along_sign", ALONG_SIGN0)
            fs = (arms[a].get("finger_sign") or 1.0) * arms[a].setdefault("servo_e_sign", 1.0)   # servo-only flip
            horiz = abs(z_["e"]) > SERVO_WIN_E or not SERVO_WIN_F[0] <= z_["f"] <= SERVO_WIN_F[1]
            if horiz:
                e_mm = z_["e"] * mm_per_gap / sc["e"] if abs(z_["e"]) > SERVO_WIN_E / 2 else 0.0
                f_mm = (z_["f"] - SERVO_TGT_F) * mm_per_gap / sc["f"] if not SERVO_WIN_F[0] <= z_["f"] <= SERVO_WIN_F[1] else 0.0
                if abs(z_["e"]) > 0.6 or not -1.0 <= z_["f"] <= 0.6:   # 17:05: wrong object / detection (gap units); the old
                    log_.append({"k": k, "stop": f"implausible e {z_['e']:+.2f} f {z_['f']:+.2f}"}); break   # 45 mm mm-estimate cap
                # quit 11/19 live 17:00 before any move (mm_per_gap from a small-looking object inflates the estimate) -> clip + measure
                e_mm = float(np.clip(e_mm, -SERVO_STEP_MM, SERVO_STEP_MM)); f_mm = float(np.clip(f_mm, -SERVO_STEP_MM, SERVO_STEP_MM))
                d = -fs * e_mm * xh + sg * f_mm * yh
                what = f"across {e_mm:+.1f} / along {f_mm:+.1f} mm"
            else:                                                # centred and deep enough, object looks small = too high
                if not down_ok or down_mm + SERVO_DOWN_STEP_MM > SERVO_DOWN_MAX_MM + 1e-6:
                    log_.append({"k": k, "stop": "down limit"}); break
                d = np.array([0.0, 0.0, -SERVO_DOWN_STEP_MM]); what = f"down {SERVO_DOWN_STEP_MM:.1f} mm"
            q_n, e_ik = kin.ik(Tq[:3, 3] + d, mv.q, down=False, axis=Tq[:3, 2])
            if e_ik > 3.0:
                log_.append({"k": k, "stop": f"no IK ({what})"}); break
            if DRY:
                log_.append({"k": k, "dry": what}); break
            q_prev = np.asarray(mv.q, float).copy(); z0 = z_
            if not horiz and base_ is None:
                base_ = np.mean([(mv.read(), np.abs(np.asarray(mv.load, float)).copy())[1] for _ in range(3)], axis=0)
            mv.move(q_n, settle_s=0.3)
            if not horiz:
                qm_ = mv.read(); ld_ = np.abs(np.asarray(mv.load, float))
                dl_ = float((ld_ - base_)[[1, 2, 3]].max()); lag_ = float(np.abs(np.asarray(q_n) - qm_)[[1, 2]].max())
                if dl_ > FIXED_JAW_TOUCH_LOAD or lag_ > FIXED_JAW_TOUCH_ERR_DEG:
                    mv.move(q_prev, settle_s=0.2); down_ok = False      # touched the table/object: back up, no more down
                    log_.append({"k": k, "touch": f"load +{dl_:.0f} %, lag {lag_:.1f} deg -> back up"})
                    print(f"  [{a}] servo: TOUCH on the way down (load +{dl_:.0f} %, lag {lag_:.1f} deg) -> back up", flush=True)
                    continue
                down_mm += SERVO_DOWN_STEP_MM
            w_img = cam.fresh(f"{a}_wrist", settle_frames=1)
            z_ = grasp_zone(w_img, o.get("colour"), gdir / f"{tag}_servo{k + 1}.jpg")
            rec["zone"].append(z_)
            flipped_now = False
            if horiz and "f" in z_:                              # measure: how far did the image move vs predicted?
                for ax, cmd in (("e", e_mm), ("f", f_mm)):
                    if abs(cmd) < 1.0:
                        continue
                    pred_d = cmd * sc[ax] / mm_per_gap                     # gap units this step should have removed
                    real_d = (z0[ax] - z_[ax])                             # gap units it actually removed
                    ratio = real_d / pred_d * sc[ax] if abs(pred_d) > 1e-6 else sc[ax]
                    wrong_now = ratio < -0.2 and abs(real_d) > 0.04
                    if ratio > 0.2 and abs(real_d) > 0.04:
                        confirmed_[ax] = True
                    if wrong_now and confirmed_[ax]:
                        continue                         # this axis already worked this grasp: a bad LOOK, not a sign
                    if wrong_now and ax == "f":                             # wrong way along: flip this arm's sign
                        arms[a]["along_sign"] = -sg; ratio = -ratio; flipped_now = True
                        print(f"  [{a}] servo: along went the wrong way -> sign flipped for this arm", flush=True)
                    if wrong_now and ax == "e":
                        arms[a]["servo_e_sign"] = -arms[a]["servo_e_sign"]; ratio = -ratio; flipped_now = True
                        print(f"  [{a}] servo: across went the wrong way -> grip side flipped for this arm", flush=True)
                    sc[ax] = float(np.clip(0.5 * sc[ax] + 0.5 * ratio, 0.4, 2.5))
            log_.append({"k": k, "move": what, "zone": {kk: z_.get(kk) for kk in ("e", "f", "w")}, "scale": dict(sc)})
            print(f"  [{a}] servo {k + 1}: {what} -> {z_.get('why')}"
                  + (f" (e {z_['e']:+.2f} f {z_['f']:+.2f} w {z_['w']:.2f})" if "f" in z_ else ""), flush=True)
            d_now = dist_(z_)
            if d_now < best_[0] - 1e-6:
                best_ = (d_now, np.asarray(mv.q, float).copy(), z_)
            elif d_now > best_[0] + 0.3:                              # clearly worse than the best pose seen
                if flipped_now and not DRY:                           # it was the sign: back to the best pose, go on
                    mv.move(best_[1], settle_s=0.3); z_ = best_[2]
                    continue
                break                                                 # a bad look on a confirmed axis: stop here
        if dist_(z_) > best_[0] + 1e-6 and not DRY:                    # end at the BEST pose seen (never worse than the start)
            mv.move(best_[1], settle_s=0.3); z_ = best_[2]
            log_.append({"back_to_best": {kk: z_.get(kk) for kk in ("e", "f", "w")}})
            print(f"  [{a}] servo: back to the best pose ({z_.get('why')})", flush=True)
        ok_ = in_win(z_)
        rec["servo_in_window"] = ok_
        print(f"  [{a}] servo: {'IN the demo window' if ok_ else 'not in the window -> old rule decides'}"
              + (f" after {len([l for l in log_ if 'move' in l])} steps" if log_ else ""), flush=True)
        return z_

    def stand_up(a):
        """13:20 user: from rest, first STAND UP (park pose, high, gripper down) slowly, then go for the object."""
        mv = arms[a]["mv"]; qs = execute.stand_q(arms[a]["rest"], cal[a])
        if qs is None:
            print(f"  [{a}] stand up: no standing pose -> old approach", flush=True); return
        tz_ = execute.table_z(cal[a]); q0 = np.asarray(mv.q, float)
        path_ = [q0 + (qs - q0) * t_ for t_ in np.linspace(0, 1, 25)[1:]]
        low_ = min(kin.fk_xyz(q_)[2] - tz_ for q_ in path_)
        if low_ < 120:
            print(f"  [{a}] stand up: path dips to {low_:.0f} mm -> skipped", flush=True); return
        arms[a]["status"] = "standing up"
        if check_events: ros.event("phase", arm=a, phase="stand up", object=None, bin=None, style=None)
        mv.set_clip(execute.BASE_CLIP_DEG); mv.cap = None
        mv.follow(path_, peak_deg_s=execute.STAND_DEG_S); mv.move(qs, settle_s=0.15)
        print(f"  [{a}] stood up (tip {kin.fk_xyz(qs)[2] - tz_:.0f} mm over the table, lowest on the way {low_:.0f})", flush=True)

    def run(a, o, bp, plan=None):
        from_rest = arms[a]["at_rest"]
        centre_job = ONION and len(names) == 2 and abs(side(a, o["u"], o["v"])) < CENTRE_PX
        if centre_job:                                  # 13:35 user: first arm to ask gets the centre; told to the other
            info["centre_owner"] = a                    # (single dispatcher thread: no race); ROS event for the log/feedback
            print(f"  [{a}] CENTRE TOKEN claimed for {o['id']} (other arm keeps away from the centre line)", flush=True)
            if check_events: ros.event("centre", arm=a, state="claimed", object=o["id"])
        ticket_ = None
        if CROSS_TICKET and len(names) == 2:              # 18:35 user: a TICKET for every job into the other arm's half
            why_ = []
            if side(a, o["u"], o["v"]) < -LINE_TOL_PX:
                why_.append(f"object {o['id']} on its side")
            if side(a, bp[0], bp[1]) < -LINE_TOL_PX:
                why_.append("handover spot" if info["handoff"].get((a, o["tid"])) is not None else f"{_dest(o, rnd)} bin")
            if why_:
                info["ticket_n"] = info.get("ticket_n", 0) + 1
                b_arm_ = next(n_ for n_ in names if n_ != a)
                ticket_ = {"n": info["ticket_n"], "arm": a, "into": b_arm_, "object": o["id"], "why": why_, "t0": time.time(),
                           "other_status": arms[b_arm_].get("status")}
                info.setdefault("tickets", {})[a] = ticket_
                info.setdefault("ticket_log", []).append(dict(ticket_))
                print(f"  TICKET #{ticket_['n']} OPEN: {a} -> {b_arm_}'s half for {o['id']} ({', '.join(why_)}); "
                      f"{b_arm_} is: {ticket_['other_status']}", flush=True)
                if check_events:
                    ros.event("cross_ticket", state="open", n=ticket_["n"], arm=a, into=b_arm_, object=o["id"], why=why_)

        def wrap():
            try:
                if execute.STAND_UP and from_rest and not DRY:
                    stand_up(a)
                job(a, o, bp, plan)
            except KeyboardInterrupt:
                pass
            except Exception as e:
                if ros_round:
                    st.update(quit=True, preserve_pose=True)
                    ros.event("fault", detail=str(e))
                import traceback; traceback.print_exc(); print(f"  [{a}] job error: {e}", flush=True)
            finally:
                if centre_job and info.get("centre_owner") == a:
                    info["centre_owner"] = None
                    print(f"  [{a}] CENTRE TOKEN released", flush=True)
                    if check_events: ros.event("centre", arm=a, state="released", object=o["id"])
                if ticket_ is not None and info.get("tickets", {}).get(a) is ticket_:
                    info["tickets"][a] = None
                    print(f"  TICKET #{ticket_['n']} CLOSED: {a} back from {ticket_['into']}'s half "
                          f"({time.time() - ticket_['t0']:.1f} s)", flush=True)
                    if check_events:
                        ros.event("cross_ticket", state="closed", n=ticket_["n"], arm=a, into=ticket_["into"],
                                  object=o["id"], seconds=round(time.time() - ticket_["t0"], 1))
                arms[a]["claim"] = None; arms[a]["job"] = None
                arms[a]["status"] = "idle (above the last bin)" if not arms[a]["at_rest"] else "idle (rest)"
        arms[a]["claim"] = {"tid": o["tid"], "u": o["u"], "v": o["v"], "bu": bp[0], "bv": bp[1]}
        arms[a]["at_rest"] = False
        t = threading.Thread(target=wrap, daemon=True); arms[a]["job"] = t; t.start()

    def go_rest(a):
        def wrap():
            try:
                if not DRY:
                    try:
                        home(a)
                    except execute.Contact as e:          # never let a guard stop kill the arm thread
                        print(f"  [{a}] rest move stopped by guard: {e} -> backing off, staying put", flush=True)
                        try: arms[a]["mv"].back_off()
                        except execute.Contact: pass
            finally:
                arms[a]["job"] = None; arms[a]["status"] = "idle (rest)"
        arms[a]["at_rest"] = True; arms[a]["status"] = "going to rest"
        t = threading.Thread(target=wrap, daemon=True); arms[a]["job"] = t; t.start()

    # ---------------------------------------------------------------- DECLUSTER (opt-in CHAND_DECLUSTER=1, user 09:25)
    # Push plans are computed in the planner pool (decluster_plans: clusters on this arm's side -> best legal push ->
    # straight IK path), at most one request per arm per world look. A plan is used only if every cluster member is
    # still where it was (< 8 px) and it was seen AFTER the last push on that cluster (one push per cluster per look).
    dc = {"n": 0, "tries": {}, "pushed_t": {}, "fut": {}, "plan": {}, "said": {}, "after": {}}
    info["decluster"] = []

    def decluster_request(a, objs, bins):
        f_ = dc["fut"].get(a)
        if f_ is not None:
            if not f_[1].done():
                return
            dc["fut"].pop(a)
            try:
                _, res_, err_ = f_[1].result()
            except Exception as e_:
                res_, err_ = None, f"planner crashed: {e_}"
            if err_:
                print(f"  [{a}] DECLUSTER planning failed: {err_}", flush=True)
            dc["plan"][a] = (f_[0], res_ or [])
            for r_ in res_ or []:
                if r_.get("cand") is None and dc["said"].get((a, r_["key"])) != r_["why"]:
                    dc["said"][(a, r_["key"])] = r_["why"]
                    print(f"  [{a}] DECLUSTER: cluster ({', '.join(map(str, r_['members']))}) not pushable: {r_['why']}", flush=True)
        ft = getattr(world, "frame_t", None)
        if dc["n"] >= DECLUSTER_MAX or ft is None or (a in dc["plan"] and dc["plan"][a][0] >= ft):
            return
        now_ = time.time()
        lite = [{k_: o_.get(k_) for k_ in ("tid", "id", "u", "v", "box", "contour", "size")} for o_ in objs
                if o_.get("contour") is not None and now_ - o_.get("seen", now_) <= 2.0]
        skip = {k_ for k_, n_ in dc["tries"].items() if n_ >= DECLUSTER_TRIES} | \
               {k_ for k_, t_ in dc["pushed_t"].items() if ft <= t_}
        avoid = []
        for b_ in names:
            c_ = arms[b_]["claim"]
            if b_ != a and c_ is not None:
                avoid += [(c_["u"], c_["v"], CLAIM_PX), (c_["bu"], c_["bv"], CLAIM_PX)]
        two = len(names) == 2
        if BIN_FALLBACK:                                     # remembered bins count too (never push toward a hidden bin)
            bins = {**BIN_MEM, **bins}
        args = (ft, lite, {c_: {"contour": b_["contour"]} for c_, b_ in bins.items() if b_.get("contour") is not None},
                cal[a], mid.copy() if two else None, nrm.copy() if two else None, -1.0 if a == "right" else 1.0,
                list(skill["grasp"]["q_deg"]), has3d[a], skip, avoid)
        dc["fut"][a] = (ft, planner.submit(_decluster_worker, args))

    def decluster_next(a, objs):
        """The arm's newest usable push plan, or None."""
        if dc["n"] >= DECLUSTER_MAX or a not in dc["plan"]:
            return None
        ft_p, res_ = dc["plan"][a]
        pos = {o_["tid"]: (o_["u"], o_["v"]) for o_ in objs}
        for r_ in res_:
            if r_.get("cand") is None or dc["tries"].get(r_["key"], 0) >= DECLUSTER_TRIES or ft_p <= dc["pushed_t"].get(r_["key"], 0):
                continue
            if not all(t_ in pos for t_ in r_["key"]):
                continue                                     # a member was picked / lost since: plan is stale
            o_ = r_["cand"]["obj"]
            if np.hypot(pos[o_["tid"]][0] - o_["u"], pos[o_["tid"]][1] - o_["v"]) > 8:
                continue
            if any(arms[b_]["claim"] is not None and arms[b_]["claim"]["tid"] in r_["key"] for b_ in names if b_ != a):
                continue
            return r_
        return None

    def push_job(a, r_):
        mv = arms[a]["mv"]; cd = r_["cand"]; o = cd["obj"]; key = r_["key"]
        short = lambda t_: f"t{t_}" if isinstance(t_, (int, np.integer)) else str(t_)
        members = sorted(key, key=str)
        print(f"  [{a}] DECLUSTER push {short(o['tid'])} {r_['push_mm']:.0f} mm away from cluster ({','.join(short(t_) for t_ in members)})"
              f" | {cd['turn_deg']} deg off 'outward', gap after ~{cd['gap_after_mm']:.0f} mm | push {dc['n']}/{DECLUSTER_MAX},"
              f" try {dc['tries'][key]}/{DECLUSTER_TRIES} on this cluster", flush=True)
        rec = {"arm": a, "tid": o["tid"], "obj": o.get("id"), "cluster": [str(t_) for t_ in members], "push_mm": r_["push_mm"],
               "start_px": [round(v_) for v_ in cd["start_px"]], "end_px": [round(v_) for v_ in cd["end_px"]],
               "obj_end_px": [round(v_) for v_ in cd["obj_end_px"]], "start_mm": r_["start_mm"], "end_mm": r_["end_mm"],
               "gap_after_mm": cd["gap_after_mm"], "turn_deg": cd["turn_deg"], "n": dc["n"], "try": dc["tries"][key],
               "t_start": round(time.time() - info["t0"], 1), "dry": DRY}
        if check_events:
            ros.event("decluster", **rec)
        arms[a]["status"] = f"DECLUSTER push {o.get('id')}"
        zone = needs_zone(a, [cd["start_px"], cd["end_px"], cd["obj_end_px"]])
        blocked = False
        try:
            if DRY:
                time.sleep(2.0)
            else:
                if zone:
                    arms[a]["status"] = "DECLUSTER: waiting for the shared middle area"
                    while not ZONE.acquire(timeout=0.2):
                        if st["quit"]: raise KeyboardInterrupt
                try:
                    execute.push_object(mv, cal[a], r_["push"], step=lambda n_: arms[a].update(status=f"DECLUSTER {o.get('id')}: {n_}"))
                finally:
                    if zone:
                        try: ZONE.release()
                        except RuntimeError: pass
            rec["result"] = "pushed"
        except execute.Contact as e:                  # guard: blocked -> back out the way it came, like a pick
            rec["result"] = f"contact stop: {e}"
            try:
                mv.back_off()
            except execute.Contact as e2:
                blocked = True
                rec["result"] += f"; blocked again backing off: {e2}"
                if ros_round:
                    st.update(quit=True, preserve_pose=True)
                else:
                    st["pause"] = True
                arms[a]["status"] = f"PAUSED: {a} arm blocked twice during a push ({e2.joint}). Free it, then SPACE"
        if not DRY and not blocked and not st["quit"]:
            arms[a]["status"] = "DECLUSTER done -> clearing the view, re-looking"
            try:
                home(a); arms[a]["at_rest"] = True
            except execute.Contact:
                pass
        t_clear = time.time()
        dc["pushed_t"][key] = dc["after"][a] = t_clear + 1.0   # frame_t = end of a ~0.5 s SAM look: only looks started after the push count
        while not DRY and time.time() - t_clear < 3.0 and getattr(world, "frame_t", 0) < t_clear + 0.2:
            time.sleep(0.1)                           # a fresh SAM look with the arm out of the view
        rec["t_job"] = round(time.time() - info["t0"] - rec["t_start"], 1)
        info["decluster"].append(rec)
        print(f"  [{a}] DECLUSTER {short(o['tid'])}: {rec['result']} ({rec['t_job']} s)", flush=True)

    def run_push(a, r_):
        def wrap():
            try:
                push_job(a, r_)
            except KeyboardInterrupt:
                pass
            except Exception as e:
                if ros_round:
                    st.update(quit=True, preserve_pose=True)
                    ros.event("fault", detail=f"decluster: {e}")
                import traceback; traceback.print_exc(); print(f"  [{a}] decluster job error: {e}", flush=True)
            finally:
                arms[a]["claim"] = None; arms[a]["job"] = None
                arms[a]["status"] = "idle (rest)" if arms[a]["at_rest"] else "idle"
        cd = r_["cand"]
        dc["n"] += 1; dc["tries"][r_["key"]] = dc["tries"].get(r_["key"], 0) + 1     # counted here (dispatcher thread)
        arms[a]["claim"] = {"tid": cd["obj"]["tid"], "u": cd["obj"]["u"], "v": cd["obj"]["v"], "bu": cd["obj_end_px"][0], "bv": cd["obj_end_px"][1]}
        arms[a]["at_rest"] = False
        t = threading.Thread(target=wrap, daemon=True); arms[a]["job"] = t; t.start()

    if DECLUSTER:
        print(f"DECLUSTER ON (user 09:25): order {DECLUSTER_ORDER}, gap < {perceive.DECLUSTER_GAP_MM:.0f} mm = cluster, push "
              f"{DECLUSTER_PUSH_MM:.0f} mm at {execute.PUSH_LOW_MM:.0f} mm over the table, <= {execute.PUSH_DEG_S:.0f} deg/s, "
              f"max {DECLUSTER_MAX} pushes, {DECLUSTER_TRIES} per cluster", flush=True)

    # ---------------------------------------------------------------- dispatcher
    world.start(min_period=1.0)

    # VLM WATCHDOG (user 2026-11-22: "VLM every 2 s to make sure all is okay"): Qwen looks at the top camera every
    # WATCH_S and answers one yes/no question (gripper pushing/knocking a bin or block?). Phase 1 = LOG ONLY + photo
    # (logs/watchdog/), so its accuracy can be checked before it is allowed to pause the arms (CHAND_WATCH_PAUSE=1).
    WATCH_S = 2.0
    watch = {"yes": 0, "asked": 0, "last": None}
    def watchdog():
        wdir = HERE / "logs" / "watchdog"; wdir.mkdir(parents=True, exist_ok=True)
        while not st["quit"]:
            t0_ = time.time()
            if not st["pause"] and not DRY:
                try:
                    img_ = cam.fresh("top", settle_frames=0)
                    ans = perceive.vlm_yesno(img_, perceive.WATCH_Q)
                    watch["asked"] += 1; watch["last"] = ans
                    if ans:
                        watch["yes"] += 1
                        tag = time.strftime("%H%M%S")
                        cv2.imwrite(str(wdir / f"{tag}_yes.jpg"), img_)
                        print(f"  WATCHDOG {tag}: Qwen says a gripper is pushing/knocking something "
                              f"(arms: {[arms[x]['status'] for x in names]})", flush=True)
                        if os.environ.get("CHAND_WATCH_PAUSE") == "1":
                            st["pause"] = True
                except Exception as e_:
                    print("  watchdog error:", e_, flush=True)
            time.sleep(max(0.1, WATCH_S - (time.time() - t0_)))
    # 2026-11-22 test on labelled frames: best question flagged the bad frame but also 3/6 normal frames -> OFF by default
    if os.environ.get("CHAND_WATCH") == "1":
        threading.Thread(target=watchdog, daemon=True).start()
    if DRY and os.environ.get("CHAND_AUTOSTART") == "1":
        st["pause"] = False                         # dry runs only: no SPACE needed (nothing moves)
    if ros_round:
        ros.event("ready", waiting=bool(st["pause"]), dry=DRY)
    while st["pause"] and not st["quit"]:
        ui("SPACE = START (timer starts)"); time.sleep(0.05)
    info["t0"] = time.time(); idle_since = None
    # PLAN FIRST (user 2026-11-22): know every bin's colour + side before moving, then say where each object goes
    t_b = time.time()
    def _ready():
        o_, b_ = world.snapshot()
        return len(b_) >= 4 and o_ and all(x["shape"] and (rnd == 1 or x["verified"]) for x in o_)
    while not st["quit"] and time.time() - t_b < 12.0 and not _ready():
        ui("looking: all 4 bins + every object's shape ..."); time.sleep(0.2)
    objs0, bins0 = world.snapshot()
    print("BINS: " + ", ".join(f"{c_} at px ({b_['u']:.0f},{b_['v']:.0f}) = {'RIGHT' if side('right', b_['u'], b_['v']) >= 0 else 'LEFT'} arm's side"
                               for c_, b_ in sorted(bins0.items())) + (f"   MISSING: {sorted(set(SHAPE_BIN.values()) - set(bins0))}" if len(bins0) < 4 else ""), flush=True)
    for o_ in sorted(objs0, key=lambda o_: o_["u"]):
        dest_ = _dest(o_, rnd); b_ = bins0.get(dest_)
        own = "right" if side("right", o_["u"], o_["v"]) >= 0 else "left"
        if b_ is None:
            how = f"-> {dest_} bin NOT SEEN (waits)"
        else:
            bside = "right" if side("right", b_["u"], b_["v"]) >= 0 else "left"
            band = abs(side("right", o_["u"], o_["v"])) < MID_MARGIN_PX
            how = f"-> {dest_} bin: {own} arm drops it straight in" if bside == own else \
                  (f"-> {dest_} bin: in the SHARED BAND, the {bside} arm picks it directly" if band else
                   f"-> {dest_} bin on the {bside} side: {own} arm HANDS IT OVER, then {bside} arm bins it")
        print(f"  PLAN {o_['id']} ({o_.get('shape')}, {o_['size']}) on the {own} side {how}", flush=True)
    try:
        while not st["quit"]:
            ui()
            if time.time() - info["t0"] > max_s or (max_jobs and len(info["log"]) >= max_jobs):
                break
            if MAX_PER_ARM and all(n_jobs(a_) >= MAX_PER_ARM and arms[a_]["job"] is None for a_ in names):
                print(f"  TEST LIMIT: {MAX_PER_ARM} pick(s) per arm done -> round ends", flush=True)
                break
            if st["pause"]:
                time.sleep(0.05); continue
            objs, bins = world.snapshot()
            bins = lock_bins(bins)
            collect_plans()
            if time.time() - info.get("stat_t", 0) > 10:                 # status line for the log every 10 s
                info["stat_t"] = time.time()
                print(f"  [t {time.time() - info['t0']:.0f}s] " + " | ".join(f"{n}: {arms[n]['status']}" for n in names)
                      + f" | assist {info['assist']} req {info['assist_req']} | objs {[(o_['id'], o_['verified']) for o_ in objs]}", flush=True)
            for a in names:
                if arms[a]["job"] is not None:
                    choose(a, objs, bins)              # busy: keep its next plans coming
                    continue
                if MAX_PER_ARM and n_jobs(a) >= MAX_PER_ARM:
                    if not arms[a]["at_rest"]:
                        go_rest(a)
                    arms[a]["status"] = f"done ({MAX_PER_ARM} test pick)"
                    continue
                if info["assist"] not in (None, a) or info["assist_req"] not in (None, a):
                    if not arms[a]["at_rest"]:
                        go_rest(a)                     # the other arm is (about to be) across the border: wait at home
                    arms[a]["status"] = "home: waiting while the other arm hands over"
                    continue
                if DECLUSTER and DECLUSTER_ORDER == "staged":
                    # user 10:45: 1) lone objects near this arm first (not next to a bin), 2) then break clusters
                    c = choose(a, objs, bins, only=lambda o_: lone_free(o_, objs, bins))
                    if c is not None:
                        run(a, c[1], c[2], c[3]); idle_since = None
                        continue
                    if dc["n"] < DECLUSTER_MAX:
                        decluster_request(a, objs, bins)
                        r_ = decluster_next(a, objs)
                        if r_ is not None:
                            run_push(a, r_); idle_since = None
                            continue
                        w_ = dc["after"].get(a)
                        if (a not in dc["plan"] or (w_ is not None and dc["plan"][a][0] < w_)) and time.time() - (w_ or info["t0"]) < 8.0:
                            arms[a]["status"] = "DECLUSTER: looking for clusters"
                            continue
                elif DECLUSTER and DECLUSTER_ORDER == "first" and dc["n"] < DECLUSTER_MAX:
                    # user 09:25: break clusters on this arm's side BEFORE picking; at the round start and after each
                    # push the arm waits (max 8 s) for a push plan made from a fresh look
                    decluster_request(a, objs, bins)
                    r_ = decluster_next(a, objs)
                    if r_ is not None:
                        run_push(a, r_); idle_since = None
                        continue
                    w_ = dc["after"].get(a)
                    if (a not in dc["plan"] or (w_ is not None and dc["plan"][a][0] < w_)) and time.time() - (w_ or info["t0"]) < 8.0:
                        arms[a]["status"] = "DECLUSTER: looking for clusters"
                        continue
                c = choose(a, objs, bins)
                if c is None and arms[a]["status"].startswith("home: waiting"):
                    arms[a]["status"] = "idle (rest)" if arms[a]["at_rest"] else "idle"
                if c is not None:
                    run(a, c[1], c[2], c[3]); idle_since = None
                elif (DECLUSTER and DECLUSTER_ORDER == "last" and dc["n"] < DECLUSTER_MAX
                      and not any(k_[0] == a for k_ in plan_futs)):
                    decluster_request(a, objs, bins)  # nothing pickable for this arm now: break a cluster instead
                    r_ = decluster_next(a, objs)
                    if r_ is not None:
                        run_push(a, r_); idle_since = None
                    elif not arms[a]["at_rest"]:
                        go_rest(a)
                elif not arms[a]["at_rest"]:
                    # nothing for this arm right now: leave the view (the other arm / camera may need it)
                    go_rest(a)
            waiting = [o for o in objs if o["shape"] is None or (rnd > 1 and not o["verified"] and o["shape_src"] != "unsure x3")]
            waiting += list(plan_futs)
            if all(arms[a]["job"] is None and arms[a]["at_rest"] for a in names) and not waiting:
                idle_since = idle_since or time.time()
                if time.time() - idle_since > 4.0:
                    left = [o["id"] for o in objs]
                    ui(f"DONE: nothing pickable left ({len(left)} left alone: {left}) -> declare completion")
                    info["done_t"] = info["done_t"] or round(time.time() - info["t0"], 1)
                    if BIN_FALLBACK and not objs:            # user 07:25: keep working until the TABLE is empty, then stop
                        ui("TABLE EMPTY: every object is in a bin -> round over")
                        break
            time.sleep(0.1)
    finally:
        st["quit"] = True; world.stop(); planner.shutdown(wait=False, cancel_futures=True)
        for a in names:
            if arms[a]["job"] is not None: arms[a]["job"].join(timeout=60)
        if not DRY and not (ros_round and (st.get("preserve_pose") or any(arms[a]["job"] for a in names))):
            for a in names:
                try:
                    mv = arms[a]["mv"]; mv.hold = None
                    if np.abs(mv.read() - arms[a]["rest"]).max() > 3: execute.go_home_safe(mv, arms[a]["rest"], cal[a])
                except Exception as e:
                    print(f"{a} final rest move failed: {e}", flush=True)
                try: mv.f.disconnect()
                except Exception: pass
        el = time.time() - (info["t0"] or time.time())
        try:
            for o_ in world.snapshot()[0]:
                print(f"  left on table: {o_['id']} px ({o_['u']},{o_['v']}) shape {o_.get('shape')} ({o_.get('shape_src')}, "
                      f"verified {o_.get('verified')}, fast {o_.get('shape_fast')}) tries {info['failed'].get(o_['tid'], 0)} "
                      f"side R {side('right', o_['u'], o_['v']):.0f}", flush=True)
            print("  world stats:", world.stats, flush=True)
        except Exception as e_:
            print("  table dump failed:", e_, flush=True)
        if not DRY:                                       # SELF-MAINTAINING CALIBRATION (autocal.py): no user session
            for a_ in names:
                try:
                    autocal.refit(a_, say=lambda m_: print(m_, flush=True))
                except Exception as e_:
                    print(f"  autocal {a_} failed: {e_}", flush=True)
        out = HERE / "logs" / time.strftime(f"g1_round{rnd}_%Y%m%d_%H%M%S{'_dry' if DRY else ''}.json")
        json.dump({"round": rnd, "arms": names, "dry": DRY, "elapsed_s": round(el, 1), "done_t": info["done_t"],
                   "binned": info["binned"], "points_if_correct": info["points"], "jobs": info["log"], "decluster": info.get("decluster", []), "tickets": info.get("ticket_log", []),
                   "world_stats": world.stats, "plans": {"ok": sum(v[0] is not None for v in plans.values()),
                   "failed": sum(v[0] is None for v in plans.values())}}, open(out, "w"), indent=1, default=str)
        try:
            print("grasp lessons written:", BRAIN.lessons(), flush=True)
        except Exception as e_:
            print("grasp lessons failed:", e_, flush=True)
        print(f"GAME 1 ROUND {rnd} END: binned {len(info['binned'])}, points if all correct {info['points']}, "
              f"{el:.0f} s. Log: {out}", flush=True)
        if ros_round:
            ros.event("summary", dry=DRY, verified_deliveries=0 if DRY else len(info["binned"]),
                      simulated_deliveries=len(info["binned"]) if DRY else 0,
                      attempts=len(info["log"]), report=str(out), fault=bool(st.get("preserve_pose")))
        try: root.destroy()
        except Exception: pass
        cam.stop()


if __name__ == "__main__":
    g1_main() if "--g1" in ARGS else main()
