"""M4 teach-once. Record ONE leader demo (pick a red rock -> drop in the red bin -> back to rest),
then extract the skill and ask Muse Spark for the rule.

  python teach.py              record (window: SPACE teleop on/off, R start/stop recording, Q quit)
  python teach.py --process    re-process the last recording (no robot)
  add --dry to print the Spark prompt instead of sending it

Start AND end the recording with the arm at rest, out of the top cam view (the first and last frames
are the before/after scene).
"""
import json, sys, time, base64
from pathlib import Path
import cv2, numpy as np
import kin, perceive, brain

HERE = Path(__file__).parent
REC = HERE / "recordings"
J = [f"{j}.pos" for j in kin.JOINTS]
# 28 Nov: --arm right|left and --grasps (GRASP MEASUREMENT: N teleop pick+drops -> where YOUR jaws were vs the object,
# judged by the SAME grasp-zone check the robot uses; writes recordings/grasps_*/grasps.json only, never skill.json)
ARM = "left" if "--arm" in sys.argv and sys.argv[sys.argv.index("--arm") + 1] == "left" else "right"
GRASPS = "--grasps" in sys.argv
LEADER_PORT, ARM_ID = {"right": ("/dev/ttyLeaderRight", "thumbi_right"), "left": ("/dev/ttyLeaderLeft", "thumbi_left")}[ARM]
WRIST_CAM = {"right": "/dev/v4l/by-path/platform-3610000.usb-usb-0:4.1.3:1.0-video-index0",
             "left": "/dev/v4l/by-path/platform-3610000.usb-usb-0:4.1.4:1.0-video-index0"}[ARM]


def _cam(path):
    c = cv2.VideoCapture(path, cv2.CAP_V4L2)
    c.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG")); c.set(3, 640); c.set(4, 480)
    return c


def record():
    import tkinter as tk
    from PIL import Image, ImageTk
    from lerobot.teleoperators.so_leader import SOLeader, SOLeaderTeleopConfig
    import two_arm
    follower = two_arm.connect(ARM)                  # refuses a port <-> calibration mismatch
    leader = SOLeader(SOLeaderTeleopConfig(port=LEADER_PORT, id=ARM_ID))
    leader.connect(calibrate=False)
    top, wrist = _cam(perceive.TOP_CAM), _cam(WRIST_CAM)
    root = tk.Tk(); root.title("chand teach"); panel = tk.Label(root); panel.pack()
    keys = []
    root.bind("<Key>", lambda e: keys.append(e.char.lower() if e.char else ""))
    root.protocol("WM_DELETE_WINDOW", lambda: (print("window closed", flush=True), keys.extend(["q", "q"])))
    teleop, rec, rows, frames, wframes = False, False, [], [], []
    msg = "PAUSED: match leader to follower, SPACE. Arm at rest, then R to start recording"
    REC.mkdir(exist_ok=True)
    out = REC / time.strftime(f"grasps_{ARM}_%H%M%S" if GRASPS else "demo_%H%M%S")
    qt = [0.0, False]
    takes = []                                # 28 Nov (user: "re-record"): every R..R is its own take; X discards
    tops, wrists, n_loop = [], [], 0          # --grasps: JPEGs at ~10 Hz (a 2-min set of raw frames would be ~3 GB)
    root.title(f"chand teach: {ARM.upper()} arm" + (" - GRASP MEASUREMENT" if GRASPS else ""))
    t0 = None
    try:
        while True:
            act = leader.get_action()
            if teleop:
                follower.send_action(act)
            ok, f = top.read()
            ok2, w = wrist.read()
            obs = follower.get_observation()
            if rec:
                rows.append([time.time() - t0] + [obs[k] for k in J] + [obs["gripper.pos"], act["gripper.pos"]])
                if GRASPS:
                    n_loop += 1
                    if n_loop % 3 == 0 or len(tops) == 0:
                        tops.append((rows[-1][0], cv2.imencode(".jpg", f)[1]))
                        if ok2: wrists.append((rows[-1][0], cv2.imencode(".jpg", w)[1]))
                else:
                    frames.append(f); wframes.append(w if ok2 else None)
            view = f.copy()
            if GRASPS and ok2:      # user 28 Nov: teleop from the camera feeds -> top | wrist side by side
                view = np.hstack([cv2.resize(view, (560, 420)), cv2.resize(w, (560, 420))])
            cv2.putText(view, f"{'REC %.1fs' % (time.time() - t0) if rec else 'not recording'} | {'teleop' if teleop else 'PAUSED'}",
                        (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255) if rec else (0, 128, 0), 2)
            cv2.putText(view, msg, (8, view.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 0, 0), 2)
            img = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(view, cv2.COLOR_BGR2RGB)))
            panel.configure(image=img); panel.image = img; root.update()
            c = keys.pop(0) if keys else ""
            if c:
                print(f"key {c!r}", flush=True)
            if GRASPS and c == "q" and rec:               # 28 Nov: Q while recording lost a whole set -> save, then quit
                c, qt[1] = "r", True
            elif GRASPS and c == "q":                      # 28 Nov: the window closed twice by a stray Q -> confirm
                if time.time() - qt[0] > 2.0:
                    qt[0] = time.time(); msg = "press Q AGAIN within 2 s to quit"; c = ""
            if c == " ":
                teleop = not teleop; msg = "teleop ON" if teleop else "PAUSED (follower holds)"
            elif GRASPS and c == "x":
                if rec:
                    rec = False; msg = "take DISCARDED (not saved). R = record again"
                elif takes:
                    import shutil
                    gone = takes.pop(); shutil.rmtree(gone, ignore_errors=True)
                    msg = f"deleted last take {gone.name}. R = record again"
                print(msg, flush=True)
            elif c == "r":
                if not rec:
                    if GRASPS:
                        out = REC / time.strftime(f"grasps_{ARM}_%H%M%S")
                    rec, t0, rows, frames, wframes = True, time.time(), [], [], []
                    tops, wrists, n_loop = [], [], 0
                    msg = ("RECORDING: grasp, lift, drop in a bin, back near rest; R = save, X = discard" if GRASPS
                           else "RECORDING: pick ONE red rock, drop it in the bin, back to rest, then R")
                else:
                    rec = False
                    out.mkdir(parents=True, exist_ok=True)
                    np.save(out / "joints.npy", np.array(rows))
                    if GRASPS:
                        for sub, lst in (("top", tops), ("wrist", wrists)):
                            (out / sub).mkdir(exist_ok=True)
                            for t_, b_ in lst:
                                (out / sub / f"{t_:08.3f}.jpg").write_bytes(b_.tobytes())
                        takes.append(out)
                        msg = f"saved take {len(takes)} ({rows[-1][0]:.1f}s). R = next take, X = delete it, Q = done"
                        print(msg, flush=True)
                        if qt[1]:
                            break
                        continue
                    cv2.imwrite(str(out / "top_first.jpg"), frames[0]); cv2.imwrite(str(out / "top_last.jpg"), frames[-1])
                    vw = cv2.VideoWriter(str(out / "top.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 30, (640, 480))
                    for fr in frames: vw.write(fr)
                    vw.release()
                    vw = cv2.VideoWriter(str(out / "wrist.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 30, (640, 480))
                    for fr in wframes:
                        if fr is not None: vw.write(fr)
                    vw.release()
                    msg = f"saved {len(rows)} steps ({rows[-1][0]:.1f}s) to {out.name}. Q to quit, R to redo"
                    print(msg, flush=True)
            elif c == "q":
                break
    finally:
        top.release(); wrist.release()
        try: root.destroy()
        except Exception: pass
        follower.disconnect(); leader.disconnect()
    return takes if GRASPS else out


def segment(D, gap=4.0, min_s=0.5):
    """Holding = the rock blocks the gripper: measured stays > commanded by `gap`. The longest such
    stretch is the carry. Works whether the gripper starts open or closed.
    D columns: t, 5 joints, gripper(meas), gripper(cmd)."""
    t, g, gc = D[:, 0], D[:, 6], D[:, 7]
    hold = (g - gc) > gap
    best, i = (0, 0), 0
    while i < len(hold):
        if hold[i]:
            j = i
            while j < len(hold) and hold[j]:
                j += 1
            if t[j - 1] - t[i] > t[best[1] - 1] - t[best[0]] if best[1] else True:
                best = (i, j)
            i = j
        else:
            i += 1
    i_closed, i_release = best
    if not i_release or t[i_release - 1] - t[i_closed] < min_s:
        raise RuntimeError("no holding stretch found (gripper never blocked by a rock)")
    i_release -= 1
    i_close = i_closed                    # walk back to where the closing began (gripper still moving down)
    while i_close > 0 and g[i_close - 1] > g[i_close] + 0.05:
        i_close -= 1
    pre = slice(max(0, i_close - 30), i_close)
    g_open = float(np.median(g[pre]))     # opening used just before the grasp
    return dict(g_open=g_open, g_min=float(g[i_closed:i_release].min()), i_close=i_close, i_closed=i_closed,
                i_release=i_release, i_open=i_release)


def process(out, dry=False):
    D = np.load(out / "joints.npy"); t = D[:, 0]; Q = D[:, 1:6]
    seg = segment(D)
    calib = perceive.load_calib()
    before = cv2.imread(str(out / "top_first.jpg")); after = cv2.imread(str(out / "top_last.jpg"))
    rocks_before, bin_mm = perceive.scene(before, calib)
    rocks_after, _ = perceive.scene(after, calib)
    q_grasp = Q[seg["i_close"]]
    tip = kin.fk(q_grasp)
    picked = min(rocks_before, key=lambda r: np.hypot(r["x_mm"] - tip[0, 3], r["y_mm"] - tip[1, 3]))
    off = [float(tip[0, 3] - picked["x_mm"]), float(tip[1, 3] - picked["y_mm"]), float(tip[2, 3] - calib["rock_top_z_mm"])]
    i_pre = int(np.searchsorted(t, t[seg["i_close"]] - 1.0))    # 1 s before closing = approach pose
    drop_tip = kin.fk_xyz(Q[seg["i_release"]])
    # carry waypoints at 5 Hz from 'closed' to release
    idx = np.arange(seg["i_closed"], seg["i_release"] + 1, 6)
    grip_hold = float(np.median(D[seg["i_closed"]:seg["i_release"], 6]))
    skill = {
        "demo": out.name, "duration_s": round(float(t[-1]), 1),
        "picked": {k: picked[k] for k in ("colour", "x_mm", "y_mm", "angle_deg")},
        "grasp": {"q_deg": q_grasp.round(2).tolist(), "tip_mm": tip[:3, 3].round(1).tolist(),
                  "tool_z": tip[:3, 2].round(3).tolist(), "offset_from_rock_top_mm": np.round(off, 1).tolist(),
                  "wrist_roll_minus_rock_angle": round(float(q_grasp[4] - picked["angle_deg"]), 1)},
        "approach_q_deg": Q[i_pre].round(2).tolist(),
        "gripper": {"open": round(seg["g_open"], 1), "closed_on_rock": round(grip_hold, 1),
                    "close_cmd": round(grip_hold - 3, 1)},   # just past the object, not 0 (overload lesson)
        "carry_q_deg": Q[idx].round(2).tolist(),
        "drop_q_deg": Q[seg["i_release"]].round(2).tolist(), "drop_tip_mm": drop_tip.round(1).tolist(),
        "rest_q_deg": Q[-1].round(2).tolist(),
        "segments_s": {k: round(float(t[v]), 2) for k, v in seg.items() if k.startswith("i_")},
        "scene_before": rocks_before, "scene_after": rocks_after, "bin_mm": bin_mm,
    }
    print(json.dumps({k: v for k, v in skill.items() if k not in ("carry_q_deg",)}, indent=1))
    skill["rule"] = ask_rule(skill, before, after, dry)
    json.dump(skill, open(HERE / "skill.json", "w"), indent=1)
    json.dump(skill, open(out / "skill.json", "w"), indent=1)
    print("rule:", json.dumps(skill["rule"], indent=1))
    return skill


def ask_rule(skill, before, after, dry):
    summary = {
        "table_before": [{"id": r["id"], "colour": r["colour"], "x_mm": r["x_mm"], "y_mm": r["y_mm"]} for r in skill["scene_before"]],
        "note": "White objects are also on the table (the colour detector only lists red ones). The red bin is the container.",
        "operator_picked": skill["picked"],
        "released_at_mm": skill["drop_tip_mm"], "red_bin_centre_mm": skill["bin_mm"],
        "red_left_on_table_after": len(skill["scene_after"]),
    }
    sys_p = ("You turn ONE human demonstration of a robot arm into a general sorting rule for a rover that will "
             "repeat the task alone. Reply with ONLY a JSON object: "
             '{"pick": {"colour": "<colour>"}, "place_in": "<container id>", "leave_alone": ["<colour>", ...], '
             '"stop_when": "<condition>", "rule_text": "<one sentence>"}')
    text = [{"type": "text", "text": "Demonstration summary (arm base frame, mm):\n" + json.dumps(summary, indent=1) +
             "\nThe images are the top camera before and after the demo."}]
    content = text
    for im in (before, after):
        ok, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 70])
        content = content + [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(buf).decode()}}]
    msgs = [{"role": "system", "content": sys_p}, {"role": "user", "content": content}]
    if dry:
        brain.chat([{"role": "system", "content": sys_p}, {"role": "user", "content": text[0]["text"] + "\n[+2 images]"}], dry=True)
        return {"pick": {"colour": "red"}, "place_in": "red_bin", "leave_alone": ["white"], "stop_when": "no red left", "rule_text": "(dry run)"}
    try:
        reply = brain.chat(msgs, tag="teach_rule", reasoning_effort="low")
    except Exception as e:  # images not accepted -> text only
        print("image call failed:", e, "-> text only")
        reply = brain.chat([msgs[0], {"role": "user", "content": text[0]["text"]}], tag="teach_rule_text", reasoning_effort="low")
    rule = brain.parse_json(reply)
    rule["source"] = "muse-spark"
    return rule


def holds(D, gap=4.0, min_s=0.5):
    """Every stretch where the object blocks the gripper (measured > commanded by gap) for >= min_s."""
    t, g, gc = D[:, 0], D[:, 6], D[:, 7]
    hold = (g - gc) > gap
    out, i = [], 0
    while i < len(hold):
        if hold[i]:
            j = i
            while j < len(hold) and hold[j]:
                j += 1
            if t[j - 1] - t[i] >= min_s:
                k = i
                while k > 0 and g[k - 1] > g[k] + 0.05:        # back to where the closing began
                    k -= 1
                out.append((k, i, j - 1))
            i = j
        else:
            i += 1
    return out


def measure(out):
    """Per grasp: the object (top camera, first frame), YOUR jaw pose at the close (FK), and the robot's own
    grasp-zone verdict on the wrist frame just before your jaws closed."""
    import json as _j
    D = np.load(out / "joints.npy"); t = D[:, 0]; Q = D[:, 1:6]
    cal = _j.loads((HERE / ("calib.json" if ARM == "right" else "calib_left.json")).read_text())
    tz = cal["rock_top_z_mm"] - cal.get("rock_height_mm", 30.0)
    tf = sorted((out / "top").glob("*.jpg")); wf = sorted((out / "wrist").glob("*.jpg"))
    wt = np.array([float(f.stem) for f in wf])
    img0 = cv2.imread(str(tf[0]))
    objs, _bins = perceive.segment_g1(img0)
    crops = []
    for o in objs:
        o["xy"] = np.array(perceive.to_mm_z(o["u"], o["v"], tz + 15.0, cal))
        a_ = np.radians(float(o.get("angle_deg") or 0.0))      # object orientation: image angle -> arm frame
        p1 = np.array(perceive.to_mm_z(o["u"] + 20 * np.cos(a_), o["v"] + 20 * np.sin(a_), tz + 15.0, cal))
        o["ang_arm"] = float(np.degrees(np.arctan2(*(p1 - o["xy"])[::-1])))
        x0, y0, x1, y1 = [int(v) for v in o["box"]] if o.get("box") is not None else (int(o["u"]) - 40, int(o["v"]) - 40, int(o["u"]) + 40, int(o["v"]) + 40)
        crops.append(img0[max(0, y0 - 15):y1 + 15, max(0, x0 - 15):x1 + 15])
    shapes = perceive.classify_shapes(crops) if crops else []
    label = sys.argv[sys.argv.index("--shape") + 1] if "--shape" in sys.argv else None
    for o, sh in zip(objs, shapes):
        o["shape"] = label or sh
    used, res = set(), []
    for n, (k, i_held, i_rel) in enumerate(holds(D)):
        T = kin.fk(Q[k]); tip = T[:3, 3]
        if tip[2] - tz > 80.0:                     # a squeeze while carrying / at the bin, not a pick from the table
            print(f"hold {n + 1}: tip {tip[2] - tz:.0f} mm above the table -> carry squeeze, not a grasp (skipped)", flush=True)
            continue
        cands = [(np.hypot(*(o["xy"] - tip[:2])), m) for m, o in enumerate(objs) if m not in used]
        d, m = min(cands) if cands else (None, None)
        o = objs[m] if m is not None else None
        if m is not None:
            used.add(m)
        r = {"n": n + 1, "t_close_s": round(float(t[k]), 2), "held_s": round(float(t[i_rel] - t[i_held]), 1),
             "q_close": Q[k].round(1).tolist(), "tip_mm": tip.round(1).tolist(), "tip_above_table_mm": round(float(tip[2] - tz), 1),
             "tool_z": T[:3, 2].round(3).tolist(), "jaw_x": T[:3, 0].round(3).tolist()}
        if o is not None:
            jaw = float(np.degrees(np.arctan2(T[1, 0], T[0, 0])))        # jaws close along tip-frame x (table projection)
            r.update(shape=o.get("shape"), jaw_minus_obj_deg=round(((jaw - o["ang_arm"]) % 180.0), 1),
                     tilt_from_vertical_deg=round(float(np.degrees(np.arccos(np.clip(-T[2, 2], -1, 1)))), 1))
            r.update(colour=o["colour"], size=o.get("size"), obj_mm=o["xy"].round(1).tolist(), obj_angle_deg=o.get("angle_deg"),
                     tip_minus_obj_mm=(tip[:2] - o["xy"]).round(1).tolist(), nearest_mm=round(float(d), 1))
            if len(wt):
                j_ = int(np.argmin(np.abs(wt - (t[k] - 0.25))))        # jaws still open, around the object
                img = cv2.imread(str(wf[j_]))
                z = perceive.grasp_zone(img, o["colour"], save=str(out / f"zone_{n + 1}.jpg"))
                r["zone"] = {kk: z.get(kk) for kk in ("ok", "e", "f", "w", "why")}
        res.append(r)
        zz = r.get("zone", {})
        print(f"grasp {n + 1}: {r.get('shape')} {r.get('size')} tilt {r.get('tilt_from_vertical_deg')} deg, jaw-vs-object {r.get('jaw_minus_obj_deg')} deg | {r.get('colour')} at {r.get('obj_mm')} | your tip-obj {r.get('tip_minus_obj_mm')} mm, "
              f"tip {r['tip_above_table_mm']} mm above table, roll {Q[k][4]:.0f} (obj angle {r.get('obj_angle_deg')}) | "
              f"robot's zone check on YOUR grasp: {zz.get('why')} (across {zz.get('e')}, along {zz.get('f')}, width {zz.get('w')})", flush=True)
    (out / "grasps.json").write_text(_j.dumps(res, indent=1, default=float))
    print(f"{len(res)} grasps -> {out / 'grasps.json'}", flush=True)
    summary()


def summary():
    """All measured grasps of this arm, per shape + size: medians the planner can copy."""
    import json as _j
    from collections import defaultdict
    G = defaultdict(list)
    for f in sorted(REC.glob(f"grasps_{ARM}_*/grasps.json")):
        for r in _j.loads(f.read_text()):
            if r.get("tip_above_table_mm", 0) <= 80.0:
                G[(r.get("shape"), r.get("size"))].append(r)
    print(f"\n=== {ARM.upper()} arm: your grasps per shape (median over demos) ===", flush=True)
    for (sh, sz), rs in sorted(G.items(), key=str):
        med = lambda k: (float(np.median([r[k] for r in rs if r.get(k) is not None])) if any(r.get(k) is not None for r in rs) else None)
        zf = [r["zone"]["f"] for r in rs if r.get("zone", {}).get("f") is not None]
        ze = [r["zone"]["e"] for r in rs if r.get("zone", {}).get("e") is not None]
        print(f"  {sh} {sz}: n={len(rs)} tip {med('tip_above_table_mm')} mm above table, tilt {med('tilt_from_vertical_deg')} deg, "
              f"jaw-vs-object {[r.get('jaw_minus_obj_deg') for r in rs]} deg, zone across {np.round(ze, 2).tolist()} "
              f"along {np.round(zf, 2).tolist()} (robot limits: across +-0.08, along -0.40..+0.10)", flush=True)


if __name__ == "__main__":
    dry = "--dry" in sys.argv
    if GRASPS and "--summary" in sys.argv:
        summary(); sys.exit(0)
    if GRASPS:
        outs = [sorted(REC.glob(f"grasps_{ARM}_*"))[-1]] if "--process" in sys.argv else record()
        for out in outs:
            if (out / "joints.npy").exists():
                measure(out)
        sys.exit(0)
    if "--process" in sys.argv:
        out = sorted(REC.glob("demo_*"))[-1]
    else:
        out = record()
    if (out / "joints.npy").exists():
        process(out, dry)
