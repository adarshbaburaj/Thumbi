#!/home/thumbi/workspaces/lerobot_v061_env/bin/python
"""Thumbi competition launcher (2026-11-24, ROS 2 / Python runtime 2026-11-28): one window, one button per game/round.

  ~/chand-tests/launcher.py      # over ssh: use `ssh -X` to get the window on your laptop; without a display it opens
                                 # on the Orin's own screen (DISPLAY=:0). Works with NO wifi (everything offline).

Runtime (Game 1 only; Game 2 / Final always run their Python scripts):
  ROS 2   one click: VLM servers (shape rounds) -> `ros2 launch thumbi_r1 round1.launch.py` -> wait for the action
          server -> send the RunRound goal (worker warms up) -> GO button (= /thumbi/start, or SPACE in plan_view).
  Python  the same ROS-mode worker logic without ROS: mission.py with CHAND_ROS_R1=1 CHAND_ROS_STDIN=1, GO / stop over
          its stdin.
Both use the 28 Nov competition profile (PROFILE below = /tmp/ros_fj_env.sh of today's runs).
STOP: cancel / "stop" -> wait for the worker to exit -> (ROS) stop the launch -> HOME both arms. Hardware e-stop = 12 V plug.
"""
import os, signal, subprocess, threading, time, json, shutil, shlex
from pathlib import Path
import urllib.request

HERE = Path(__file__).resolve().parent
PY = str(Path.home() / "workspaces/lerobot_v061_env/bin/python")
LOGS = HERE / "logs"; LOGS.mkdir(exist_ok=True)
ROS_LOGS = LOGS / "ros2"
TUNE, TUNE_GOLDEN = HERE / "tune.json", LOGS / "tune_golden_20261124.json"
MODELS = Path.home() / "chand_models"
LLAMA = Path.home() / "workspaces/llama.cpp/build/bin/llama-server"
VLM = {8090: ["-m", "qwen3vl-8b/Qwen3VL-8B-Instruct-Q8_0.gguf", "--mmproj", "qwen3vl-8b/mmproj-Qwen3VL-8B-Instruct-F16.gguf",
              "-ngl", "99", "-fa", "on", "-np", "4", "-c", "8192", "--host", "127.0.0.1", "--port", "8090"],
       8091: ["-m", "qwen3vl-4b/Qwen3VL-4B-Instruct-Q8_0.gguf", "--mmproj", "qwen3vl-4b/mmproj-Qwen3VL-4B-Instruct-F16.gguf",
              "-ngl", "99", "-fa", "on", "-np", "2", "-c", "4096", "--host", "127.0.0.1", "--port", "8091"]}
VLM_WAIT_S = 240.0
CAMS = {"top": "4.2", "right wrist": "4.1.3", "left wrist": "4.1.4"}
ARM_PORTS = {"right": "/dev/ttyFollowerRight", "left": "/dev/ttyFollowerLeft"}
#        key        button text                                  rulebook limit (s)   needs VLM
GAMES = [("g1r1", "GAME 1 · Round 1\nColour sort", 420, True),       # colour routing; VLM shapes pick the grasp style
         ("g1r2", "GAME 1 · Round 2\nShape sort", 420, True),
         ("g1r3", "GAME 1 · Round 3\nDynamic sort (moving bins)", 420, True),
         ("g2pour", "GAME 2 · Round 1\nRice pour OPTION 1 (right arm)", 120, False),   # 29 Nov: pour.py --option 1
         ("g2pour2", "GAME 2 · Round 1\nRice pour OPTION 2 (left lifts bowl)", 120, False),   # pour.py --option 2
         ("g2pour5", "GAME 2 · Round 1\nRice pour OPTION 5 (left sweeps bowl)", 120, False),   # pour.py --option 5 (Python runtime)
         ("g2fold", "GAME 2 · Round 2\nFolding (4 cloths, both arms)", 300, False),   # 29 Nov: fold_trial.py (ROS 2 or Python)
         ("final", "FINAL\nTower stacking (from the top)", 900, False)]
POUR_KEYS = {"g2pour": 1, "g2pour2": 2}   # 29 Nov: Game 2 pour buttons -> pour.py option (ROS 2 or Python runtime)
ROS_G2 = set(POUR_KEYS) | {"g2fold"}                    # Game 2 buttons with a ROS 2 runtime (fold: fold.launch.py)
G1_MAX_S = 420                  # 17:55 user: 7 min rounds (the stop button ends it earlier)
# 28 Nov competition profile = the switch set of today's live runs (/tmp/ros_fj_env.sh). Offline: no cloud, no wifi.
PROFILE = dict(CHAND_MAX_ROUND_S="420",      # 17:55 user: round_server accepts 7 min goals

    DISPLAY=":0", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", ROS_LOCALHOST_ONLY="1", CHAND_TOP_SHARE="0.75",
    CHAND_LEVEL="smart", CHAND_SHAPE_STYLE="1", CHAND_TRY_CLOSE="1", CHAND_FRONT_FIRST="1",
    CHAND_BIN_FALLBACK="1", CHAND_SPEED_RAMP="1", CHAND_IGNORE_NEIGHBOURS="1", CHAND_NEAR_DROP="1",
    CHAND_HOME_LIFT_FIRST="1", CHAND_PICK_RULES="1", CHAND_COLOUR_STRICT="1", CHAND_PROX_WATCH="1",
    CHAND_DROP_UP_OUT="1", CHAND_BIN_COMPLETE="1", CHAND_ISOLATED_FIRST="1", CHAND_SLOW_CAP_DEG_S="90",
    CHAND_DESCEND_DEG_S="35", CHAND_BIN_REACH="1",
    # 28 Nov 11:40 cleanup (user: golden grasp + fixes): FIXED_JAW and ALONG_NUDGE OFF (removed from the profile)
    CHAND_NO_MEMORY_SHIFT="1", CHAND_SAFE_CENTRE="1", CHAND_HELD_COLOUR="1",   # 12:00: ROS_LADDER off (0/7 retries held, ~8 s each)
    CHAND_NO_BLIND_DROP="1", CHAND_INDEPENDENT="1", CHAND_APPROACH_HIGH="1",
    CHAND_BIN_LOCK="1",
    # 12:00 user 'too slow' + left arm misses: background checks, along nudge back ON with the corrected sign (-1)
    CHAND_FAST_CHECKS="1", CHAND_ALONG_NUDGE="1", CHAND_ALONG_SIGN="-1",
    # 12:45 user: grip stronger, trap the object between BOTH jaws (no fixed-jaw): force 28 %, large objects open 55 %
    CHAND_GRIP_FORCE="28", CHAND_OPEN_LARGE="55",
    CHAND_FIXED_SHIFT_MM="5",
    CHAND_LYING_LOW="1", CHAND_CENTRE_FIRST="1")   # 13:10 user: lying cylinders low+side first, centre objects first   # 12:55 user: the fixed finger touched the object centre in every run -> 5 mm to the side   # 11:52: Rounds 1+2 bins fixed -> locked + fast carry
OFFLINE = dict(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", ROS_LOCALHOST_ONLY="1")
ROS_SOURCE = f"source /opt/ros/humble/setup.bash && source {shlex.quote(str(HERE / 'ros2_ws/install/ament/setup.bash'))}"
ROS_ACTION = "/thumbi/run_round"
ROS_INSTALLED = [HERE / "ros2_ws/install/ament/thumbi_r1/lib/thumbi_r1/round_server",
                 HERE / "ros2_ws/install/ament/thumbi_r1/share/thumbi_r1/launch/round1.launch.py"]
ROS_REBUILD = (f"cd {HERE / 'ros2_ws'} && source /opt/ros/humble/setup.bash && colcon build --packages-select thumbi_r1 "
               "--build-base build/ament --install-base install/ament --cmake-args -DPython3_EXECUTABLE=/usr/bin/python3")
ROS_START = ["ros2", "service", "call", "/thumbi/start", "std_srvs/srv/Trigger"]
ROS_CANCEL = ["ros2", "service", "call", f"{ROS_ACTION}/_action/cancel_goal", "action_msgs/srv/CancelGoal", "{}"]

if not os.environ.get("DISPLAY"):
    os.environ["DISPLAY"] = ":0"
    print("no DISPLAY (plain ssh): the launcher opens on the Orin's screen. Use `ssh -X` to get it on your laptop.")

import tkinter as tk
from tkinter import scrolledtext


# ---------------------------------------------------------------------- command / env builders (no side effects)
def clean_env(base=None):
    """os.environ without the robot venv / Python 3.12 leftovers (ROS runs under the system Python 3.10)."""
    env = dict(os.environ if base is None else base)
    venv = env.pop("VIRTUAL_ENV", None)
    for k in ("PYTHONPATH", "PYTHONHOME"):
        env.pop(k, None)
    if venv:
        env["PATH"] = os.pathsep.join(p for p in env.get("PATH", "").split(os.pathsep) if not p.startswith(venv))
    return env


ONE_PICK = {"value": False}    # GUI checkbox '1 pick per arm (test)' (CHAND_MAX_JOBS_PER_ARM=1)
SPEED = {"value": "fast"}       # GUI speed radio normal/fast/faster/fastest (CHAND_SPEED_LEVEL): grasp + drop stay slow
DECLUSTER = {"value": False}     # GUI checkbox 'break clusters first' (CHAND_DECLUSTER=1), read by g1_env


def g1_env(rnd, top_share, profile=True, ros=False, base=None):
    """Environment of a Game 1 run. ros=False: the mission.py worker itself (Python mode, same switches round_server
    gives it). ros=True: the `ros2 launch` process (round_server adds the worker-only switches)."""
    env = clean_env(base)
    if profile:
        env.update(PROFILE)
    env.update(OFFLINE, CHAND_TOP_SHARE=f"{top_share:.2f}", PYTHONUNBUFFERED="1", CHAND_ROUND=str(rnd))
    if DECLUSTER["value"]:                           # user 10:25: cluttered table -> break clusters first
        env.update(CHAND_DECLUSTER="1", CHAND_DECLUSTER_ORDER="staged")
    if ONE_PICK["value"]:
        env["CHAND_MAX_JOBS_PER_ARM"] = "1"
    env["CHAND_SPEED_LEVEL"] = SPEED["value"]        # user 28 Nov: travel / carry / home speed level (execute.SPEED_LEVELS)
    env["CHAND_ROS_SHAPE_VLM"] = "1"                # R2/3: routing by shape; R1 (user 10:40): shape only picks the GRASP
                                                    # style (a standing cylinder from the side), routing stays colour
    if not ros:                                      # = round_server's worker env
        env.update(CHAND_ROS_R1="1", CHAND_ROS_STDIN="1", CHAND_COMPETITION="1", CHAND_GUARD="on",
                   CHAND_NEAR_DROP=env.get("CHAND_NEAR_DROP", "0") if env.get("CHAND_BIN_FALLBACK") == "1" else "0")
    return env


def g1_python_cmd(rnd, arms, dry):
    if arms == "left":
        raise ValueError("Game 1 'left only' is not supported by mission.py (use both or right only)")
    cmd = [PY, "-B", "-u", "mission.py", "--g1", "--round", str(rnd), "--no-viz", "--offline", "--max-s", str(G1_MAX_S)]
    if arms == "right":
        cmd.append("--one-arm")
    if dry:
        cmd.append("--dry")
    return cmd


def ros_shell(args):
    """A ros2 CLI command with Humble + this workspace sourced (plain bash -c: no login profile / venv activation)."""
    return ["bash", "-c", f"{ROS_SOURCE} && exec {shlex.join(args)}"]


def ros_launch_args(rnd, arms):
    if arms == "left":
        raise ValueError("ROS Game 1 supports arms both or right only")
    return ["ros2", "launch", "thumbi_r1", "round1.launch.py", f"arms:={arms}", "allow_live:=true", "check:=true", "laya:=true",   # 13:20 user: Laya checks the grasp (advisory, logged)
            "view:=true", f"round:={rnd}", f"repo:={HERE}"]


def ros_goal_args(dry, timeout_s=None):
    goal = (f"{{dry_run: {'true' if dry else 'false'}, timeout_seconds: {timeout_s or G1_MAX_S}, max_attempts: 0, "
            f"wait_for_start: true}}")
    return ["ros2", "action", "send_goal", ROS_ACTION, "thumbi_r1/action/RunRound", goal, "--feedback"]


def ros_install_has_rounds():
    """The colcon install is a COPY (no symlink install): rounds 2/3 need the rebuilt round_server + launch file."""
    try:
        return all("CHAND_ROUND" in p.read_text() for p in ROS_INSTALLED)
    except OSError:
        return False


def home_arms(arms):
    return ["left", "right"] if arms == "both" else [arms]


def home_cmd(arms, base=None):
    env = clean_env(base)
    env.update(CHAND_HOME_LIFT_FIRST="1", CHAND_GUARD="on", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               PYTHONUNBUFFERED="1")
    return [PY, "-B", "-u", "-c", f"import execute; execute.home_both({home_arms(arms)!r})"], env


# ---------------------------------------------------------------------- status helpers
def vlm_up(port):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as r:
            return r.status == 200
    except Exception:
        return False


def procs():
    """[(pid, argv)] of every process (read from /proc: no pgrep, and shells that merely mention a script don't count)."""
    out = []
    for d in Path("/proc").iterdir():
        if not d.name.isdigit():
            continue
        try:
            argv = [a.decode(errors="replace") for a in (d / "cmdline").read_bytes().split(b"\0") if a]
        except OSError:
            continue
        if argv:
            out.append((int(d.name), argv))
    return out


def _is_py(argv):
    return "python" in Path(argv[0]).name


def robot_pids(scripts=("mission.py", "fold_trial.py", "stack_trial.py", "pour.py")):
    """Robot scripts running anywhere on the machine (python <flags> script.py ...)."""
    return [(pid, argv) for pid, argv in procs()
            if _is_py(argv) and any(Path(a).name in scripts for a in argv[1:4])]


def worker_pids():
    return robot_pids(("mission.py",))


def round_server_up():
    return any(_is_py(a) and len(a) > 1 and a[1].endswith("thumbi_r1/round_server") for _, a in procs())


def ros_launch_pids():
    return [pid for pid, a in procs() if _is_py(a) and len(a) > 2 and Path(a[1]).name == "ros2" and a[2] == "launch"
            and "thumbi_r1" in a]


def stale_round_servers():
    """thumbi_r1 round_server / plan_view processes left without their `ros2 launch` (29 Nov 04:53: an orphaned
    round_server from a dry test answered the next goal -> 'more than one action server', lease Errno 11)."""
    return [pid for pid, a in procs() if _is_py(a) and len(a) > 1 and Path(a[1]).name in ("round_server", "plan_view")
            and "thumbi_r1" in a[1]]


def kill_stale_round_servers():
    pids = stale_round_servers()
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGKILL):
        for pid in pids:
            try: os.kill(pid, sig)
            except (ProcessLookupError, PermissionError): pass
        time.sleep(1.5)
        pids = stale_round_servers()
        if not pids:
            break
    return pids


def status():
    s = {f"VLM {p}": vlm_up(p) for p in VLM}
    s["right arm"] = Path(ARM_PORTS["right"]).exists()
    s["left arm"] = Path(ARM_PORTS["left"]).exists()
    for name, port in CAMS.items():
        s[name + " cam"] = Path(f"/dev/v4l/by-path/platform-3610000.usb-usb-0:{port}:1.0-video-index0").exists()
    s["ROS server"] = round_server_up()
    s["worker running"] = bool(worker_pids())
    return s


def alive(p):
    return p is not None and p.poll() is None


class App:
    def __init__(self):
        self.root = tk.Tk(); self.root.title("THUMBI — competition launcher")
        self.proc = self.launch_proc = self.goal_proc = self.home_proc = None
        self.t0 = self.t_click = self.limit = self.game = None
        self.seq_active = False              # a start sequence (VLM wait, ROS launch, goal) is in progress
        self.stopping = False
        self.abort = threading.Event()
        self.ready = False                   # worker warm, waiting for GO
        self.run = {}                        # mode / round / arms / dry of the current run
        self.logfile = None
        f = ("Sans", 12)
        self.stat = tk.Label(self.root, font=("Sans", 11), anchor="w", justify="left"); self.stat.pack(fill="x", padx=8, pady=4)
        top = tk.Frame(self.root); top.pack(fill="x", padx=8)
        tk.Button(top, text="Start VLM servers", command=self.start_vlm).pack(side="left")
        self.mode = tk.StringVar(value="ros")
        tk.Label(top, text="   Runtime (G1 + pour):", font=("Sans", 12, "bold")).pack(side="left")
        for v, t in (("ros", "ROS 2"), ("python", "Python")):
            tk.Radiobutton(top, text=t, variable=self.mode, value=v, font=("Sans", 12, "bold")).pack(side="left")
        self.profile = tk.BooleanVar(value=True)
        tk.Checkbutton(top, text="28 Nov competition profile (switches)", variable=self.profile, font=f).pack(side="left", padx=10)
        opt = tk.Frame(self.root); opt.pack(fill="x", padx=8, pady=6)
        self.arms = tk.StringVar(value="both"); self.dry = tk.BooleanVar(value=False)
        self.slow = tk.BooleanVar(value=True); self.top = tk.DoubleVar(value=0.75)
        self.comp = tk.BooleanVar(value=True)   # 27 Nov: competition freeze ON by default (CHAND_COMPETITION=1)
        tk.Label(opt, text="Arms:", font=f).pack(side="left")
        for v, t in (("both", "both"), ("right", "right only"), ("left", "left only")):
            tk.Radiobutton(opt, text=t, variable=self.arms, value=v, font=f).pack(side="left")
        tk.Checkbutton(opt, text="DRY (no motion)", variable=self.dry, font=f).pack(side="left", padx=10)
        self.declust = tk.BooleanVar(value=False)
        tk.Checkbutton(opt, text="break clusters first", variable=self.declust, font=f,
                       command=lambda: DECLUSTER.update(value=bool(self.declust.get()))).pack(side="left", padx=6)
        tk.Checkbutton(opt, text="golden slow speed", variable=self.slow, font=f).pack(side="left")
        self.speed = tk.StringVar(value=SPEED["value"])
        tk.Label(opt, text="  Speed (grasp/drop always slow):", font=f).pack(side="left")
        for v in ("normal", "fast", "faster", "fastest"):
            tk.Radiobutton(opt, text=v, variable=self.speed, value=v, font=f,
                           command=lambda: SPEED.update(value=self.speed.get())).pack(side="left")
        self.one = tk.BooleanVar(value=False)
        tk.Checkbutton(opt, text="1 pick per arm (test)", variable=self.one, font=f,
                       command=lambda: ONE_PICK.update(value=bool(self.one.get()))).pack(side="left", padx=6)
        tk.Checkbutton(opt, text="COMPETITION freeze (G2/Final; G1 always)", variable=self.comp, font=f).pack(side="left")
        tk.Label(opt, text="top-grasp share (G2/Final only; Game 1 picks by shape)", font=f).pack(side="left")
        tk.Scale(opt, variable=self.top, from_=0.0, to=1.0, resolution=0.05, orient="horizontal", length=120).pack(side="left")
        grid = tk.Frame(self.root); grid.pack(padx=8, pady=6)
        self.btns = {}
        for i, (key, text, lim, _) in enumerate(GAMES):
            b = tk.Button(grid, text=f"{text}\n({lim // 60} min)", width=26, height=4, font=("Sans", 13, "bold"),
                          command=lambda k=key: self.launch(k))
            b.grid(row=i // 3, column=i % 3, padx=6, pady=6); self.btns[key] = b
        self.home_btn = tk.Button(grid, text="HOME ARMS\n(selected arms -> rest)", width=26, height=4,
                                  font=("Sans", 13, "bold"), command=self.home)
        self.home_btn.grid(row=len(GAMES) // 3, column=len(GAMES) % 3, padx=6, pady=6)
        bar = tk.Frame(self.root); bar.pack(fill="x", padx=8)
        self.timer = tk.Label(bar, text="idle", font=("Sans", 20, "bold")); self.timer.pack(side="left")
        tk.Button(bar, text="STOP", bg="#c62828", fg="white", activebackground="#b71c1c", font=("Sans", 24, "bold"),
                  width=10, height=2, command=self.stop).pack(side="right")
        self.go_btn = tk.Button(bar, text="GO", bg="#2e7d32", fg="white", activebackground="#1b5e20",
                                font=("Sans", 24, "bold"), width=8, height=2, command=self.go, state="disabled")
        self.go_btn.pack(side="right", padx=12)
        self.hint = tk.Label(self.root, font=f, fg="#555", justify="left",
                             text="Game 1: click the round, wait for 'READY', then GO (ROS: SPACE in plan_view works too).\n"
                                  "STOP = safe stop + HOME.  Game 2 / Final open their own window: SPACE = start, Q = safe stop.  "
                                  "Hardware e-stop = the 12 V plug.")
        self.hint.pack(anchor="w", padx=8)
        self.log = scrolledtext.ScrolledText(self.root, height=18, width=120, font=("Monospace", 9)); self.log.pack(fill="both", expand=True, padx=8, pady=6)
        self.lines = []; self.lock = threading.Lock()
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.tick(); self.refresh_status()

    # ------------------------------------------------------------------ status
    def refresh_status(self):
        def work():
            s = status()
            need = [k for k in s if k not in ("ROS server", "worker running")]
            txt = "   ".join(f"{'●' if v else '○'} {k}" for k, v in s.items())
            self.root.after(0, lambda: self.stat.configure(text=txt, fg="#1b5e20" if all(s[k] for k in need) else "#b71c1c"))
        threading.Thread(target=work, daemon=True).start()
        self.root.after(3000, self.refresh_status)

    def start_vlm(self):
        for port, args in VLM.items():
            if vlm_up(port):
                continue
            logf = open(LOGS / f"vlm{port}_{time.strftime('%Y%m%d_%H%M%S')}.log", "w")
            subprocess.Popen([str(LLAMA)] + args, cwd=str(MODELS), stdout=logf, stderr=subprocess.STDOUT, start_new_session=True)
            self.say(f"started VLM server on :{port} (takes ~30 s to load)")

    def ensure_vlm(self):
        """Start both VLM servers if needed and wait until /health is ok. False = aborted / timed out."""
        if all(vlm_up(p) for p in VLM):
            return True
        self.start_vlm()
        t = time.time()
        while time.time() - t < VLM_WAIT_S:
            if self.abort.is_set():
                return False
            if all(vlm_up(p) for p in VLM):
                self.say(f"VLM servers up ({time.time() - t:.0f} s)")
                return True
            time.sleep(1.0)
        self.say(f"NOT STARTED: VLM servers not healthy after {VLM_WAIT_S:.0f} s (see logs/vlm*.log)")
        return False

    # ------------------------------------------------------------------ games
    def busy(self):
        return self.seq_active or self.stopping or any(alive(p) for p in (self.proc, self.launch_proc, self.goal_proc, self.home_proc))

    def legacy_command(self, key):
        arms, dry = self.arms.get(), self.dry.get()
        if key in ("g2pour2", "g2pour5"):                # 2: left lifts the bowl 45 mm; 5: left sweeps it (then right pours)
            if arms != "both":
                raise ValueError("Pour options 2 and 5 need both arms (left moves the bowl, right pours)")
            return [PY, "-u", "pour.py", "--option", key[-1]] + ([] if dry else
                    ["--prepare-live", "--objects", "pour_objects.json", "--go"])
        if key == "g2pour":                              # option 1: right arm only, bowl stays on the table
            if arms == "left":
                raise ValueError("Pour option 1 uses the RIGHT arm (select right or both)")
            return [PY, "-u", "pour.py", "--option", "1"] + ([] if dry else
                    ["--prepare-live", "--objects", "pour_objects.json", "--go"])
        if key == "g2fold":
            if arms != "both":
                raise ValueError("Folding needs both arms (rulebook 5.8.1.124-126)")
            return [PY, "-u", "fold_trial.py"] + (["--dry"] if dry else [])
        return [PY, "-u", "stack_trial.py", "--arm", "left" if arms == "left" else "right"] + (["--dry"] if dry else [])

    def apply_speed(self):
        if self.slow.get() and TUNE_GOLDEN.exists():      # speed: golden slow tune (24 Nov) or the defaults
            shutil.copy(TUNE_GOLDEN, TUNE)
        elif not self.slow.get() and TUNE.exists():
            TUNE.unlink()

    def open_log(self, key):
        self.logfile = open(LOGS / f"gui_{key}_{self.run['mode']}_{time.strftime('%Y%m%d_%H%M%S')}{'_dry' if self.run['dry'] else ''}.log", "w")

    def launch(self, key):
        if self.busy():
            self.say("something is already running: STOP it first"); return
        others = robot_pids()
        if others:
            self.say(f"NOT STARTED: a robot script is already running outside this launcher (pid {others[0][0]}: "
                     f"{' '.join(others[0][1][1:6])} ...) -> stop it first"); return
        g = next(x for x in GAMES if x[0] == key)
        arms, dry = self.arms.get(), self.dry.get()
        mode = self.mode.get() if (key.startswith("g1") or key in ROS_G2) else "python"
        self.run = dict(key=key, mode=mode, rnd=int(key[-1]) if key.startswith("g1") else None, arms=arms, dry=dry,
                        legacy=not key.startswith("g1") and not (key in ROS_G2 and mode == "ros"))
        try:                                         # validate arms etc. before anything starts
            if self.run["legacy"]:
                self.legacy_command(key)
            elif key in ROS_G2:                      # 29 Nov: Game 2 pour / fold on ROS 2 (warm-up, READY, GO)
                self.legacy_command(key)             # same arm rules as the Python runtime
            elif mode == "ros":
                ros_launch_args(self.run["rnd"], arms)
            else:
                g1_python_cmd(self.run["rnd"], arms, dry)
        except ValueError as e:
            self.say(f"NOT STARTED: {e}"); return
        if mode == "ros" and self.run["rnd"] not in (None, 1) and not ros_install_has_rounds():
            self.say("NOT STARTED: the installed ROS package is older than the source (its round_server always runs Round 1)."
                     f"\n      rebuild once (no robot process needed):  {ROS_REBUILD}\n      or use the Python runtime"); return
        if mode == "ros" and not ros_launch_pids() and stale_round_servers():
            left = kill_stale_round_servers()
            self.say("cleared a leftover ROS round_server from an earlier run" + (f" - STILL RUNNING {left}, not started" if left else ""))
            if left:
                return
        if mode == "ros" and ros_launch_pids():
            self.say(f"NOT STARTED: a `ros2 launch thumbi_r1` started outside this launcher is running (pid "
                     f"{ros_launch_pids()[0]}); its round/arms can't be changed -> stop it first"); return
        self.apply_speed()
        self.abort.clear(); self.ready = False
        self.t0, self.t_click, self.limit, self.game = None, time.time(), g[2], key
        self.open_log(key)
        for b in list(self.btns.values()) + [self.home_btn]: b.configure(state="disabled")
        if self.run["legacy"]:
            self.start_legacy(key, g)
        else:
            self.seq_active = True
            threading.Thread(target=self.g1_sequence, args=(g,), daemon=True).start()

    def start_legacy(self, key, g):
        """Game 2 / Final: unchanged Python scripts, their own window (SPACE / Q)."""
        cmd = self.legacy_command(key)
        env = dict(clean_env(), CHAND_TOP_SHARE=f"{self.top.get():.2f}", PYTHONUNBUFFERED="1", **OFFLINE)
        if self.dry.get():
            env["CHAND_AUTOSTART"] = "1"
        env["CHAND_COMPETITION"] = "1" if self.comp.get() else "0"
        self.say(f"\n===== {g[1].replace(chr(10), ' — ')}   {' '.join(cmd[2:])}   ({'COMPETITION freeze' if self.comp.get() else 'learning ON'})"
                 + ("\n      -> starts by itself (plan ~30 s, then the right arm moves); Q in its window = pause, STOP = freeze"
                    if key in ("g2pour", "g2pour2") else "\n      -> press SPACE in the game window to start, Q there = safe stop"))
        self.proc = subprocess.Popen(cmd, cwd=str(HERE), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     text=True, bufsize=1, start_new_session=True)
        self.t0 = time.time()
        threading.Thread(target=self.pump, args=(self.proc, ""), daemon=True).start()

    def g1_sequence(self, g):
        r = self.run
        try:
            self.say(f"\n===== {g[1].replace(chr(10), ' — ')}   runtime {r['mode'].upper()}   arms {r['arms']}"
                     f"{'   DRY' if r['dry'] else ''}   profile {'28 Nov' if self.profile.get() else 'OFF'}   "
                     f"top share {self.top.get():.2f}   {'slow' if self.slow.get() else 'normal'} speed, level {SPEED['value']}")
            if g[3] and not self.ensure_vlm():
                return
            if self.abort.is_set():
                return
            if r["mode"] == "python":
                self.start_g1_python()
            else:
                self.run_g1_ros()
        except Exception as e:                      # never leave the GUI stuck in 'busy'
            self.say(f"START FAILED: {type(e).__name__}: {e}")
        finally:
            self.seq_active = False

    # ---- Python runtime (ROS-mode worker logic, stdin control)
    def start_g1_python(self):
        r = self.run
        cmd = g1_python_cmd(r["rnd"], r["arms"], r["dry"])
        env = g1_env(r["rnd"], self.top.get(), self.profile.get(), ros=False)
        self.say("$ " + " ".join(cmd[2:]) + "\n      -> wait for READY, then GO")
        self.proc = subprocess.Popen(cmd, cwd=str(HERE), env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, text=True, bufsize=1, start_new_session=True)
        threading.Thread(target=self.pump, args=(self.proc, ""), daemon=True).start()

    # ---- ROS 2 runtime
    def ros_run(self, args, timeout=30.0):
        """Run a short ros2 CLI command; returns (returncode, output)."""
        try:
            p = subprocess.run(ros_shell(args), cwd=str(HERE), env=g1_env(self.run.get("rnd") or 1, self.top.get(),
                                                                          self.profile.get(), ros=True),
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout)
            return p.returncode, p.stdout
        except subprocess.TimeoutExpired as e:
            return -1, f"timeout after {timeout:.0f} s: {(e.stdout or '')[-300:] if isinstance(e.stdout, str) else ''}"

    def action_server_up(self):
        rc, out = self.ros_run(["ros2", "action", "info", ROS_ACTION], timeout=20)
        for line in out.splitlines():
            if line.startswith("Action servers:"):
                return line.split(":")[1].strip() not in ("", "0")
        return False

    def run_g1_ros(self):
        r = self.run
        if r["key"] in ROS_G2:                       # Game 2 pour / fold: clean env (as tested), pour/fold.launch.py
            env = dict(clean_env(), PYTHONUNBUFFERED="1", **OFFLINE)
            largs = (["ros2", "launch", "thumbi_r1", "fold.launch.py", "allow_live:=true", "view:=true", f"repo:={HERE}"]
                     if r["key"] == "g2fold" else
                     ["ros2", "launch", "thumbi_r1", "pour.launch.py", f"option:={POUR_KEYS[r['key']]}",
                      f"arms:={r['arms']}", "allow_live:=true", "view:=true", f"repo:={HERE}"])
        else:
            env = g1_env(r["rnd"], self.top.get(), self.profile.get(), ros=True)
            largs = ros_launch_args(r["rnd"], r["arms"])
        ROS_LOGS.mkdir(parents=True, exist_ok=True)
        self.say("$ " + shlex.join(largs))
        self.launch_proc = subprocess.Popen(ros_shell(largs), cwd=str(HERE), env=env, stdout=subprocess.PIPE,
                                            stderr=subprocess.STDOUT, text=True, bufsize=1, start_new_session=True)
        threading.Thread(target=self.pump, args=(self.launch_proc, "[ros] "), daemon=True).start()
        t = time.time()
        while not self.action_server_up():
            if self.abort.is_set():
                return
            if not alive(self.launch_proc):
                self.say("ROS launch exited before the action server came up (see the [ros] lines)"); return
            if time.time() - t > 90:
                self.say("action server /thumbi/run_round not up after 90 s -> stopping the launch")
                self.stop_launch(); return
            time.sleep(1.0)
        self.say(f"action server up ({time.time() - t:.0f} s)")
        if self.abort.is_set():
            return
        gargs = ros_goal_args(r["dry"], 120 if r["key"] in POUR_KEYS else 300 if r["key"] == "g2fold" else None)
        self.say("$ " + shlex.join(gargs) + "\n      -> worker warms up (~30 s), wait for READY, then GO")
        t_goal = time.time()
        self.goal_proc = subprocess.Popen(ros_shell(gargs), cwd=str(HERE), env=env, stdout=subprocess.PIPE,
                                          stderr=subprocess.STDOUT, text=True, bufsize=1, start_new_session=True)
        threading.Thread(target=self.pump, args=(self.goal_proc, "[goal] "), daemon=True).start()
        threading.Thread(target=self.follow_worker_log, args=(t_goal,), daemon=True).start()
        threading.Thread(target=self.watch_ros_end, daemon=True).start()

    def watch_ros_end(self):
        """Goal finished on its own (time up / done / fault): wait for the worker, then stop our launch."""
        told = False
        while alive(self.goal_proc):
            if not alive(self.launch_proc) and not self.stopping and not told:
                self.say("ROS launch died during the round -> ending the goal client")
                self.signal(self.goal_proc, signal.SIGINT); told = True
            time.sleep(0.5)
        if self.stopping:
            return                                  # STOP owns the shutdown + HOME
        self.wait_worker_gone(60)
        if not self.stopping:
            self.say("round finished -> stopping the ROS launch")
            self.stop_launch()

    def follow_worker_log(self, t_goal):
        """Stream the newest logs/ros2/worker_*.log of this goal into the log pane."""
        path = None
        while path is None:
            cands = [p for p in ROS_LOGS.glob("worker_*.log") if p.stat().st_mtime >= t_goal - 1]
            if cands:
                path = max(cands, key=lambda p: p.stat().st_mtime)
                break
            if not alive(self.goal_proc):
                return
            time.sleep(0.5)
        self.say(f"worker log: {path}")
        with open(path, errors="replace") as fh:
            idle = 0
            while True:
                line = fh.readline()
                if line:
                    idle = 0
                    self.handle_line(line, "")
                    continue
                if not alive(self.goal_proc) and not worker_pids():
                    idle += 1
                    if idle > 4:
                        return
                time.sleep(0.25)

    def stop_launch(self):
        p = self.launch_proc
        if not alive(p):
            return
        self.say("stopping the ROS launch (Ctrl-C to its process group) ...")
        for sig, wait in ((signal.SIGINT, 10.0), (signal.SIGTERM, 5.0), (signal.SIGKILL, 2.0)):
            if self.signal(p, sig, group=True, wait=wait):
                self.say("ROS launch stopped"); return
            self.say(f"ROS launch still running after {sig.name}")

    # ---- shared process plumbing
    def signal(self, p, sig, group=False, wait=0.0):
        """Send sig (to the process group if group) and wait up to `wait` s; True when p has exited."""
        try:
            os.killpg(p.pid, sig) if group else p.send_signal(sig)
        except ProcessLookupError:
            return True
        t = time.time()
        while time.time() - t < wait:
            if p.poll() is not None:
                return True
            time.sleep(0.1)
        return p.poll() is not None

    def handle_line(self, line, prefix):
        if line.startswith("WARNING:root:Relative goal") or line.startswith("{") or line.startswith("    '"):
            return                                   # LeRobot clip warnings: noise
        if line.startswith("THUMBI_EVENT "):
            try:
                d = json.loads(line[len("THUMBI_EVENT "):])
            except ValueError:
                return
            kind = d.get("kind")
            if kind in ("scene", "plan_image"):
                return
            if kind == "phase" and d.get("phase") == "started" and self.t0 is None:
                self.t0 = time.time()                # GO from plan_view's SPACE (or this launcher)
            if kind == "ready":
                self.ready = True
                line = ("===== READY (warm) -> press GO\n" if d.get("waiting", True) else "===== warm: running\n")
                if not d.get("waiting", True) and self.t0 is None:
                    self.t0 = time.time()
            else:
                detail = d.get("status") or d.get("detail") or d.get("phase") or ""
                line = f"  [{kind}] {str(detail)[:160]}\n"
        if self.logfile is not None:
            try:
                self.logfile.write(prefix + line); self.logfile.flush()
            except ValueError:
                pass
        with self.lock:
            self.lines.append(prefix + line)

    def pump(self, proc, prefix):
        for line in proc.stdout:
            self.handle_line(line, prefix)
        proc.wait()
        self.say(f"===== {prefix.strip() or 'game'} ended (exit code {proc.returncode})")

    # ------------------------------------------------------------------ GO / STOP / HOME
    def go(self):
        r = self.run
        if r.get("legacy") or not r:
            self.say("GO is for Game 1 and the ROS pour / fold (Python pour / fold / Final: SPACE in the game window)"); return
        if not self.ready:
            self.say("not warm yet: wait for READY"); return
        if r["mode"] == "python":
            if self.send_stdin("go"):
                self.t0 = time.time(); self.say("GO sent: round clock started")
            else:
                self.say("GO failed: worker gone")
            return

        def work():
            rc, out = self.ros_run(ROS_START, timeout=20)
            ok = rc == 0 and "success=True" in out
            if ok:
                self.t0 = time.time()
            self.say(("GO: " if ok else "GO FAILED: ") + " ".join(out.split())[-200:])
        threading.Thread(target=work, daemon=True).start()

    def send_stdin(self, cmd):
        p = self.proc
        if not alive(p) or p.stdin is None:
            return False
        try:
            p.stdin.write(cmd + "\n"); p.stdin.flush(); return True
        except (BrokenPipeError, ValueError, OSError):
            return False

    def wait_worker_gone(self, timeout, nudge=None):
        """Wait until no mission.py runs; nudge() every 15 s while waiting (ROS: re-send the cancel)."""
        t, last, last_nudge = time.time(), 0, time.time()
        while worker_pids() or alive(self.proc if not self.run.get("legacy") else None):
            if time.time() - t > timeout:
                return False
            if time.time() - last > 10:
                last = time.time(); self.say(f"  waiting for the worker to finish its current move ({time.time() - t:.0f} s)")
            if nudge is not None and time.time() - last_nudge > 15:
                last_nudge = time.time(); nudge()
            time.sleep(0.25)
        return True

    def stop(self):
        if self.stopping:
            self.say("STOP already in progress"); return
        self.abort.set()
        if alive(self.home_proc):                       # STOP during HOME: interrupt the homing (arms hold their pose)
            self.say("STOP: interrupting HOME (arms hold their pose)")
            self.signal(self.home_proc, signal.SIGINT, group=True)
            return
        self.stopping = True
        threading.Thread(target=self.stop_work, daemon=True).start()

    def stop_work(self):
        r = self.run
        try:
            if r.get("legacy") and alive(self.proc):
                self.stop_legacy(); return
            mode = r.get("mode") if (self.seq_active or alive(self.proc) or alive(self.launch_proc) or alive(self.goal_proc)) \
                else self.mode.get()
            ext = worker_pids()
            had_worker = bool(ext) or alive(self.proc)
            dry = r.get("dry", False) if (alive(self.proc) or alive(self.goal_proc)) else \
                any("--dry" in a for _, a in ext)
            t = time.time()
            while self.seq_active and time.time() - t < 25:     # let a starting sequence notice the abort
                time.sleep(0.1)
            nudge = None
            if mode == "ros":
                def cancel():
                    if round_server_up():
                        self.say("STOP: cancelling the ROS goal ...")
                        rc, out = self.ros_run(ROS_CANCEL, timeout=20)
                        self.say("  cancel: " + " ".join(out.split())[-200:])
                cancel()
                nudge = lambda: worker_pids() and cancel()     # a goal accepted after the first cancel
                had_worker = had_worker or bool(worker_pids())
            elif alive(self.proc):
                self.say("STOP: 'stop' to the worker (it finishes the current move, then exits) ...")
                if self.send_stdin("stop"):
                    try: self.proc.stdin.close()            # EOF = stop as well
                    except Exception: pass
            elif ext:
                self.say(f"STOP: mission.py pid {ext[0][0]} was not started by this launcher (Python mode) -> stop it "
                         "where it was started (or switch the runtime to ROS 2 if it is a ROS worker)")
                return
            gone = self.wait_worker_gone(90, nudge)
            if not gone and alive(self.proc):
                for sig, wait in ((signal.SIGINT, 30.0), (signal.SIGTERM, 10.0), (signal.SIGKILL, 2.0)):
                    self.say(f"  worker still running -> {sig.name}")
                    if self.signal(self.proc, sig, group=True, wait=wait):
                        break
                gone = self.wait_worker_gone(5)
            if alive(self.goal_proc):
                self.signal(self.goal_proc, signal.SIGINT, wait=5.0)
            self.stop_launch()
            if not gone:
                self.say("STOP: the worker is STILL running -> NOT homing. Use the 12 V plug if the arm misbehaves.")
                return
            self.say("worker stopped")
            if not had_worker:
                self.say("(no worker was running -> no HOME)")
            elif dry:
                self.say("(DRY run: nothing moved -> no HOME)")
            else:
                self.stopping = False
                self.home(after_stop=True)
        except Exception as e:
            self.say(f"STOP error: {type(e).__name__}: {e}")
        finally:
            self.stopping = False

    def stop_legacy(self):
        p = self.proc
        self.say("STOP: Ctrl-C to the game ...")
        for sig, wait in ((signal.SIGINT, 4.0), (signal.SIGTERM, 3.0), (signal.SIGKILL, 1.0)):
            if self.signal(p, sig, group=True, wait=wait):
                return
            self.say(f"STOP: still running after {sig.name} -> next signal")

    def home(self, after_stop=False):
        if not after_stop and self.busy():
            self.say("HOME: not while something is running (STOP first)"); return
        others = robot_pids()
        if others:
            self.say(f"HOME refused: a robot script is running (pid {others[0][0]}: {' '.join(others[0][1][1:6])})"); return
        arms = self.arms.get()
        cmd, env = home_cmd(arms)
        self.say(f"HOME: {', '.join(home_arms(arms))} arm(s) -> rest (straight up first, then fold) ...")
        if self.logfile is None or self.logfile.closed:
            self.logfile = open(LOGS / f"gui_home_{time.strftime('%Y%m%d_%H%M%S')}.log", "w")
        self.abort.clear(); self.t0 = None
        if self.game is None:
            self.t_click, self.game, self.t0, self.limit = time.time(), "home", None, 60
        self.home_proc = subprocess.Popen(cmd, cwd=str(HERE), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                          text=True, bufsize=1, start_new_session=True)
        for b in list(self.btns.values()) + [self.home_btn]: b.configure(state="disabled")
        threading.Thread(target=self.pump, args=(self.home_proc, "[home] "), daemon=True).start()

    # ------------------------------------------------------------------ ui loop
    def say(self, text):
        if self.logfile is not None:
            try:
                self.logfile.write(text + "\n"); self.logfile.flush()
            except ValueError:
                pass
        with self.lock:
            self.lines.append(text + "\n")

    def tick(self):
        with self.lock:
            new, self.lines = self.lines, []
        if new:
            self.log.insert("end", "".join(new)); self.log.see("end")
        g1 = bool(self.run) and not self.run.get("legacy")
        self.go_btn.configure(state="normal" if (g1 and self.ready and self.t0 is None and self.busy() and not self.stopping)
                              else "disabled")
        if self.busy():
            if self.stopping:
                self.timer.configure(text=f"{self.game or ''}  STOPPING ...", fg="#b71c1c")
            elif self.t0 is None:
                el = time.time() - (self.t_click or time.time())
                what = "homing" if alive(self.home_proc) else ("READY: press GO" if self.ready else "warming up")
                self.timer.configure(text=f"{self.game or ''}  {what}  {int(el // 60)}:{int(el % 60):02d}", fg="#e65100")
            else:
                el = time.time() - self.t0; left = self.limit - el
                self.timer.configure(text=f"{self.game}  {int(el // 60)}:{int(el % 60):02d}  ({'+' if left < 0 else ''}{int(abs(left) // 60)}:{int(abs(left) % 60):02d} {'OVER' if left < 0 else 'left'})",
                                     fg="#b71c1c" if left < 60 else "#000")
        elif self.game is not None:
            self.timer.configure(text="idle", fg="#000"); self.game = None; self.ready = False; self.t0 = None
            for b in list(self.btns.values()) + [self.home_btn]: b.configure(state="normal")
            try: self.logfile.close()
            except Exception: pass
            self.logfile = None
        self.root.after(200, self.tick)

    def close(self):
        if self.busy():
            self.say("something is still running: STOP it before closing the launcher"); return
        self.root.destroy()


if __name__ == "__main__":
    App().root.mainloop()
