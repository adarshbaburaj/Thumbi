#!/home/thumbi/workspaces/lerobot_v061_env/bin/python
"""Thumbi competition launcher (2026-11-24): one window, one button per game/round (rulebook v0.8).

  ~/chand/launcher.py            # over ssh: use `ssh -X` to get the window on your laptop; without a display it opens
                                 # on the Orin's own screen (DISPLAY=:0)

Runs the SAME scripts that worked live (no new motion code): mission.py (Game 1 rounds 1-3), fold_trial.py (Game 2
fold, scoop), stack_trial.py (Final, top mode). Each game still opens its own window: SPACE = start, Q = safe stop.
STOP here = Ctrl-C to the game, then terminate (arms then hold their pose). Hardware e-stop = the 12 V plug.
"""
import os, signal, subprocess, sys, threading, time, json, shutil
from pathlib import Path
import urllib.request

HERE = Path(__file__).resolve().parent
PY = str(Path.home() / "workspaces/lerobot_v061_env/bin/python")
LOGS = HERE / "logs"; LOGS.mkdir(exist_ok=True)
TUNE, TUNE_GOLDEN = HERE / "tune.json", LOGS / "tune_golden_20261124.json"
MODELS = Path.home() / "chand_models"
LLAMA = Path.home() / "workspaces/llama.cpp/build/bin/llama-server"
VLM = {8090: ["-m", "qwen3vl-8b/Qwen3VL-8B-Instruct-Q8_0.gguf", "--mmproj", "qwen3vl-8b/mmproj-Qwen3VL-8B-Instruct-F16.gguf",
              "-ngl", "99", "-fa", "on", "-np", "4", "-c", "8192", "--host", "127.0.0.1", "--port", "8090"],
       8091: ["-m", "qwen3vl-4b/Qwen3VL-4B-Instruct-Q8_0.gguf", "--mmproj", "qwen3vl-4b/mmproj-Qwen3VL-4B-Instruct-F16.gguf",
              "-ngl", "99", "-fa", "on", "-np", "2", "-c", "4096", "--host", "127.0.0.1", "--port", "8091"]}
CAMS = {"top": "4.2", "right wrist": "4.1.3", "left wrist": "4.1.4"}
#        key        button text                                  rulebook limit (s)   needs VLM
GAMES = [("g1r1", "GAME 1 · Round 1\nColour sort", 300, True),
         ("g1r2", "GAME 1 · Round 2\nShape sort", 300, True),
         ("g1r3", "GAME 1 · Round 3\nDynamic sort (moving bins)", 300, True),
         ("g2fold", "GAME 2 · Round 2\nFolding (scoop, both arms)", 300, False),
         ("final", "FINAL\nTower stacking (from the top)", 900, False)]

if not os.environ.get("DISPLAY"):
    os.environ["DISPLAY"] = ":0"
    print("no DISPLAY (plain ssh): the launcher opens on the Orin's screen. Use `ssh -X` to get it on your laptop.")

import tkinter as tk
from tkinter import scrolledtext


def vlm_up(port):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as r:
            return r.status == 200
    except Exception:
        return False


def status():
    s = {f"VLM {p}": vlm_up(p) for p in VLM}
    s["right arm"] = Path("/dev/ttyFollowerRight").exists()
    s["left arm"] = Path("/dev/ttyFollowerLeft").exists()
    for name, port in CAMS.items():
        s[name + " cam"] = Path(f"/dev/v4l/by-path/platform-3610000.usb-usb-0:{port}:1.0-video-index0").exists()
    return s


class App:
    def __init__(self):
        self.root = tk.Tk(); self.root.title("THUMBI — competition launcher")
        self.proc, self.t0, self.limit, self.game = None, None, None, None
        f = ("Sans", 12)
        self.stat = tk.Label(self.root, font=("Sans", 11), anchor="w", justify="left"); self.stat.pack(fill="x", padx=8, pady=4)
        tk.Button(self.root, text="Start VLM servers (Game 1 needs them)", command=self.start_vlm).pack(anchor="w", padx=8)
        opt = tk.Frame(self.root); opt.pack(fill="x", padx=8, pady=6)
        self.arms = tk.StringVar(value="both"); self.dry = tk.BooleanVar(value=False)
        self.slow = tk.BooleanVar(value=True); self.top = tk.DoubleVar(value=0.75); self.rerun = tk.BooleanVar(value=False)
        self.comp = tk.BooleanVar(value=True)   # 27 Nov: competition freeze ON by default (CHAND_COMPETITION=1)
        tk.Label(opt, text="Arms:", font=f).pack(side="left")
        for v, t in (("both", "both"), ("right", "right only"), ("left", "left only")):
            tk.Radiobutton(opt, text=t, variable=self.arms, value=v, font=f).pack(side="left")
        tk.Checkbutton(opt, text="DRY (no motion)", variable=self.dry, font=f).pack(side="left", padx=10)
        tk.Checkbutton(opt, text="golden slow speed", variable=self.slow, font=f).pack(side="left")
        tk.Checkbutton(opt, text="Rerun viewer", variable=self.rerun, font=f).pack(side="left", padx=10)
        tk.Checkbutton(opt, text="COMPETITION freeze (no learning)", variable=self.comp, font=f).pack(side="left")
        tk.Label(opt, text="top grasps", font=f).pack(side="left")
        tk.Scale(opt, variable=self.top, from_=0.0, to=1.0, resolution=0.05, orient="horizontal", length=120).pack(side="left")
        grid = tk.Frame(self.root); grid.pack(padx=8, pady=6)
        self.btns = {}
        for i, (key, text, lim, _) in enumerate(GAMES):
            b = tk.Button(grid, text=f"{text}\n({lim // 60} min)", width=26, height=4, font=("Sans", 13, "bold"),
                          command=lambda k=key: self.launch(k))
            b.grid(row=i // 3, column=i % 3, padx=6, pady=6); self.btns[key] = b
        bar = tk.Frame(self.root); bar.pack(fill="x", padx=8)
        self.timer = tk.Label(bar, text="idle", font=("Sans", 20, "bold")); self.timer.pack(side="left")
        tk.Button(bar, text="STOP", bg="#c62828", fg="white", activebackground="#b71c1c", font=("Sans", 20, "bold"),
                  width=10, command=self.stop).pack(side="right")
        self.hint = tk.Label(self.root, font=f, fg="#555", justify="left",
                             text="Each game opens its own window: SPACE = start, Q = safe stop.  Hardware e-stop = the 12 V plug.")
        self.hint.pack(anchor="w", padx=8)
        self.log = scrolledtext.ScrolledText(self.root, height=18, width=120, font=("Monospace", 9)); self.log.pack(fill="both", expand=True, padx=8, pady=6)
        self.lines = []; self.lock = threading.Lock()
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.tick(); self.refresh_status()

    # ------------------------------------------------------------------ status
    def refresh_status(self):
        def work():
            s = status()
            txt = "   ".join(f"{'●' if ok else '○'} {k}" for k, v in [(k, v) for k, v in s.items()] for ok in [v])
            self.root.after(0, lambda: self.stat.configure(text=txt, fg="#1b5e20" if all(s.values()) else "#b71c1c"))
        threading.Thread(target=work, daemon=True).start()
        self.root.after(3000, self.refresh_status)

    def start_vlm(self):
        for port, args in VLM.items():
            if vlm_up(port):
                continue
            logf = open(LOGS / f"vlm{port}_{time.strftime('%Y%m%d_%H%M%S')}.log", "w")
            subprocess.Popen([str(LLAMA)] + args, cwd=str(MODELS), stdout=logf, stderr=subprocess.STDOUT, start_new_session=True)
            self.say(f"started VLM server on :{port} (takes ~30 s to load)")

    # ------------------------------------------------------------------ games
    def command(self, key):
        arms, dry = self.arms.get(), self.dry.get()
        if key.startswith("g1"):
            if arms == "left":
                raise ValueError("Game 1 'left only' is not supported by mission.py (use both or right only)")
            cmd = [PY, "-u", "mission.py", "--g1", "--round", key[-1], "--max-s", "300"]
            if arms == "right": cmd.append("--one-arm")
            if dry: cmd += ["--dry", "--autostart"]
            if not self.rerun.get(): cmd.append("--no-viz")
        elif key == "g2fold":
            if arms != "both":
                raise ValueError("Folding needs both arms (rulebook 5.8.1.124-126)")
            cmd = [PY, "-u", "fold_trial.py"] + (["--dry"] if dry else [])
        else:
            cmd = [PY, "-u", "stack_trial.py", "--arm", "left" if arms == "left" else "right"] + (["--dry"] if dry else [])
        return cmd

    def launch(self, key):
        if self.proc is not None and self.proc.poll() is None:
            self.say("a game is already running: STOP it first"); return
        try:
            cmd = self.command(key)
        except ValueError as e:
            self.say(f"NOT STARTED: {e}"); return
        g = next(x for x in GAMES if x[0] == key)
        if g[3] and not self.dry.get() and not (vlm_up(8090) and vlm_up(8091)):
            self.say("NOT STARTED: the VLM servers are down -> 'Start VLM servers', wait for both green dots"); return
        # speed: golden slow tune (24 Nov) or the defaults
        if self.slow.get() and TUNE_GOLDEN.exists():
            shutil.copy(TUNE_GOLDEN, TUNE)
        elif not self.slow.get() and TUNE.exists():
            TUNE.unlink()
        env = dict(os.environ, CHAND_TOP_SHARE=f"{self.top.get():.2f}", PYTHONUNBUFFERED="1",
                   HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")   # rules: no cloud in scored runs (SAM 3 loads from disk)
        if self.dry.get():
            env["CHAND_AUTOSTART"] = "1"
        env["CHAND_COMPETITION"] = "1" if self.comp.get() else "0"
        self.logfile = open(LOGS / f"gui_{key}_{time.strftime('%Y%m%d_%H%M%S')}{'_dry' if self.dry.get() else ''}.log", "w")
        self.say(f"\n===== {g[1].replace(chr(10), ' — ')}   {' '.join(cmd[2:])}   (top share {self.top.get():.2f}, "
                 f"{'slow' if self.slow.get() else 'normal'} speed, {'COMPETITION freeze' if self.comp.get() else 'learning ON'})\n      -> press SPACE in the game window to start, Q there = safe stop")
        self.proc = subprocess.Popen(cmd, cwd=str(HERE), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     text=True, bufsize=1, start_new_session=True)
        self.t0, self.limit, self.game = time.time(), g[2], key
        for b in self.btns.values(): b.configure(state="disabled")
        threading.Thread(target=self.pump, args=(self.proc,), daemon=True).start()

    def pump(self, proc):
        for line in proc.stdout:
            if line.startswith("WARNING:root:Relative goal") or line.startswith("{") or line.startswith("    '"):
                continue                                   # LeRobot clip warnings: noise
            self.logfile.write(line); self.logfile.flush()
            with self.lock:
                self.lines.append(line)
        proc.wait()
        with self.lock:
            self.lines.append(f"===== game ended (exit code {proc.returncode})\n")

    def stop(self):
        p = self.proc
        if p is None or p.poll() is not None:
            self.say("nothing running"); return
        self.say("STOP: Ctrl-C to the game ...")
        def work():
            for sig, wait in ((signal.SIGINT, 4.0), (signal.SIGTERM, 3.0), (signal.SIGKILL, 1.0)):
                try:
                    os.killpg(p.pid, sig)
                except ProcessLookupError:
                    return
                t = time.time()
                while time.time() - t < wait:
                    if p.poll() is not None:
                        return
                    time.sleep(0.1)
                with self.lock:
                    self.lines.append(f"STOP: still running after {sig.name} -> next signal\n")
        threading.Thread(target=work, daemon=True).start()

    # ------------------------------------------------------------------ ui loop
    def say(self, text):
        with self.lock:
            self.lines.append(text + "\n")

    def tick(self):
        with self.lock:
            new, self.lines = self.lines, []
        if new:
            self.log.insert("end", "".join(new)); self.log.see("end")
        if self.proc is not None and self.proc.poll() is None:
            el = time.time() - self.t0; left = self.limit - el
            self.timer.configure(text=f"{self.game}  {int(el // 60)}:{int(el % 60):02d}  ({'+' if left < 0 else ''}{int(abs(left) // 60)}:{int(abs(left) % 60):02d} {'OVER' if left < 0 else 'left'})",
                                 fg="#b71c1c" if left < 60 else "#000")
        elif self.game is not None:
            self.timer.configure(text="idle", fg="#000"); self.game = None
            for b in self.btns.values(): b.configure(state="normal")
            try: self.logfile.close()
            except Exception: pass
        self.root.after(200, self.tick)

    def close(self):
        if self.proc is not None and self.proc.poll() is None:
            self.say("a game is still running: STOP it before closing the launcher"); return
        self.root.destroy()


if __name__ == "__main__":
    App().root.mainloop()
