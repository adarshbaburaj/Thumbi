"""LOCAL ONLY (never published): build the clean public copy of Chand in ~/chand_public.

  python publish.py            # export + checks (no git)
Then commit/push from ~/chand_public. The working project ~/chand keeps everything (including the optional
camera-check plugin); the public copy leaves that plugin out and has no notes (.md) except README.md.
"""
import ast, re, shutil, subprocess, sys
from pathlib import Path

SRC = Path(__file__).parent
DST = Path.home() / "chand_public"
CODE = ["assist.py", "autotune.py", "brain.py", "calibrate.py", "cams.py", "capture.py", "cost.py", "execute.py",
        "grip_probe.py", "kin.py", "mission.py", "paint_workspace.py", "perceive.py", "sam3_detect.py", "selfcal.py",
        "teach.py", "teach_bin.py", "tune.py", "two_arm.py", "viz.py"]
DATA = ["skill.json", "calib.json", "calib_left.json", "calib_points.json", "calib_points_left.json", "bin_drop.json",
        "work_area.json", "handoff.json", "capture_right.json", "capture_left.json", "grasp_memory.json",
        "selfcal_points_right.json", "selfcal_points_left.json", "calib_oldcam.json", "calib_left_oldcam.json",
        "work_area_oldcam.json", "workspace_right.json", "workspace_left.json", "workspace_right.png", "workspace_left.png",
        "workspace_right_table.png", "workspace_left_table.png", "workspace_right_canvas.png", "workspace_left_canvas.png",
        "assets/so101_new_calib.urdf"]
BANNED = re.compile(r"jev|typesafe|judge|JUDGE", re.I)


def sub(text, old, new, count=1):
    if old not in text:
        raise SystemExit(f"publish: pattern not found: {old[:70]!r}")
    return text.replace(old, new, count)


def cut_block(text, start, end_marker):
    """Remove from the line containing `start` up to (not including) the line containing `end_marker`."""
    a = text.index(start); a = text.rfind("\n", 0, a) + 1
    b = text.index(end_marker, a); b = text.rfind("\n", 0, b) + 1
    return text[:a] + text[b:]


def clean_execute(t):
    t = sub(t, "    # (the wrist-camera jacobian self-calibration is no longer needed: depth/side come from Jev's 'where' choice)\n", "")
    # drop the optional wrist-camera check plugin (class Vision and its constants) at the end of the file
    a = t.index("# ---------------------------------------------------------------- wrist-camera visual aim")
    t = t[:a] + ('# ---------------------------------------------------------------- options\n'
                 'TROUBLESHOOT = False   # extra retries (camera servo, steeper angle) after 3 misses: off (keep it simple)\n'
                 'SERVO_LOG = []\n')
    return t


def clean_mission(t):
    t = re.sub(r"--no-judge[^\n]*\n", "", t)
    t = re.sub(r'JUDGE = [^\n]*\n', "", t)
    t = sub(t, "import kin, perceive, brain, execute, judge, cams, viz,", "import kin, perceive, brain, execute, cams, viz,")
    t = cut_block(t, "        if JUDGE and check_target is not None:", "        rt, _ = execute.memory_get(rock.get(\"shape\", \"_other\"))\n        try:")
    t = re.sub(r"        vis = \(execute\.Vision\([^)]*\)[^\n]*\n[^\n]*if JUDGE[^\n]*\n", "        vis = None\n", t)
    t = re.sub(r"        vis = execute\.Vision\([^\n]*if JUDGE else None\n", "        vis = None\n", t)
    t = re.sub(r"        if vis is not None: vis\.peek[^\n]*\n", "", t)
    return t


def clean_cost(t):
    t = sub(t, "(every Muse Spark and Jev call is logged there)", "(every Muse Spark call is logged there)")
    t = re.sub(r"  jev \(TypeSafe\)[^\n]*\n", "", t)
    t = re.sub(r'    "typesafe": \{[^\n]*\n', "", t)
    t = re.sub(r'    if rec\.get\("backend"\) == "typesafe":\n[^\n]*\n', "", t)
    return t


def clean_capture(t):
    t = sub(t, "-> Jev referee on the frame with the zone drawn as a green box:\n  \"is the red object inside the green box?\" -> close",
            "-> close")
    return t


CLEAN = {"execute.py": clean_execute, "mission.py": clean_mission, "cost.py": clean_cost, "capture.py": clean_capture}


def main():
    if DST.exists():
        for p in DST.iterdir():
            if p.name != ".git":
                shutil.rmtree(p) if p.is_dir() else p.unlink()
    DST.mkdir(exist_ok=True)
    for f in CODE + DATA:
        s = SRC / f
        if not s.exists():
            print("  (skip, missing)", f); continue
        d = DST / f; d.parent.mkdir(parents=True, exist_ok=True)
        if f.endswith(".py"):
            t = s.read_text()
            if f in CLEAN:
                t = CLEAN[f](t)
            d.write_text(t)
        else:
            shutil.copy2(s, d)
    shutil.copy2(SRC / "public_README.md", DST / "README.md")
    (DST / ".gitignore").write_text(".env\n*.gguf\nlogs/\nsnapshots/\nrecordings/\n__pycache__/\n*.pyc\ntune.json\n"
                                    "wrist_jac_*.json\n*.md\n!README.md\n")
    # ---- checks: no trace of the private plugin, everything parses, the modules import
    bad = []
    for p in DST.rglob("*"):
        if p.is_file() and p.suffix in (".py", ".md", ".json", ".txt", ".urdf") and ".git" not in p.parts:
            for i, line in enumerate(p.read_text(errors="ignore").splitlines(), 1):
                if BANNED.search(line):
                    bad.append(f"{p.relative_to(DST)}:{i}: {line.strip()[:90]}")
    if bad:
        print("FAILED: private references left:\n  " + "\n  ".join(bad)); sys.exit(1)
    for p in DST.glob("*.py"):
        ast.parse(p.read_text())
    r = subprocess.run([sys.executable, "-c", "import kin, perceive, brain, execute, cams, viz, two_arm, assist, cost, autotune, "
                        "capture, tune, sam3_detect; import sys; sys.argv=['mission.py']; import mission; print('imports OK')"],
                       cwd=DST, capture_output=True, text=True)
    print(r.stdout.strip() or r.stderr[-800:])
    if "imports OK" not in r.stdout:
        sys.exit(1)
    print(f"public copy ready in {DST} ({sum(1 for _ in DST.rglob('*') if _.is_file() and '.git' not in _.parts)} files)")


if __name__ == "__main__":
    main()
