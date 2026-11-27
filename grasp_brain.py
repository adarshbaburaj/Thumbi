"""Grasp brain (2026-11-22): rewards + memory for every Game 1 grasp try, so the robot learns what works.

Self-supervised like Pinto & Gupta (2016) / QT-Opt: the robot labels its own tries (jaws stopped on something? binned?)
and learns which grasp STYLE succeeds for each (arm, shape, size). Small data -> a Bayesian bandit, not a network:
every (context, style) keeps a Beta posterior over success; contexts back off from exact -> (arm, size) -> (size) ->
everything; the next try's style is chosen by Thompson sampling (mostly the best, sometimes a less-tried one), and a
style already tried twice on the same object is skipped.

Rewards (what is good / what to avoid):
    binned +1.0 | held but dropped on the way +0.4 | missed (jaws on air) 0.0 | arm pushed until the guard stopped it -0.5
Memory: grasp_brain.jsonl (one line per try, incl. the wrist photo tag). Lessons: grasp_lessons.md (human-readable).
"""
import json, os, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent
MEMORY = HERE / "grasp_brain.jsonl"
LESSONS = HERE / "grasp_lessons.md"

STYLES = {
    "vertical_1": "tool straight down, jaws level, wrist turned to the best face pair (grasp predictor #1)",
    "vertical_2": "tool straight down, jaws level, wrist turned to the second-best face pair (predictor #2)",
    "tilted": "tool tilted like the user's demos (~45 deg), jaws level, wrist NOT turned, aim at the object centre",
    "low_side": "tool almost flat (70 deg from vertical) coming low from the base side, fingertips at the object's middle, "
                "jaws level across the approach (user 2026-11-22: 'from down, like a parallel gripper')",
}
REWARD = {"binned": 1.0, "dropped": 0.4, "missed": 0.0, "contact": -0.5}
# user knowledge as pseudo-counts (successes, failures), overruled by data as it comes in
# 2026-11-22 14:30 user: "make sure most of the grasps are sideways" + teleop footage: 9/10 demo grasps tilted 35-55 deg,
# jaws level, wrist not turned, object deep between the fingertips -> strong side-grasp prior for EVERY shape
USER_PRIORS = {s_: {"tilted": (4.0, 0.0), "low_side": (3.0, 0.0)}
               for s_ in ("pentagonal prism", "cylinder", "cube", "dodecahedron", None, "other")}
STATIC_LESSONS = [
    "Keep the jaws LEVEL: rolling the wrist with a tilted tool tips the jaw line vertical (one finger on top, one at the table).",
    "After a miss the object has usually moved: clear the camera view and LOOK AGAIN before the next try.",
    "Never pick from a bin: only objects on white table count (white-ring test + remembered bin outlines).",
    "Drop like the user: lower into the red bin (tip ~60 mm) / release ~126 mm over green, straight down from above.",
    "Heights matter: the flat camera calibration is 55-100 mm off at 70-120 mm height; use the camera-centre model.",
    "Shape naming: Qwen3-VL-8B 20/20 at 0.11 s/object; Inkling 2 Mini 18/20 at ~5 s/object (removed).",
]


def outcome_of(result):
    r = (result or "").lower()
    if r.startswith("binned") or r.startswith("handed over"):     # a handoff = the grasp worked
        return "binned"
    if "dropped" in r:
        return "dropped"
    if r.startswith("contact"):
        return "contact"
    if "missed" in r:
        return "missed"
    return None                                     # planning failures etc. teach nothing about the grasp style


class GraspBrain:
    def __init__(self, path=MEMORY, seed=None):
        self.path = Path(path)
        self.tries = []
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                try:
                    self.tries.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
        self.rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------ learning
    def _counts(self, match):
        """{style: (successes, failures)} over tries matching `match` (dict of fields)."""
        c = {s: [0.0, 0.0] for s in STYLES}
        for t in self.tries:
            if t.get("style") not in c or any(t.get(k) != v for k, v in match.items()):
                continue
            r = REWARD.get(t.get("outcome"), None)
            if r is None:
                continue
            if r >= 0:
                c[t["style"]][0] += r; c[t["style"]][1] += 1 - r
            else:
                c[t["style"]][1] += 1 - r                # a guard stop counts as 1.5 failures
        return c

    def posterior(self, arm, shape, size):
        """Beta(a, b) per style: exact context, plus half-weight pseudo-counts from broader contexts (back-off)."""
        levels = [({"arm": arm, "shape": shape, "size": size}, 1.0), ({"arm": arm, "size": size}, 0.5),
                  ({"size": size}, 0.25), ({}, 0.1)]
        a = {s: 1.0 for s in STYLES}; b = {s: 1.0 for s in STYLES}
        for match, w in levels:
            for s, (succ, fail) in self._counts(match).items():
                a[s] += w * succ; b[s] += w * fail
        for s, (pa, pb) in USER_PRIORS.get(shape, {}).items():
            a[s] += pa; b[s] += pb
        return a, b

    def choose(self, arm, shape, size, tried=None, allowed=None):
        """Style for the next try on this object (Thompson sampling); styles tried twice on it are skipped."""
        tried = tried or {}
        a, b = self.posterior(arm, shape, size)
        # allowed=None = unrestricted; an explicit EMPTY list = nothing is feasible -> None (the caller treats it as
        # crowded). Never fall back to the full style list: that restored styles the clearance check had blocked.
        base = list(STYLES) if allowed is None else [s for s in allowed if s in STYLES]
        if not base:
            return None
        opts = [s for s in base if tried.get(s, 0) < 2] or base   # all tried twice -> reuse the permitted ones (as before)
        # user mix (2026-11-24 "most from the top, some from the side"): CHAND_TOP_SHARE=0.75 -> each choice first draws
        # the family (top = vertical_*, side = tilted/low_side), then Thompson sampling inside it (falls back if empty)
        share = os.environ.get("CHAND_TOP_SHARE")
        if share:
            top = self.rng.random() < float(share)
            fam = [s for s in opts if s.startswith("vertical") == top]
            opts = fam or opts
        draws = {s: self.rng.beta(a[s], b[s]) for s in opts}
        return max(draws, key=draws.get)

    def record(self, **t):
        t.setdefault("t", time.strftime("%Y-%m-%d %H:%M:%S"))
        t["reward"] = REWARD.get(t.get("outcome"))
        if os.environ.get("CHAND_COMPETITION") == "1":   # competition freeze: logged, but never changes the next choice
            t["frozen"] = True
            with open(self.path.with_name("grasp_brain_competition.jsonl"), "a") as f:
                f.write(json.dumps(t) + "\n")
            return
        self.tries.append(t)
        with open(self.path, "a") as f:
            f.write(json.dumps(t) + "\n")

    # ------------------------------------------------------------------ explaining
    def lessons(self):
        """Human-readable brain: what works per arm/shape/size, what fails, what not to do."""
        if os.environ.get("CHAND_COMPETITION") == "1":   # frozen: nothing new was learned -> leave the file as it is
            return LESSONS
        L = [f"# Grasp lessons (auto-written {time.strftime('%Y-%m-%d %H:%M')}, {len(self.tries)} tries in memory)", "",
             "Reward: binned +1, dropped on the way +0.4, missed 0, pushed until the guard stopped it -0.5.", "",
             "## Rules learned the hard way", *[f"- {x}" for x in STATIC_LESSONS], "",
             "## Grasp styles", *[f"- **{k}**: {v}" for k, v in STYLES.items()], "",
             "## Success rate per arm / shape / size (style: successes/tries)"]
        ctx = sorted({(t.get("arm"), t.get("shape"), t.get("size")) for t in self.tries if t.get("outcome")}, key=str)
        for arm, shape, size in ctx:
            c = self._counts({"arm": arm, "shape": shape, "size": size})
            n = {s: sum(1 for t in self.tries if t.get("style") == s and t.get("arm") == arm and t.get("shape") == shape
                        and t.get("size") == size and t.get("outcome")) for s in STYLES}
            parts = [f"{s} {c[s][0]:.1f}/{n[s]}" for s in STYLES if n[s]]
            a, b = self.posterior(arm, shape, size)
            best = max(STYLES, key=lambda s: a[s] / (a[s] + b[s]))
            L.append(f"- {arm} {size} {shape}: " + ", ".join(parts) + f"  -> next best guess: **{best}**")
        bad = [t for t in self.tries if t.get("outcome") == "contact"]
        L += ["", "## What NOT to do (guard stops = the arm pushed on something)"]
        L += [f"- {t.get('t')} {t.get('arm')} {t.get('size')} {t.get('shape')} style {t.get('style')}: {t.get('note', '')}" for t in bad[-10:]] or ["- none yet"]
        miss = [t for t in self.tries if t.get("outcome") == "missed"]
        L += ["", f"## Recent misses ({len(miss)} total; wrist photos in logs/grasp_frames/)"]
        L += [f"- {t.get('t')} {t.get('arm')} {t.get('size')} {t.get('shape')} r {t.get('r_mm')} mm style {t.get('style')}"
              f" photo {t.get('photo')}" for t in miss[-10:]] or ["- none"]
        LESSONS.write_text("\n".join(L) + "\n")
        return LESSONS
