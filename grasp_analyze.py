"""Evidence-based grasp diagnosis, including existing round summaries. No hardware access.
An empty close is an outcome; physical cause stays UNKNOWN without independent evidence.
"""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import statistics

from grasp_inspect import clean, save_json

CATEGORIES = ("EMPTY_CLOSE", "ABOVE_OBJECT", "BELOW_CONTACT_HEIGHT", "LATERAL_OFFSET",
              "LONGITUDINAL_OFFSET", "INSUFFICIENT_OPENING", "UNSTABLE_CONTACT",
              "OBJECT_ROLLED", "OBJECT_DISPLACED", "SLIP_AFTER_LIFT", "TABLE_CONTACT",
              "BIN_CONTACT", "IK_FAILURE", "STALE_CAMERA_FRAME", "OBJECT_NOT_VISIBLE",
              "INVALID_TELEMETRY", "UNKNOWN")


def diagnose(evidence):
    findings, plausible = [], []

    def finding(category, why):
        findings.append({"category": category, "evidence": why})

    if evidence.get("telemetry_valid") is False:
        finding("INVALID_TELEMETRY", "explicit telemetry validation failure; no inferred position or motion recovery")
    if evidence.get("camera_fresh") is False:
        finding("STALE_CAMERA_FRAME", "frame freshness check failed")
    if evidence.get("object_visible") is False or evidence.get("fingers_visible") is False:
        finding("OBJECT_NOT_VISIBLE", "target/fingers not observable; alignment not established")
    if evidence.get("ik_failed") is True:
        finding("IK_FAILURE", evidence.get("planning_error", "IK/posture planning rejected"))
    for k in ("table_contact", "bin_contact"):
        if evidence.get(k) is True:
            finding(k.upper(), "independently identified contact with "+k.split('_')[0])
    if evidence.get("unknown_contact") is True:
        plausible += ["TABLE_CONTACT", "BIN_CONTACT", "OBJECT_DISPLACED"]
    if evidence.get("empty_close") is True:
        finding("EMPTY_CLOSE", "valid contact/hold telemetry reports no object")
        plausible += ["ABOVE_OBJECT", "LATERAL_OFFSET", "LONGITUDINAL_OFFSET", "INSUFFICIENT_OPENING"]
    e, f = evidence.get("e"), evidence.get("f")
    if isinstance(e, (int, float)) and math.isfinite(e) and abs(e) > .08:
        finding("LATERAL_OFFSET", f"wrist e={e:+.3f} gap; image-plane offset, physical cause unproven")
    if isinstance(f, (int, float)) and math.isfinite(f) and not -.40 <= f <= .10:
        finding("LONGITUDINAL_OFFSET", f"wrist f={f:+.3f} gap; image-plane offset, height/target identity remain confounders")
    # Width ratio alone, a VLM answer, or commanded FK never establishes height.
    if evidence.get("independent_contact_height_verified") is True:
        z = evidence.get("measured_contact_z_mm")
        lo, hi = evidence.get("object_contact_z_interval_mm", [None, None])
        if all(isinstance(x, (int, float)) and math.isfinite(x) for x in (z, lo, hi)):
            if z > hi:
                finding("ABOVE_OBJECT", f"measured physical contact Z {z} > independent interval [{lo}, {hi}]")
            elif z < lo:
                finding("BELOW_CONTACT_HEIGHT", f"measured physical contact Z {z} < independent interval [{lo}, {hi}]")
    if evidence.get("measured_opening_mm") is not None and evidence.get("required_opening_mm") is not None:
        if evidence["measured_opening_mm"] < evidence["required_opening_mm"]:
            finding("INSUFFICIENT_OPENING", "measured opening smaller than measured required contact width + slack")
    if evidence.get("object_rolled_verified") is True:
        finding("OBJECT_ROLLED", "tracked target position/orientation changed during approach; rolling independently verified")
    elif evidence.get("object_displaced_verified") is True:
        finding("OBJECT_DISPLACED", "same target displaced during approach")
    if evidence.get("unstable_contact_verified") is True:
        finding("UNSTABLE_CONTACT", "closure images independently show object ejection or unstable contacts")
    if (evidence.get("telemetry_valid") is True and evidence.get("initial_held") is True
            and evidence.get("post_lift_held") is False):
        finding("SLIP_AFTER_LIFT", "valid immediate hold followed by empty post-lift hold")
    if not findings or (evidence.get("empty_close") and not any(x["category"] not in ("EMPTY_CLOSE",) for x in findings)):
        finding("UNKNOWN", "available evidence does not establish the physical cause")
    categories = {x["category"] for x in findings}
    if categories & {"TABLE_CONTACT", "BIN_CONTACT"}:
        recovery = "exclude this trajectory; retreat only with valid measured telemetry and a verified path; no same-path retry"
    elif "INVALID_TELEMETRY" in categories:
        recovery = "FAULT_POSITION_UNKNOWN: no autonomous home/retreat; operator establishes physical state"
    elif "SLIP_AFTER_LIFT" in categories or "UNSTABLE_CONTACT" in categories:
        recovery = "reobserve; compare another validated contact pair/approach; keep torque unchanged"
    elif categories & {"OBJECT_ROLLED", "OBJECT_DISPLACED"}:
        recovery = "reobserve target; exclude pushing approach; defer while other profitable work remains"
    elif "OBJECT_NOT_VISIBLE" in categories or "STALE_CAMERA_FRAME" in categories:
        recovery = "fresh wrist observation; defer if target identity/fingers remain unavailable"
    elif "LONGITUDINAL_OFFSET" in categories:
        recovery = "inspect target identity and depth from safe pre-grasp; validate complete corrected path before a trial"
    elif "LATERAL_OFFSET" in categories:
        recovery = "existing bounded lateral correction only if target identity and whole corrected approach are verified"
    else:
        recovery = "reobserve; review pre-close image and measured contact geometry; bounded retries only; otherwise defer"
    return {"findings": findings, "plausible_unconfirmed_causes": sorted(set(plausible)-categories),
            "recovery": recovery, "automatic_correction": None}


def legacy_evidence(job):
    zone = (job.get("zone") or [{}])[-1]
    result = job.get("res") or job.get("execution") or {}
    grasps = job.get("grasps") or result.get("grasps") or []
    # The round schema stores result under different keys in older versions. Never parse unrelated arm stdout.
    for value in job.values():
        if isinstance(value, dict) and "grasps" in value:
            result, grasps = value, value["grasps"]
            break
    initial = grasps[-1].get("held") if grasps else None
    lift = result.get("lifted") or {}
    e = {"e": zone.get("e"), "f": zone.get("f"), "w": zone.get("w"),
         "initial_held": initial, "post_lift_held": None, "telemetry_valid": None,
         "empty_close": bool(grasps) and initial is False and grasps[-1].get("contact") is None,
         "fingers_visible": False if "grips not visible" in zone.get("why", "") else None,
         "object_visible": False if "not in the wrist" in zone.get("why", "") else None}
    if initial is True and result.get("held") is False and lift:
        # Older holding() result lacks an explicit post-lift boolean / all-read validity.
        e["legacy_slip_indication"] = True
    return e


def load_attempts(paths):
    rows = []
    for path in paths:
        p = Path(path)
        data = json.loads(p.read_text())
        if data.get("dry") is True or data.get("live") is False:
            continue
        for i, job in enumerate(data.get("jobs", [data])):
            row = dict(job)
            row["source_file"] = str(p)
            row.setdefault("trial_id", f"legacy:{p.name}:{i}")
            row["diagnosis"] = diagnose(row.get("evidence") or legacy_evidence(row))
            rows.append(row)
    # Unique trial identity; a record supplied twice must not count twice.
    return list({r["trial_id"]: r for r in rows}.values())


def trial_table(rows):
    groups = defaultdict(list)
    for r in rows:
        if r.get("live") is False or r.get("physical_attempt_started") is False:
            continue
        key = (r.get("arm"), r.get("shape"), r.get("size"), r.get("resting_pose", "unknown"),
               r.get("selected_style") or r.get("style") or "demo/unspecified")
        if isinstance(key[3], dict):
            key = (*key[:3], key[3].get("resting_pose", "unknown"), key[4])
        groups[key].append(r)
    out = []
    for key, group in sorted(groups.items(), key=lambda x: str(x[0])):
        evidence = [r.get("evidence") or legacy_evidence(r) for r in group]
        def rate(field):
            known = [e[field] for e in evidence if isinstance(e.get(field), bool)]
            return f"{sum(known)}/{len(known)}" if known else "unknown"
        durations = [r.get("total_attempt_duration_s", r.get("t_job")) for r in group]
        durations = [d for d in durations if isinstance(d, (float, int)) and math.isfinite(d)]
        common = Counter(f["category"] for r in group for f in r["diagnosis"]["findings"])
        out.append(dict(zip(("arm", "shape", "size", "resting_pose", "style"), key)) |
                   {"trials": len(group), "initial_grasp": rate("initial_held"), "post_lift": rate("post_lift_held"),
                    "correct_delivery": rate("verified_correct_delivery"),
                    "legacy_software_binned": sum(str(r.get("result", "")).startswith("binned") for r in group),
                    "mean_attempt_s": round(statistics.mean(durations), 2) if durations else None,
                    "common_failure": common.most_common(1)[0][0] if common else "UNKNOWN",
                    "recommended_approach": "pending controlled current-rig trials",
                    "competition_validated": False})
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reports", nargs="+", type=Path, help="round summary JSON or trial.json")
    p.add_argument("--output", type=Path, default=Path("logs/sage_analysis.json"))
    args = p.parse_args()
    rows = load_attempts(args.reports)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = {"attempts": rows, "table": trial_table(rows),
              "warning": "legacy software binned does not verify correct delivery; unknowns are not successes"}
    save_json(args.output, report)
    print(json.dumps(clean(report["table"]), indent=2)); print(args.output)


if __name__ == "__main__":
    main()
