"""SAGE: local, deterministic recommendations. No hardware access and no parameter writes.

Unknown safety checks exclude a candidate. Historical labels are hypotheses unless their
configuration fingerprint matches. Cube execution always stays on the legacy path.
"""
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
STYLES = ("vertical_1", "vertical_2", "tilted", "low_side")
POSES = ("upright", "sideways", "angled", "unknown")
WEIGHTS = dict(historical_reliability=.35, contact_geometry=.30,
               clearance_quality=.20, IK_quality=.10, execution_efficiency=.05)
HARD_CHECKS = ("opening", "joint_limits", "reach", "table_clearance", "bin_clearance",
               "object_clearance", "shared_workspace", "tool_orientation", "approach_retreat")
POINTS = {("cube", "small"): 1, ("cube", "large"): 2,
          ("cylinder", "small"): 2, ("cylinder", "large"): 3,
          ("dodecahedron", "small"): 3, ("dodecahedron", "large"): 4,
          ("pentagonal prism", "small"): 5, ("pentagonal prism", "large"): 5}


def fingerprint(root=HERE):
    """Full hashes of configuration AND decision/controller code; absent files are explicit.
    Exclude grasp_profiles itself to avoid a self-referential fingerprint.
    """
    root = Path(root)
    names = ["calib.json", "calib_left.json", "skill.json", "demo_skills_right.json",
             "demo_skills_left.json", "rest_poses.json", "grasp_memory.json", "tune.json",
             "limits_measured.json", "execute.py", "perceive.py", "kin.py", "two_arm.py",
             "grasp_brain.py", "grasp_brain.jsonl", "mission.py", "grasp_policy.py",
             "grasp_inspect.py", "grasp_trial.py", "assets/so101_new_calib.urdf"]
    paths = {n: root / n for n in names}
    motor = Path.home() / ".cache/huggingface/lerobot/calibration/robots/so_follower"
    paths.update({f"motor/{n}.json": motor / f"{n}.json" for n in ("thumbi_right", "thumbi_left")})
    files = {n: hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else "absent"
             for n, p in paths.items()}
    return {"sha256": hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest(), "files": files}


def load_profiles(path=HERE / "grasp_profiles.json"):
    data = json.loads(Path(path).read_text())
    if data.get("schema_version") != 1:
        raise ValueError("unsupported grasp profile schema")
    return data


def posterior(successes, failures):
    """Beta(1+s,1+f); one standard deviation below mean, clipped to [0,1].
    A conservative ranking feature, NOT a calibrated confidence bound. 2/2 -> .556.
    """
    a, b = 1 + successes, 1 + failures
    mean = a / (a + b)
    return dict(successes=successes, failures=failures, mean=mean,
                conservative=max(0., mean - math.sqrt(a*b / ((a+b)**2 * (a+b+1)))))


def historical(brain, arm, shape, size, style, current_fingerprint=None):
    # Reuse raw GraspBrain observations ONCE, at the exact context. No overlapping backoff.
    rows = [r for r in brain.tries if all(r.get(k) == v for k, v in
            dict(arm=arm, shape=shape, size=size, style=style).items())]
    known = [r for r in rows if r.get("outcome") in ("binned", "missed", "dropped", "contact")]
    s = sum(r.get("outcome") == "binned" for r in known)
    matched = [r for r in known if current_fingerprint is not None and
               r.get("configuration_fingerprint") == current_fingerprint]
    return {"legacy_label_posterior": posterior(s, len(known)-s),
            "current_configuration_observations": len(matched),
            "correct_delivery_posterior": None,
            "warning": "legacy binned/handoff labels do not independently verify correct delivery"}


def contour_geometry(contour):
    c = np.asarray(contour, np.float32).reshape(-1, 1, 2)
    (_, _), (w, h), angle = cv2.minAreaRect(c)
    p = c[:, 0, :].astype(float)
    _, vec = np.linalg.eigh(np.cov(p.T))
    major = vec[:, -1]
    perimeter = cv2.arcLength(c, True)
    area = cv2.contourArea(c)
    ellipse = None
    if len(c) >= 5:
        _, axes, eangle = cv2.fitEllipse(c)
        ellipse = {"axes_px": list(axes), "angle_deg": eangle}
    return dict(width_px=min(w, h), length_px=max(w, h),
                aspect=max(w, h)/max(min(w, h), 1e-6), rect_angle_deg=angle,
                circularity=4*math.pi*area/max(perimeter**2, 1e-6),
                major_axis_px=major.tolist(), ellipse=ellipse)


def resting_pose(obj, geometry, dimensions=None, observation=None):
    """Keep identity, silhouette evidence, independent pose observation and heights separate.
    Aspect/circularity/ellipse provide hypotheses, never a universal cylinder threshold.
    observation may be an operator or independent wrist assessment; a VLM alone stays advisory.
    dimensions must be measured/official, with source and uncertainty. No default millimetres.
    """
    dim = dimensions or {}
    pose, confidence, source = "unknown", None, "insufficient evidence"
    if observation and observation.get("source") in ("operator", "validated_wrist"):
        pose = observation.get("resting_pose", "unknown")
        if pose not in POSES:
            raise ValueError("invalid resting pose")
        confidence, source = observation.get("confidence"), observation["source"]
    hypotheses = []
    if obj.get("shape") == "cylinder":
        hypotheses = ["upright: visible circular end + measured diameter agreement required",
                      "sideways: longitudinal axis + measured diameter/length agreement required",
                      "angled: independent side/wrist evidence required"]
    elif "prism" in str(obj.get("shape")) or obj.get("shape") == "dodecahedron":
        hypotheses = ["identify visible support/contact faces from wrist or operator; silhouette insufficient"]
    height = None
    if dim.get("source") and dim.get("uncertainty_mm") is not None:
        if obj.get("shape") == "cylinder" and pose in ("upright", "sideways"):
            height = dim.get("axial_length_mm" if pose == "upright" else "diameter_mm")
        elif pose != "unknown":
            height = (dim.get("resting_heights_mm") or {}).get(pose)
    return {"resting_pose": pose, "resting_pose_confidence": confidence, "source": source,
            "geometry": geometry, "hypotheses": hypotheses,
            "height_mm": height, "height_uncertainty_mm": dim.get("uncertainty_mm") if height is not None else None,
            "centre_height_mm": None if height is None else height/2,
            "note": "feature observation height and desired contact height are independent"}


def matching_profiles(data, obj, arm, pose, radius, azimuth):
    return [p for p in data["profiles"] if p.get("arm") == arm and p.get("shape") == obj.get("shape")
            and p.get("size") == obj.get("size") and p.get("resting_pose") == pose
            and p.get("reach_region") is not None
            and p["reach_region"]["r_mm"][0] <= radius <= p["reach_region"]["r_mm"][1]
            and p["reach_region"]["az_deg"][0] <= azimuth <= p["reach_region"]["az_deg"][1]]


def rank(candidates, *, competition=True, authorized_training=False, fingerprint_sha=None):
    """Rank fully checked candidates; an empty list remains empty. Stable ties by candidate ID.
    Features: posterior lower score; contour overlap score [0,1]; min clearance/margin
    [0,1]; 1-IK_mm/6 clipped; 1/(1+mean_seconds/60). Unknown features reject.
    Profiles use independent trial IDs as the sole current reliability source.
    """
    accepted, rejected = [], []
    for candidate in candidates:
        c = dict(candidate)
        checks, profile = c.get("checks", {}), c.get("profile") or {}
        why = [f"{k}: {checks.get(k, 'unknown')}" for k in HARD_CHECKS if checks.get(k) is not True]
        if competition:
            if profile.get("enabled") is not True or profile.get("experimental") is not False:
                why.append("no enabled competition profile")
            if not fingerprint_sha or profile.get("configuration_fingerprint") != fingerprint_sha:
                why.append("profile configuration is unvalidated/stale")
            if not profile.get("trial_ids") or profile.get("live_validation_attempts", 0) < 1:
                why.append("no current live validation")
        elif not authorized_training:
            why.append("training exploration needs explicit operator authorization")
        f = c.get("features", {})
        for k in WEIGHTS:
            if not isinstance(f.get(k), (float, int)) or not math.isfinite(f[k]) or not 0 <= f[k] <= 1:
                why.append(f"undefined/invalid normalized feature {k}")
        if why:
            c["rejection_reasons"] = why
            rejected.append(c)
        else:
            c["policy_score"] = sum(WEIGHTS[k]*f[k] for k in WEIGHTS)
            accepted.append(c)
    accepted.sort(key=lambda c: (-c["policy_score"], str(c["candidate_id"])))
    return dict(status="recommend" if accepted else "defer", selected=accepted[0] if accepted else None,
                accepted=accepted, rejected=rejected)


def expected_points_per_minute(profile):
    # No substitution of initial grasp success or legacy 'binned' for verified delivery.
    n = profile.get("verified_delivery_attempts", 0)
    duration = profile.get("average_attempt_duration_s")
    if not n or not duration or duration <= 0:
        return None
    s = profile.get("verified_correct_deliveries", 0)
    if not 0 <= s <= n:
        return None
    p = posterior(s, n-s)["conservative"]
    return POINTS.get((profile.get("shape"), profile.get("size")), 0)*p*60/duration
