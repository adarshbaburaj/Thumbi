"""Read-only grasp inspection. Cameras/perception + offline IK; NEVER connects to motors.

Extends perceive.py's existing diagnostics instead of duplicating its detector/grasp sampler.
No profile is promoted by this utility. Nulls mean unmeasured, never zero.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import uuid

import cv2
import numpy as np

import execute
import grasp_brain
import grasp_policy as policy
import kin
import perceive

HERE = Path(__file__).resolve().parent


def preflight(arm="right"):
    """Device visibility and local VLM health only; no motor connection or model load."""
    import cams
    import two_arm
    from urllib.parse import urlparse
    urls = (perceive.VLM_URL, perceive.FAST_URL)
    local = all(urlparse(url).hostname in ("localhost", "127.0.0.1", "::1") for url in urls)
    devices = {name: Path(path).exists() for name, path in cams.PATHS.items()}
    gpu = Path("/dev/nvmap").exists()
    vlm = {str(port): perceive.vlm_up(url, timeout=.5) if local else False
           for port, url in zip((8090, 8091), urls)}
    return dict(motion=False, camera_devices=devices, gpu_device_visible=gpu,
                arm_port_visible=Path(two_arm.PORTS[arm][0]).exists(), local_vlm_urls=local,
                vlm_health=vlm,
                inspection_ready=devices.get("top", False) and gpu and local and vlm["8090"],
                note="visibility is a preflight indication; it does not prove CUDA/camera/serial operation")


def require_runtime(*, camera=False, allow_cpu=False):
    """Fail before loading SAM when this process cannot access required devices."""
    import cams
    if camera and not Path(cams.PATHS["top"]).exists():
        raise RuntimeError("top-camera device is unavailable in this process; run from the Jetson terminal with device access")
    if not allow_cpu and not Path("/dev/nvmap").exists():
        raise RuntimeError("Jetson GPU device is unavailable; use the Jetson terminal, or --allow-cpu for explicit offline replay")
    if not allow_cpu:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable in this process; inspection stopped before loading SAM weights")


def plan_checks(plan, *, deliver=False, max_orientation_error_deg=5.):
    """Checks for the actual selected plan. Physical clearance stays a separate review.
    Pick-only excludes unused taught delivery paths; delivery includes the bin path.
    """
    paths = [plan["descend"], plan["lift"]]
    if deliver:
        paths += [plan["carry"], np.atleast_2d(plan["drop"])]
        if "drop_line" in plan:
            paths.append(plan["drop_line"])
    path = np.vstack(paths)
    lo = np.degrees([kin.LIMITS[j][0] for j in kin.JOINTS])
    hi = np.degrees([kin.LIMITS[j][1] for j in kin.JOINTS])
    joints = bool(np.isfinite(path).all() and ((path >= lo) & (path <= hi)).all())
    actual_axis = kin.fk(plan["q_grasp"])[:3, 2]
    angle = float(np.degrees(np.arccos(np.clip(np.dot(actual_axis, plan["axis"]), -1, 1))))
    target = plan.get("rock", {})
    radius = float(np.hypot(target["x_mm"]+plan.get("shift", [0, 0])[0],
                            target["y_mm"]+plan.get("shift", [0, 0])[1]))
    return {"joint_limits": joints, "tool_orientation": bool(np.isfinite(angle) and angle <= max_orientation_error_deg),
            "reach": execute.REACH_MM[0] <= radius <= execute.REACH_MM[1]}, angle


def clean(value):
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    return value


def save_json(path, value):
    Path(path).write_text(json.dumps(clean(value), indent=2, allow_nan=False) + "\n")


def unique_id():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ") + "_" + uuid.uuid4().hex[:8]


def to_px(xyz, calib):
    """Inverse of the actual observation model, including auto_corr, for an FK point.
    Never apply the inverse flat affine to a raised fingertip.
    """
    x = np.asarray(xyz, float).copy()
    if calib.get("auto_corr") is not None:
        C = np.vstack([calib["auto_corr"], [0, 0, 1]])
        x[:2] = np.linalg.solve(C, [*x[:2], 1])[:2]
    if calib.get("camera_mm") is not None:
        camera = np.asarray(calib["camera_mm"], float)
        flat = camera[:2] + (x[:2]-camera[:2]) * (camera[2]-calib["rock_top_z_mm"])/(camera[2]-x[2])
    elif calib.get("P_mm_to_px") is not None:
        return perceive.project(calib["P_mm_to_px"], [x])[0]
    else:
        flat = x[:2]
    A = np.vstack([calib["A_px_to_mm"], [0, 0, 1]])
    return np.linalg.solve(A, [*flat, 1])[:2]


def provisional_rock(obj, style, calib, observation_z=None):
    """Exactly the current predictor convention, for diagnosis. Assumptions are reported.
    low_side's half-height pixel projection is retained visibly as a suspected inconsistency.
    This never uses desired contact height as the camera observation height.
    """
    nominal = {"small": 30., "large": 45.}.get(obj.get("size"), 30.)
    z = observation_z if observation_z is not None else execute.table_z(calib) + nominal/(2 if style == "low_side" else 1)
    gs = [g for g in obj.get("grasps", []) if np.linalg.norm(
          np.asarray(calib["A_px_to_mm"])[:, :2] @ (np.array(g["close_dir_px"])*g["width_px"])) <= 55.]
    k = 1 if style == "vertical_2" else 0
    if style.startswith("vertical") and len(gs) <= k:
        raise ValueError("no distinct feasible contour candidate for this style")
    g = gs[k] if style.startswith("vertical") else None
    u, v = (g["u"], g["v"]) if g else (obj["u"], obj["v"])
    xy = perceive.to_mm_z(u, v, z, calib)
    rock = dict(x_mm=xy[0], y_mm=xy[1], id=obj["id"], shape=obj.get("shape"),
                size=obj["size"], style=style, grasp={"style": style})
    if g:
        n = np.asarray(calib["A_px_to_mm"])[:, :2] @ g["close_dir_px"]
        rock["width_mm"] = float(np.linalg.norm(n)*g["width_px"])
        if not g.get("round"):
            rock["close_dir_mm"] = (n / np.linalg.norm(n)).tolist()
    if style == "low_side":
        rock["approach_tilt_deg"] = 70.
    return rock, g, z


def finger_sweep(plan, width, calib, tool=None):
    """FK fixed-finger reference + moving-finger CONTACT estimate and swept corridor.
    Width is contact separation, not the opening in flight. Without a measured jaw mapping
    or pad geometry, show reference tracks; mark the full physical envelope unknown.
    """
    tool = tool or {}
    gap = tool.get("initial_opening_mm")
    contact_offset = np.asarray(tool.get("fixed_contact_offset_tool_mm") or [0, 0, 0], float)
    paths = []
    for q in plan["descend"]:
        T = kin.fk(q)
        fixed = T[:3, 3] + T[:3, :3] @ contact_offset
        moving = fixed - (gap if gap is not None else width)*T[:3, 0]
        paths.append([to_px(fixed, calib).tolist(), to_px(moving, calib).tolist()])
    cloud = np.asarray(paths).reshape(-1, 2).astype(np.float32)
    return {"finger_paths_px": paths, "corridor_px": cv2.convexHull(cloud)[:, 0, :].tolist(),
            "opening_mm": gap, "contact_separation_mm": width,
            "physical_pad_envelope_known": all(tool.get(k) is not None for k in
                                             ("fixed_contact_offset_tool_mm", "initial_opening_mm", "pad_width_mm", "pad_length_mm")),
            "warning": "FK reference tracks/contact estimate; corridor excludes unmeasured pad/body extent and is not a 3D safety certificate"}


def inspect_object(obj, objects, bins, calib, arm, data, brain, observation=None, observation_z=None):
    geom = policy.contour_geometry(obj["contour"])
    dims = data.get("object_dimensions", {}).get(obj.get("shape"), {}).get(obj["size"], {})
    pose = policy.resting_pose(obj, geom, dims, observation)
    fp = policy.fingerprint()["sha256"]
    xy = perceive.to_mm(obj["u"], obj["v"], calib)
    r, az = float(np.hypot(*xy)), float(np.degrees(np.arctan2(xy[1], xy[0])))
    profiles = policy.matching_profiles(data, obj, arm, pose["resting_pose"], r, az)
    candidates = []
    skill = json.loads((HERE / "skill.json").read_text())
    rt, _ = execute.memory_get(obj.get("shape") or "_other", arm)
    for style in policy.STYLES:
        profile = next((p for p in profiles if style in p.get("preferred_styles", [])), {})
        c = {"candidate_id": style, "style": style, "profile": profile,
             "history": policy.historical(brain, arm, obj.get("shape"), obj["size"], style, fp),
             "checks": {k: None for k in policy.HARD_CHECKS}, "features": {}, "concerns": []}
        c["checks"]["reach"] = execute.REACH_MM[0] <= r <= execute.REACH_MM[1]
        if style == "low_side":
            c["concerns"].append("half nominal object height used for observed feature; contact height does not justify this projection")
        try:
            rock, g, z = provisional_rock(obj, style, calib, observation_z)
            shift = execute.rt_to_world(rt, np.arctan2(rock["y_mm"], rock["x_mm"]))
            plan = execute.plan_pick(rock, skill, calib, shift=shift, dz=execute.G1_DZ.get(obj["size"], 0.))
            c.update(rock=rock, observation_feature_z_mm=z,
                     observation_height_source="operator" if observation_z is not None else "legacy size assumption; unvalidated",
                     planned_tcp=plan["tip"], q_grasp=plan["q_grasp"], q_pre=plan["q_pre"],
                     ik_residual_mm=plan["ik_err"], tilt_blend=plan["tilt_blend"],
                     tool_axis=plan["axis"], planned_fk=kin.fk_xyz(plan["q_grasp"]),
                     actual_tool_axis=kin.fk(plan["q_grasp"])[:3, 2])
            checks, error = plan_checks(plan, max_orientation_error_deg=profile.get("max_orientation_error_deg", 5.))
            c["checks"].update(checks)
            c["orientation_residual_deg"] = error
            # Natural tilted roll also needs a two-finger overlay. Estimate silhouette width
            # along the ACTUAL planned jaw axis rather than drawing only the centre dot.
            T = kin.fk(plan["q_grasp"])
            pts = np.asarray(obj["contour"]).reshape(-1, 2)
            contour_mm = np.array([perceive.to_mm_z(*p, z, calib) for p in pts])
            jaw_xy = T[:2, 0] / max(np.linalg.norm(T[:2, 0]), 1e-6)
            projected = contour_mm @ jaw_xy
            width = rock.get("width_mm", float(np.ptp(projected)))
            c["estimated_contact_width_mm"] = width
            c["fixed_finger_fk_reference_mm"] = T[:3, 3].tolist()
            c["planned_closing_direction_arm"] = (-T[:3, 0]).tolist()
            c["estimated_jaw_centre_mm"] = (T[:3, 3] - width/2*T[:3, 0]).tolist()
            c["physical_jaw_centre_mm"] = None  # pink pad offsets/opening have not been measured
            tool = (data.get("tool_geometry") or {}).get(arm, {})
            if width is not None:
                c["width_mm_flat_affine"] = width
                c["finger_sweep"] = finger_sweep(plan, width, calib, tool)
                max_gap, slack = tool.get("max_opening_mm"), tool.get("opening_slack_mm")
                c["checks"]["opening"] = None if max_gap is None or slack is None else bool(width+slack <= max_gap)
                # This is only a projected centre-line sweep. A collision is a useful exclusion;
                # a clear image never certifies the unmeasured physical hand or 3D trajectory.
                corridor = np.zeros((480, 640), np.uint8)
                cv2.fillPoly(corridor, [np.int32(c["finger_sweep"]["corridor_px"])], 1)
                for other in objects:
                    if other is obj or other.get("contour") is None:
                        continue
                    mask = np.zeros_like(corridor)
                    cv2.drawContours(mask, [np.asarray(other["contour"], np.int32)], -1, 1, -1)
                    if np.any(mask & corridor):
                        c["checks"]["object_clearance"] = False
                        c["concerns"].append("projected corridor intersects "+other["id"])
                for colour, b in bins.items():
                    if b.get("contour") is None:
                        continue
                    mask = np.zeros_like(corridor)
                    cv2.drawContours(mask, [np.asarray(b["contour"], np.int32)], -1, 1, -1)
                    if np.any(mask & corridor):
                        c["checks"]["bin_clearance"] = False
                        c["concerns"].append("projected corridor intersects "+colour+" bin")
            if g:
                c["contour_candidate"] = g
                a, b = g.get("contact_a_px"), g.get("contact_b_px")
                if a is not None and b is not None and observation_z is not None:
                    aa = perceive.to_mm_z(*a, observation_z, calib)
                    bb = perceive.to_mm_z(*b, observation_z, calib)
                    c["width_mm_projected_experimental"] = float(np.linalg.norm(np.subtract(aa, bb)))
                c["features"]["contact_geometry"] = float(np.clip(g["score"], 0, 1))
            c["features"]["IK_quality"] = float(np.clip(1-plan["ik_err"]/6, 0, 1))
            c["concerns"].append("IK plan is provisional: physical table/pads/contact height and shared workspace not certified")
        except (ValueError, np.linalg.LinAlgError) as e:
            c["planning_error"] = str(e)
        # No invented clearance, success, or duration normalization.
        if profile:
            stats = profile.get("history", {})
            c["features"]["historical_reliability"] = policy.posterior(stats.get("successes", 0), stats.get("failures", 0))["conservative"]
            duration = profile.get("average_attempt_duration_s")
            if duration:
                c["features"]["execution_efficiency"] = 1/(1+duration/60)
        candidates.append(c)
    ranked = policy.rank(candidates, fingerprint_sha=fp)
    metric_dimensions = None
    if observation_z is not None:
        points = np.array([perceive.to_mm_z(*p, observation_z, calib)
                           for p in np.asarray(obj["contour"]).reshape(-1, 2)], np.float32)
        _, wh, _ = cv2.minAreaRect(points.reshape(-1, 1, 2))
        metric_dimensions = sorted(wh)
    return {"track_id": obj.get("tid"), "observation_id": obj["id"],
            "track_id_note": "one-shot detector has no persistent track; IDs are observation-local" if obj.get("tid") is None else None,
            "shape": obj.get("shape"), "colour": obj.get("colour"), "size": obj.get("size"),
            "shape_confidence": obj.get("shape_confidence"), "shape_source": obj.get("shape_src"),
            "segmentation_confidence": obj.get("score"), "size_uncertain": obj.get("size_uncertain"),
            "resting_pose": pose, "position_arm_mm_flat_reference": xy,
            "model_reference_table_z_mm": execute.table_z(calib),
            "physical_table_z_mm": data.get("physical_table_z_mm", {}).get(arm),
            "visible_feature_z_mm": observation_z, "desired_contact_height_above_physical_table_mm": None,
            "width_px": geom["width_px"], "length_px": geom["length_px"],
            "width_mm": metric_dimensions[0] if metric_dimensions else None,
            "length_mm": metric_dimensions[1] if metric_dimensions else None,
            "contour": obj["contour"], "existing_grasps": obj.get("grasps", []),
            "candidates": candidates, "policy": ranked,
            "recommended_style": None if ranked["selected"] is None else ranked["selected"]["style"],
            "cube_route": "legacy unchanged" if obj.get("shape") == "cube" else None,
            "safety": "defer until hard checks and current-rig validation are complete"}


def draw_object(image, obj, report):
    vis = image.copy()
    mask = obj.get("mask")
    if mask is not None:
        vis[mask.astype(bool)] = (vis[mask.astype(bool)]*.6 + np.array([0, 180, 180])*.4).astype(np.uint8)
    cv2.drawContours(vis, [np.asarray(obj["contour"], np.int32)], -1, (0, 255, 255), 2)
    for i, g in enumerate(obj.get("grasps", [])):
        p = np.array([g["u"], g["v"]]); n = np.array(g["close_dir_px"])
        a = tuple(np.round(p-n*g["width_px"]/2).astype(int)); b = tuple(np.round(p+n*g["width_px"]/2).astype(int))
        cv2.arrowedLine(vis, a, b, (255, 180, 0), 2, tipLength=.2)
        cv2.putText(vis, f"{i+1} {g['width_px']:.1f}px", a, 0, .4, (255, 255, 0), 1)
    # One separate overlay per style is saved below; overview uses vertical_1 if it planned.
    return vis


def draw_sweep(image, candidate):
    vis = image.copy()
    sweep = candidate.get("finger_sweep")
    if sweep:
        corridor = np.ascontiguousarray(sweep["corridor_px"], dtype=np.int32).reshape(-1, 1, 2)
        cv2.polylines(vis, [corridor], True, (120, 80, 255), 1)
        points = np.int32(sweep["finger_paths_px"])
        for finger in (0, 1):
            # Slicing (N, 2 fingers, 2 coordinates) leaves a strided array. OpenCV
            # checkVector rejects it; each contour must own a contiguous int32 view.
            path = np.ascontiguousarray(points[:, finger], dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(vis, [path], False, (255, 100, 255), 2)
            cv2.circle(vis, tuple(points[-1, finger]), 5, (255, 255, 255), -1)
    for i, line in enumerate([candidate["style"]+": PROVISIONAL, NOT CLEARED", "FK finger tracks / estimated contact separation", "Physical pads + open-jaw sweep need measurement"]):
        cv2.putText(vis, line, (8, 20+18*i), 0, .43, (0, 0, 255), 1)
    return vis


def run(image, output, arm="right", no_vlm=False, profiles=None, observation=None, observation_z=None, observation_index=None):
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    if image is None or image.shape[:2] != (480, 640):
        raise ValueError("inspection requires a valid 640x480 working frame; do not silently rescale calibration")
    cv2.imwrite(str(output / "initial_top.jpg"), image)
    objs, bins, timing = perceive.detect_g1(image, classify=not no_vlm, diagnostics=True)
    if len(objs) > 1 and (observation is not None or observation_z is not None) and observation_index is None:
        raise ValueError("select --object INDEX for an operator pose/feature-height observation in a multi-object scene")
    data = policy.load_profiles(profiles or HERE / "grasp_profiles.json")
    calib = json.loads((HERE / ("calib.json" if arm == "right" else "calib_left.json")).read_text())
    brain = grasp_brain.GraspBrain()
    reports = []
    for i, obj in enumerate(objs):
        selected = observation_index is None or i == observation_index
        report = inspect_object(obj, objs, bins, calib, arm, data, brain,
                                observation if selected else None, observation_z if selected else None)
        report["index"] = i
        stem = f"object_{i:02d}"
        report["mask_file"] = f"{stem}_mask.png"
        report["mask_note"] = "original SAM segmentation, not a reconstructed filled contour"
        # Preserve useful perception/planning evidence even if a later renderer fails.
        save_json(output / f"{stem}.json", report)
        cv2.imwrite(str(output / f"{stem}_mask.png"), obj["mask"].astype(np.uint8)*255)
        overlay = draw_object(image, obj, report)
        cv2.putText(overlay, f"{i}: {obj['colour']} {obj['size']} {obj['shape']} / pose {report['resting_pose']['resting_pose']}", (8, 475), 0, .44, (0, 0, 255), 1)
        cv2.imwrite(str(output / f"{stem}.jpg"), overlay)
        for c in report["candidates"]:
            cv2.imwrite(str(output / f"{stem}_{c['style']}.jpg"), draw_sweep(overlay, c))
        reports.append(report)
    import hashlib
    profile_path = Path(profiles or HERE / "grasp_profiles.json")
    manifest = dict(inspection_id=output.name, timestamp=datetime.now(timezone.utc).isoformat(), arm=arm,
                    configuration_fingerprint=policy.fingerprint(), timing=timing, objects=reports,
                    profiles_sha256=hashlib.sha256(profile_path.read_bytes()).hexdigest(),
                    source="saved_image_or_camera", motion=False, bins=bins)
    save_json(output / "inspection.json", manifest)
    return manifest, objs, bins


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image", nargs="?", help="saved top frame; omitted = camera only, no motors")
    p.add_argument("--arm", choices=("right", "left"), default="right")
    p.add_argument("--output", type=Path)
    p.add_argument("--no-vlm", action="store_true")
    p.add_argument("--profiles", type=Path)
    p.add_argument("--object", type=int, help="object index to associate operator pose/feature height with")
    p.add_argument("--resting-pose", choices=policy.POSES)
    p.add_argument("--observation-z-mm", type=float, help="independently established visible feature Z in arm/FK frame; NOT contact Z")
    p.add_argument("--preflight", action="store_true", help="report device/local VLM availability without model load or motor connection")
    p.add_argument("--allow-cpu", action="store_true", help="explicitly allow slow saved-image SAM replay without Jetson GPU devices")
    args = p.parse_args()
    if args.preflight:
        status = preflight(args.arm)
        print(json.dumps(status, indent=2))
        return 0 if status["inspection_ready"] else 2
    try:
        require_runtime(camera=not args.image, allow_cpu=args.allow_cpu)
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    if args.image:
        img = cv2.imread(args.image)
    else:
        import cams
        cam = cams.Cams.start(("top",))
        try:
            img = cam.fresh("top", settle_frames=3)
        finally:
            cam.stop()
    observation = {"resting_pose": args.resting_pose, "source": "operator", "confidence": None} if args.resting_pose else None
    output = args.output or HERE / "logs/grasp_frames" / ("inspect_"+unique_id())
    manifest, _, _ = run(img, output, args.arm, args.no_vlm, args.profiles, observation, args.observation_z_mm, args.object)
    print(f"NO ARM CONNECTION. {len(manifest['objects'])} objects. Report: {output/'inspection.json'}")
    for obj in manifest["objects"]:
        print(obj["index"], obj["observation_id"], "pose", obj["resting_pose"]["resting_pose"], "recommendation", obj["recommended_style"] or "DEFER")
    return 0


if __name__ == "__main__":
    sys.exit(main())
