"""One-object trials using the existing Mover and pick_place; dry-run is the default.

Live requires a current inspection, a documented physical clearance review, then an
interactive approval of the exact trial. No automatic home/disconnect torque change.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

import execute
import grasp_analyze
import grasp_inspect as inspect
import grasp_policy as policy
import kin

HERE = Path(__file__).resolve().parent


class VisualGateAbort(RuntimeError):
    """Known visual rejection; do not mislabel it as a serial communication failure."""


def detected_bin_target(colour, bins, calib, arm):
    """Use fresh bin observation and existing demo drop convention; never guessed XY.
    The 60 mm observation plane is explicitly the current G1 convention, not a new
    measurement of the rim. Physical clearance still requires operator review.
    """
    import perceive
    if colour not in bins:
        raise ValueError(f"requested {colour} bin is not detected; no fallback destination")
    bin_ = bins[colour]
    box = bin_.get("box")
    if box is None or box[0] <= 1 or box[1] <= 1 or box[2] >= 638 or box[3] >= 478:
        raise ValueError(f"requested {colour} bin is clipped or lacks a full outline")
    observation_z = execute.table_z(calib) + 60.
    xy = np.asarray(perceive.to_mm_z(bin_["u"], bin_["v"], observation_z, calib), float)
    demo_file = HERE / f"demo_skills_{arm}.json"
    drop = (json.loads(demo_file.read_text()).get("drop_style", {}).get(colour)
            if demo_file.exists() else None)
    if drop:
        radial = xy/max(np.linalg.norm(xy), 1e-6)
        tangent = np.array([-radial[1], radial[0]])
        xy += drop["radial_mm"]*radial + drop["tangential_mm"]*tangent
    pixel = inspect.to_px([*xy, observation_z], calib)
    if cv2.pointPolygonTest(np.asarray(bin_["contour"], np.float32), tuple(map(float, pixel)), True) <= 0:
        raise ValueError("demonstrated drop correction leaves the detected bin; no fallback")
    return dict(colour=colour, xy_mm=xy.tolist(), detected_pixel=[bin_["u"], bin_["v"]],
                release_pixel_at_observation_plane=pixel.tolist(), observation_z_mm=observation_z,
                observation_height_source="existing G1 nominal mid-wall convention, not newly measured",
                drop_height_mm=min(drop["tip_height_mm"], execute.G1_DROP_INTO_MM) if drop else None)


def prepare(obj, arm, style, calib, bin_xy=None, observation_z=None, drop_height_mm=None):
    rock, _, _ = inspect.provisional_rock(obj, style, calib, observation_z)
    skill = json.loads((HERE / "skill.json").read_text())
    if drop_height_mm is not None:
        rock["drop_h_mm"] = drop_height_mm
    rt, _ = execute.memory_get(obj.get("shape") or "_other", arm)
    shift = execute.rt_to_world(rt, np.arctan2(rock["y_mm"], rock["x_mm"]))
    plan = execute.plan_pick(rock, skill, calib, shift=shift,
                             dz=execute.G1_DZ.get(obj["size"], 0.), bin_xy=bin_xy)
    return plan, skill


def validate_review(review, candidate, fp):
    errors = []
    if review.get("configuration_fingerprint") != fp:
        errors.append("clearance review configuration fingerprint differs")
    if review.get("candidate_id") != candidate["style"]:
        errors.append("clearance review is for another style")
    if not review.get("operator") or not review.get("physical_evidence"):
        errors.append("physical clearance review needs operator and evidence references")
    for k in policy.HARD_CHECKS:
        if review.get("checks", {}).get(k) is not True:
            errors.append(f"{k} has not been physically reviewed")
    return errors


def scene_changes(before, bins_before, after, bins_after):
    """Invalidate review if any target, obstacle or bin changes or association is ambiguous."""
    problems = []
    if len(before) != len(after):
        return ["object count changed"]

    def mask_of(obj):
        if obj.get("mask") is not None:
            return np.asarray(obj["mask"], bool)
        mask = np.zeros((480, 640), np.uint8)
        cv2.drawContours(mask, [np.asarray(obj["contour"], np.int32)], -1, 1, -1)
        return mask.astype(bool)

    def same_footprint(a, b):
        ma, mb = mask_of(a), mask_of(b)
        union = np.count_nonzero(ma | mb)
        return union > 0 and np.count_nonzero(ma & mb)/union >= .90

    used = set()
    for obj in before:
        matches = [i for i, new in enumerate(after) if i not in used
                   and all(new.get(k) == obj.get(k) for k in ("colour", "shape", "size"))
                   and np.hypot(new["u"]-obj["u"], new["v"]-obj["v"]) <= 3]
        if len(matches) != 1:
            problems.append("object moved or identity ambiguous: "+obj["id"])
            continue
        i = matches[0]; used.add(i)
        if not same_footprint(obj, after[i]):
            problems.append("object footprint/orientation changed: "+obj["id"])
    if set(bins_before) != set(bins_after):
        problems.append("bin visibility changed")
    for colour in set(bins_before) & set(bins_after):
        if not same_footprint(bins_before[colour], bins_after[colour]):
            problems.append("bin moved or its footprint changed: "+colour)
    return problems


class TrialMover(execute.Mover):
    """Telemetry taps around golden methods; motion and force control are inherited.
    No disk/camera/model work inside the 50 Hz controller loop.
    """
    def __init__(self, follower, record, capture, output, arm):
        super().__init__(follower, name=arm)
        self.record, self.capture, self.output = record, capture, output
        self.sequence = 0
        self.trial_samples = []

    def read(self, *args, **kwargs):
        measured = super().read(*args, **kwargs)
        # Buffer every measured sample, including moves longer than Mover.tele's 8 s window.
        if hasattr(self, "trial_samples"):
            self.trial_samples.append((time.time_ns(), measured.copy(),
                                       np.asarray(getattr(self, "q_cmd", self.q)).copy(), self.load.copy()))
        return measured

    def snapshot(self, phase):
        measured = self.read()
        valid = measured.shape == (5,) and np.isfinite(measured).all()
        if not valid:
            self.record["evidence"]["telemetry_valid"] = False
            raise RuntimeError("invalid measured joint telemetry")
        planned = np.asarray(getattr(self, "q_cmd", self.q))
        pos, load, current = self.grip_sense()
        telemetry_valid = bool(np.isfinite([pos, load, current]).all() and current >= 0)
        if not telemetry_valid:
            self.record["evidence"]["telemetry_valid"] = False
            raise RuntimeError("invalid gripper telemetry; hold is not independently established")
        sample = dict(phase=phase, timestamp=datetime.now(timezone.utc).isoformat(), time_ns=time.time_ns(),
                      q_measured_deg=measured, q_commanded_deg=planned,
                      planned_fk_mm=kin.fk_xyz(planned), measured_fk_mm=kin.fk_xyz(measured),
                      gripper_position=pos, load_pct=load, current_raw=current, temperature_c=self.grip_temp(),
                      arm_load_pct=self.load.copy())
        self.record.setdefault("telemetry", []).append(inspect.clean(sample))
        inspect.save_json(self.output / "trial.json", self.record)
        return sample

    def grasp_ff(self, *args, **kwargs):
        self.capture("immediately_before_closure")
        im = self.capture("preclose_zone", only_wrist=True)
        fingers, _ = __import__("perceive").wrist_fingers(im)
        self.record["evidence"]["fingers_visible"] = fingers is not None
        zone = __import__("perceive").grasp_zone(im, self.record["colour"], self.output / "preclose_zone.jpg")
        self.record["wrist_zone"] = zone
        for k in ("e", "f", "w"):
            self.record["evidence"][k] = zone.get(k)
        self.record["evidence"]["object_visible"] = "e" in zone
        if fingers is None or "e" not in zone or not zone["ok"]:
            self.snapshot("visual_gate_rejected")
            raise VisualGateAbort("trial stopped before closing: target/finger geometry not established: "+zone["why"])
        self.snapshot("before_closure")
        result = super().grasp_ff(*args, **kwargs)
        self.record["closure"] = inspect.clean(result)
        self.record["evidence"].update(initial_held=bool(result["held"]), empty_close=result["contact"] is None and not result["held"])
        self.capture("immediately_after_closure")
        self.snapshot("after_closure")
        return result

    def follow(self, *args, **kwargs):
        try:
            return super().follow(*args, **kwargs)
        finally:
            # Flush every measured/commanded joint sample before deque rolls over at next phase.
            self.flush_trajectory()

    def move(self, *args, **kwargs):
        try:
            return super().move(*args, **kwargs)
        finally:
            self.flush_trajectory()

    def flush_trajectory(self):
        with (self.output / "joint_trajectory.jsonl").open("a") as f:
            for t, qm, qc, loads in self.trial_samples:
                f.write(json.dumps(dict(time_ns=t, q_measured=qm.tolist(), q_commanded=np.asarray(qc).tolist(),
                                        arm_load_pct=loads.tolist(), trial_id=self.record["trial_id"],
                                        measured_fk_mm=kin.fk_xyz(qm).tolist(), planned_fk_mm=kin.fk_xyz(qc).tolist()))+"\n")
        self.trial_samples.clear()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("right", "left"), default="right")
    parser.add_argument("--object", type=int, required=True, help="index in this inspection (never a stale track ID)")
    parser.add_argument("--style", choices=(*policy.STYLES, "recommended"), required=True)
    parser.add_argument("--image", help="saved top image; dry-run only")
    parser.add_argument("--live", action="store_true")
    destination = parser.add_mutually_exclusive_group()
    destination.add_argument("--place", nargs=2, type=float, metavar=("BIN_X_MM", "BIN_Y_MM"), help="complete pick/place to reviewed bin; default pick-only")
    destination.add_argument("--bin", choices=("red", "green", "blue", "yellow"), help="complete delivery to this freshly detected bin; no guessed coordinates")
    parser.add_argument("--target-shape", choices=("cube", "cylinder", "dodecahedron", "pentagonal prism"), help="reject if selected object has another shape")
    parser.add_argument("--clearance-review", type=Path, help="physical path/tool/workspace evidence, not just 2D clearance")
    parser.add_argument("--resting-pose", choices=policy.POSES)
    parser.add_argument("--observation-z-mm", type=float)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--allow-cpu", action="store_true", help="allow slow saved-image planning replay; never live")
    args = parser.parse_args(argv)
    if args.live and args.image:
        parser.error("live trials require a fresh camera observation")
    if args.live and __import__("os").environ.get("CHAND_GRASP_TRIAL") != "1":
        parser.error("experimental live trials require CHAND_GRASP_TRIAL=1")
    if args.live and __import__("os").environ.get("CHAND_COMPETITION") == "1":
        parser.error("training trials are disabled during competition freeze")
    if args.live and execute.GUARD_MODE != "on":
        parser.error("live trials require the existing contact guard in 'on' mode")
    if args.allow_cpu and (args.live or not args.image):
        parser.error("--allow-cpu is only for saved-image dry runs")
    trial_id = inspect.unique_id()
    output = args.output or HERE / "logs/grasp_frames" / ("trial_"+trial_id)
    output.mkdir(parents=True, exist_ok=False)
    cam = None
    follower = None
    mv = None
    record = dict(trial_id=trial_id, timestamp=datetime.now(timezone.utc).isoformat(), arm=args.arm,
                  live=args.live, physical_attempt_started=False, evidence={}, status="planning", verified_placement_outcome=None)
    start = time.monotonic()
    execution_start = None
    exit_code = 2
    try:
        inspect.require_runtime(camera=not args.image, allow_cpu=args.allow_cpu)
        if args.image:
            img = cv2.imread(args.image)
        else:
            import cams
            cam = cams.Cams.start(("top", f"{args.arm}_wrist") if args.live else ("top",))
            required = ("top", f"{args.arm}_wrist") if args.live else ("top",)
            missing = [name for name in required if name not in cam.cams]
            if missing:
                raise RuntimeError("required cameras unavailable; no arm connection: "+", ".join(missing))
            img = cam.fresh("top", settle_frames=3)
        observation = dict(resting_pose=args.resting_pose, source="operator") if args.resting_pose else None
        manifest, objs, bins = inspect.run(img, output / "inspection", args.arm, observation=observation,
                                       observation_z=args.observation_z_mm, observation_index=args.object)
        if not 0 <= args.object < len(objs):
            raise ValueError("selected object is absent from fresh inspection")
        obj, report = objs[args.object], manifest["objects"][args.object]
        if args.target_shape and obj.get("shape") != args.target_shape:
            raise ValueError(f"selected object is {obj.get('shape')}, expected {args.target_shape}; no motion")
        style = report["recommended_style"] if args.style == "recommended" else args.style
        if style is None:
            raise ValueError("DEFER: no validated recommended candidate")
        candidate = next(c for c in report["candidates"] if c["style"] == style)
        calib = json.loads((HERE / ("calib.json" if args.arm == "right" else "calib_left.json")).read_text())
        target = detected_bin_target(args.bin, bins, calib, args.arm) if args.bin else None
        bin_xy = target["xy_mm"] if target else args.place
        deliver = bin_xy is not None
        plan, skill = prepare(obj, args.arm, style, calib, bin_xy, args.observation_z_mm,
                              drop_height_mm=target["drop_height_mm"] if target else None)
        candidate = dict(candidate, checks=dict(candidate["checks"]))
        checks, orientation_error = inspect.plan_checks(plan, deliver=deliver)
        candidate["checks"].update(checks)
        candidate["orientation_residual_deg"] = orientation_error
        record.update(shape=obj.get("shape"), size=obj["size"], colour=obj["colour"], selected_style=style,
                      resting_pose=report["resting_pose"]["resting_pose"], object_position=[obj["u"], obj["v"]],
                      configuration_fingerprint=manifest["configuration_fingerprint"], selected_candidate=candidate,
                      planned_tcp=plan["tip"], ik_residual_mm=plan["ik_err"], q_pre=plan["q_pre"],
                      q_grasp=plan["q_grasp"], closing_direction=plan["rock"].get("close_dir_mm"),
                      contact_height_mm=None, observation_feature_z_mm=candidate.get("observation_feature_z_mm"),
                      initial_gripper_opening_pct=max(skill["gripper"]["open"]+8, execute.G1_OPEN_LARGE if obj["size"] == "large" else 0),
                      delivery_target=target or ({"xy_mm": args.place, "source": "explicit operator coordinates"} if deliver else None),
                      status="dry_run_planned")
        inspect.save_json(output / "plan.json", plan)
        inspect.save_json(output / "trial.json", record)
        import hashlib
        plan_sha = hashlib.sha256((output / "plan.json").read_bytes()).hexdigest()
        inspect.save_json(output / "clearance_review.template.json", {
            "configuration_fingerprint": manifest["configuration_fingerprint"]["sha256"],
            "candidate_id": style, "plan_sha256": plan_sha, "operator": None,
            "physical_evidence": [], "checks": {k: None for k in policy.HARD_CHECKS},
            "note": "Operator records physical evidence for the exact full path; clear 2D footprint alone is insufficient"})
        print(f"Trial {trial_id}: {args.arm} {obj['id']} {style}; IK {plan['ik_err']} mm")
        print(f"Preview: {output/'inspection'/f'object_{args.object:02d}_{style}.jpg'}")
        print(f"Plan/acceptance details: {output/'trial.json'}")
        print("Planner checks:", inspect.clean(candidate["checks"]))
        print("Concerns:", candidate["concerns"])
        if target:
            print(f"Delivery: detected {target['colour']} bin, arm XY {np.round(target['xy_mm'], 1).tolist()} mm")
        if not args.live:
            print("DRY RUN: no arm connection. No physical outcome recorded.")
            return 0
        errors = []
        for check, result in candidate.get("checks", {}).items():
            if result is False:
                errors.append("planner exclusion cannot be overridden by review: "+check)
        if style == "low_side" and (candidate.get("profile", {}).get("live_validation_attempts", 0) < 1
                                     or not candidate.get("profile", {}).get("enabled")):
            errors.append("low_side has no matching physically validated profile/reach region")
        if errors:
            raise ValueError("live rejected: "+"; ".join(errors))
        review_path = args.clearance_review
        if review_path is None:
            review_path = output / "clearance_review.json"
            review_path.write_text((output / "clearance_review.template.json").read_text())
            record["status"] = "awaiting_physical_review"
            inspect.save_json(output / "trial.json", record)
            print(f"No arm is connected. Review the exact preview/plan and fill: {review_path}")
            if input("When the physical review is recorded, type REVIEWED (anything else cancels): ").strip() != "REVIEWED":
                raise ValueError("physical review cancelled; no connection")
        review = json.loads(review_path.read_text())
        errors = validate_review(review, candidate, policy.fingerprint()["sha256"])
        # Review is bound to this exact object/pose and full plan; cannot reuse on a moved object.
        if review.get("plan_sha256") != plan_sha:
            errors.append("review does not match the displayed complete plan SHA256: "+plan_sha)
        if errors:
            raise ValueError("live rejected: "+"; ".join(errors))
        record["physical_clearance_review"] = review
        print("Review images and complete approach/retreat/carry, physical jaw opening, table and bins.")
        print("Other arm must be parked, workspace clear, operator present with emergency stop.")
        token = f"APPROVE {trial_id} {args.arm} {style}"
        if input(f"Explicit approval required; type '{token}': ").strip() != token:
            raise ValueError("operator did not approve; no connection")
        if policy.fingerprint()["sha256"] != manifest["configuration_fingerprint"]["sha256"]:
            raise ValueError("configuration changed after preview; reinspect")
        if hashlib.sha256((HERE / "grasp_profiles.json").read_bytes()).hexdigest() != manifest["profiles_sha256"]:
            raise ValueError("profiles changed after preview; reinspect")
        # Reobserve after approval. Require the same isolated target at essentially the same pose.
        import perceive
        fresh = cam.fresh("top", settle_frames=2)
        now, now_bins, _ = perceive.detect_g1(fresh, diagnostics=True)
        changes = scene_changes(objs, bins, now, now_bins)
        if changes:
            raise ValueError("scene changed since approval; reinspect: "+"; ".join(changes))
        if policy.fingerprint()["sha256"] != manifest["configuration_fingerprint"]["sha256"]:
            raise ValueError("configuration changed during reobservation; reinspect")
        record["operator_approval"] = dict(token=token, timestamp=datetime.now(timezone.utc).isoformat())

        def capture(phase, only_wrist=False):
            wrist_image = None
            for camera in ([f"{args.arm}_wrist"] if only_wrist else ["top", f"{args.arm}_wrist"]):
                requested = time.time_ns()
                im = cam.fresh(camera, settle_frames=1)
                name = f"{time.time_ns()}_{phase}_{camera}.jpg"
                if not cv2.imwrite(str(output / name), im):
                    raise RuntimeError("image save failed")
                record.setdefault("images", []).append(dict(trial_id=trial_id, phase=phase, camera=camera, file=name,
                                                            requested_ns=requested, returned_ns=time.time_ns()))
                if "wrist" in camera:
                    wrist_image = im
            return wrist_image

        import two_arm
        follower = two_arm.connect(args.arm)
        execute.boost_gripper(follower)
        execute.smooth_servos(follower)
        mv = TrialMover(follower, record, capture, output, args.arm)
        measured = mv.read()
        rest = json.loads((HERE / "rest_poses.json").read_text()).get(args.arm, skill["rest_q_deg"])
        if np.max(np.abs(measured-np.asarray(rest))) > 5:
            raise RuntimeError("not at reviewed rest start; no automatic home; operator must establish start pose")
        record["evidence"].update(telemetry_valid=True, camera_fresh=True)
        capture("initial_observation")
        mv.snapshot("initial")
        record["status"] = "executing"
        execution_start = time.monotonic()
        record["physical_attempt_started"] = True
        approach_start = time.monotonic()

        def after_lift():
            capture("after_lift")
            held, pos, load, cur = mv.holding()
            mv.snapshot("after_lift")
            record["evidence"]["post_lift_held"] = bool(held)
            record["post_lift_hold"] = dict(held=held, pos=pos, load=load, current=cur)

        def step(phase):
            if phase == "descend":
                capture("pre_grasp_wrist")
                mv.snapshot("pre_grasp")
            if phase.startswith("close"):
                record["approach_duration_s"] = time.monotonic()-approach_start
            if phase == "carry":
                after_lift()
            if phase == "drop":
                record["at_destination_hold"] = inspect.clean(mv.holding())
                mv.snapshot("at_destination")

        def pick_only(_mv, _plan):
            after_lift()

        result = execute.pick_place(mv, plan, skill, step=step, ladder=False, end_pose="stay",
                                    place=None if deliver else pick_only)
        record["execution"] = inspect.clean(result)
        # If empty, pick_place bypasses both carry and the pick-only callback.
        if "post_lift_hold" not in record:
            after_lift()
        if deliver:
            capture("final_placement")
            answer = input("Verify final placement in the reviewed correct bin (yes/no/unknown): ").strip().lower()
            record["evidence"]["verified_correct_delivery"] = {"yes": True, "no": False}.get(answer)
            record["verified_placement_outcome"] = answer
        record["status"] = "complete_pick_place" if deliver else "complete_pick_only_holding_pose"
        print("Trial complete. Arm remains at the measured final pose; pick-only may still hold the object.")
        exit_code = 0
    except BaseException as exc:
        import traceback
        record["status"] = "FAULT_REQUIRES_OPERATOR" if follower is not None else "rejected_no_motion"
        record["fault"] = f"{type(exc).__name__}: {exc}"
        record["fault_traceback"] = traceback.format_exc()
        if isinstance(exc, execute.Contact):
            record["evidence"]["unknown_contact"] = True
        if mv is not None:
            record["contact_events"] = inspect.clean(mv.contacts)
        if follower is not None and isinstance(exc, VisualGateAbort):
            record["status"] = "aborted_visual_gate"
            record["fault_state"] = "last measured pose recorded; no automatic home, release or retreat; operator review required"
        elif follower is not None:
            record["evidence"]["telemetry_valid"] = False
            record["fault_state"] = "POSITION_NOT_ESTABLISHED; no automatic home, release or retreat; operator intervention required"
        print(record["fault"])
    finally:
        if mv is not None:
            try:
                mv.flush_trajectory()
            except OSError as exc:
                record["telemetry_flush_error"] = str(exc)
        if follower is not None:
            # Close serial transport only: LeRobot disconnect defaults can disable torque.
            try:
                follower.bus.port_handler.closePort()
            except Exception:
                pass
        if cam is not None:
            cam.stop()
        record["session_duration_s"] = time.monotonic()-start
        record["total_attempt_duration_s"] = None if execution_start is None else time.monotonic()-execution_start
        record["diagnosis"] = grasp_analyze.diagnose(record["evidence"])
        inspect.save_json(output / "trial.json", record)
        print(output / "trial.json")
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
