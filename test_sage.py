"""Software safety/regression checks. These do not establish physical grasp success."""
import importlib.util
from contextlib import ExitStack, redirect_stdout
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

import execute
import grasp_analyze as analyze
import grasp_brain
import grasp_inspect as inspect
import grasp_policy as policy
import grasp_trial as trial
import perceive

ROOT = Path(__file__).resolve().parent
BACKUP = ROOT / "snapshots/sage_20261127_235746_620098"


class SafetyTests(unittest.TestCase):
    def candidate(self):
        return dict(candidate_id="vertical_1", style="vertical_1",
                    checks={k: True for k in policy.HARD_CHECKS},
                    profile=dict(enabled=True, experimental=False, configuration_fingerprint="same",
                                 live_validation_attempts=3, trial_ids=["a", "b", "c"]),
                    features={k: .5 for k in policy.WEIGHTS})

    def test_no_fallback_for_empty_or_excluded_candidates(self):
        self.assertEqual(policy.rank([], fingerprint_sha="same")["status"], "defer")
        for check in policy.HARD_CHECKS:
            c = self.candidate(); c["checks"][check] = False
            self.assertIsNone(policy.rank([c], fingerprint_sha="same")["selected"])
            c["checks"][check] = None
            self.assertIsNone(policy.rank([c], fingerprint_sha="same")["selected"])

    def test_deterministic_and_sample_size_aware(self):
        c = self.candidate()
        self.assertEqual(policy.rank([c], fingerprint_sha="same")["selected"]["candidate_id"], "vertical_1")
        self.assertLess(policy.posterior(2, 0)["conservative"], .6)
        self.assertGreater(policy.posterior(20, 0)["conservative"], policy.posterior(2, 0)["conservative"])

    def test_stale_or_unvalidated_profiles_defer(self):
        self.assertIsNone(policy.rank([self.candidate()], fingerprint_sha="changed")["selected"])
        c = self.candidate(); c["profile"]["experimental"] = True
        self.assertIsNone(policy.rank([c], fingerprint_sha="same")["selected"])
        c = self.candidate(); c["features"]["clearance_quality"] = float("nan")
        self.assertIsNone(policy.rank([c], fingerprint_sha="same")["selected"])

    def test_training_authorization(self):
        self.assertIsNone(policy.rank([self.candidate()], competition=False)["selected"])
        self.assertIsNotNone(policy.rank([self.candidate()], competition=False, authorized_training=True)["selected"])

    def test_no_aspect_only_pose_or_height(self):
        g = dict(aspect=1.50, circularity=.8, ellipse={"axes_px": [30, 45]})
        self.assertEqual(policy.resting_pose({"shape": "cylinder"}, g)["resting_pose"], "unknown")
        self.assertIsNone(policy.resting_pose({"shape": "cylinder"}, g)["height_mm"])

    def test_cylinder_sideways_height_uses_measured_diameter(self):
        dims = dict(source="caliper", uncertainty_mm=.5, diameter_mm=24., axial_length_mm=70.)
        r = policy.resting_pose({"shape": "cylinder"}, {}, dims,
                                dict(source="operator", resting_pose="sideways"))
        self.assertEqual(r["height_mm"], 24.)
        r = policy.resting_pose({"shape": "cylinder"}, {}, dims,
                                dict(source="vlm", resting_pose="sideways"))
        self.assertIsNone(r["height_mm"])

    def test_empty_close_and_image_width_do_not_prove_above(self):
        r = analyze.diagnose(dict(empty_close=True, w=.1))
        cats = {f["category"] for f in r["findings"]}
        self.assertEqual(cats, {"EMPTY_CLOSE", "UNKNOWN"})
        self.assertIsNone(r["automatic_correction"])

    def test_verified_height_requires_measured_evidence(self):
        e = dict(measured_contact_z_mm=50., object_contact_z_interval_mm=[20., 40.])
        self.assertNotIn("ABOVE_OBJECT", [f["category"] for f in analyze.diagnose(e)["findings"]])
        e["independent_contact_height_verified"] = True
        self.assertIn("ABOVE_OBJECT", [f["category"] for f in analyze.diagnose(e)["findings"]])

    def test_hold_then_loss_requires_valid_telemetry(self):
        e = dict(initial_held=True, post_lift_held=False, telemetry_valid=False)
        r = analyze.diagnose(e)
        self.assertNotIn("SLIP_AFTER_LIFT", [f["category"] for f in r["findings"]])
        self.assertIn("no autonomous home", r["recovery"])
        e["telemetry_valid"] = True
        self.assertIn("SLIP_AFTER_LIFT", [f["category"] for f in analyze.diagnose(e)["findings"]])

    def test_invisible_fingers_are_not_positive_alignment(self):
        r = analyze.diagnose(dict(fingers_visible=False))
        self.assertIn("OBJECT_NOT_VISIBLE", [f["category"] for f in r["findings"]])

    def test_no_points_rate_from_grasp_success_alone(self):
        self.assertIsNone(policy.expected_points_per_minute(dict(history={"successes": 100}, average_attempt_duration_s=20)))

    def test_original_allowed_empty_fix_is_present(self):
        with tempfile.TemporaryDirectory() as d:
            brain = grasp_brain.GraspBrain(Path(d)/"absent")
            self.assertIsNone(brain.choose("right", "cylinder", "large", allowed=[]))

    def test_historical_backoff_does_not_duplicate_observations(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"history.jsonl"
            row = dict(arm="right", shape="cylinder", size="large", style="tilted", outcome="binned")
            path.write_text(json.dumps(row)+"\n"+json.dumps(row | {"outcome": "missed"})+"\n")
            result = policy.historical(grasp_brain.GraspBrain(path), "right", "cylinder", "large", "tilted")
            self.assertEqual(result["legacy_label_posterior"]["successes"], 1)
            self.assertEqual(result["legacy_label_posterior"]["failures"], 1)
            self.assertIsNone(result["correct_delivery_posterior"])

    def test_round_summary_top_level_grasps_and_unique_trials(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/"round.json"
            p.write_text(json.dumps(dict(jobs=[dict(arm="right", shape="cube", size="large",
                        grasps=[dict(held=True, contact=20., load=20.)], result="binned")])))
            rows = analyze.load_attempts([p, p])
            self.assertEqual(len(rows), 1)
            self.assertEqual(analyze.trial_table(rows)[0]["initial_grasp"], "1/1")
            self.assertEqual(analyze.trial_table(rows)[0]["correct_delivery"], "unknown")

    def test_review_requires_all_checks_and_configuration(self):
        errors = trial.validate_review({}, self.candidate(), "current")
        self.assertGreater(len(errors), len(policy.HARD_CHECKS))

    def test_dry_and_rejected_trials_do_not_become_physical_trials(self):
        for row in (dict(live=False), dict(live=True, physical_attempt_started=False)):
            self.assertEqual(analyze.trial_table([row]), [])

    def test_no_gpu_fails_before_model_load(self):
        with patch.object(inspect.Path, "exists", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "GPU device is unavailable"):
                inspect.require_runtime()

    def test_pick_only_does_not_check_unused_demo_delivery(self):
        # Use joint-name order, independent of the URDF dictionary's insertion order.
        import kin
        q = np.degrees([sum(kin.LIMITS[j])/2 for j in kin.JOINTS])
        bad = q.copy(); bad[0] = 10000
        plan = dict(descend=[q], lift=[q], carry=[bad], drop=bad, q_grasp=q,
                    axis=kin.fk(q)[:3, 2], rock=dict(x_mm=250, y_mm=0))
        self.assertTrue(inspect.plan_checks(plan)[0]["joint_limits"])
        self.assertFalse(inspect.plan_checks(plan, deliver=True)[0]["joint_limits"])

    def test_neighbor_or_bin_movement_invalidates_review(self):
        c = np.array([[[100, 200]], [[130, 200]], [[130, 230]], [[100, 230]]], np.int32)
        a = dict(id="target", colour="red", shape="cylinder", size="large", u=115, v=215, contour=c)
        b = dict(a, id="neighbor", colour="blue", u=215, contour=c+[100, 0])
        moved = dict(b, u=230, contour=b["contour"]+[15, 0])
        self.assertTrue(trial.scene_changes([a, b], {}, [a, moved], {}))
        self.assertTrue(trial.scene_changes([a], {"red": {"contour": c}}, [a], {"red": {"contour": c+[20, 0]}}))
        # A min-area-rectangle angle can wrap while the actual mask stays unchanged.
        self.assertFalse(trial.scene_changes([dict(a, angle_deg=89)], {}, [dict(a, angle_deg=1)], {}))

    def test_invisible_fingers_block_closure_even_if_legacy_gate_says_ok(self):
        mover = object.__new__(trial.TrialMover)
        mover.record = dict(evidence={}, colour="red")
        mover.capture = Mock(return_value=np.zeros((480, 640, 3), np.uint8))
        mover.snapshot = Mock()
        with tempfile.TemporaryDirectory() as d:
            mover.output = Path(d)
            with patch.object(perceive, "wrist_fingers", return_value=(None, None)), \
                    patch.object(perceive, "grasp_zone", return_value=dict(ok=True, why="grips not visible -> not judged")), \
                    patch.object(execute.Mover, "grasp_ff") as close:
                with self.assertRaises(trial.VisualGateAbort):
                    mover.grasp_ff(0)
                close.assert_not_called()
        self.assertFalse(mover.record["evidence"]["fingers_visible"])
        self.assertNotIn("empty_close", mover.record["evidence"])

    def test_named_delivery_bin_is_required_and_must_be_fully_visible(self):
        calib = dict(A_px_to_mm=[[1, 0, 0], [0, 1, 0]], rock_top_z_mm=30, rock_height_mm=30)
        with self.assertRaisesRegex(ValueError, "not detected"):
            trial.detected_bin_target("red", {}, calib, "right")
        clipped = dict(box=[120, 200, 250, 480])
        with self.assertRaisesRegex(ValueError, "clipped"):
            trial.detected_bin_target("red", {"red": clipped}, calib, "right")

    def test_named_bin_target_uses_detected_position_and_demo_drop(self):
        calib = dict(A_px_to_mm=[[1, 0, 0], [0, 1, 0]], rock_top_z_mm=30, rock_height_mm=30)
        contour = np.array([[[150, 150]], [[350, 150]], [[350, 350]], [[150, 350]]], np.int32)
        detected = dict(u=250, v=250, box=[150, 150, 350, 350], contour=contour)
        with tempfile.TemporaryDirectory() as d, patch.object(trial, "HERE", Path(d)):
            (Path(d)/"demo_skills_right.json").write_text(json.dumps(dict(drop_style={"red": dict(
                radial_mm=0., tangential_mm=0., tip_height_mm=59.8)})))
            target = trial.detected_bin_target("red", {"red": detected}, calib, "right")
        self.assertEqual(target["xy_mm"], [250., 250.])
        self.assertEqual(target["detected_pixel"], [250, 250])
        self.assertEqual(target["drop_height_mm"], 59.8)


class TrialFlowTests(unittest.TestCase):
    """Exercise the operator boundary and fault cleanup with fake cameras/serial only."""
    def run_fixture(self, directory, *, live=True, review=True, approve=True, serial_fault=False,
                    delivery_invalid=False, moved_bin=False, missing_wrist=False, visual_fault=False):
        import cams
        import kin
        import two_arm
        q = np.degrees([sum(kin.LIMITS[j])/2 for j in kin.JOINTS])
        bad_q = q.copy(); bad_q[0] = 10000
        contour = np.array([[[180, 260]], [[210, 260]], [[210, 290]], [[180, 290]]], np.int32)
        obj = dict(id="software_fixture", colour="red", shape="cylinder", size="large", u=195, v=275, contour=contour)
        candidate = dict(style="tilted", checks={k: None for k in policy.HARD_CHECKS}, concerns=[], profile={})
        manifest = dict(configuration_fingerprint=policy.fingerprint(),
                        profiles_sha256=__import__("hashlib").sha256((ROOT/"grasp_profiles.json").read_bytes()).hexdigest(),
                        objects=[dict(recommended_style=None, candidates=[candidate], resting_pose={"resting_pose": "unknown"})])
        plan = dict(q_grasp=q, q_pre=q, descend=[q], lift=[q], carry=[q], drop=bad_q if delivery_invalid else q,
                    tip=kin.fk_xyz(q), axis=kin.fk(q)[:3, 2], ik_err=0., rock=dict(x_mm=250, y_mm=0), shift=[0, 0])
        skill = dict(gripper=dict(open=23., close_cmd=12.), rest_q_deg=q.tolist())
        camera = Mock()
        camera.cams = {"top": Mock()} if missing_wrist else {"top": Mock(), "right_wrist": Mock()}
        camera.fresh.return_value = np.full((480, 640, 3), 255, np.uint8)
        follower = Mock()
        connection = Mock(return_value=follower)
        mover = Mock()
        rest = json.loads((ROOT/"rest_poses.json").read_text())["right"]
        mover.read.return_value = np.array(rest)
        mover.holding.return_value = (True, 20., 20., 8)
        mover.contacts = []
        output = Path(directory)/"trial"
        count = [0]

        def operator(prompt):
            connection.assert_not_called()
            count[0] += 1
            if count[0] == 1:
                path = output/"clearance_review.json"
                record = json.loads(path.read_text())
                if review:
                    record.update(operator="SOFTWARE TEST ONLY", physical_evidence=["mocked fixture, no real hardware"],
                                  checks={k: True for k in policy.HARD_CHECKS})
                    path.write_text(json.dumps(record))
                return "REVIEWED"
            return "APPROVE software-fixture right tilted" if approve else "CANCEL"

        def executor(mv, selected_plan, selected_skill, **kwargs):
            if serial_fault:
                raise ConnectionError("software fixture: serial link lost")
            if visual_fault:
                raise trial.VisualGateAbort("software fixture: target not visible")
            kwargs["place"](mv, selected_plan)
            return dict(held=True)

        after_bins = {"red": {"contour": contour}} if moved_bin else {}
        with ExitStack() as stack:
            stack.enter_context(patch.dict(os.environ, {"CHAND_GRASP_TRIAL": "1", "CHAND_COMPETITION": "0"}))
            stack.enter_context(patch.object(execute, "GUARD_MODE", "on"))
            stack.enter_context(patch.object(inspect, "require_runtime"))
            stack.enter_context(patch.object(inspect, "unique_id", return_value="software-fixture"))
            stack.enter_context(patch.object(inspect, "run", return_value=(manifest, [obj], {})))
            stack.enter_context(patch.object(cams.Cams, "start", return_value=camera))
            stack.enter_context(patch.object(trial, "prepare", return_value=(plan, skill)))
            stack.enter_context(patch.object(two_arm, "connect", connection))
            stack.enter_context(patch.object(trial, "TrialMover", return_value=mover))
            stack.enter_context(patch.object(execute, "boost_gripper"))
            stack.enter_context(patch.object(execute, "smooth_servos"))
            stack.enter_context(patch.object(execute, "pick_place", side_effect=executor))
            stack.enter_context(patch.object(perceive, "detect_g1", return_value=([obj], after_bins, {})))
            stack.enter_context(patch("builtins.input", side_effect=operator))
            stack.enter_context(redirect_stdout(io.StringIO()))
            args = ["--arm", "right", "--object", "0", "--style", "tilted", "--output", str(output)]
            if live:
                args += ["--live"]
            if delivery_invalid:
                args += ["--place", "250", "0"]
            status = trial.main(args)
        return status, json.loads((output/"trial.json").read_text()), connection, mover, follower, count[0]

    def test_dry_run_never_requests_review_or_connects(self):
        with tempfile.TemporaryDirectory() as d:
            status, record, connection, _, _, prompts = self.run_fixture(d, live=False)
        self.assertEqual(status, 0)
        self.assertEqual(prompts, 0)
        connection.assert_not_called()
        self.assertFalse(record["physical_attempt_started"])

    def test_missing_wrist_camera_never_requests_approval_or_connects(self):
        with tempfile.TemporaryDirectory() as d:
            status, record, connection, _, _, prompts = self.run_fixture(d, missing_wrist=True)
        self.assertEqual(status, 2)
        self.assertEqual(prompts, 0)
        connection.assert_not_called()
        self.assertIn("required cameras unavailable", record["fault"])

    def test_missing_physical_review_never_connects(self):
        with tempfile.TemporaryDirectory() as d:
            status, record, connection, _, _, _ = self.run_fixture(d, review=False)
        self.assertEqual(status, 2)
        connection.assert_not_called()
        self.assertEqual(record["status"], "rejected_no_motion")

    def test_declined_approval_never_connects(self):
        with tempfile.TemporaryDirectory() as d:
            status, _, connection, _, _, prompts = self.run_fixture(d, approve=False)
        self.assertEqual(status, 2)
        self.assertEqual(prompts, 2)
        connection.assert_not_called()

    def test_changed_bin_after_approval_never_connects(self):
        with tempfile.TemporaryDirectory() as d:
            status, record, connection, _, _, _ = self.run_fixture(d, moved_bin=True)
        self.assertEqual(status, 2)
        self.assertIn("bin visibility changed", record["fault"])
        connection.assert_not_called()

    def test_actual_delivery_plan_exclusion_cannot_be_overridden(self):
        with tempfile.TemporaryDirectory() as d:
            status, record, connection, _, _, prompts = self.run_fixture(d, delivery_invalid=True)
        self.assertEqual(status, 2)
        self.assertEqual(prompts, 0)
        self.assertIn("joint_limits", record["fault"])
        connection.assert_not_called()

    def test_serial_failure_does_not_home_release_or_disable_torque(self):
        with tempfile.TemporaryDirectory() as d:
            status, record, connection, mover, follower, _ = self.run_fixture(d, serial_fault=True)
        self.assertEqual(status, 2)
        connection.assert_called_once_with("right")
        self.assertEqual(record["status"], "FAULT_REQUIRES_OPERATOR")
        self.assertFalse(record["evidence"]["telemetry_valid"])
        mover.move.assert_not_called()
        mover.gripper.assert_not_called()
        follower.disconnect.assert_not_called()
        follower.bus.port_handler.closePort.assert_called_once()

    def test_visual_rejection_does_not_invent_a_communication_failure(self):
        with tempfile.TemporaryDirectory() as d:
            status, record, _, mover, _, _ = self.run_fixture(d, visual_fault=True)
        self.assertEqual(status, 2)
        self.assertEqual(record["status"], "aborted_visual_gate")
        self.assertTrue(record["evidence"]["telemetry_valid"])
        mover.move.assert_not_called()
        mover.gripper.assert_not_called()

    def test_successful_mock_pick_records_retention_but_does_not_claim_delivery(self):
        with tempfile.TemporaryDirectory() as d:
            status, record, connection, _, _, _ = self.run_fixture(d)
        self.assertEqual(status, 0)
        self.assertEqual(record["status"], "complete_pick_only_holding_pose")
        self.assertTrue(record["evidence"]["post_lift_held"])
        self.assertNotIn("verified_correct_delivery", record["evidence"])


class GoldenRegressionTests(unittest.TestCase):
    def test_two_finger_sweep_renders_with_opencv_413(self):
        # Regression: points[:, finger] has strides (16,4), which checkVector rejects.
        image = np.zeros((480, 640, 3), np.uint8)
        points = np.array([[[110, 160], [140, 160]], [[115, 190], [145, 190]],
                           [[120, 220], [150, 220]]], np.int32)
        self.assertFalse(points[:, 0].flags.c_contiguous)
        candidate = dict(style="tilted", finger_sweep=dict(
            corridor_px=[[110, 160], [140, 160], [150, 220], [120, 220]],
            finger_paths_px=points.tolist()))
        output = inspect.draw_sweep(image, candidate)
        self.assertEqual(output.shape, image.shape)
        self.assertTrue(np.any(output[155:225, 105:155]))
        self.assertTrue(np.any(output[215:225, 145:155]))

    def test_inspection_artifacts_without_hardware_or_model_access(self):
        # Software-only integration: synthetic SAM output, real projection/planner/report code.
        image = np.full((480, 640, 3), 255, np.uint8)
        contour = np.array([[[180, 260]], [[210, 260]], [[210, 290]], [[180, 290]]], np.int32)
        mask = np.zeros((480, 640), np.uint8)
        cv2.drawContours(mask, [contour], -1, 1, -1)
        obj = dict(id="software_fixture", colour="red", shape="cylinder", shape_src="fixture", size="large",
                   u=195, v=275, score=.9, contour=contour, area_px=int(mask.sum()), mask=mask.astype(bool),
                   grasps=perceive.grasp_candidates(contour, diagnostics=True))
        import two_arm
        with tempfile.TemporaryDirectory() as d, patch.object(perceive, "detect_g1", return_value=([obj], {}, {})), \
                patch.object(two_arm, "connect", side_effect=AssertionError("inspection must never connect")):
            manifest, _, _ = inspect.run(image, d, no_vlm=True)
            self.assertTrue((Path(d)/"object_00_mask.png").exists())
            self.assertTrue((Path(d)/"object_00_tilted.jpg").exists())
            self.assertEqual(manifest["objects"][0]["policy"]["status"], "defer")
            self.assertIsNone(manifest["objects"][0]["resting_pose"]["height_mm"])

    def test_default_candidate_sampler_identical_to_saved_golden(self):
        spec = importlib.util.spec_from_file_location("sage_saved_perceive", BACKUP / "perceive.py")
        old = importlib.util.module_from_spec(spec); spec.loader.exec_module(old)
        rng = np.random.default_rng(42)
        for _ in range(80):
            centre = rng.uniform([100, 100], [500, 380])
            axes = rng.uniform([10, 10], [60, 60])
            angle = rng.uniform(0, 180)
            contour = cv2.ellipse2Poly(tuple(centre.astype(int)), tuple(axes.astype(int)), int(angle), 0, 360, 8).reshape(-1, 1, 2)
            self.assertEqual(perceive.grasp_candidates(contour), old.grasp_candidates(contour))
            diag = perceive.grasp_candidates(contour, diagnostics=True)
            for a, b in zip(diag, old.grasp_candidates(contour)):
                self.assertEqual({k: a[k] for k in b}, b)

    def test_controller_and_golden_configuration_untouched(self):
        import hashlib
        hashes = json.loads((BACKUP / "manifest.json").read_text())
        for name in ("execute.py", "mission.py", "kin.py", "two_arm.py", "calib.json", "calib_left.json",
                     "skill.json", "grasp_memory.json", "grasp_brain.jsonl", "tune.json", "demo_skills_right.json"):
            self.assertEqual(hashlib.sha256((ROOT / name).read_bytes()).hexdigest(), hashes[str(ROOT / name)], name)

    def test_height_aware_projection_round_trip(self):
        for name in ("calib.json", "calib_left.json"):
            cal = json.loads((ROOT / name).read_text())
            for z in (-20., 10., 60.):
                for pixel in ((200, 200), (320, 300), (450, 240)):
                    xyz = [*perceive.to_mm_z(*pixel, z, cal), z]
                    self.assertTrue(np.allclose(inspect.to_px(xyz, cal), pixel, atol=1e-7))


if __name__ == "__main__":
    unittest.main()
