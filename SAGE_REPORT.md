# SAGE audit and diagnostic tooling — 28 November 2026

Status: P0 audit and software diagnostics implemented; isolated trial tooling implemented but **not physically validated**. No new physical trials, no measured non-cube improvement, no competition profile promotion, and no autonomous round run in this session. The hardware-improvement acceptance requirement is **not met**. P2 mission integration and failure-aware motion retries remain pending live evidence.

## Preserved baseline

- Local HEAD: `509d5f43b5d3c19e6df135c8f722c7e898d5f310`.
- Snapshot: `snapshots/sage_20261127_235746_620098/` (81 files), including SHA256 manifest, `git_status.txt`, `git_head.txt`, `uncommitted.patch`, untracked-file inventory, code, all root calibration/configuration/history files, demo skills, rest poses, tune, and follower/leader motor calibration JSONs under `motor_calibration/`.
- Historical golden tag remains `golden-grasp-20261124`; the snapshot preserves the actual newer local configuration. Existing uncommitted calibration/selfcal/history edits were retained.
- `execute.py`, `mission.py`, `kin.py`, `two_arm.py`, `skill.json`, both active calibrations, `grasp_brain.py`, grasp history/memory, motor calibration and `tune.json` were not changed by SAGE. Controller force, torque, thermal, contact, hold and competition-freeze behavior remain unchanged.
- Current tune remains the user's existing 50/25/0.5 configuration. The separate successful three-cube run used default 40/25/0.6. Neither speed setup was rewritten.

## Notes and source audit

Reviewed the local code first, including all functions listed in the brief, existing trial/gripper/calibration tools, current round summaries and wrist/top/zone evidence. Read the operating/history Markdown: `CHAND.md`, `PLAN_V2.md`, `public_README.md`, `grasp_lessons.md`, `~/SO101_handoff.md`, `~/so101_daily/chat_brief.md`, `~/so101_daily/checks_log.md`, `~/thumbi_research/RESEARCH_LOG.md`, `~/thumbi_research/diagnosis_20261128/report.md`, and the local Thumbi README/setup README. Older design plans, USB mappings and LeRobot 0.4 notes are historical; current `two_arm.PORTS` and the active 0.6.1 environment govern.

Connected GitHub listings confirm the public Chand reference is older than the working tree. No remote version was copied over local code, and nothing was pushed.

The local v0.8 PDF explicitly lists **pentagonal prism** in 5.8.1.18, with five-point scoring. Earlier v0.7 terminology conflicts are documented in the local notes. The organiser's [resources page](https://www.ieeemalta.org/ieee-robot-championship-2026/) currently links both v0.8 and a newer V1.0 Final PDF. The online PDF reader could not fetch either 21 MB PDF. Consequently, v0.8 was checked locally; **V1.0 changes were not verified**. Preserve existing competition restrictions and verify V1.0 with the organiser before scored runs. No hexagonal geometry is silently aliased to pentagonal geometry.

No official competition object STLs were found locally. The organiser links [object assets on Drive](https://drive.google.com/drive/folders/1MOniEgNNpXbZhYcdyNki_IArArTn5MDl); its contents were unavailable to the web reader. Object dimensions remain unknown until measured from the actual set or recovered from the official assets. No new models/packages were installed.

## Findings and implications

1. **Empty allowed-list bug already fixed locally.** `GraspBrain.choose(allowed=[])` returns `None`; `g_rock()` rejects no permitted styles and the scheduler records/rechecks crowded objects. Regression tested; no change needed.
2. **Missing fingers currently pass the legacy wrist gate.** `grasp_zone()` returns `ok=True` with “grips not visible -> not judged.” SAGE diagnosis treats this as unavailable evidence, and isolated trials stop before closure. The golden mission gate itself is unchanged.
3. **Longitudinal wrist error is recurrent.** Latest right prism demo attempts were refused with f = -0.62, -0.54, -0.53; left dodecahedron attempts reached -0.64 to -0.76. `wrist_centre()` mainly corrects the lateral error e. These are image-plane measurements, not proven metric depth/height errors. No new depth servo or automatic descent was added.
4. **A centred image does not establish contact.** The failed gauge-offset cube attempt passed the gate then closed on air. Independent operator observations and the documented frame mismatch support that specific historical height diagnosis. New analysis never labels ABOVE_OBJECT from w, a VLM answer or an empty close alone.
5. **Do not reapply gauge constants.** The +21/+16.6 offsets measured a fingertip-end versus FK grasp-reference difference and were reverted before this session. Physical table Z, model reference table Z, observed feature Z, resting/centre height, contact height, fixed-finger FK and physical jaw centre are reported separately. Physical table/contact pad offsets remain unmeasured.
6. **`low_side` mixes observation and contact assumptions.** It projects the same detected top-camera feature at half nominal size height. Contacting lower does not justify lowering the feature observation plane. This is flagged in diagnostics, not globally corrected. New low-side live trials require a matching physically validated profile/reach region.
7. **Width conversion is inconsistent with height-aware XY.** Mission grasp widths/directions use the flat affine while feature XY can use a height-aware camera model. Diagnostic projected widths intersect both contact rays at an explicitly supplied observation Z. This remains experimental and never changes mission planning.
8. **FK is the fixed-finger reference.** `plan_pick()` adds a half-width roll correction relative to demo roll; low-side uses a separate centre/offset path. Rotating/tilting again during IK may change the actual jaw geometry. No global correction or double-offset diagnosis is claimed without pad measurements and measured joint evidence. Diagnostic overlays use actual planned FK orientation, with physical-pad/opening uncertainty stated.
9. **Wrist identity remains uncertain near bins.** SAM selects a nearby same-colour mask; colour fallback selects a large plausible blob. It has no persistent wrist target association. Old observations suggest bin confusion, but do not prove each failure had that cause. No new thresholds were trained from this small sample.
10. **History is not current-rig certification.** `grasp_brain.jsonl` has 105 observations; its generated lessons now differ from the earlier committed sample. `binned` can include a handoff and does not independently verify correct delivery. SAGE reads exact-context rows once instead of overlapping Bayesian backoff and exposes historical labels separately.

## Latest rig evidence table

These are pre-existing physical attempts from `logs/g1_round1_20261127_234622.json` and `logs/g1_round1_20261127_235255.json`, not new SAGE trials. Pose was not recorded. Rates use only attempts with the corresponding recorded evidence; gate refusals never count as empty closes. JSON omits explicit post-lift hold and independently verified placement, so those columns remain unknown. The detailed text log additionally reports a held-then-empty left dodecahedron; its telemetry validity cannot be reconstructed fully.

| Arm | Shape | Size | Resting pose | Style | Attempts | Initial hold (known closes) | Post-lift | Correct delivery | Mean s | Common evidence | Recommended next action | SAGE competition validated |
|---|---|---|---|---|---:|---|---|---|---:|---|---|---|
| Right | Cube | Small | Unknown | Demo (ep 0) | 2 | 2/2 | Unknown in JSON | Unknown; 2 software binned | 49.35 | No failure established | Preserve golden/demo control | No new certification; existing golden retained |
| Right | Cube | Large | Unknown | Demo (ep 0) | 2 | 2/2 | Unknown in JSON | Unknown; 2 software binned | 39.15 | No failure established | Preserve golden/demo control | No new certification; existing golden retained |
| Left | Cube | Large | Unknown | vertical_2 | 2 | 1/2 | Unknown | Unknown; 1 software binned | 41.80 | Air close, missing visual evidence | Preserve control; camera discrepancy remains | No |
| Left | Cube | Large | Unknown | low_side | 1 | No close | Not reached | Not reached | 20.60 | Gate refused e/f | Do not change golden cube | No |
| Right | Pentagonal prism | Large | Unknown | Demos ep 10/9/7 | 3 | No close | Not reached | Not reached | 20.03 | Longitudinal gate refusals | Isolated measured face/corner trial after cylinder | No |
| Left | Dodecahedron | Large | Unknown | vertical_2 | 3 | No close | Not reached | Not reached | 17.33 | Longitudinal gate refusals | Resolve observation/target identity first | No |
| Left | Dodecahedron | Large | Unknown | vertical_1 | 2 | 1/1 known close | Log indicates loss after lift | No delivery | 28.70 | Gate refusal, then held/empty | Inspect sloped contacts; alternate pair, same torque | No |
| Right | Cylinder | Large | Upright/sideways not recorded | tilted | 0 on this setup in these runs | Unknown | Unknown | Unknown | — | Historical 2/2 software outcomes only | First controlled trial hypothesis | No |

Machine-readable per-attempt diagnoses and table: `logs/sage_current_rig_analysis.json`. Full older history (34 arm/shape/size/style groups, including small prism/cylinder/dodecahedron): `logs/sage_legacy_history.json`; detailed table follows below. There is **no current verified-delivery/time estimate** for any new non-cube profile, so expected points/minute is null rather than inferred from grasp success. For future verified trials the policy uses point values 1/2, 2/3, 3/4 and prism 5, times a conservative delivery probability, divided by measured attempt minutes.

## Implemented files and behavior

| File | Change |
|---|---|
| `perceive.py` | Optional `diagnostics=False` on existing sampler/detectors; diagnostic support contacts, overlap, support normals, outline angle, jaw centre and original SAM mask. Default outputs unchanged. |
| `grasp_inspect.py` | New diagnostic CLI around existing perception/projection/IK. Per-object JSON, original mask PNG, contour/candidate JPG and per-style FK finger/corridor overlay. No motor connection. Unknown pad/open-jaw extent prevents a physical safety claim. |
| `grasp_profiles.json` | Golden cube reference with snapshot hashes; twelve disabled non-cube profile placeholders. No guessed dimensions, heights, force or live validation counts. |
| `grasp_policy.py` | Deterministic ranking API, exact-context historical evidence, Beta mean-minus-one-SD reliability, fail-closed hard checks, current-configuration fingerprints, separate verified delivery points/minute. Not wired into mission. |
| `grasp_trial.py` | One object/arm/style or validated recommendation; dry-run default, optional delivery to a reviewed bin, exact plan hash and physical clearance review, interactive approval before connection, inherited Mover/gripper, strict trial wrist gate, stage images and joint/closure/retention telemetry under one microsecond+UUID trial ID. No automatic home on fault. |
| `grasp_analyze.py` | All requested failure categories; evidence versus plausible causes, legacy round reader, deduplicated trial IDs, verified physical height requirement and no automatic correction. Dry/non-executed records excluded from physical trial counts. |
| `test_sage.py` | Software safety/regression tests, including baseline sampler identity, preserved controller hashes, projection round trips, unknown safety/height handling, no history double counting and no hardware connection in inspection. |
| `SAGE_REPORT.md` | This report. |

Outside the repository, append-only session notes are added to `~/so101_daily/checks_log.md`, `~/SO101_handoff.md` and `~/thumbi_research/RESEARCH_LOG.md`. Snapshot/report/log artifacts remain local. No existing diagnostic equivalent to full-object inspection or isolated explicit-style grasp trials was found; existing gripper audit and calibration scripts were reused by reference rather than duplicated.

Normalization: each scoring feature must be finite in [0,1]. Weights are .35 reliability, .30 contour contact, .20 clearance, .10 IK, .05 efficiency. Reliability is Beta(1+s,1+f) mean minus one SD (a conservative heuristic, not a formal confidence bound); contact is the existing clipped outline score; IK is clip(1-error_mm/6); efficiency is 1/(1+mean_seconds/60). Clearance remains undefined until a measured physical margin/normalization is supplied. Missing features reject. Training ranking requires explicit authorization; competition ranking requires enabled non-experimental current-fingerprint profiles and live trial IDs. No weighted score can restore a hard exclusion.

## Commands (run from the real Jetson session)

Camera-only inspection, no motor connection:

```bash
cd /home/thumbi/chand
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 /home/thumbi/workspaces/lerobot_v061_env/bin/python -B grasp_inspect.py --arm right --output logs/sage_inspection_right
```

Saved top frame (software/perception replay only); `--no-vlm` makes shape labels explicitly geometric, never competition verification:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 /home/thumbi/workspaces/lerobot_v061_env/bin/python -B grasp_inspect.py logs/grasp_frames/235005_right_t0_red_pentagonal_prism_l_try3_top.jpg --arm right --output logs/sage_prism_saved
```

After inspecting the index of an isolated object, plan one style with **no arm connection**:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 /home/thumbi/workspaces/lerobot_v061_env/bin/python -B grasp_trial.py --arm right --object 0 --style tilted --output logs/sage_trial_plan
```

This emits `plan.json`, `trial.json`, overlays and `clearance_review.template.json`. For a live trial, omit `--clearance-review` to prepare and review the exact plan in one session. The tool creates `clearance_review.json` beside that plan, prints the path and pauses **before any arm connection**. Record the physical evidence/checks there, type REVIEWED, then give the separate unique approval token. Missing/false checks reject; a clear 2D corridor is insufficient. An existing `--clearance-review` file remains supported, but it must match that exact plan/configuration. Whole-scene reobservation after approval rejects moved objects or bins. There is no approval by timeout.

```bash
CHAND_GRASP_TRIAL=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 /home/thumbi/workspaces/lerobot_v061_env/bin/python -B grasp_trial.py --arm right --object 0 --style tilted --output logs/sage_trial_live
```

Default is pick-only; the arm remains at the measured final pose and may hold the object. Do not leave it unattended. A later complete delivery trial adds `--place X Y`, with actual reviewed bin coordinates in that arm's frame; no bin coordinates are guessed here. `--style recommended` currently defers, because no non-cube candidate has all hard checks and current live validation. `--resting-pose sideways` and `--observation-z-mm Z` accept independent operator observations; feature Z is absolute in the arm/FK frame, not grasp height. No automatic height correction is introduced.

Analyze existing physical evidence and check software:

```bash
/home/thumbi/workspaces/lerobot_v061_env/bin/python -B grasp_analyze.py logs/g1_round1_20261127_234622.json logs/g1_round1_20261127_235255.json --output logs/sage_current_rig_analysis.json
/home/thumbi/workspaces/lerobot_v061_env/bin/python -B -m unittest -v test_sage
```

## Competition commands and feature state

**Existing mission only; SAGE is not competition integrated or live validated.** `CHAND_GRASP_POLICY=shape_adaptive` is deliberately not wired in yet; do not claim that setting it enables a validated policy. New profile values cannot affect scored runs. The following are the existing right-arm commands with frozen calibration/history and demo grasp selection. They wait for SPACE, retaining the existing stop controls. Both local VLM servers must already be healthy. No scored run was launched by this work.

```bash
cd /home/thumbi/chand
DISPLAY=:0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CHAND_COMPETITION=1 CHAND_DEMO_GRASP=1 CHAND_TOP_SHARE=0.75 /home/thumbi/workspaces/lerobot_v061_env/bin/python -B -u mission.py --g1 --round 1 --one-arm --no-viz --max-s 300
DISPLAY=:0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CHAND_COMPETITION=1 CHAND_DEMO_GRASP=1 CHAND_TOP_SHARE=0.75 /home/thumbi/workspaces/lerobot_v061_env/bin/python -B -u mission.py --g1 --round 2 --one-arm --no-viz --max-s 300
DISPLAY=:0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CHAND_COMPETITION=1 CHAND_DEMO_GRASP=1 CHAND_TOP_SHARE=0.75 /home/thumbi/workspaces/lerobot_v061_env/bin/python -B -u mission.py --g1 --round 3 --one-arm --no-viz --max-s 300
```

Run one selected round, not all commands at once. Removing `--one-arm` invokes existing two-arm mode; the notes still flag left-camera calibration as stale, so this report does not recommend it as newly validated. Existing randomness and golden behavior remain available and unchanged. `CHAND_GRASP_TRIAL` is off unless explicitly set to 1 and live trial code refuses `CHAND_COMPETITION=1`.

## Validation limits and next physical experiment

Software: 36 tests pass, including 80 outline comparisons with bit-identical default candidate dictionaries, unchanged controller/configuration hashes, projection round trips on both actual camera models, report artifacts from a **synthetic detector fixture**, the real OpenCV 4.13 strided-array rendering regression, and mocked operator/serial trial flows. These verify cancellation before connection, strict visual evidence, exact delivery-plan checks, moving-neighbor/bin rejection, retention recording and no autonomous home/release/torque-disable after simulated serial failure. No fixture or offline result is counted as physical success.

Fresh-camera inspection was blocked: this sandbox has no `/dev/v4l/by-path`; the execution policy rejected the camera-only elevated command because sandbox escalation is disabled. CUDA devices are also unavailable in the sandbox. Two saved-image SAM CPU invocations were stopped with SIGINT after loading the existing local weights; neither completed detection. Partial replay directories contain only their initial top image. **End-to-end real SAM/VLM inspection and the live wrapper remain unverified on the Jetson hardware.**

Next: outside this sandbox, run camera-only inspection with the right arm parked and one isolated large cylinder at a comfortable previously validated reach. Measure diameter/axial length and jaw opening/pad geometry. Independently record upright/sideways pose and observed feature height. Review the actual planned tilted and vertical approaches, obtain explicit operator approval, then run one bounded pick-only trial per style with stage evidence. Repeat promising outcomes across orientation/reach before profile promotion; compare a preserved cube control without changing its grasp. Then test the pentagonal prism and dodecahedron. No low-side experiments without a matching physical validation. Only after verified delivery evidence should profiles, failure-aware retries, points/time scheduling and `g_rock` integration be enabled.

Remaining risks: unmeasured physical pad/TCP/table reference, camera errors (especially left), top silhouette versus sloped contact surfaces, wrist mask/colour target confusion, unvalidated live telemetry taps, unknown swept 3D hand/body volume, and old software delivery labels. Automatic physical-pose inference, wrist/VLM pose disambiguation, validated shape-specific motion corrections, profile promotion workflow, mission retries/scheduling and full-round acceptance are not complete.

### Follow-up software hardening

The follow-up changed only `grasp_inspect.py`, `grasp_trial.py`, `test_sage.py` and this report. Previous SAGE copies are backed up at `snapshots/sage_before_trial_hardening_20261128_003006/`. The original golden snapshot and cube/controller/configuration hashes remain intact.

- Inspection has `--preflight`: checks visible device files and local VLM health without loading SAM or connecting to motors. Actual camera/CUDA operation is still separately required. Inspection/trial startup now fails early when devices/CUDA are inaccessible; saved-image CPU replay requires explicit `--allow-cpu`.
- Trial review can happen in the same process after displaying the actual plan. Actual selected-plan kinematics are checked, including delivery paths only when delivery was requested. Unused taught delivery paths no longer reject a pick-only experiment.
- Reobservation checks every object and bin, preventing reuse of clearance approval when a neighbor or bin moved. It compares footprints rather than trusting unstable rotated-rectangle angle representations.
- Missing wrist cameras reject before approval/connection. A visual gate rejection is recorded distinctly from a serial fault. Rejected/faulted commands exit nonzero; dry runs and physical trial results remain separate.
- Runtime preflight here remains negative for all cameras, the arm port, GPU device visibility and VLM reachability: `logs/sage_preflight_20261128.json`. This describes the sandbox's view, not a diagnosis that the host Jetson is disconnected. The official public asset-listing retry also failed (web access unavailable; shell DNS restricted), so dimensions remain unknown.

For the first isolated-cylinder preparation on the actual Jetson, park both arms, place one large cylinder at a previously validated right-arm reach, and run this **dry-run only** command (no `--live`, no motor connection):

```bash
cd /home/thumbi/chand
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 /home/thumbi/workspaces/lerobot_v061_env/bin/python -B grasp_trial.py --arm right --object 0 --style tilted
```

The output directory contains the actual inspection, candidate preview and plan for review before any later live approval. No measured grasp improvement is claimed by these software changes.

## Rollback

No active mission configuration changed. Stop using SAGE tools; unset `CHAND_GRASP_TRIAL`. New code has no effect on existing launches.

To remove the optional diagnostic extension from the only edited pre-existing Python file, first stop running perception/mission processes, then restore the saved local file (not Git HEAD, which would lose newer local context):

```bash
cd /home/thumbi/chand
cp snapshots/sage_20261127_235746_620098/perceive.py perceive.py
```

Keep reports and trial artifacts for evidence. The six added Python/JSON implementation/test files and this report can be archived separately; do not reset the working tree or restore all calibrations indiscriminately. The snapshot contains complete exact pre-SAGE copies if a later configuration restore is needed. No controller, calibration or memory restore is required for this change.

## Historical styles — all locally recorded contexts

These 105 older observations span calibration/motor/camera changes. Initial hold, post-lift and verified delivery rates, resting pose and duration are not recoverable from this history. None establishes current-rig competition validation. `binned` is the legacy software label only.

| Arm | Shape | Size | Resting pose | Style | Trials | Legacy binned | Initial hold | Post-lift | Correct delivery | Mean s | Cause | Next approach | Current-rig validated |
|---|---|---|---|---|---:|---:|---|---|---|---|---|---|---|
| left | cube | large | Unknown | tilted | 1 | 1 | Unknown | Unknown | Unknown | Unknown | Not established | Isolated current-rig validation | No |
| left | cube | large | Unknown | vertical_1 | 1 | 1 | Unknown | Unknown | Unknown | Unknown | Not established | Isolated current-rig validation | No |
| left | cube | large | Unknown | vertical_2 | 7 | 6 | Unknown | Unknown | Unknown | Unknown | Not established | Isolated current-rig validation | No |
| left | cube | small | Unknown | vertical_2 | 1 | 1 | Unknown | Unknown | Unknown | Unknown | Not established | Isolated current-rig validation | No |
| left | cylinder | large | Unknown | tilted | 4 | 2 | Unknown | Unknown | Unknown | Unknown | Not established | Isolated current-rig validation | No |
| left | cylinder | large | Unknown | vertical_1 | 1 | 0 | Unknown | Unknown | Unknown | Unknown | Not established | Isolated current-rig validation | No |
| left | cylinder | large | Unknown | vertical_2 | 2 | 0 | Unknown | Unknown | Unknown | Unknown | Not established | Isolated current-rig validation | No |
| left | dodecahedron | large | Unknown | low_side | 1 | 1 | Unknown | Unknown | Unknown | Unknown | Not established | Isolated current-rig validation | No |
| left | dodecahedron | large | Unknown | tilted | 3 | 0 | Unknown | Unknown | Unknown | Unknown | Not established | Isolated current-rig validation | No |
| left | dodecahedron | large | Unknown | vertical_1 | 5 | 1 | Unknown | Unknown | Unknown | Unknown | Not established | Isolated current-rig validation | No |
| left | dodecahedron | large | Unknown | vertical_2 | 7 | 3 | Unknown | Unknown | Unknown | Unknown | Not established | Isolated current-rig validation | No |
| left | dodecahedron | small | Unknown | low_side | 2 | 0 | Unknown | Unknown | Unknown | Unknown | Not established | Isolated current-rig validation | No |
| left | dodecahedron | small | Unknown | tilted | 1 | 0 | Unknown | Unknown | Unknown | Unknown | Not established | Isolated current-rig validation | No |
| left | dodecahedron | small | Unknown | vertical_1 | 1 | 1 | Unknown | Unknown | Unknown | Unknown | Not established | Isolated current-rig validation | No |
| left | dodecahedron | small | Unknown | vertical_2 | 1 | 0 | Unknown | Unknown | Unknown | Unknown | Not established | Isolated current-rig validation | No |
| left | pentagonal prism | large | Unknown | tilted | 1 | 1 | Unknown | Unknown | Unknown | Unknown | Not established | Isolated current-rig validation | No |
| left | pentagonal prism | large | Unknown | vertical_1 | 2 | 0 | Unknown | Unknown | Unknown | Unknown | Not established | Isolated current-rig validation | No |
| left | pentagonal prism | large | Unknown | vertical_2 | 1 | 0 | Unknown | Unknown | Unknown | Unknown | Not established | Isolated current-rig validation | No |
| left | pentagonal prism | small | Unknown | tilted | 4 | 0 | Unknown | Unknown | Unknown | Unknown | Not established | Isolated current-rig validation | No |
| left | pentagonal prism | small | Unknown | vertical_1 | 4 | 0 | Unknown | Unknown | Unknown | Unknown | Not established | Isolated current-rig validation | No |
| left | pentagonal prism | small | Unknown | vertical_2 | 3 | 1 | Unknown | Unknown | Unknown | Unknown | Not established | Isolated current-rig validation | No |
| right | cube | large | Unknown | tilted | 7 | 2 | Unknown | Unknown | Unknown | Unknown | Not established | Isolated current-rig validation | No |
| right | cube | large | Unknown | vertical_1 | 4 | 1 | Unknown | Unknown | Unknown | Unknown | Not established | Isolated current-rig validation | No |
| right | cube | large | Unknown | vertical_2 | 12 | 4 | Unknown | Unknown | Unknown | Unknown | Not established | Isolated current-rig validation | No |
| right | cube | small | Unknown | tilted | 7 | 3 | Unknown | Unknown | Unknown | Unknown | Not established | Isolated current-rig validation | No |
| right | cube | small | Unknown | vertical_1 | 2 | 1 | Unknown | Unknown | Unknown | Unknown | Not established | Isolated current-rig validation | No |
| right | cube | small | Unknown | vertical_2 | 1 | 1 | Unknown | Unknown | Unknown | Unknown | Not established | Isolated current-rig validation | No |
| right | cylinder | large | Unknown | tilted | 2 | 2 | Unknown | Unknown | Unknown | Unknown | Not established | Isolated current-rig validation | No |
| right | cylinder | large | Unknown | vertical_1 | 4 | 1 | Unknown | Unknown | Unknown | Unknown | Not established | Isolated current-rig validation | No |
| right | cylinder | large | Unknown | vertical_2 | 3 | 0 | Unknown | Unknown | Unknown | Unknown | Not established | Isolated current-rig validation | No |
| right | cylinder | small | Unknown | vertical_2 | 1 | 0 | Unknown | Unknown | Unknown | Unknown | Not established | Isolated current-rig validation | No |
| right | dodecahedron | small | Unknown | tilted | 6 | 2 | Unknown | Unknown | Unknown | Unknown | Not established | Isolated current-rig validation | No |
| right | dodecahedron | small | Unknown | vertical_2 | 2 | 0 | Unknown | Unknown | Unknown | Unknown | Not established | Isolated current-rig validation | No |
| right | pentagonal prism | small | Unknown | vertical_1 | 1 | 0 | Unknown | Unknown | Unknown | Unknown | Not established | Isolated current-rig validation | No |


## 2026-11-28T00:44:54+04:00 — [CHAND] Actual Jetson dry-run overlay crash fixed
- User ran grasp_trial.py --arm right --object 0 --style tilted in the normal Jetson terminal. SAM loaded on CUDA in 8 s; saved actual top frame and SAM mask; OpenCV 4.13 polylines assertion stopped the run before motor connection. Original record: chand/logs/grasp_frames/trial_20261127T204132.790240Z_33825224/trial.json (live=false, physical_attempt_started=false).
- Reproduced exact assertion in this environment: a finger slice from (N,2,2) has non-contiguous strides (16,4); OpenCV checkVector rejects it. grasp_inspect.draw_sweep now passes contiguous int32 (N,1,2) paths/corridor. Added a real drawing regression; inspection saves per-object JSON before rendering so errors retain planning evidence. grasp_trial records fault tracebacks for future diagnosis.
- Verified all four overlays on the original saved SAM cylinder mask, with actual offline IK plans (9 FK samples each, IK residual 0.9/1.0/1.0/1.2 mm). Outputs: chand/logs/grasp_frames/sage_overlay_repair_20261127T204351.811915Z_9249624d/. Classification label copied from saved overlay; replay bins HSV-only; no new SAM/VLM vote or physical trial.
- 34 software tests pass; golden motion/controller/calibration/cube hashes retained. This session still has no USB/GPU device access; it cannot grant itself elevated execution. Host Jetson device operation is confirmed by the user's actual run. Retry the same dry-run command there; no live improvement claimed.


## 2026-11-28T00:52:18+04:00 — [CHAND] Requested live cylinder-to-bin trial; reach checked, NO motion
- User explicitly requested one live right-arm cylinder grasp/drop, then requested maximum stretch within the existing protections. New-permission device check still shows no camera/GPU/serial device nodes in this active sandbox. No elevated command or permission bypass attempted.
- Added named fresh-bin selection to grasp_trial.py: --bin red (mutually exclusive with manual --place); --target-shape cylinder prevents picking another shape. Uses current G1 bin-observation plane and existing demonstrated drop correction/height. Missing or clipped bins, targets outside the observed bin and planner exclusions reject. No guessed bin XY, altered controller or changed reach limit.
- 36 software tests pass, including named-bin detection/visibility and demonstrated drop targeting.
- Saved-frame planner result: red bin centroid at r519 mm; demonstrated corrected centre r508 mm. Reused mission._bin_point with its existing 38 px inset to test the nearest usable point: r490 mm before demo correction, r479 mm after. Both rejected by existing 435 mm bin reach bound. Thus stretching to the nearest permitted bin area still cannot provide a drop path. No grasp was started.
- Required physical change: move red bin closer to the right arm, away from the cylinder approach corridor, then acquire a fresh observation. After that, actual Jetson terminal command: CHAND_GRASP_TRIAL=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 ~/workspaces/lerobot_v061_env/bin/python -B grasp_trial.py --arm right --object 0 --target-shape cylinder --style tilted --bin red --live. It presents the exact fresh plan and review before connection; it does not bypass hard exclusions.
- User asked to observe errors for a second-run offset: first trial captures pre-close e/f/w, measured FK, closure and post-lift telemetry. Any later correction must be justified by fresh evidence and a feasible full path; no blind height/depth offset from an empty close and no automatic torque increase. Hardware improvement remains unverified.
