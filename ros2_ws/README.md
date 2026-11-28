# Thumbi ROS 2 Game 1 Round 1

The `ros2-game1-r1` branch adds a ROS 2 action server around the one-arm Round 1 worker. The worker owns its camera streams, CUDA models, planner and existing arm controller. The server runs under Humble's system Python 3.10 and relays JSON scene and attempt events from the Python 3.12 worker. Camera frames and the 50 Hz servo loop stay in the worker. The coordinator and arm execution are co-located in this first version so the existing scheduler and controller can be reused.

Use the existing `/home/thumbi/chand` checkout for the legacy launcher. The rollback tag is `pre-ros2-20261128`. The rig's local runtime backup (including ignored tune and motor calibration) is at `/home/thumbi/chand/snapshots/pre-ros2-20261128`. The ROS worktree is `/home/thumbi/chand-ros2`. Run one robot process at a time.

## Build and exercise the action

Install ROS 2 Humble ROS Base and Colcon using the [official Jammy instructions](https://raw.githubusercontent.com/ros2/ros2_documentation/humble/source/Installation/Ubuntu-Install-Debs.rst). The build uses `rosidl_default_generators` and `ament_cmake`. If either is missing, install the corresponding `ros-humble-rosidl-default-generators` or `ros-humble-ament-cmake` package. Keep the robot virtual environment separate from the ROS shell.

```bash
cd /home/thumbi/chand-ros2/ros2_ws
source /opt/ros/humble/setup.bash
colcon build --build-base build/ament --install-base install/ament \
  --packages-select thumbi_r1 --cmake-args -DPython3_EXECUTABLE=/usr/bin/python3
source install/ament/setup.bash
ros2 launch thumbi_r1 round1.launch.py
```

In a second system shell:

```bash
source /opt/ros/humble/setup.bash
source /home/thumbi/chand-ros2/ros2_ws/install/ament/setup.bash
export ROS_LOCALHOST_ONLY=1
ros2 action send_goal /thumbi/run_round thumbi_r1/action/RunRound \
  '{dry_run: true, timeout_seconds: 30, max_attempts: 1}' --feedback
```

`max_attempts: 0` gives the full time budget to the round. The server accepts one goal at a time. `/thumbi/scene` uses sensor-data QoS. `/thumbi/attempt_events` carries stages, attempt records, and the summary. Each goal returns a worker or round log path. Dry runs report simulated and verified deliveries separately.

## First supervised live goal

Use a single isolated object and a reachable matching bin. Keep the other arm parked, the workspace clear, and the operator at the stop control. Verify the current camera view, calibration, planned path and drop location on the Jetson. Start the same launch with `allow_live:=true` and send the same goal with `dry_run: false` and `max_attempts: 1`. The accepted live action dispatches automatically. Reserve it for a supervised session. Cancellation requests a stop in the worker. During active motion the worker finishes the current controller segment and checks cancellation at the next phase boundary. Use the hardware stop for immediate interruption.

The worker tries vertical approaches first. Two failed top attempts move a tracked object to the deferred queue. Once ordinary work is exhausted, it can take one feasible side approach. A contact fault excludes the track. Alignment uses existing wrist centring and IK. The worker rejects missing final wrist evidence and checks near-vertical tool angle. Near-bin releases are disabled in this launch.

Before opening the gripper the worker requires force and wrist evidence that it holds an object and projects the measured jaw centre into the inset of the current matching bin. The inset is a proxy for the opening based on the camera contour. Occlusion and same-colour segmentation can leave delivery unverified. A fresh post-release image must show one new object inside the inset before it scores. Diagnostic images go in `logs/ros2`; Round 1 JSON goes in `logs`. Review any stop with the operator on the rig. The initial release geometry and same-colour recognition need physical validation.

## Camera-only worker check before ROS is installed

```bash
cd /home/thumbi/chand-ros2
CHAND_ROS_R1=1 CHAND_NEAR_DROP=0 CHAND_COMPETITION=1 CHAND_GUARD=on \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  /home/thumbi/workspaces/lerobot_v061_env/bin/python -B -u mission.py \
  --g1 --round 1 --one-arm --no-viz --offline --autostart --max-s 20 --dry
```

Compare scene age, vision processing time, attempt time and verified bin deliveries against the legacy run before making a speed or reliability claim.

## Update log

### 2026-11-28 — bin centres and table preview

- Changed ROS Round 1 bin targets to the centroid of the detected bin mask pixels. When a mask is unavailable, the centroid of the detected contour is used. The earlier target selection moved toward the arm for distant bins. The new centre must still pass the existing reach, IK, clearance, and release checks.
- Captured a fresh top-camera image and annotated 16 detected objects with two opposing arrows for each available top-view grasp candidate. Numbers identify detections in that image, rather than a promised execution order. Coloured X marks indicate the detected bin centroids. Image: `/home/thumbi/chand-ros2/logs/ros2/table_all_arrows_centres.png`.
- The arrows show predicted jaw-closing directions from the top-view contour. The image does not establish physical finger contact or a collision-free path. Mask and contour centroid calculations passed software checks. Python compilation and `git diff --check` passed.
- The centre targeting change is in commit `197c46e` on `ros2-game1-r1`. The updated release path and physical placement at the centre have not been tested on the arm. No live trial occurred during this update.
- ROS action dry-run report: `/home/thumbi/chand-ros2/logs/g1_round1_20261128_025608_dry.json`. Its simulated delivery is a software result. The legacy rollback tag is `pre-ros2-20261128`; runtime and motor-calibration backup is `/home/thumbi/chand/snapshots/pre-ros2-20261128/`.

## 2026-11-28T03:09:47+04:00 — User-approved grasp visualization
- User approved the grasping direction shown in ~/chand-ros2/logs/ros2/table_all_arrows_centres.png. For the initial Game 1 approach, come from above and use the two opposing arrows as the intended jaw-closing direction around each object. Centre the jaws using fresh camera evidence. After two failed top attempts, defer the object and later consider a feasible alternate side/down approach.
- The PNG shows projected contour-based candidate directions; the numbers identify detections, not a guaranteed pickup sequence. It is an approval of the intended grasping form, not evidence that each pictured contact or trajectory has been physically validated.
- Aim deliveries at the centroid of the observed matching-bin pixels, subject to existing reach, clearance, hold, and visual verification checks. Physical centre-drop performance remains to be validated. Preserve the pre-ROS golden system and rollback tag pre-ros2-20261128.

## 2026-11-28 03:40 — v0.2: warm start, approved grasp image, runtime check

Nodes (all in `ros2 launch thumbi_r1 round1.launch.py`):

| node | does | never does |
|---|---|---|
| `round_server` | action `/thumbi/run_round`; starts the Python 3.12 worker; services `/thumbi/start` (GO) and `/thumbi/pause`; relays `/thumbi/scene`, `/thumbi/attempt_events`; publishes `/thumbi/grasp_plan/compressed` | open cameras or the arm itself |
| worker (`mission.py`, `CHAND_ROS_R1=1`) | owns top + right wrist cameras, SAM 3, planner and the arm bus; refuses to start if another process holds the top camera, the right wrist camera or `/dev/ttyFollowerRight` | run without the ROS lease |
| `runtime_check` | ADVISORY: gripper force sensor at post-lift / pre-release (instant) + Qwen3-VL 4B on the wrist frame every ~2 s ("colour of the block between the fingers or none", ~1 s) vs what the phase expects → `/thumbi/runtime_check`, log `logs/ros2/runtime_check_<day>.jsonl` | stop or move the arm |
| `plan_view` | operator window: live grasp plan + phase + latest check; SPACE = GO, P = pause | — |

- `wait_for_start: true` warms models, cameras and the arm first (about 26 s in a dry run), then waits. The round clock starts at `/thumbi/start` (or SPACE in `plan_view`). Without it the round starts as soon as it is warm.
- The grasp plan image is the approved picture, made from the same data the executor uses: same jaw-width filter and same clearance test, vertical_1 = grasp 0, vertical_2 = grasp 1. Arrows = jaw-closing line of the first CLEAR top grasp; grey disc = no clear top grasp right now; X = the bin centroid the drop aims at. Numbers = track ids (same as `tN_` in the logs). Render about 0.2 s per new top frame, in its own thread.
- Runtime check wording test (6 real wrist photos from 28 Nov 01:20, 1 held / 5 empty, 2 JPEG qualities): the single-field question was 12/12 correct; a 3-field version contradicted itself on the held cube. Small sample: count it as unproven until it is checked on live runs.
- Docker: not used. ROS Humble is native here and the worker needs the Jetson CUDA venv (Python 3.12, sm_87 torch), the serial port, 2 USB cameras and the display. A container adds start-up time and device risk with no speed gain on the same GPU.

```bash
# shell 1
source /opt/ros/humble/setup.bash && source /home/thumbi/chand-ros2/ros2_ws/install/ament/setup.bash
ros2 launch thumbi_r1 round1.launch.py                 # add allow_live:=true only for a supervised live run
# shell 2
ros2 action send_goal /thumbi/run_round thumbi_r1/action/RunRound \
  '{dry_run: true, timeout_seconds: 60, max_attempts: 0, wait_for_start: true}' --feedback
ros2 service call /thumbi/start std_srvs/srv/Trigger    # or SPACE in the plan_view window
ros2 topic echo /thumbi/runtime_check
```

Verified (software only, arm off): colcon build; ROS dry goal warm → ready → GO → 2 simulated deliveries → SUCCEEDED (`logs/g1_round1_20261128_032306_dry.json`); plan image published at each new top frame; runtime_check gives ok for a held red cube during carry and MISMATCH for empty jaws during carry. Not verified: anything on the moving arm.

2026-11-28: Round 1 launch defaults `bin_complete:=true`, enabling clipped-bin completion and the table-row filter. Set `bin_complete:=false` to restore the previous launch behavior. Predicted centres can lie outside the camera frame and require physical validation; release checks still use the visible bin observation. Build with `colcon build --packages-select thumbi_r1 --build-base build/ament --install-base install/ament` from `ros2_ws`.

2026-11-28: Round 1 launch defaults `isolated_first:=true`. The scheduler ranks objects by the number of other tracked object centres within 80 top-camera pixels, then uses the existing job score. This radius is an initial image-space heuristic and needs live validation. Set `isolated_first:=false` to restore the previous ranking. Existing clearance checks still apply.

2026-11-28: Laya remains disabled by default (`laya:=false`). Stale advisory processes from earlier stopped launches, including a Laya worker, were terminated to free resources. Historical Laya verdicts are advisory and are not validated as grasp outcomes.

2026-11-28 operator preference: Continue sorting other feasible objects when a bin or object is temporarily out of view. Use a last-seen or predicted bin location where available and report uncertainty. Defer an affected delivery when its destination or a feasible release path cannot be established. A partially clipped bin is addressed by `bin_complete`; the current `BIN_FALLBACK` also bypasses release checks and requires revision before use for this preference.
