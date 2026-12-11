# Review context: g1d_draw → standing G1 Edu + ballpoint pen via decoupled WBC

Written 2026-12-04 after a review of `skills/g1d_draw/mujoco_sim/` (uncommitted work).
Read this before you change code. Facts marked **[verified]** were checked by running code or reading the source.
Facts marked **[guess]** were not checked.

## 1. Goal

- Run the g1d_draw pipeline on a **real Unitree G1 Edu** (not G1-D).
- The robot **stands on its own legs**. It is not on a stand.
- Leg balance comes from **Decoupled WBC** in `~/work/GR00T-WholeBodyControl/decoupled_wbc/`.
  Decoupled WBC = an RL policy for the legs plus open-loop interpolation for the upper body.
- **Do not use SONIC.** The user decided this because SONIC has tracking error on moving body parts.
- The tool is a **ballpoint pen**, not a brush. There is no paint, no reload and no wash.
- **Hand: Dex3.** The pen sits in a **spring-loaded holder**.
  - **Real robot:** the right Dex3 hand **grasps** the holder with its fingers.
  - **Simulation:** the holder is **mounted (welded)** to the hand. See 3.4 for what this hides.
- **Waist: unlocked** (3-DoF).

There are two separate tracks. Keep both working.

| Track | Robot | Tool | Where it runs | Purpose |
|---|---|---|---|---|
| **A. Brush demo** | G1-D, fixed base, Dex1 | Brush + paint | **Simulation only** (`mujoco_sim/`, fixed-base) | Verify the original g1d_draw brush pipeline. Never run on hardware. |
| **B. Pen** | G1 Edu, standing, Dex3 | Spring pen holder | Decoupled WBC MuJoCo sim, then the real robot | Final goal. |

- The two tracks share the planner and IK compiler in `src/`.
- They differ in backend, robot model, tool and sim.
- A change for track B must not break track A. Run the track A demo as a regression test after shared-code changes.

## 0. Status on 2026-12-11 (read this first; it replaces the plan in section 5)

The work order is the user's four steps: (1) Dex3 on the fixed-base sim, (2) G1 Edu with fixed
legs, (3) decoupled WBC, (4) real robot. Steps 1 to 3 pass in simulation. Nothing is committed.

**Measured (1.0x speed, pass = every stroke covered >= 90% within 2 mm, no ink > 4 mm off):**

| Run | Command | Result |
|---|---|---|
| Brush, G1-D + Dex1 | `run_painting_demo` | pass: 53 batches, coverage 100%, overshoot 1.0 mm |
| Pen, fixed base + Dex3 | `run_painting_demo --hand dex3` | pass: 38 batches, coverage min 96.9%, overshoot 1.1 mm |
| Pen, standing + WBC, pose from A4 tag sheets | `run_wbc_pen_demo` | pass: coverage 100%, overshoot 3.5 mm; start posture -> rest -> table height by touch -> drawing -> start posture, table 10 mm lower than the layout |
| Arm check script for the real robot | `run_wbc_pen_demo --air-check-only` | pass: no jump, peak arm speed 0.27 rad/s |
| Pen, standing + WBC, no tracking | `run_wbc_pen_demo --no-base-tracking` | fail (older run): ink within 2 mm for 42% of the plan |

The pen demos keep the same sheet of paper (user decision 2026-12-11): the dots of the touch
calibration stay on the drawing and `score_coverage(marks_uv=...)` accepts ink there.

**Findings that closed or changed section 4:**

- F1b cause found: the executor drew at the transfer speed (0.65 rad/s, tip up to 549 mm/s), and
  PD tracking lag was 5.8 mm mean, 23 mm max. Fix: `motion.contact_speed_rad_s` (demos use 0.1).
  The move down to a stroke and the move up from it also use this speed: a spring pen touches
  before it arrives, and a fast landing left marks up to 4.6 mm beside the stroke start.
- IK put targets exactly on a joint limit and the job aborted at 1.0x. Fix: `LIMIT_MARGIN_RAD`
  in `src/kinematics.py`.
- F5 closed: default speed is 1.0x and `sim_summary.lag_s` reports how far the sim fell behind.
- F7 closed for the pen: ink flows only while the pen spring is pushed in by a real collision
  with the paper. The brush still uses the height window.
- F2 is closed only in the standing demo (the probe is checked against the real spring depth
  and the real dot position). The fixed-base probe still reads back the commanded pose.
- F3 is still open. In the standing scene the table collides with nothing.
- `ok` now needs the coverage score (`score_coverage`), not only `job_completed`.
- A pen leaves a dot at every touch calibration point. One dot is exactly 4 mm from the nearest
  stroke; that was the "4.0 mm overshoot" of the fixed-base pen demo. Both pen demos now swap in
  a fresh sheet before the drawing (SIGUSR1 to the simulator; the old sheet is saved as
  `calibration_sheet.png`). The real robot needs the same step or probe points off the drawing.

**Standing robot (step 3), measured in the WBC sim:**

- Use `enable_waist=False`. With the waist owned by the upper body the sway is three times larger.
- WBC adds no gravity torque to the arms. `G1WBCBackend` shifts each goal by `gravity / wbc.arm_kp`.
- The robot walks 14-25 cm when the support band is released and keeps turning for a while
  (10 degrees in the first minute). The demo places the table 45 s after start; after that the
  torso turns about +-1 degree.
- Why the base moves: the leg policy has no position goal (it only balances), the feet creep
  (no steps; up to 0.6 mm/s, 5 degrees of stance yaw in 6 minutes), and the torso leans back
  about 16 mm when the arm reaches out. The motion is slow (median 1.1 mm/s); the fast part is
  0.1-0.2 mm.
- Fix 1, base tracking (`device.wbc.base_tracking`): the backend reads the pose of `torso_link`
  in the station frame (`geometry_msgs/PoseStamped`) and moves the drawing arm so the tool stays
  where the plan put it (`PinocchioKinematics.shift_base`). The job stops if the pose is stale,
  the base moved too far, or the arm cannot reach (tool miss > 2 mm).
- Pose source (`src/tag_pose.py`, done 2026-12-11): AprilTags (36h11, 40.6 mm) on two A4 sheets
  beside the paper, seen by the head camera (`d435_link`, 1280x720, 16.7 Hz, 60 ms delay and
  grey noise in the demo). A4 is the largest size the user can print. The sheets are placed by
  hand, so the tracker first measures where they are (`tag_pose.survey`, arms at rest); the
  "far" sheet defines the station frame. A tag that the hand partly hides is dropped from the
  fit. In the demo the sheets lie 2-3 mm and 0.5-1 degree off; the survey found the left sheet
  to 0.3 mm. Over a drawing: 11629 poses from 11639 images, 15-30 tags each, tool error from
  the pose error 0.07 / 0.04 / 0.19 mm (std x / y / z), 1.7 mm worst in z.
  Print files: `mujoco_sim/models/tag_sheet_{far,left}.pdf` (A4, 100%).
- Fix 2, joint trim (`device.wbc.arm_trim_*`): the soft WBC arm gains leave a steady joint error
  (3-4 mm at the tool). A slow integrator on (sent - measured) removes it. It holds still in
  fast moves and runs only on `arm_trim_hands`.
- Reach is tight. With the fixed-base layout the far paper corners are lost when the base is
  10-15 mm back. The demo puts the table 35 mm closer (`WBC_STAND_CLOSER_M`). A layout made
  for the standing robot is still to do.
- The GR00T model has the `torso_link` origin 10 mm above the g1d_draw URDF (the arms agree).
  `run_wbc_host.py` publishes the URDF frame.
- A 15 mm spring keeps the pen on the paper (spring while drawing 0.3-12 mm, target 7.5).

**Stage changes on the standing robot (user request 2026-12-11), measured in the sim:**

- Take-over: `G1WBCBackend` reads the arm command that WBC sends now (`rt/lowcmd`, read only)
  and starts from it. The goal step at take-over is 0 rad; before, it was up to 0.02 rad.
- `src/standing.py move`: minimum-jerk joint path from the measured posture. Start posture of
  WBC (arms at the sides) -> rest posture and back: speed change at most 0.05 rad/s per 20 ms
  (2.5 rad/s^2), peak 0.27 rad/s.
- `motion.smooth_transfers`: the executor's moves in the air also start and stop at zero speed.
- `src/standing.py find-table`: the tool goes straight down at 5 mm/s until the measured tool
  height stays 3 mm behind the command; the surface is where it began to stay behind. Found a
  table that was 10 mm lower than the layout to 0.1 mm (one run). The first version read the
  height at the stop and was 4.8 mm low, mostly because the pen's end stop is soft in the sim.
- Still there: inside a probe or a drawing job, moves in the air reach 0.59 rad/s and
  5.6 rad/s^2 (limit asked: 0.3 rad/s). Base tracking adds arm motion when the body leans.
  Not a jump between stages; lower `max_speed_rad_s` if it disturbs the real robot.
- Order with a real table: raise the arms, then bring the table; take the table away, then
  lower the arms. In the start posture of WBC the pen tip is only about 20 mm above the paper.
- Real robot: `scripts/standing_arm_check.sh --interface <NIC>` (no table, no pen, no tags).
  It needs decoupled WBC. SONIC listens on the same topic name for wrist poses, not joint
  angles: do not run it against SONIC.

**Not checked:** a real camera (lens distortion, motion blur, exposure, the true
camera-to-torso mount: the demo takes it from the URDF); a ROS node that runs `tag_pose` on real
images (in the demo the tracker is a thread of `run_wbc_host.py`); the real robot; a left-hand
job. The left hand rests above the left sheet; with a real table it must not push the sheet. `src/` executor and IK changes are shared with real
G1-D runs and were not run on hardware.

## 2. What exists now

| Item | Path | State |
|---|---|---|
| Painting skill (planner, IK compiler, executor) | `skills/g1d_draw/src/` | Works offline. Backend is fixed-base G1-D only (`SKILL.md:17`, `README.md:7,50`). |
| DDS backend | `skills/g1d_draw/src/g1.py` `G1DDSBackend` | Publishes the **whole** `rt/lowcmd`. Sets every unused slot to `mode=0, kp=kd=0` (`g1.py:264-266`). |
| Fixed-base MuJoCo HIL sim | `skills/g1d_draw/mujoco_sim/{build_assets,simulator,run_painting_demo}.py` | Runs end to end. See findings. |
| Import rename `unitree_gpt6` → `skills` | `examples/*.py`, `scripts/draw.sh`, `src/task.py` | Correct but not complete (finding F8). |

Backend methods the executor calls: `connect`, `read`, `acquire(grip_q2, waist_q3, tau14)`,
`command(q14, tau14)`, `hold`, `health`, `close` (`src/g1.py:146-456`).

**[verified]** Last full run: `skills/g1d_draw/local/mujoco_golden_gate/` (2026-12-04 15:18–15:25).
- Result: `job_completed`, 53/53 batches, 38/38 strokes, 5 paint loads, 5 washes.
- Sim time 789 s in 315 s wall time (2.5× speed-up).

## 3. Blocker for a standing robot (read this first)

### 3.1 Two writers on `rt/lowcmd`

- Decoupled WBC's `G1Env` owns `rt/lowcmd` for all 29 body joints.
- `G1DDSBackend` also publishes `rt/lowcmd`, and it sets the leg slots to `mode=0` (limp).
- **If both run, the legs go limp and the robot falls.**
- So g1d_draw must **never** publish `rt/lowcmd` on the Edu.
  It must become a **client** of the WBC control loop.

### 3.2 The decoupled WBC input interface [verified from source]

| Item | Value | Source |
|---|---|---|
| Transport | ROS 2, `std_msgs/ByteMultiArray`, payload = `msgpack` + `msgpack_numpy` dict | `decoupled_wbc/control/utils/ros_utils.py:83-111` |
| Goal topic | `ControlPolicy/upper_body_pose` (`CONTROL_GOAL_TOPIC`) | `decoupled_wbc/control/main/constants.py` |
| State topic | `G1Env/env_state_act` (`STATE_TOPIC_NAME`) | same file |
| Joint-safety status | `ControlPolicy/joint_safety_status` | same file |
| Control loop | `run_g1_control_loop.py`, 50 Hz default (`control_frequency`) | `decoupled_wbc/control/main/teleop/` |
| Goal keys | `target_upper_body_pose`, `target_time`, `navigate_cmd`, `base_height_command`, `interpolation_garbage_collection_time` | `policy/g1_decoupled_whole_body_policy.py:37-58` |
| `target_upper_body_pose` | Joint positions of group `upper_body` = `arms` **plus** `hands` | `robot_model/supplemental_info/g1/g1_supplemental_info.py:239-244` |
| `target_time` | Absolute `time.monotonic()` of the control-loop process. A **list** is allowed for many waypoints (with list-valued poses of the same length). | `policy/interpolation_policy.py:91-118` |
| Waist | Owned by the **leg RL policy** unless `enable_waist=True` (default `False`) | `main/teleop/configs/configs.py:105`, `run_g1_control_loop.py` |
| Comms timeout | Only if a goal has `navigate_cmd` or `base_height_command`. If no goal arrives for 1 s, a safe hold goal is injected. | `g1_decoupled_whole_body_policy.py:59-61, 116-128` |
| Upper body control | Open-loop interpolation. No feedback and no torque feed-forward input. The leg policy receives the **commanded** arm q so it can compensate. | `g1_decoupled_whole_body_policy.py:28-30, 152-157` |
| Simulator | MuJoCo, floating base, speaks Unitree DDS through `unitree_sdk2py_bridge.py`. Scene `robot_model/model_data/g1/scene_29dof.xml`. Has an **elastic band** that holds the torso. | `envs/g1/sim/base_sim.py:36-115` |

Consequences:
- **`tau14` is not used.** WBC takes positions only, so the g1d_draw gravity feed-forward has no effect.
- **Clock:** `target_time` uses the control-loop process's monotonic clock. Run the g1d_draw client on the **same machine**, or send relative times and convert them on that machine.
- **Timeout:** always send `navigate_cmd=[0,0,0]` and a constant `base_height_command`, and stream goals at 50 Hz or faster. This turns on the 1 s comms timeout. You want it as a safety net.
- **Hand joints:** they are part of `target_upper_body_pose`.
  - The WBC robot model already has Dex3: 7 joints per hand, `{left,right}_hand_{thumb_0..2,index_0..1,middle_0..1}_joint`, 43 DoF in total (`supplemental_info/g1/g1_supplemental_info.py:81-100`, `model_data/g1/g1_29dof_with_hand.{urdf,xml}`).
  - Send a fixed right-hand grasp pose that holds the pen holder.
  - Hold the left hand still.
- **Robot model for track B:** build the g1d_draw IK URDF from WBC's `model_data/g1/g1_29dof_with_hand.urdf`, with the pen holder added. Then IK and WBC use the same kinematics. Do not reuse the G1-D/Dex1 URDF from `build_assets.py`.
- **DDS isolation:** branch `work/phase0-stationary-tabletop` (`~/work/GR00T-WholeBodyControl-phase0-stationary-tabletop`, commits `227d142`, `d40d432`, `1cc55c5`) adds DDS domain isolation for the sim. Reuse it so a sim run cannot reach a real robot.

### 3.3 Fixed-base IK on a moving body

- g1d_draw solves IK in the **pelvis frame** and assumes that the pelvis does not move relative to the paper (`README.md:50`).
- On a standing robot, the pelvis sways, and it shifts when the arm moves because the leg policy compensates.
- The waist is also moved by the leg policy.
- A ballpoint needs the tip height right to about **±1 mm**:
  - 0.5 mm too high → no line.
  - 1 mm too low → the arm pushes into the table.
- **The size of the sway is unknown. Measure it before you design the fix (Phase 1).**

Possible fixes, from cheapest to most work. Choose after Phase 1 data.
1. **Spring-loaded pen holder (approved by the user, use it).**
   - Its travel must be larger than the measured z error plus the calibration error.
   - Plan the pen tip to sit a few mm into the spring travel during strokes.
   - Small xy errors stay. Fixes 2–3 are only for the case where the xy error is too large.
2. **Lower the stroke speed** and add settle time, so the leg policy disturbs less.
3. **Closed loop:** read the pelvis/torso pose (sim: ground truth; real: IMU + leg kinematics, or a camera on a table marker) and re-solve the arm IK for the measured base each control tick. This is the most work. It also means g1d_draw cannot send its whole pre-compiled trajectory open-loop.

### 3.4 Grasped pen on the robot, mounted pen in the sim (user decision)

**Sim mount**
- The WBC MJCF has no separate palm body. The Dex3 palm is a geom on `right_wrist_yaw_link`, and the finger bodies (`right_hand_thumb_0_link`, …) are its children (`model_data/g1/g1_29dof_with_hand.xml:440-470`).
- So weld the pen holder as a child body of `right_wrist_yaw_link`, at the pose a real grasp gives.
- Put the same fixed transform in the IK URDF as the tool transform.
- Command the Dex3 fingers to the grasp pose so the scene looks right.
- Turn off finger-to-holder collisions (`contype/conaffinity` or `<exclude>`), so the fingers do not push the welded holder.

**What the sim cannot show (handle these on the real robot)**
1. **Slip along the pen axis.**
   - The spring pushes the holder back into the hand with up to (spring rate × travel) of force.
   - If friction carries that load, the pen slides and the tip offset changes mid-drawing.
   - Ask for a holder with a **flange or shoulder** that rests on the fingers or palm, so the axial load goes into the hand and not into friction.
2. **Tip offset changes with each grasp.** Every grasp puts the pen a little differently.
   - After each grasp, measure the tip offset again by touching a known reference point or block.
   - Do this before the paper probe.
   - Never reuse the sim tool transform.
3. **Tilt or rotation during strokes.** Sideways drag on the paper can roll the pen in the fingers.
   - Add a check point in the middle of the job: touch the reference point again and compare.
   - Stop if the offset moved more than the tolerance (start with 1 mm).
4. **Grasp holding force.**
   - Send a firm, fixed finger pose from `target_upper_body_pose`, and check that the measured finger joints reach it.
   - If the finger positions are far from the command, the grip is probably not holding.
   - Dex3 pressure sensors were **not** checked in this review **[guess: they may help detect slip]**.

## 4. Review findings, ranked for the pen + standing goal

### F1a — The sim's paint capacity does not match the planner (**track A only**)
- `simulator.py:103` gives 0.25 m of paint per load.
- The planner reloads once every 5 parts of up to 0.14 m each (`run_painting_demo.py:45,138`).
- So the brush ran dry.
- **Fix in track A:** set the sim capacity from the planner's brush data, and check that the planned paint use per load fits it. A brush demo that runs dry by design is not a valid check.
- **Track B:** not relevant, because a pen has no reloads.

### F1b — The tip left the planned path, and the cause is unknown (**critical for a pen**)
**[verified]** Planned centerlines were compared with `sim_outputs/painted_canvas.png` (±1 mm window):
- 18 of 38 strokes are under 90% covered.
- Vertical strokes (towers, suspenders) run about **10 mm past their planned end**.
- `sky-1` has a **40 mm gap** right after a paint load, while paint remained.

**Root-cause this before hardware.**
- Log the brush-tip world position at each sim step, together with the stroke ID.
- Compare it with the planned path in xy and z.
- Two causes are possible:
  - The sim's touch window (`simulator.py:148`: 8 mm below to 4.5 mm above the paper).
  - Real path or timing error in the executor/IK.
- Script to reproduce the coverage numbers: section 8.

### F2 — The probe calibration is circular (**critical for a pen**)
- Paper, wells, water cup and brush all have `contype="0" conaffinity="0"` (`build_assets.py:312-319, 504-509`). The tool passes through the paper.
- **[verified]** Each probe "measurement" = the commanded target + 0.3–0.8 mm of tracking error. Moving the paper would not change it.
- `populate_measurements_from_probe` writes `contact_verified: True` for the paper samples and the stations (`run_painting_demo.py:262, 280`). `SKILL.md:39` says FK is not a contact sensor.
- **Fix:**
  - Make the paper and table collide.
  - Model the pen tip as a short spring or a compliant capsule.
  - Probe to a few mm **below** the expected surface and record where the tip stops.
  - Test with a paper height or offset that the planner does not know.

### F3 — "0 collisions" was never checked (**critical when standing**)
- Preflight reports `collision_detection: false` (`src/task.py:340`).
- The sim does not count contacts either.
- On a standing robot the body moves, so arm–table and arm–torso clearance must be checked in the sim. Log `mj_data.contact` for robot geoms.

### F4 — The runner deletes the workspace with no guard (data loss)
- `run_painting_demo.py:388-389` calls `shutil.rmtree(workspace)`. With `--workspace .` it deletes the repo.
- **Fix:** only delete a folder that has a marker file the runner wrote.

### F5 — Speed-up hides tracking error
- Default `--speedup 2.5`. The controller runs on wall-clock time, so the arm moves 2.5× slower in sim time.
- `cmd_dq` (wall-clock units) is applied as sim-time velocity (`simulator.py:366`).
- **The WBC leg policy must run in real time. Run every standing test at 1.0×.**

### F6 — The fixed-base sim behaves unlike the robot
- `mode=0` slots are pulled back to the start pose by a hidden PD loop (`simulator.py:359-363`).
- There is no `lowcmd` timeout.
- The brush is welded to the wrist, so gripper commands only change the visuals.
- **This sim cannot model a standing robot** (pelvis fixed, legs held by PD). Do not extend it for the standing goal.
  Use the decoupled WBC MuJoCo sim, and **turn off the elastic band** for real tests.

### F7 — "Contact" is only a height window
- `simulator.py:148`. Replace it with a check on MuJoCo contacts or on spring compression.

### F8 — Smaller items
- **Rename leftovers:** `unitree_gpt6` is still in `SKILL.md:17`, `SKILL.zh.md:17`, `src/main.py:1`, `examples/capture_images.py:191`.
- **Copied internals:** the attempt folder is rebuilt as `sha256(job_id)` in `run_painting_demo.py:506-513`, which copies storage internals.
- **Cross-skill meshes:** meshes are symlinked from `g1d_gomoku`, `g1d_chess`, `r17a_bathroom_tidy` (`build_assets.py:22-25`).
- **Two source models:**
  - The URDF comes from `g1d_gomoku` and the MJCF from `g1d_chess`.
  - **[verified]** FK agrees to under 1 µm over 50 random poses. Gravity agrees to within 0.09 Nm.
  - No test keeps it that way.
- **Numbers do not repeat between runs:** checked joint samples were 8,063 in the summary and 8,258 in this run.

**Good, keep:**
- CRC check on `lowcmd`.
- Joint torque limits stay in place (`actuatorfrcrange` is on the joints).
- The unmodified g1d_draw CLI, `check_connection.py` and `capture_images.py` work against the sim.

## 5. Suggested work order

Each phase has an acceptance check. Do not start a phase before the check of the one before it passes.

**Phase 0 — Cleanup (small, shared)**
- F4 rmtree guard.
- F8 rename leftovers.
- Make paint, LOAD and WASH optional in the plan. Track A keeps them. Track B (pen) turns them off.
- Check: `--workspace .` is refused, and `grep -rn unitree_gpt6 skills/g1d_draw` returns nothing outside `local/`.

**Phase A — Make the brush demo a valid G1-D sim check (track A)**
- Fix F1a (paint capacity matches the plan).
- Root-cause F1b (log tip position compared with the plan).
- Fix F2: the paper collides, the probe goes below the surface, and `contact_verified` is set only from a real sim contact.
- Fix F3: count robot contacts. Fix F7: paint from contact, not from a height window.
- Add a coverage score that `ok` needs.
- Default `--speedup` to 1.0 for the verification run (F5).
- Check:
  - The Golden Gate run passes with every stroke ≥ 95% covered within ±1 mm.
  - No robot contact except the brush tip on paper or in the wells.
  - A paper offset that the planner does not know is detected by the probe.
- This track stays in simulation only.

**Phase 1 — Measure the sway (track B, decides the design in 3.3)**
- Start the decoupled WBC MuJoCo sim at 1.0× with the elastic band **off**. Activate the leg policy.
- From a small client, send an arm trajectory compiled for the Dex3 + pen model as goals on `ControlPolicy/upper_body_pose`.
- Log the pelvis and torso world pose, and the pen-tip world position compared with the plan.
- Run it **twice** to decide who owns the unlocked waist:
  1. `enable_waist=False`: the leg policy moves the waist, and the IK keeps the waist at its reference.
  2. `enable_waist=True`: g1d_draw commands the waist and holds it fixed.

  Choose the setting with the smaller pen-tip error.
- Check: a table for each setting, with tip error per stroke (xy and z, mean and max) and pelvis drift.
  Compare the z error with the pen-holder spring travel. Report it to the user before Phase 2.

**Phase 2 — WBC backend for g1d_draw**
- New backend class with the same methods as `G1DDSBackend` (`connect/read/acquire/command/hold/health/close`).
- It reads state from `rt/lowstate` or `G1Env/env_state_act`, and sends goals to the WBC topic. It never writes `rt/lowcmd`.
- `acquire` must check that the WBC leg policy is active (`ControlPolicy/lower_body_policy_status`) and that `joint_safety_ok` is true.
- Map g1d_draw `q14` order onto the WBC `upper_body` joint order **by joint name**, never by index. Include the hand joints.
- Check: the unit tests pass, and a probe job runs in the WBC sim with the robot still standing at the end.

**Phase 3 — A pen sim that can fail**
- Add to the WBC sim scene: a table and paper with collision, and a compliant pen tip. Draw lines from real contact.
- Probe to below the surface (F2), check collisions (F3), and add a line-coverage score to the report. `ok` must need that score, not only `job_completed`.
- Add the chosen sway fix from 3.3.
- Check: line coverage ≥ 95% within ±1 mm, no robot–table contact outside the pen tip, and a paper offset the planner does not know is detected by the probe.

**Phase 4 — Real robot**
- Only after Phase 3 passes, and only with the user present.
- Gantry or safety harness attached for the first runs.
- Hardware E-stop reachable.
- Re-measure the pen tip offset and the paper on the real setup.
- After each grasp, measure the tip offset on a reference point first.
- Add the mid-job re-check for slip from 3.4. Neither can be tested in the sim.

## 6. Do not

- Do not publish `rt/lowcmd` from g1d_draw while WBC runs.
- Do not use SONIC (user decision).
- Do not reuse sim coordinates, tool offsets (`RIGHT_TOOL_TIP = (0.1485, 0, -0.095)` is made up) or `contact_verified=true` on hardware.
- Do not run sim and real on the same DDS domain or network interface.
- Do not commit `local/` outputs. They are git-ignored.

## 7. User decisions (2026-12-04)

1. **Hand:** Dex3 on the G1 Edu.
2. **Waist:** unlocked. Who owns it (leg policy or g1d_draw) is decided by measurement in Phase 1.
3. **Pen holder:** a spring-loaded holder is approved. Its travel and tip offset must be measured on the real part.
4. **Brush demo:** keep it, but verify it **only on G1-D in simulation** (track A). Do not run it on hardware.
5. **Holding the pen:** the Dex3 hand **grasps** the holder on the real robot. In the sim it is **mounted on the hand** (3.4).

Still open (ask the user when it becomes relevant):
- Spring travel and stiffness of the pen holder.
- Whether the holder can have a flange or shoulder that takes the axial spring load (3.4 item 1).

## 8. Reproduce the checks

Run these from the repo root with the venv `skills/g1d_draw/.venv/bin/python` and `env -u LD_LIBRARY_PATH PYTHONPATH="$PWD"`.

**Line coverage** (needs a finished run in `local/mujoco_golden_gate`):

```python
import json, cv2, numpy as np
W = "skills/g1d_draw/local/mujoco_golden_gate"
img = cv2.imread(f"{W}/sim_outputs/painted_canvas.png").astype(int)
st = json.load(open(f"{W}/task/strokes.json"))
for s in st["strokes"]:
    h = st["palette"][s["color"]].lstrip("#")
    bgr = np.array([int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16)])
    pts = np.array(s["points_uv_m"]) * 5000  # 5 px per mm
    hit = n = 0
    for a, b in zip(pts[:-1], pts[1:]):
        for t in np.linspace(0, 1, max(2, int(np.linalg.norm(b - a) / 5))):
            x, y = (a + (b - a) * t).astype(int); n += 1
            win = img[max(0, y-5):y+6, max(0, x-5):x+6].reshape(-1, 3)  # ±1 mm
            hit += (np.abs(win - bgr).sum(1) < 60).any()
    print(f"{s['id']:22s} {100*hit/n:5.1f}%")
```

**Probe circularity** (measured minus scene truth, in mm):

```python
import json
from skills.g1d_draw.mujoco_sim.build_assets import uv_to_pelvis_xyz
m = json.load(open("skills/g1d_draw/local/mujoco_golden_gate/task/measurements.json"))
for s in m["paper"]["anchors"] + m["paper"]["checks"]:
    t = uv_to_pelvis_xyz(*s["uv_m"])
    print(s["uv_m"], [round(1000*(a-b), 2) for a, b in zip(s["xyz_m"], t)])
```

**FK and gravity agreement (URDF vs MJCF):**
- Set the same random arm and waist joint values in Pinocchio (`models/g1_dex1_paint.urdf`) and MuJoCo (`models/scene_g1_paint.xml`).
- Compare frame `right_brush_tip_link` (+ `PELVIS_WORLD_Z`) with site `brush_tip`.
- Compare `pin.computeGeneralizedGravity` with `qfrc_bias` on the arm joints.
- Expected: under 1e-6 m and under 0.1 Nm.
