# MuJoCo Hardware-in-the-Loop Simulation for `g1d_draw` (G1 + Dex1 Painting)

This directory provides a full **DDS + TeleImager ZMQ + MuJoCo** simulation environment for reproducing `g1d_draw` with a fixed-base **Unitree G1 (29-DoF) + Dex1 grippers + paintbrush**, matching the exact `rt/lowstate` & `rt/lowcmd` protocol used by real G1-D / G1 Edu upper-body controllers.

## What It Simulates

1. **Unified URDF & MJCF Kinematics/Dynamics (`build_assets.py`)**:
   - Generates `models/g1_dex1_paint.urdf` (for Pinocchio FK/IK and RNEA gravity compensation) and `models/scene_g1_paint.xml` (for 500 Hz MuJoCo physics).
   - Mounts 2-jaw **Dex1** grippers on both wrists and a 5.5 mm round paintbrush in the right gripper (`brush_tip` at `[0.1485, 0.0, -0.095]` m in `right_wrist_yaw_link`).
   - Places a wooden painting table, an `180 × 120 mm` watercolor paper canvas, 5 pigment wells (`sky_blue`, `cloud_gold`, `hill_ochre`, `sea_blue`, `bridge_red`), and a water cup in front of the right arm (`y ∈ [-0.34, -0.095]` m) with zero self-collision across all strokes.
2. **Real Unitree SDK2 / CycloneDDS Loopback (`simulator.py`)**:
   - Publishes `rt/lowstate` (`unitree_hg::msg::dds_::LowState_`) at **250 Hz** on `lo`.
   - Subscribes to `rt/lowcmd` (`unitree_hg::msg::dds_::LowCmd_`), checks CRC, and executes real motor PD + RNEA feedforward torque control on arm slots `15..28`, waist slots `12..13`, and internal Dex1 slots `31, 33`.
3. **TeleImager ZMQ Camera Server (`simulator.py`)**:
   - Answers `GET_DATA` discovery on `tcp://127.0.0.1:60200` and streams single-JPEG ZMQ frames for `head_camera`, `left_wrist_camera`, and `right_wrist_camera`.
4. **Physical Brush Loading, Water Washing & Live Canvas Texture (`VirtualBrushCanvas`)**:
   - Tracks 3D `brush_tip` contact in MuJoCo: dipping into a pigment well tints the 3D bristles and loads paint; dwelling in the water cup washes the brush clean; touching the paper soft-blends watercolor strokes onto the `900 × 600` canvas texture and uploads it live to all MuJoCo cameras.

## Quick Start

From the repository root:

### 1. Run the Complete End-to-End Golden Gate Bridge Workflow (Headless + MP4 + Canvas PNG)

```bash
env -u LD_LIBRARY_PATH PYTHONPATH="$PWD" \
  skills/g1d_draw/.venv/bin/python -m skills.g1d_draw.mujoco_sim.run_painting_demo \
  --workspace skills/g1d_draw/local/mujoco_golden_gate \
  --interface lo --domain-id 88
```

This runs all 6 stages of `SKILL.md` against the live MuJoCo DDS robot:
1. `init-task` + URDF/MJCF generation + Golden Gate Bridge stroke composition (`strokes.json`).
2. `compile-probe` offline IK compilation of the 4-point paper contact probe.
3. Starts `simulator.py` in the background on `lo`.
4. Runs `examples/check_connection.py`, `examples/capture_images.py` (pre-run ZMQ snapshots), `observe`, and live `probe` over DDS to measure paper anchors/checks into `measurements.json`.
5. Runs `prepare` to fit paper plane calibration, sequence `LOAD` / `PAINT` / `WASH` batches, solve all 623 IK waypoints, run preflight checks, and export `preview.svg` + `run.sh`.
6. Executes `bash ready/golden-gate-attempt-1/run.sh` over DDS (53 batches, 38 strokes), captures post-painting ZMQ camera frames, and saves:
   - `sim_outputs/painted_canvas.png` — final `900 × 600` watercolor canvas
   - `sim_outputs/simulation_painting.mp4` — `1280 × 720` HD video with live picture-in-picture canvas inset
   - `sim_outputs/final_*.png` — final overview, head, wrist, and top-down camera renders
   - `ready/golden-gate-attempt-1/preview.svg` — planned stroke coverage SVG

### 2. Run Interactively with the MuJoCo 3D GUI Viewer

If you are on a desktop X11/Wayland display, add `--viewer`:

```bash
env -u LD_LIBRARY_PATH PYTHONPATH="$PWD" \
  skills/g1d_draw/.venv/bin/python -m skills.g1d_draw.mujoco_sim.run_painting_demo \
  --workspace skills/g1d_draw/local/mujoco_golden_gate_gui \
  --viewer
```

Or start the standalone simulator in one terminal and run `robot-paint-execute` commands manually in another:

```bash
# Terminal 1: Standalone MuJoCo DDS + ZMQ robot
env -u LD_LIBRARY_PATH PYTHONPATH="$PWD" \
  skills/g1d_draw/.venv/bin/python -m skills.g1d_draw.mujoco_sim.simulator \
  --interface lo --domain-id 0 --viewer --output-dir ./skills/g1d_draw/local/manual_sim

# Terminal 2: Standard g1d_draw tools
PYTHONPATH="$PWD" skills/g1d_draw/.venv/bin/python skills/g1d_draw/examples/check_connection.py \
  --config skills/g1d_draw/local/mujoco_golden_gate/task/device.json --camera-host 127.0.0.1 --camera-config-port 60000
```

### 3. Dex3 Hand + Ballpoint Pen (Fixed Base)

```bash
env -u LD_LIBRARY_PATH PYTHONPATH="$PWD" \
  skills/g1d_draw/.venv/bin/python -m skills.g1d_draw.mujoco_sim.run_painting_demo \
  --workspace skills/g1d_draw/local/mujoco_gg_dex3_pen --hand dex3 --domain-id 89
```

The pen is welded in the right Dex3 fist and has a spring. Ink flows only while the spring is
pushed in by the paper. `reproduction_report.json` has `ok` (job completed **and** coverage) and
the per-stroke coverage.

### 4. Standing G1 Edu + Decoupled WBC + Pen

Needs `~/work/GR00T-WholeBodyControl` (or `GR00T_WBC_ROOT`), ROS 2 Humble, and a second Python
environment for the WBC loop, layered on that repository's `.venv_sim`:

```bash
G=~/work/GR00T-WholeBodyControl; V=skills/g1d_draw/local/wbc_venv
uv venv --python $G/.venv_sim/bin/python $V
echo "import site; site.addsitedir('$G/.venv_sim/lib/python3.10/site-packages')" > $V/lib/python3.10/site-packages/venv_sim.pth
uv pip install --python $V/bin/python gymnasium onnxruntime pygame termcolor "rerun-sdk==0.21.0" \
  opencv-python-headless imageio imageio-ffmpeg pyzmq "numpy==1.26.4"

env -u LD_LIBRARY_PATH PYTHONPATH="$PWD" \
  skills/g1d_draw/.venv/bin/python -m skills.g1d_draw.mujoco_sim.run_wbc_pen_demo
```

The demo uses a private ROS and DDS domain (91) with `ROS_LOCALHOST_ONLY=1`, so its goals cannot
reach a real robot on the network. It takes about 17 minutes and passes the coverage limit.

Sequence: the robot stands with its arms at its sides (the start posture of WBC) -> the arms go
to the rest posture -> the table is brought -> the pen finds the table height by touch (the
table in the demo is 10 mm lower than the layout; `--table-dz-mm`) -> hover and touch
calibration -> drawing -> the table is taken away -> the arms go back to the start posture.
The report has a `motion` part: it fails if an arm jumps at a change between these stages.

The standing robot drifts over the floor (20 mm and 5 degrees in a drawing). The demo corrects
this with `device.wbc.base_tracking`: the drawing arm follows a pose of the torso in the station
frame, sent as `geometry_msgs/PoseStamped` on `g1d_draw/torso_in_station`. The pose comes from
the head camera and AprilTags (`src/tag_pose.py`): two A4 sheets lie beside the paper, one
beyond its far edge (landscape) and one to the left (portrait). Print
`mujoco_sim/models/tag_sheet_far.pdf` and `tag_sheet_left.pdf` on A4 at 100%; the black squares
must be 40.6 mm. The sheets need not be placed exactly: the tracker measures them at the start.
`--pose-source truth` uses the simulator's own pose; `--no-base-tracking` shows the result
without the correction. The two print files are also in `wbc/tag_sheets/`.

### 5. Arm Check on the Real Standing G1 Edu (No Table, No Pen)

```bash
# 1. Start decoupled WBC (run_g1_control_loop.py). The robot stands, the leg policy is on.
# 2. On the same computer, with the ROS_DOMAIN_ID that WBC uses:
skills/g1d_draw/scripts/standing_arm_check.sh --interface <NIC to the robot>
```

The script shows the arm posture and waits for `go`. Then the arms move from the posture they
have to the g1d_draw rest posture, draw a 60 x 40 mm rectangle and a 30 mm dip in the air, and
go back. Peak joint speed is 0.27 rad/s. Ctrl-C stops the arms where they are; WBC keeps
holding them. It never sends `rt/lowcmd`. The same script runs against the simulation with
`run_wbc_pen_demo --air-check-only`.

**Decoupled WBC only.** SONIC (`gear_sonic_deploy`) listens on the same topic name for a
different message (wrist poses). Do not run this script while SONIC listens.
See `REVIEW_CONTEXT.md` section 0 for the numbers and the limits.

## Transferring to Your Real Unitree G1 Edu Hardware

> The steps below are for a robot on a fixed stand. A **standing** Edu must use
> `device.control_interface: "wbc"` (`src/g1_wbc.py`). Direct `rt/lowcmd` sets the leg slots to
> `mode=0` and the robot falls.


Because `g1d_draw` only actuates upper-body DDS slots (`12..13` waist yaw/pitch, `15..28` dual 7-DoF arms, and `31, 33` Dex1 grippers or external gripper topics) while leaving leg slots `0..11` untouched (`mode=0`):
1. Put your G1 Edu on its fixed stand / seated mount or upper-body arm-control mode (`rt/lowstate` & `rt/lowcmd`), with a reachable hardware E-stop.
2. In `device.json`, change `"interface": "lo"` to your wired NIC connected to G1 Edu (e.g. `"enp4s0"`), `"domain_id": 0`, and set `"gripper_interface"` (or fixed brush mount with `grip_tolerance` adjusted if using Inspire/3-finger hands or a 3D-printed brush holder).
3. Re-measure your physical table/paper/paint coordinates using `compile-probe` & `probe` before running `prepare` (never run simulation coordinates directly on physical hardware).
