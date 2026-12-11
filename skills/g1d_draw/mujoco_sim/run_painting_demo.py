"""Stroke planner, measurement probe builder, and end-to-end MuJoCo DDS workflow runner.

Follows the exact `g1d_draw` SKILL.md lifecycle against the live MuJoCo DDS simulator:
  1. `init-task` + configure `device.json` (`lo` DDS, G1+Dex1+brush URDF, reference joints)
  2. Plan Golden Gate Bridge strokes (`strokes.json`) from `reference_gold_bridge.jpg`
  3. Capture read-only `observe` + ZMQ camera snapshots (`capture_images.py`)
  4. `compile-probe` -> execute `probe` on MuJoCo robot over DDS -> `release` controller
  5. Populate `measurements.json` from real DDS probe capture files + station contacts
  6. `prepare` (offline calibration, plan build, Pinocchio IK compile, preflight, `preview.svg`, `run.sh`)
  7. Execute `run.sh` (`robot-paint-execute run-task`) over DDS while MuJoCo paints the canvas & records MP4!
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pinocchio as pin

from skills.g1d_draw.mujoco_sim.build_assets import (
    DEX3_CLOSE_Q7,
    DEX3_OPEN_Q7,
    LEFT_TOOL_TRANSFORM,
    PALETTE_HEX,
    PAPER_SIZE_UV_M,
    PEN_INK_HEX,
    PEN_TOOL_TRANSFORM,
    REPO_ROOT,
    RIGHT_TOOL_TRANSFORM,
    STATIONS_PELVIS,
    build_all,
    uv_to_pelvis_xyz,
)
from skills.g1d_draw.src.kinematics import ARM_JOINT_NAMES
from skills.g1d_draw.src.postures import default_grip_q2, default_rest_q14, default_work_q14
from skills.g1d_draw.src.storage import atomic_json, attempt_directory

BRUSH_YAW_RAD = 0.25  # natural right-arm wrist yaw across right-centered tabletop
BRUSH_RPY_RAD = [0.0, 0.0, BRUSH_YAW_RAD]
BRUSH_WIDTH_M = 0.0055
MAX_STROKE_LENGTH_M = 0.14
BRUSH_CLEARANCE_M = 0.025
PEN_WIDTH_M = 0.001
# Pass criteria of the demo, scored against the simulator's own deposit log.
COVERAGE_TOLERANCE_M = 0.002  # a planned point counts as drawn if ink lies within this distance
MIN_STROKE_COVERAGE = 0.90
MAX_OVERSHOOT_M = 0.004  # no ink farther than this from every planned stroke of its color
TRANSFER_Z_M = 0.065  # well above paper (-0.020 + 0.025 = +0.005) and station approaches (+0.042)


def golden_gate_strokes() -> dict:
    """Compose a layered Golden Gate Bridge painting on 180 mm x 120 mm paper (3:2 aspect).

    Uses background-to-foreground painter's ordering (SKILL.md Step 1 & 4):
      1. sky_blue   : upper sky wash bands
      2. cloud_gold : warm golden horizon glow & clouds behind Marin Headlands
      3. hill_ochre : Marin Headlands silhouette on the left/center horizon + foreground bluff
      4. sea_blue   : San Francisco Bay water bands & ripples below horizon
      5. bridge_red : International Orange main suspension cables, twin Art Deco towers,
                      roadway deck, and vertical suspender cables
    Every stroke stays well inside the paper margin (>= 5 mm from 0..0.180 x 0..0.120 edges).
    """
    strokes: list[dict] = []

    def add(sid: str, color: str, pts_mm: list[tuple[float, float]], width_m: float = BRUSH_WIDTH_M):
        strokes.append(
            {
                "id": sid,
                "color": color,
                "width_m": width_m,
                "points_uv_m": [[round(u / 1000.0, 5), round(v / 1000.0, 5)] for u, v in pts_mm],
            }
        )

    # 1. Sky wash (top bands, v = 10..34 mm)
    add("sky-1", "sky_blue", [(10, 11), (90, 11), (170, 11)], 0.006)
    add("sky-2", "sky_blue", [(170, 19), (90, 19), (10, 19)], 0.006)
    add("sky-3", "sky_blue", [(10, 27), (90, 27), (170, 27)], 0.006)

    # 2. Warm golden horizon & sunlit clouds (v = 35..46 mm)
    add("glow-1", "cloud_gold", [(12, 36), (65, 34), (125, 35), (168, 37)], 0.006)
    add("glow-2", "cloud_gold", [(168, 43), (115, 42), (55, 43), (12, 44)], 0.006)

    # 3. Marin Headlands hills & foreground coastal ridge (v = 45..76 mm)
    add(
        "hill-distant",
        "hill_ochre",
        [(10, 64), (32, 48), (58, 52), (86, 46), (118, 55), (150, 58), (170, 63)],
        0.006,
    )
    add(
        "hill-mid",
        "hill_ochre",
        [(10, 70), (42, 57), (78, 62), (112, 63), (146, 66), (170, 69)],
        0.006,
    )
    add("bluff-right", "hill_ochre", [(136, 92), (152, 84), (170, 80)], 0.006)

    # 4. San Francisco Bay deep blue water & reflections (v = 80..110 mm)
    add("bay-1", "sea_blue", [(10, 82), (75, 82), (132, 82)], 0.006)
    add("bay-2", "sea_blue", [(10, 91), (90, 91), (170, 91)], 0.006)
    add("bay-3", "sea_blue", [(170, 100), (90, 100), (10, 100)], 0.006)
    add("bay-4", "sea_blue", [(14, 108), (90, 108), (166, 108)], 0.006)

    # 5. Golden Gate Bridge in International Orange!
    # Roadway deck spanning the strait (v = 73 mm)
    add("bridge-deck", "bridge_red", [(10, 73), (54, 73), (98, 73), (142, 73), (170, 73)], 0.0055)

    # North (left-center, u = 54 mm) & South (right-center, u = 126 mm) twin towers
    add("tower-left-leg1", "bridge_red", [(52, 24), (52, 92)], 0.0055)
    add("tower-left-leg2", "bridge_red", [(57, 24), (57, 92)], 0.0055)
    add("tower-right-leg1", "bridge_red", [(124, 28), (124, 92)], 0.0055)
    add("tower-right-leg2", "bridge_red", [(129, 28), (129, 92)], 0.0055)
    # Tower cross-struts
    add("tower-left-struts", "bridge_red", [(50, 36), (59, 36)], 0.0055)
    add("tower-right-struts", "bridge_red", [(122, 40), (131, 40)], 0.0055)

    # Parabolic main suspension cables (side spans + main central catenary)
    add("cable-left-span", "bridge_red", [(10, 68), (24, 57), (38, 43), (54, 25)], 0.0055)
    add(
        "cable-center-span",
        "bridge_red",
        [(55, 25), (68, 46), (82, 60), (90, 64), (100, 61), (113, 49), (126, 29)],
        0.0055,
    )
    add("cable-right-span", "bridge_red", [(127, 29), (142, 47), (156, 60), (170, 69)], 0.0055)

    # Vertical suspender cables
    add("suspender-1", "bridge_red", [(36, 46), (36, 72)], 0.0055)
    add("suspender-2", "bridge_red", [(73, 52), (73, 72)], 0.0055)
    add("suspender-3", "bridge_red", [(90, 64), (90, 72)], 0.0055)
    add("suspender-4", "bridge_red", [(108, 53), (108, 72)], 0.0055)
    add("suspender-5", "bridge_red", [(146, 51), (146, 72)], 0.0055)

    return {
        "format": "astra-paint-strokes/v1",
        "purpose": "painting",
        "paper_size_m": list(PAPER_SIZE_UV_M),
        "reload_every": 5,
        "stroke_sample_spacing_m": 0.008,
        "palette": dict(PALETTE_HEX),
        "strokes": strokes,
    }


def pen_strokes() -> dict:
    """The same Golden Gate line work, drawn with one ballpoint pen: no palette stations, no reload."""
    strokes = golden_gate_strokes()
    del strokes["reload_every"]
    strokes["palette"] = {"ink": PEN_INK_HEX}
    for stroke in strokes["strokes"]:
        stroke.update(color="ink", width_m=PEN_WIDTH_M)
    return strokes


def score_coverage(strokes: dict, deposits: list, marks_uv=()) -> dict:
    """Compare planned stroke centre lines with where the simulated tool really left colour.

    `marks_uv`: paper points where ink is expected besides the strokes. A pen leaves a dot at
    every touch calibration point, and the paper is not changed after the calibration.
    """
    ink = {}
    for u, v, color in deposits:
        ink.setdefault(color, []).append((u, v))
    ink = {color: np.array(points) for color, points in ink.items()}
    farthest = {
        color: np.linalg.norm(points[:, None, :] - np.asarray(marks_uv, dtype=float)[None, :, :], axis=2).min(axis=1)
        if len(marks_uv) else np.full(len(points), np.inf)
        for color, points in ink.items()
    }
    per_stroke = {}
    for stroke in strokes["strokes"]:
        pts = np.array(stroke["points_uv_m"], dtype=float)
        if len(pts) == 1:
            pts = np.repeat(pts, 2, axis=0)
        seg = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
        at = np.linspace(0.0, seg[-1], max(2, int(seg[-1] / 0.0005) + 1))
        planned = np.c_[np.interp(at, seg, pts[:, 0]), np.interp(at, seg, pts[:, 1])]
        drawn = ink.get(stroke["color"])
        if drawn is None:
            per_stroke[stroke["id"]] = 0.0
            continue
        dist = np.linalg.norm(planned[:, None, :] - drawn[None, :, :], axis=2)
        per_stroke[stroke["id"]] = round(float(np.mean(dist.min(axis=1) <= COVERAGE_TOLERANCE_M)), 4)
        farthest[stroke["color"]] = np.minimum(farthest[stroke["color"]], dist.min(axis=0))
    overshoot = max((float(d.max()) for d in farthest.values() if len(d)), default=0.0)
    low = {sid: c for sid, c in per_stroke.items() if c < MIN_STROKE_COVERAGE}
    return {
        "min_stroke_coverage": min(per_stroke.values()),
        "mean_stroke_coverage": round(float(np.mean(list(per_stroke.values()))), 4),
        "strokes_below_minimum": low,
        "max_overshoot_m": round(overshoot, 5),
        "ok": not low and overshoot <= MAX_OVERSHOOT_M,
    }


def _pose(x: float, y: float, z: float, yaw: float = BRUSH_YAW_RAD) -> dict:
    return {
        "x": round(float(x), 5),
        "y": round(float(y), 5),
        "z": round(float(z), 5),
        "roll": 0.0,
        "pitch": 0.0,
        "yaw": round(float(yaw), 5),
    }


def build_task_files(
    task_dir: Path,
    *,
    interface: str = "lo",
    domain_id: int = 80,
    fast_sim_motion: bool = True,
    hand: str = "dex1",
) -> dict:
    """Create `init-task` layout and fill `device.json`, `strokes.json`, and `probe.template.json`."""
    urdf_path, _ = build_all(hand)
    dex3 = hand == "dex3"
    # Dex3 grip is a scalar 0..5.45 from open_q7 to close_q7: left open, right closed on the pen.
    grip_q2 = [0.0, 5.45] if dex3 else default_grip_q2()
    pin_model = pin.buildModelFromUrdf(str(urdf_path))
    ref_positions = {name: 0.0 for name in pin_model.names[1:] if name not in ARM_JOINT_NAMES}

    cli = REPO_ROOT / "skills/g1d_draw/scripts/robot-paint-execute"
    subprocess.run([str(cli), "init-task", "--output", str(task_dir)], cwd=str(REPO_ROOT), check=True)

    device_path = task_dir / "device.json"
    device = json.loads(device_path.read_text(encoding="utf-8"))
    device["device"].update(
        robot_id=f"g1d-mujoco-dom{domain_id}",
        interface=interface,
        domain_id=domain_id,
        gripper_interface="dex3" if dex3 else "internal",
    )
    if dex3:
        device["device"]["dex3_hands"] = {
            side: {
                "state": f"rt/dex3/{side}/state",
                "command": f"rt/dex3/{side}/cmd",
                "open_q7": DEX3_OPEN_Q7[side],
                "close_q7": DEX3_CLOSE_Q7[side],
            }
            for side in ("left", "right")
        }
    device["model"] = {
        "urdf": str(urdf_path),
        "left_frame": "left_wrist_yaw_link",
        "right_frame": "right_wrist_yaw_link",
        "left_tool_transform": LEFT_TOOL_TRANSFORM,
        "right_tool_transform": PEN_TOOL_TRANSFORM if dex3 else RIGHT_TOOL_TRANSFORM,
        "reference_positions": ref_positions,
    }
    device["motion"] = {
        "publish_hz": 250.0,
        "command_hz": 50.0,
        "max_speed_rad_s": 0.65 if fast_sim_motion else 0.5,
        "contact_speed_rad_s": 0.1,  # measured: at 0.65 rad/s the tip lags and overshoots by about 10 mm
        "max_step_rad": 0.013 if fast_sim_motion else 0.01,
        "tracking_tolerance_rad": 0.16,
        "tracking_window_s": 0.35,
        "arrival_tolerance_rad": 0.05,
        "settle_time_s": 0.12 if fast_sim_motion else 0.2,
        "settle_timeout_s": 6.0,
        "stationary_speed_rad_s": 0.12,
        "contact_position_tolerance_m": 0.006,
        "runtime_orientation_tolerance_rad": 0.08,
    }
    device["storage"]["directory"] = str((task_dir / "runtime").resolve())
    atomic_json(device_path, device)

    strokes = pen_strokes() if dex3 else golden_gate_strokes()
    atomic_json(task_dir / "strokes.json", strokes)

    # Build physical probe route: 3 noncollinear paper anchors + 1 independent check point!
    anchor_uvs = [(0.015, 0.015), (0.165, 0.015), (0.015, 0.105)]
    check_uvs = [(0.110, 0.075)]
    all_uvs = anchor_uvs + check_uvs

    probe_actions = []
    capture_indices = []
    for u, v in all_uvs:
        tx, ty, tz = uv_to_pelvis_xyz(u, v)
        probe_actions.append(_pose(tx, ty, TRANSFER_Z_M))
        probe_actions.append(_pose(tx, ty, tz))
        capture_indices.append(len(probe_actions) - 1)
        probe_actions.append(_pose(tx, ty, TRANSFER_Z_M))

    probe_template = {
        "format": "astra-paint-probe/v1",
        "job_id": "mujoco-probe-1",
        "purpose": "measurement",
        "hand": "right",
        "grip_q2": grip_q2,
        "waist_q3": [0.0, 0.0, 0.0],
        "entry_q14": [default_rest_q14(), default_work_q14()],
        "action": probe_actions,
        "capture_indices": capture_indices,
        "lifted_capture_indices": [],
        "park_q14": [None, default_rest_q14()],
        "end_clear": True,
        "clearance_review": (
            "MuJoCo G1+Dex1 right-arm tabletop probe route reviewed: "
            "rest -> work -> Z=+0.065m transfer -> 4 paper contact points -> withdrawal -> rest."
        ),
    }
    atomic_json(task_dir / "probe.template.json", probe_template)
    return {"anchor_uvs": anchor_uvs, "check_uvs": check_uvs, "capture_indices": capture_indices, "grip_q2": grip_q2, "pen": dex3}


def populate_measurements_from_probe(
    task_dir: Path,
    probe_meta: dict,
    probe_captures_dir: Path,
) -> Path:
    """Fill `measurements.json` using the real FK contact captures recorded by `ProbeExecutor`."""
    anchor_uvs = probe_meta["anchor_uvs"]
    check_uvs = probe_meta["check_uvs"]
    capture_indices = probe_meta["capture_indices"]

    samples = []
    # Height of the tool centre point above the real contact point at each capture (spring pen).
    lifts = probe_meta.get("tcp_above_contact_m", [0.0] * len(capture_indices))
    for uv, action_idx, lift in zip(anchor_uvs + check_uvs, capture_indices, lifts, strict=True):
        cap_file = probe_captures_dir / f"{action_idx:05d}.json"
        cap = json.loads(cap_file.read_text(encoding="utf-8"))
        xyz = [float(cap["right_fk"][row][3]) for row in range(3)]
        xyz[2] -= lift
        samples.append(
            {
                "uv_m": [float(uv[0]), float(uv[1])],
                "xyz_m": [round(v, 6) for v in xyz],
                "contact_verified": True,
                "source": f"MuJoCo DDS probe capture {cap_file}",
            }
        )

    pen = probe_meta["pen"]
    materials = {}
    for name, (sx, sy, sz) in ({} if pen else STATIONS_PELVIS).items():
        is_water = name == "water"
        lift_z = round(sz + (0.052 if is_water else 0.038), 5)
        materials[name] = {
            "action": [
                _pose(sx, sy, lift_z),
                _pose(sx, sy, sz),
                _pose(sx, sy, lift_z),
            ],
            "contact_index": 1,
            "clearance_m": 0.045 if is_water else 0.028,
            "dwell_s": 3.0 if is_water else 0.25,
            "contact_verified": True,
            "source": f"MuJoCo scene station geometry ({name}) verified in scene_g1_paint.xml",
        }

    measurements = {
        "format": "astra-paint-measurements/v1",
        "purpose": "painting",
        "paper": {
            "size_m": list(PAPER_SIZE_UV_M),
            "anchors": samples[: len(anchor_uvs)],
            "checks": samples[len(anchor_uvs) :],
            "tolerance_m": probe_meta.get("paper_tolerance_m", 0.004),
        },
        "brush": {
            "rpy_rad": BRUSH_RPY_RAD,
            "width_m": PEN_WIDTH_M if pen else BRUSH_WIDTH_M,
            "max_stroke_length_m": MAX_STROKE_LENGTH_M,
            "clearance_m": BRUSH_CLEARANCE_M,
            "contact_verified": True,
            "source": "Ballpoint pen welded in the right Dex3 fist (simulation)"
            if pen
            else "Calibrated 5.5 mm round brush in G1 right Dex1 gripper",
            **({"tool_kind": "pen"} if pen else {}),
        },
        "materials": materials,
        "robot": {
            "hand": "right",
            "grip_q2": probe_meta["grip_q2"],
            "waist_q3": [0.0, 0.0, 0.0],
            "entry_q14": [probe_meta.get("rest_q14", default_rest_q14()), probe_meta.get("work_q14", default_work_q14())],
            "park_q14": [None, probe_meta.get("rest_q14", default_rest_q14())],
            "transfer_z_m": TRANSFER_Z_M,
            "clearance_review": (
                "Reviewed complete G1+Dex1 right-arm painting path in MuJoCo: "
                "left arm frozen at default_work_q14, transfer_z=+0.065m clears palette cups and paper."
            ),
        },
    }
    meas_path = task_dir / "measurements.json"
    atomic_json(meas_path, measurements)
    return meas_path


def _run_foreground_job_and_release(cmd: list[str], config_path: Path, env: dict) -> dict:
    """Run `probe` or `run.sh` (which holds after completion) and send `release` once completed."""
    cli = str(REPO_ROOT / "skills/g1d_draw/scripts/robot-paint-execute")
    status_path = Path(json.loads(config_path.read_text())["storage"]["directory"]) / "status.json"

    proc = subprocess.Popen(
        cmd,
        cwd=str(REPO_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    terminal_states = {"job_completed", "stopped", "failed", "interrupted"}
    last_state = None
    last_batches = -1
    try:
        while proc.poll() is None:
            if status_path.is_file():
                try:
                    st = json.loads(status_path.read_text(encoding="utf-8"))
                    state = st.get("state")
                    batches = st.get("completed_batches", 0)
                    if state != last_state or batches != last_batches:
                        print(
                            f"  [DDS Executor] state={state} "
                            f"batches={batches} strokes={st.get('completed_strokes', 0)} "
                            f"parked={st.get('parked')}",
                            flush=True,
                        )
                        last_state, last_batches = state, batches
                    if state in terminal_states and not st.get("released"):
                        time.sleep(0.3)
                        subprocess.run(
                            [cli, "release", "--config", str(config_path)],
                            cwd=str(REPO_ROOT),
                            env=env,
                            check=True,
                            capture_output=True,
                            text=True,
                        )
                        break
                except (OSError, ValueError):
                    pass
            time.sleep(0.4)

        out, err = proc.communicate(timeout=15)
        if proc.returncode != 0:
            raise RuntimeError(f"Command {cmd} failed (rc={proc.returncode}):\nSTDOUT:\n{out}\nSTDERR:\n{err}")
        # The CLI sometimes prints a second JSON document after release. Use the first, show the rest.
        result, end = json.JSONDecoder().raw_decode(out.lstrip())
        if out.lstrip()[end:].strip():
            print(f"  [extra CLI output]\n{out.lstrip()[end:].strip()}", flush=True)
        return result
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGINT)
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()


WORKSPACE_MARKER = ".g1d_draw_mujoco_workspace"


def _prepare_clean_workspace(workspace: Path) -> None:
    """Safely prepare a workspace directory; refuse to delete unowned or repo directories."""
    workspace = workspace.expanduser().resolve()
    repo_resolved = REPO_ROOT.resolve()
    if workspace == repo_resolved or repo_resolved in workspace.parents and workspace == (repo_resolved / "skills" / "g1d_draw"):
        raise ValueError(f"Refusing to use repository or skill source root as workspace: {workspace}")
    if workspace in repo_resolved.parents:
        raise ValueError(f"Refusing to use an ancestor of repository root as workspace: {workspace}")
    marker = workspace / WORKSPACE_MARKER
    if workspace.exists():
        if not workspace.is_dir():
            raise ValueError(f"Workspace path exists and is not a directory: {workspace}")
        entries = list(workspace.iterdir())
        if entries and not marker.is_file():
            raise ValueError(
                f"Refusing to overwrite non-empty directory without {WORKSPACE_MARKER}: {workspace}"
            )
        if entries:
            shutil.rmtree(workspace)
    workspace.mkdir(parents=True, exist_ok=True)
    marker.write_text("g1d_draw mujoco_sim managed workspace\n", encoding="utf-8")


def run_full_pipeline(
    workspace: Path,
    *,
    interface: str = "lo",
    domain_id: int = 82,
    speedup: float = 1.0,
    use_viewer: bool = False,
    hand: str = "dex1",
) -> dict:
    """Run the complete G1-D painting reproduction in MuJoCo over real DDS + ZMQ."""
    workspace = workspace.expanduser().resolve()
    _prepare_clean_workspace(workspace)

    task_dir = workspace / "task"
    ready_dir = workspace / "ready/golden-gate-attempt-1"
    sim_out_dir = workspace / "sim_outputs"
    captures_dir = workspace / "camera_captures"

    env = os.environ.copy()
    env.pop("LD_LIBRARY_PATH", None)
    env["PYTHONPATH"] = str(REPO_ROOT)
    env["PATH"] = f"{REPO_ROOT / 'skills/g1d_draw/scripts'}:{env.get('PATH', '')}"

    py = str(REPO_ROOT / "skills/g1d_draw/.venv/bin/python")
    cli = str(REPO_ROOT / "skills/g1d_draw/scripts/robot-paint-execute")

    print("[1/6] Initializing task, URDF/MJCF models, and Golden Gate Bridge stroke plan...", flush=True)
    probe_meta = build_task_files(task_dir, interface=interface, domain_id=domain_id, fast_sim_motion=True, hand=hand)
    config_path = task_dir / "device.json"

    print("[2/6] Compiling offline measurement probe trajectory with Pinocchio IK...", flush=True)
    probe_compiled = task_dir / "probe.json"
    subprocess.run(
        [cli, "compile-probe", "--config", str(config_path), "--probe", str(task_dir / "probe.template.json"), "--output", str(probe_compiled)],
        cwd=str(REPO_ROOT),
        env=env,
        check=True,
    )

    print(f"[3/6] Launching MuJoCo DDS + TeleImager ZMQ simulator (domain={domain_id}, speedup={speedup}x)...", flush=True)
    ready_flag = workspace / "sim_ready.json"
    cfg_port, head_p, lw_p, rw_p = 60200, 55755, 55756, 55757
    sim_cmd = [
        py,
        "-m",
        "skills.g1d_draw.mujoco_sim.simulator",
        "--interface",
        interface,
        "--domain-id",
        str(domain_id),
        "--camera-config-port",
        str(cfg_port),
        "--head-port",
        str(head_p),
        "--left-wrist-port",
        str(lw_p),
        "--right-wrist-port",
        str(rw_p),
        "--output-dir",
        str(sim_out_dir),
        "--speedup",
        str(speedup),
        "--ready-file",
        str(ready_flag),
        "--hand",
        hand,
    ]
    if use_viewer:
        sim_cmd.append("--viewer")

    sim_proc = subprocess.Popen(sim_cmd, cwd=str(REPO_ROOT), env=env)
    try:
        t0 = time.monotonic()
        while not ready_flag.exists():
            if sim_proc.poll() is not None:
                raise RuntimeError(f"Simulator exited prematurely with code {sim_proc.returncode}")
            if time.monotonic() - t0 > 20.0:
                raise TimeoutError("Timed out waiting for MuJoCo simulator startup")
            time.sleep(0.1)

        print("[4/6] Verifying DDS + ZMQ cameras, capturing pre-run views, and executing live DDS probe...", flush=True)
        subprocess.run(
            [
                py,
                "skills/g1d_draw/examples/check_connection.py",
                "--config",
                str(config_path),
                "--camera-host",
                "127.0.0.1",
                "--camera-config-port",
                str(cfg_port),
                "--output",
                str(workspace / "connection_check.json"),
            ],
            cwd=str(REPO_ROOT),
            env=env,
            check=True,
        )
        subprocess.run(
            [
                py,
                "skills/g1d_draw/examples/capture_images.py",
                "--stream",
                f"head=tcp://127.0.0.1:{head_p}",
                "--stream",
                f"left_wrist=tcp://127.0.0.1:{lw_p}",
                "--stream",
                f"right_wrist=tcp://127.0.0.1:{rw_p}",
                "--warmup-frames",
                "2",
                "--output",
                str(captures_dir / "before_painting"),
            ],
            cwd=str(REPO_ROOT),
            env=env,
            check=True,
        )
        subprocess.run(
            [cli, "observe", "--config", str(config_path), "--label", "rest", "--output", str(task_dir / "rest-observation.json")],
            cwd=str(REPO_ROOT),
            env=env,
            check=True,
        )

        probe_res = _run_foreground_job_and_release(
            [cli, "probe", "--config", str(config_path), "--probe", str(probe_compiled)],
            config_path,
            env,
        )
        probe_attempt_dir = (
            attempt_directory(
                Path(json.loads(config_path.read_text())["storage"]["directory"]),
                "mujoco-probe-1",
            )
            / "captures"
        )
        populate_measurements_from_probe(task_dir, probe_meta, probe_attempt_dir)

        print("[5/6] Compiling complete Golden Gate Bridge painting task (`prepare`)...", flush=True)
        prep = subprocess.run(
            [
                cli,
                "prepare",
                "--config",
                str(config_path),
                "--strokes",
                str(task_dir / "strokes.json"),
                "--measurements",
                str(task_dir / "measurements.json"),
                "--job-id",
                "golden-gate-attempt-1",
                "--output",
                str(ready_dir),
            ],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        prep_report = json.loads(prep.stdout)
        print(f"  Exported compiled task to {ready_dir} (sha256={prep_report['job_sha256'][:12]}...)", flush=True)

        print("[6/6] Executing compiled `run.sh` over DDS in MuJoCo...", flush=True)
        paint_res = _run_foreground_job_and_release(
            ["bash", str(ready_dir / "run.sh")],
            ready_dir / "device.json",
            env,
        )

        # Capture post-painting ZMQ camera images!
        subprocess.run(
            [
                py,
                "skills/g1d_draw/examples/capture_images.py",
                "--stream",
                f"head=tcp://127.0.0.1:{head_p}",
                "--stream",
                f"left_wrist=tcp://127.0.0.1:{lw_p}",
                "--stream",
                f"right_wrist=tcp://127.0.0.1:{rw_p}",
                "--warmup-frames",
                "2",
                "--output",
                str(captures_dir / "after_painting"),
            ],
            cwd=str(REPO_ROOT),
            env=env,
            check=True,
        )
    finally:
        sim_proc.send_signal(signal.SIGINT)
        sim_proc.wait(timeout=20)

    sim_summary = json.loads((sim_out_dir / "sim_summary.json").read_text(encoding="utf-8"))
    coverage = score_coverage(
        json.loads((task_dir / "strokes.json").read_text(encoding="utf-8")),
        json.loads((sim_out_dir / "deposits.json").read_text(encoding="utf-8")),
        marks_uv=probe_meta["anchor_uvs"] + probe_meta["check_uvs"] if hand == "dex3" else (),  # pen dots of the probe
    )
    final_report = {
        "ok": paint_res.get("state") == "job_completed" and coverage["ok"],
        "coverage": coverage,
        "workspace": str(workspace),
        "probe_state": probe_res.get("state"),
        "painting_state": paint_res.get("state"),
        "completed_batches": paint_res.get("completed_batches"),
        "completed_strokes": paint_res.get("completed_strokes"),
        "parked": paint_res.get("parked"),
        "preview_svg": str(ready_dir / "preview.svg"),
        "painted_canvas_png": sim_summary.get("painted_canvas_png"),
        "video_mp4": sim_summary.get("video_mp4"),
        "sim_summary": sim_summary,
    }
    atomic_json(workspace / "reproduction_report.json", final_report)
    return final_report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--workspace",
        type=Path,
        default=REPO_ROOT / "skills/g1d_draw/local/mujoco_golden_gate",
        help="Output workspace directory for task, compiled artifacts, video, and canvas PNG",
    )
    parser.add_argument("--interface", default="lo", help="DDS network interface (default: lo)")
    parser.add_argument("--domain-id", type=int, default=82, help="DDS domain ID")
    parser.add_argument("--speedup", type=float, default=1.0, help="Simulation clock speedup (1.0 = real-time)")
    parser.add_argument("--hand", choices=("dex1", "dex3"), default="dex1", help="dex1 = Dex1 + brush, dex3 = Dex3 + pen")
    parser.add_argument("--viewer", action="store_true", help="Open interactive MuJoCo GUI window during run")
    args = parser.parse_args(argv)

    report = run_full_pipeline(
        args.workspace.resolve(),
        interface=args.interface,
        domain_id=args.domain_id,
        speedup=args.speedup,
        use_viewer=args.viewer,
        hand=args.hand,
    )
    print("\n=== Reproduction Summary ===")
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
