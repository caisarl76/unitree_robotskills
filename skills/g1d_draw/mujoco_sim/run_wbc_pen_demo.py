"""Standing G1 Edu pen demo in simulation: g1d_draw -> decoupled WBC -> MuJoCo.

Two programs run:
  1. wbc/run_wbc_host.py (GR00T-WholeBodyControl environment): the WBC control loop, the
     floating-base robot, the pen and the paper.
  2. the normal g1d_draw CLI (this environment) with `control_interface: wbc`.

Calibration stands in for the operator of the real robot:
  pass A  hover over four paper points; an outside view of the pen (the simulator's tool
          position) gives the transform between the world and the robot model frame.
  pass B  touch the four points. A capture counts only if the pen spring is really pushed in.
          The dot positions on the paper and the spring depth are read back, as with a ruler.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from skills.g1d_draw.mujoco_sim.build_assets import (
    WBC_PEN_SPRING,
    REPO_ROOT,
    WBC_ROOT,
    pelvis_xy_to_uv,
    uv_to_pelvis_xyz,
)
from skills.g1d_draw.mujoco_sim.run_painting_demo import (
    TRANSFER_Z_M,
    _pose,
    _prepare_clean_workspace,
    _run_foreground_job_and_release,
    build_task_files,
    populate_measurements_from_probe,
    score_coverage,
)
from skills.g1d_draw.src.config import load_config
from skills.g1d_draw.src.kinematics import LIMIT_MARGIN_RAD, PinocchioKinematics
from skills.g1d_draw.src.postures import default_rest_q14, default_work_q14
from skills.g1d_draw.src.storage import atomic_json, attempt_directory

SKILL = REPO_ROOT / "skills/g1d_draw"
CLI = str(SKILL / "scripts/robot-paint-execute")
HOVER_M = 0.03
# The pen ends about 2 mm higher at the touch than the hover fit predicts (three runs with a
# 6 mm spring), so the touch aims this much deeper. The drawing itself uses
# the measured spring depth, not this number.
TOUCH_EXTRA_M = 0.0015
INK_SPRING_M = 0.0003  # same contact limit as the simulator's ink


def _ros_env(domain_id: int) -> dict:
    """Environment with ROS 2 sourced, on a private ROS/DDS domain that stays on this computer."""
    base = {k: v for k, v in os.environ.items() if k not in ("LD_LIBRARY_PATH", "PYTHONPATH")}
    dump = subprocess.run(
        ["bash", "-c", "source /opt/ros/humble/setup.bash && env -0"], env=base, capture_output=True, check=True
    ).stdout.decode()
    env = dict(item.split("=", 1) for item in dump.split("\0") if "=" in item)
    env.update(ROS_DOMAIN_ID=str(domain_id), ROS_LOCALHOST_ONLY="1", MUJOCO_GL="egl")
    env["PYTHONPATH"] = f"{REPO_ROOT}:{env.get('PYTHONPATH', '')}"
    return env


def _read_trace(path: Path) -> np.ndarray:
    lines = path.read_text().splitlines()[1:-1]  # drop the header and a possibly unfinished last line
    return np.array([[float(x) for x in line.split(",")] for line in lines])


def _at_captures(trace: np.ndarray, captures_dir: Path, indices: list[int]):
    """Model-frame tool positions from the captures and the simulator rows at the same times."""
    model, rows = [], []
    for index in indices:
        capture = json.loads((captures_dir / f"{index:05d}.json").read_text())
        model.append([capture["right_fk"][row][3] for row in range(3)])
        near = trace[np.abs(trace[:, 0] - capture["timestamp_unix"]) <= 0.1]
        if not len(near):
            raise RuntimeError(f"no simulator trace near capture {index}")
        rows.append(near.mean(axis=0))
    return np.array(model), np.array(rows)


def _fit_rigid(source: np.ndarray, target: np.ndarray):
    """Least-squares rotation R and shift t with target = R @ source + t (Kabsch)."""
    cs, ct = source.mean(0), target.mean(0)
    u, _, vt = np.linalg.svd((source - cs).T @ (target - ct))
    d = np.sign(np.linalg.det(vt.T @ u.T))
    rotation = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    return rotation, ct - rotation @ cs


def _current_q14(config_path: Path, env: dict) -> list[float]:
    """Arm joints as g1d_draw sees them now (with base tracking: on a base that does not move)."""
    code = ("import json, sys; from skills.g1d_draw.src.config import load_config; "
            "from skills.g1d_draw.src.g1 import make_backend; "
            "b = make_backend(load_config(sys.argv[1])); b.connect(); "
            "print(json.dumps(b.read()['q14'].tolist())); b.close()")
    done = subprocess.run([sys.executable, "-c", code, str(config_path)], cwd=str(REPO_ROOT), env=env,
                          capture_output=True, text=True)
    if done.returncode:
        raise RuntimeError(f"reading the arm posture failed (rc={done.returncode}):\n{done.stdout}\n{done.stderr}")
    # The DDS library also prints to stdout ("[Reader] take sample error"); take the JSON line.
    return next(json.loads(line) for line in done.stdout.splitlines() if line.startswith("[") and line.endswith("]"))


def _probe(job_id: str, points_xyz, lifted: bool, grip_q2, rest_q14, work_q14, start_q14=None) -> tuple[dict, list[int]]:
    actions, captures = [], []
    for x, y, z in points_xyz:
        actions.append(_pose(x, y, TRANSFER_Z_M))
        actions.append(_pose(x, y, z))
        captures.append(len(actions) - 1)
        actions.append(_pose(x, y, TRANSFER_Z_M))
    return {
        "format": "astra-paint-probe/v1",
        "job_id": job_id,
        "purpose": "measurement",
        "hand": "right",
        "grip_q2": grip_q2,
        "waist_q3": [0.0, 0.0, 0.0],
        "entry_q14": [*([start_q14] if start_q14 else []), rest_q14, work_q14],
        "action": actions,
        "capture_indices": captures,
        "lifted_capture_indices": captures if lifted else [],
        "park_q14": [None, rest_q14],
        "end_clear": True,
        "clearance_review": "Standing G1 pen probe in simulation: hover rest -> work -> transfer -> paper points -> rest.",
    }, captures


def standing_task(task_dir: Path, interface: str, domain_id: int, base_tracking: bool):
    """Task files and the two device configurations of the standing robot.

    device.json       for work at the table (base tracking as asked)
    device_free.json  for arm moves with no table in place: no base tracking
    Returns (meta, kinematics). meta has rest_q14 and work_q14.
    """
    meta = build_task_files(task_dir, interface=interface, domain_id=domain_id, fast_sim_motion=False, hand="dex3")
    device = json.loads((task_dir / "device.json").read_text())
    device["device"]["control_interface"] = "wbc"
    device["device"]["wbc"] = {"arm_trim_hands": ["right"]}  # the left arm only holds its posture
    # arrival_tolerance_rad also gates the start posture, which WBC holds with gravity sag.
    # grip_tolerance: the weak Dex3 finger PD stops about 14% short of close_q7 (4.7 of 5.45).
    # On the real robot, set close_q7 from the measured grasp on the pen instead.
    device["motion"].update(publish_hz=50.0, command_hz=50.0, arrival_tolerance_rad=0.1, grip_tolerance=1.0,
                            max_speed_rad_s=0.3,  # WBC wrist gains are soft; 0.5 rad/s broke the 0.16 rad tracking limit
                            smooth_transfers=True)
    atomic_json(task_dir / "device_free.json", device)
    if base_tracking:  # the arm follows the torso pose from the tag tracker (or the simulator)
        device["device"]["wbc"]["base_tracking"] = {}
    atomic_json(task_dir / "device.json", device)
    kinematics = PinocchioKinematics(load_config(task_dir / "device.json"))

    def inside(q14):
        # The default left-arm postures are 0.003 rad from a wrist limit. With the joint trim the
        # measured joint really gets there, noise crosses the limit, and the FK check of a
        # capture then refuses the posture. Keep the same margin as IK targets.
        return np.clip(q14, kinematics.lower + LIMIT_MARGIN_RAD, kinematics.upper - LIMIT_MARGIN_RAD).tolist()

    # Rest posture for the standing robot: pen held above the near edge of the paper. The G1-D
    # default rest posture puts the pen tip at table height.
    near_edge = uv_to_pelvis_xyz(0.09, 0.12)
    meta["work_q14"] = inside(default_work_q14())
    hover = kinematics.solve(_pose(near_edge[0] - 0.02, near_edge[1], 0.08), meta["work_q14"], "right")
    meta["rest_q14"] = [*inside(default_rest_q14())[:7], *hover[7:].tolist()]
    return meta, kinematics


def _standing(command: str, config_path: Path, env: dict, grip_q2, *arguments: str) -> dict:
    """Run one src/standing.py tool; its last JSON line is the result."""
    done = subprocess.run(
        [sys.executable, "-m", "skills.g1d_draw.src.standing", command, "--config", str(config_path),
         "--grip", *map(str, grip_q2), *arguments], cwd=str(REPO_ROOT), env=env, capture_output=True, text=True)
    lines = [line for line in done.stdout.splitlines() if line.startswith("{")]
    if done.returncode or not lines:
        raise RuntimeError(f"standing {command} failed (rc={done.returncode}):\n{done.stdout}\n{done.stderr}")
    return json.loads(lines[-1])


TRANSITION_PHASES = ("to rest", "find table", "to start", "air check")


def motion_report(trace_csv: Path, phases: list) -> dict:
    """Did an arm or a finger jump? Joint speed changes between 20 ms samples of the simulator.

    A gentle move changes the speed by less than 0.05 rad/s per sample (2.5 rad/s^2). A step in
    the goal of 0.02 rad shows as 0.1 rad/s or more. `ok` is about the changes between stages:
      - the posture moves (TRANSITION_PHASES) stay under the limit, and
      - nothing moves faster than that when a new program takes the arms over (the time from
        the start of each phase to its first motion).
    Moves inside a probe or a drawing job are reported, but they do not decide `ok`.
    """
    from skills.g1d_draw.src.g1_wbc import WBC_UPPER_BODY_JOINTS

    with open(trace_csv) as handle:
        names = handle.readline().strip().split(",")
    rows = _read_trace(trace_csv)
    joints = rows[:, [names.index(f"ub_{i}") for i in range(28)]]
    speed = np.diff(joints, axis=0) / np.diff(rows[:, 1])[:, None]  # simulation time: exact 20 ms steps
    change, stamp = np.abs(np.diff(speed, axis=0)), rows[1:-1, 0]
    limit, by_phase, takeover, worst = 0.05, {}, {}, []
    for index, (name, start) in enumerate(phases[:-1]):
        window = np.flatnonzero((stamp >= start) & (stamp < phases[index + 1][1]))
        if not len(window):
            continue
        by_phase[name] = round(float(change[window].max()), 3)
        moving = window[np.abs(speed[window]).max(axis=1) > 0.02]
        quiet = window[window < moving[0]] if len(moving) else window
        takeover[name] = round(float(change[quiet].max()), 3) if len(quiet) else 0.0
        row = window[change[window].max(axis=1).argmax()]
        worst.append({"phase": name, "joint": WBC_UPPER_BODY_JOINTS[int(change[row].argmax())],
                      "speed_change_rad_s": by_phase[name], "seconds_into_phase": round(float(stamp[row] - start), 1)})
    arm = np.array(["_hand_" not in name for name in WBC_UPPER_BODY_JOINTS])
    active = (stamp >= phases[0][1]) & (stamp < phases[-1][1]) if phases else np.zeros(len(stamp), dtype=bool)
    in_job = [value for name, value in by_phase.items() if name not in TRANSITION_PHASES]
    return {
        "ok": all(value <= limit for value in takeover.values())
        and all(value <= limit for name, value in by_phase.items() if name in TRANSITION_PHASES),
        "limit_rad_s_per_sample": limit,
        "takeover_max_speed_change_rad_s": takeover,
        "max_speed_change_by_phase_rad_s": by_phase,
        "in_job_max_speed_change_rad_s": max(in_job) if in_job else None,
        "max_arm_speed_rad_s": round(float(np.abs(speed[1:][active][:, arm]).max()), 3) if active.any() else None,
        "largest_per_phase": worst,
    }


def run(workspace: Path, domain_id: int = 91, base_tracking: bool = True, pose_source: str = "tags",
        table_dz_m: float = -0.010, air_check_only: bool = False) -> dict:
    workspace = workspace.expanduser().resolve()
    _prepare_clean_workspace(workspace)
    task_dir, ready_dir, sim_out = workspace / "task", workspace / "ready/wbc-pen-1", workspace / "sim_outputs"
    env = _ros_env(domain_id)
    env["PATH"] = f"{SKILL / 'scripts'}:{env.get('PATH', '')}"

    print("[1/8] Task files for control_interface=wbc", flush=True)
    meta, kinematics = standing_task(task_dir, "lo", domain_id, base_tracking)
    config_path, free_config = task_dir / "device.json", task_dir / "device_free.json"
    device = json.loads(config_path.read_text())
    rest_q14, work_q14, grip = meta["rest_q14"], meta["work_q14"], meta["grip_q2"]

    print("[2/8] Starting the WBC control loop and simulator; the robot stands with its arms at its sides", flush=True)
    ready = workspace / "wbc_ready.json"
    host_log = open(workspace / "wbc_host.log", "w")
    host_env = dict(env, PYTHONPATH=f"{WBC_ROOT}:{env['PYTHONPATH']}")
    host = subprocess.Popen(
        [str(SKILL / "local/wbc_venv/bin/python"), str(SKILL / "wbc/run_wbc_host.py"), "--output-dir", str(sim_out),
         "--ready-file", str(ready), "--domain-id", str(domain_id), "--table-dz", str(table_dz_m),
         "--torso-in-pelvis", json.dumps(kinematics.frame_pose("torso_link").tolist()),
         "--pose-source", pose_source, "--camera-in-torso",
         json.dumps((np.linalg.inv(kinematics.frame_pose("torso_link")) @ kinematics.frame_pose("d435_link")).tolist())],
        cwd=str(WBC_ROOT), env=host_env, stdout=host_log, stderr=subprocess.STDOUT,
    )
    paint_res, calibration, phases, takeover, table, dots = {}, {}, [], {}, {}, []

    def phase(name):
        phases.append((name, time.time()))

    def table_signal(signum, placed):
        host.send_signal(signum)
        deadline = time.monotonic() + 10
        while ready.with_suffix(".table").exists() != placed:
            if time.monotonic() > deadline:
                raise TimeoutError("the simulator did not move the table")
            time.sleep(0.1)

    try:
        started = time.monotonic()
        while not ready.exists():
            if host.poll() is not None:
                raise RuntimeError(f"WBC host exited early (code {host.returncode}); see {workspace / 'wbc_host.log'}")
            if time.monotonic() - started > 180:
                raise TimeoutError("WBC host did not become ready")
            time.sleep(0.2)
        if air_check_only:
            print("[3/8] In-air arm check with the script for the real robot", flush=True)
            phase("air check")
            done = subprocess.run(["bash", str(SKILL / "scripts/standing_arm_check.sh"), "--interface", "lo", "--domain-id",
                                   str(domain_id), "--workspace", str(workspace / "air"), "--grip", *map(str, grip), "--yes"],
                                  env=env, capture_output=True, text=True)
            lines = [line for line in done.stdout.splitlines() if line.startswith("{")]
            if done.returncode or not lines:
                raise RuntimeError(f"standing_arm_check.sh failed (rc={done.returncode}):\n{done.stdout}\n{done.stderr}")
            takeover["air check"] = json.loads(lines[-1])
            phase("after g1d_draw")
        else:
            storage = Path(device["storage"]["directory"])
            anchors = meta["anchor_uvs"] + meta["check_uvs"]

            def probe(job_id, points, lifted, start_q14=None):
                template, captures = _probe(job_id, points, lifted, grip, rest_q14, work_q14, start_q14)
                atomic_json(task_dir / f"{job_id}.template.json", template)
                compiled = task_dir / f"{job_id}.json"
                subprocess.run([CLI, "compile-probe", "--config", str(config_path), "--probe",
                                str(task_dir / f"{job_id}.template.json"), "--output", str(compiled)],
                               cwd=str(REPO_ROOT), env=env, check=True, stdout=subprocess.DEVNULL)
                phase(job_id)
                _run_foreground_job_and_release([CLI, "probe", "--config", str(config_path), "--probe", str(compiled)],
                                                config_path, env)
                directory = attempt_directory(storage, job_id) / "captures"
                return captures, directory, _at_captures(_read_trace(sim_out / "trace.csv"), directory, captures)

            print("[3/8] Arms: start posture -> rest posture; then the operator brings the table", flush=True)
            phase("to rest")
            takeover["to rest"] = _standing("move", free_config, env, grip, "--to", json.dumps([rest_q14]))
            start_posture = takeover["to rest"]["start_q14"]
            table_signal(signal.SIGUSR1, True)

            print("[4/8] Find the table height by touch", flush=True)
            nominal = [uv_to_pelvis_xyz(u, v) for u, v in anchors]
            x0, y0, z0 = nominal[0]
            above = kinematics.solve(_pose(x0, y0, z0 + 0.045), work_q14, "right").tolist()
            phase("find table")
            takeover["find table"] = found = _standing(
                "find-table", config_path, env, grip, "--above", json.dumps(above),
                "--tool-give-m", str(WBC_PEN_SPRING["travel"] - WBC_PEN_SPRING["preload"]))
            surface = found["surface_z_m"]
            # Truth for the check. With the tag sheets the plan frame lies on the real table, so
            # the paper is at its nominal height there. Otherwise it is off by the table error.
            expected = z0 + (0.0 if base_tracking and pose_source == "tags" else table_dz_m)
            table = {"real_table_minus_layout_mm": table_dz_m * 1000, "surface_found_z_mm": round(surface * 1000, 2),
                     "surface_error_mm": round((surface - expected) * 1000, 2)}

            print("[5/8] Calibration pass A (hover over the paper) and pass B (touch the paper)", flush=True)
            # With base tracking the arm that g1d_draw sees is shifted from the joint posture, so
            # the first route starts where the arm is.
            start_q14 = _current_q14(config_path, env) if base_tracking else None
            _, _, (model_a, rows_a) = probe("wbc-hover-1", [(x, y, surface + HOVER_M) for x, y, _ in nominal], True, start_q14)
            rotation, shift = _fit_rigid(rows_a[:, 5:8], model_a)  # table frame tool position -> model frame
            residual = np.linalg.norm(rows_a[:, 5:8] @ rotation.T + shift - model_a, axis=1)
            calibration["hover_fit_residual_mm"] = (residual * 1000).round(2).tolist()

            world = [np.array(p) for p in nominal]  # table layout frame; only x and y are known here
            touch = [rotation @ p + shift for p in world]
            lift = surface - TOUCH_EXTRA_M - touch[0][2]  # the height found by touch at the first point
            captures, capture_dir, (_, rows_b) = probe("wbc-touch-1", [p + [0, 0, lift] for p in touch], False)
            spring_mm = rows_b[:, 8] * 1000
            calibration["touch_spring_mm"] = spring_mm.round(2).tolist()
            calibration["touch_xy_error_mm"] = (np.linalg.norm(rows_b[:, 2:4] - np.array(world)[:, :2], axis=1) * 1000).round(2).tolist()
            if np.any(spring_mm <= INK_SPRING_M * 1000) or np.any(spring_mm > WBC_PEN_SPRING["travel"] * 1000 - 0.5):
                raise RuntimeError(f"pen did not make clean contact at every probe point: spring {spring_mm.round(2)} mm")
            # Like an operator with a ruler: read where each dot really is on the paper, and how far
            # the spring was pushed in. The drawing then presses the spring to mid travel.
            dots = [pelvis_xy_to_uv(*row[2:4]) for row in rows_b]
            count = len(meta["anchor_uvs"])
            meta["anchor_uvs"], meta["check_uvs"] = dots[:count], dots[count:]
            meta["tcp_above_contact_m"] = (WBC_PEN_SPRING["preload"] - rows_b[:, 8]).tolist()
            meta["capture_indices"] = captures
            if not base_tracking:
                # Without base tracking the standing robot does not repeat to the 4 mm that the paper
                # check asks for (5.4 mm seen). Go on with a wide limit so the error can be measured.
                meta["paper_tolerance_m"] = 0.012
            populate_measurements_from_probe(task_dir, meta, capture_dir)

            print("[6/8] prepare", flush=True)
            subprocess.run([CLI, "prepare", "--config", str(config_path), "--strokes", str(task_dir / "strokes.json"),
                            "--measurements", str(task_dir / "measurements.json"), "--job-id", "wbc-pen-1",
                            "--output", str(ready_dir)], cwd=str(REPO_ROOT), env=env, check=True, stdout=subprocess.DEVNULL)

            print("[7/8] Drawing (on the same sheet: the calibration dots stay)", flush=True)
            phase("drawing")
            paint_res = _run_foreground_job_and_release(["bash", str(ready_dir / "run.sh")], ready_dir / "device.json", env)

            print("[8/8] The operator takes the table away; arms: rest posture -> start posture", flush=True)
            table_signal(signal.SIGUSR2, False)
            phase("to start")
            takeover["to start"] = _standing("move", free_config, env, grip, "--to", json.dumps([start_posture]))
            phase("after g1d_draw")
    finally:
        host.send_signal(signal.SIGINT)
        try:
            host.wait(timeout=30)
        except subprocess.TimeoutExpired:
            host.kill()
        host_log.close()
        atomic_json(workspace / "calibration_check.json", calibration)
        atomic_json(workspace / "phases.json", phases)

    summary = json.loads((sim_out / "sim_summary.json").read_text())
    motion = motion_report(sim_out / "trace.csv", phases)
    motion["takeover_step_rad"] = {name: result.get("takeover_step_rad") for name, result in takeover.items()}
    report = {"ok": motion["ok"] and not summary["fell"], "motion": motion, "sim_summary": summary}
    if not air_check_only:
        coverage = score_coverage(json.loads((task_dir / "strokes.json").read_text()),
                                  json.loads((sim_out / "deposits.json").read_text()), marks_uv=dots)
        report.update({
            "ok": report["ok"] and paint_res.get("state") == "job_completed" and coverage["ok"],
            "painting_state": paint_res.get("state"),
            "completed_batches": paint_res.get("completed_batches"),
            "completed_strokes": paint_res.get("completed_strokes"),
            "coverage": coverage,
            "calibration": calibration,
            "table": table,
            "base_tracking": base_tracking,
            "pose_source": pose_source if base_tracking else None,
            "painted_canvas_png": str(sim_out / "painted_canvas.png"),
        })
    atomic_json(workspace / "reproduction_report.json", report)
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=SKILL / "local/mujoco_wbc_pen")
    parser.add_argument("--domain-id", type=int, default=91, help="private DDS and ROS domain for the run")
    parser.add_argument("--no-base-tracking", action="store_true", help="do not correct the arm for base drift")
    parser.add_argument("--pose-source", choices=("tags", "truth"), default="tags",
                        help="torso pose for base tracking: head camera and tag board, or the simulator's true pose")
    parser.add_argument("--table-dz-mm", type=float, default=-10.0,
                        help="the table in the simulation is this much higher than the layout says; g1d_draw must find it")
    parser.add_argument("--air-check-only", action="store_true",
                        help="only run scripts/standing_arm_check.sh (the real-robot arm check) against the simulation")
    args = parser.parse_args(argv)
    report = run(args.workspace, args.domain_id, not args.no_base_tracking, args.pose_source,
                 args.table_dz_mm / 1000.0, args.air_check_only)
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
