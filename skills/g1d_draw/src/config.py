"""Deployment configuration, separate from task geometry and robot SDK imports."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import numpy as np

MOTION_DEFAULTS = {
    "publish_hz": 250.0,
    "command_hz": 50.0,
    "state_timeout_s": 0.5,
    "connect_timeout_s": 10.0,
    "max_speed_rad_s": 0.5,
    # Joint speed while the tool draws. PD tracking lag grows with speed (about kd/kp * speed),
    # so lower this for a clean line. Never faster than max_speed_rad_s.
    "contact_speed_rad_s": 0.5,
    # True: a move in the air starts and stops gently (minimum jerk) and not at full speed.
    # For a standing robot, where a sudden arm move disturbs the balance.
    "smooth_transfers": False,
    "max_step_rad": 0.02,
    "tracking_tolerance_rad": 0.08,
    "tracking_window_s": 0.2,
    "arrival_tolerance_rad": 0.04,
    "settle_timeout_s": 5.0,
    "settle_time_s": 0.2,
    "stationary_speed_rad_s": 0.1,
    "grip_tolerance": 0.18,
    "waist_tolerance_rad": 0.03,
    "fk_position_tolerance_m": 0.003,
    "fk_orientation_tolerance_rad": 0.08,
    "contact_position_tolerance_m": 0.005,
    "runtime_orientation_tolerance_rad": 0.08,
}


def vector(value, count, label):
    result = np.asarray(value, dtype=float)
    if result.shape != (count,) or not np.isfinite(result).all():
        raise ValueError(f"{label} needs {count} finite numbers")
    return result


def waist_vector(value, label="waist_q3"):
    """Validate canonical G1-D [yaw, fixed-zero roll, pitch] model coordinates."""
    result = vector(value, 3, label)
    if result[1] != 0.0:
        raise ValueError(
            f"{label} must be [yaw, 0, pitch]: G1-D has no waist roll; "
            "re-measure and rebuild legacy tasks instead of reusing old slot-ordered values"
        )
    return result


def load_config(path):
    path = Path(path).expanduser().resolve()
    return normalize_config(json.loads(path.read_text(encoding="utf-8")), path.parent)


def normalize_config(value, base=None):
    config = copy.deepcopy(value)
    base = Path.cwd() if base is None else Path(base)
    if not isinstance(config, dict):
        raise ValueError("device configuration must be a JSON object")
    for name in ("device", "gains", "storage", "motion", "model"):
        if name in config and not isinstance(config[name], dict):
            raise ValueError(f"configuration.{name} must be a JSON object")
    device = config.setdefault("device", {})
    if not isinstance(device.get("interface"), str) or not device["interface"].strip():
        raise ValueError("device.interface must name the actual wired DDS interface")
    device.setdefault("robot_id", "g1d")
    if (
        not isinstance(device["robot_id"], str)
        or not device["robot_id"]
        or any(
            c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_"
            for c in device["robot_id"]
        )
    ):
        raise ValueError("device.robot_id must use letters, digits, hyphens or underscores")
    device.setdefault("domain_id", 0)
    if type(device["domain_id"]) is not int or device["domain_id"] < 0:
        raise ValueError("device.domain_id must be a nonnegative integer")
    device.setdefault("lowstate_topic", "rt/lowstate")
    device.setdefault("lowcmd_topic", "rt/lowcmd")
    device.setdefault("gripper_interface", "internal")
    if device["gripper_interface"] not in {"internal", "external", "dex3"}:
        raise ValueError("gripper_interface must be internal, external or dex3")
    for key in ("lowstate_topic", "lowcmd_topic"):
        if not isinstance(device[key], str) or not device[key].strip():
            raise ValueError(f"device.{key} must be a topic name")
    if device["gripper_interface"] == "external":
        grippers = device.get("external_grippers", {})
        if not isinstance(grippers, dict):
            raise ValueError("device.external_grippers must be a JSON object")
        for side in ("left", "right"):
            topics = grippers.get(side, {})
            if not isinstance(topics, dict):
                raise ValueError(f"device.external_grippers.{side} must be a JSON object")
            if any(
                not isinstance(topics.get(key), str) or not topics[key].strip()
                for key in ("state", "command")
            ):
                raise ValueError(
                    "external grippers need explicit left/right state and command topics"
                )
    elif device["gripper_interface"] == "dex3":
        hands = device.setdefault(
            "dex3_hands",
            {
                "left": {
                    "state": "rt/dex3/left/state",
                    "command": "rt/dex3/left/cmd",
                    "open_q7": [0.0] * 7,
                    "close_q7": [0.0, 0.35, 0.65, -0.75, -0.65, -0.75, -0.65],
                },
                "right": {
                    "state": "rt/dex3/right/state",
                    "command": "rt/dex3/right/cmd",
                    "open_q7": [0.0] * 7,
                    "close_q7": [0.0, -0.35, -0.65, 0.75, 0.65, 0.75, 0.65],
                },
            },
        )
        if not isinstance(hands, dict):
            raise ValueError("device.dex3_hands must be a JSON object")
        for side in ("left", "right"):
            spec = hands.get(side, {})
            if not isinstance(spec, dict):
                raise ValueError(f"device.dex3_hands.{side} must be a JSON object")
            for key in ("state", "command"):
                if not isinstance(spec.get(key), str) or not spec[key].strip():
                    raise ValueError(f"device.dex3_hands.{side}.{key} must be a topic name")
            for key in ("open_q7", "close_q7"):
                spec[key] = vector(spec.get(key), 7, f"device.dex3_hands.{side}.{key}").tolist()
    device.setdefault("control_interface", "lowcmd")
    if device["control_interface"] not in {"lowcmd", "wbc"}:
        raise ValueError("control_interface must be lowcmd or wbc")
    if device["control_interface"] == "wbc":
        if device["gripper_interface"] != "dex3":
            raise ValueError("control_interface wbc needs gripper_interface dex3")
        wbc = device.setdefault("wbc", {})
        if not isinstance(wbc, dict):
            raise ValueError("device.wbc must be a JSON object")
        wbc.setdefault("goal_topic", "ControlPolicy/upper_body_pose")
        # How far ahead of now each goal is dated. WBC interpolates to it; larger is smoother and laggier.
        wbc.setdefault("goal_horizon_s", 0.04)
        # Position gains of the WBC arm motors (MOTOR_KP in g1_29dof_gear_wbc.yaml), left7 then right7.
        # WBC sends no gravity torque, so each arm goal is shifted by gravity_torque / kp.
        wbc["arm_kp"] = vector(
            wbc.get("arm_kp", [100, 100, 40, 40, 20, 20, 20] * 2), 14, "device.wbc.arm_kp"
        ).tolist()
        if min(wbc["arm_kp"]) <= 0:
            raise ValueError("device.wbc.arm_kp must be positive")
        # The soft WBC arm gains leave a steady joint error (3 to 4 mm at the tool in simulation:
        # friction, payload). A slow integrator on (sent - measured) removes it. 0 turns it off.
        wbc.setdefault("arm_trim_gain_per_s", 1.0)
        wbc.setdefault("arm_trim_limit_rad", 0.05)
        # The trim holds still while the arm goal moves faster than this. In a fast move the
        # error is tracking lag, not a steady error; integrating it bent the start of the next
        # stroke by 2 mm. Keep it above motion.contact_speed_rad_s.
        wbc.setdefault("arm_trim_max_speed_rad_s", 0.15)
        # Which arms get the trim. An arm that only holds a rest posture does not need it, and a
        # trim left over from another posture can push a joint that rests near its limit across it.
        wbc.setdefault("arm_trim_hands", ["left", "right"])
        if not isinstance(wbc["arm_trim_hands"], list) or not set(wbc["arm_trim_hands"]) <= {"left", "right"}:
            raise ValueError("device.wbc.arm_trim_hands must be a list of left and right")
        for key in ("arm_trim_gain_per_s", "arm_trim_limit_rad", "arm_trim_max_speed_rad_s"):
            if type(wbc[key]) not in (float, int) or not 0 <= wbc[key] <= 5:
                raise ValueError(f"device.wbc.{key} must be in [0, 5]")
        if not isinstance(wbc["goal_topic"], str) or not wbc["goal_topic"].strip():
            raise ValueError("device.wbc.goal_topic must be a topic name")
        if type(wbc["goal_horizon_s"]) not in (float, int) or not 0 < wbc["goal_horizon_s"] <= 1:
            raise ValueError("device.wbc.goal_horizon_s must be in (0, 1] seconds")
        # Optional. The standing robot drifts over the floor (20 mm and 5 degrees seen in
        # simulation). With this block the drawing arm follows a measured pose of the torso in
        # the station frame (the frame the plan is written in: the model base frame).
        tracking = wbc.setdefault("base_tracking", None)
        if tracking is not None:
            if not isinstance(tracking, dict):
                raise ValueError("device.wbc.base_tracking must be a JSON object or null")
            tracking.setdefault("topic", "g1d_draw/torso_in_station")  # geometry_msgs/PoseStamped
            tracking.setdefault("frame", "torso_link")  # URDF frame that the pose describes
            tracking.setdefault("hand", "right")  # the arm that follows
            tracking.setdefault("timeout_s", 0.5)  # an older pose stops the job
            tracking.setdefault("filter_s", 0.1)  # low-pass time constant; larger is smoother and laggier
            tracking.setdefault("max_shift_m", 0.08)  # a larger correction stops the job
            tracking.setdefault("max_turn_rad", 0.25)
            # The arm cannot always follow (reach, joint limits). A tool error above this stops the job.
            tracking.setdefault("max_left_over_m", 0.002)
            for key in ("topic", "frame"):
                if not isinstance(tracking[key], str) or not tracking[key].strip():
                    raise ValueError(f"device.wbc.base_tracking.{key} must be a name")
            if tracking["hand"] not in ("left", "right"):
                raise ValueError("device.wbc.base_tracking.hand must be left or right")
            for key in ("timeout_s", "max_shift_m", "max_turn_rad", "max_left_over_m"):
                if type(tracking[key]) not in (float, int) or not tracking[key] > 0:
                    raise ValueError(f"device.wbc.base_tracking.{key} must be positive")
            if type(tracking["filter_s"]) not in (float, int) or tracking["filter_s"] < 0:
                raise ValueError("device.wbc.base_tracking.filter_s must not be negative")
    config["motion"] = {**MOTION_DEFAULTS, **config.get("motion", {})}
    # Older exports include these fields. Lifted position errors now only get
    # recorded, so accept the old configuration without restoring its gates.
    for name in ("lifted_xy_tolerance_m", "lifted_z_tolerance_m"):
        config["motion"].pop(name, None)
    unknown = set(config["motion"]) - set(MOTION_DEFAULTS)
    if unknown:
        raise ValueError(f"unknown motion options: {sorted(unknown)}")
    if type(config["motion"]["smooth_transfers"]) is not bool:
        raise ValueError("motion.smooth_transfers must be true or false")
    for name, number in config["motion"].items():
        if name == "smooth_transfers":
            continue
        if type(number) not in (float, int) or not math.isfinite(number) or number <= 0:
            raise ValueError(f"motion.{name} must be finite and positive")
    if config["motion"]["command_hz"] > config["motion"]["publish_hz"]:
        raise ValueError("command_hz cannot exceed publish_hz")
    gains = config.get("gains", {})
    for name, count in (
        ("arm_kp", 14),
        ("arm_kd", 14),
        ("waist_kp", 3),
        ("waist_kd", 3),
        ("gripper_kp", 2),
        ("gripper_kd", 2),
    ):
        numbers = vector(gains.get(name), count, f"gains.{name}")
        if np.any(numbers < 0) or (name.endswith("kp") and np.any(numbers <= 0)):
            raise ValueError(f"gains.{name} has invalid gains")
        gains[name] = numbers.tolist()
    config["gains"] = gains

    def resolve(value):
        p = Path(value).expanduser()
        return str((p if p.is_absolute() else base / p).resolve())

    state = config.setdefault("storage", {})
    # Keep the disk namespace stable so renaming cannot bypass locks or claims.
    default_root = Path.home() / ".local/state/astra-paint-execute" / device["robot_id"]
    state["directory"] = resolve(state.get("directory", str(default_root)))
    state["controller_lock"] = resolve(
        state.get("controller_lock", str(default_root / "controller.lock"))
    )
    state["additional_lock_files"] = [resolve(p) for p in state.get("additional_lock_files", [])]
    # Cooperate with the preserved legacy controller when run from this checkout.
    for ancestor in (base, *base.parents):
        if ancestor.name == "astra_paint" and (ancestor / "eef_session.py").is_file():
            legacy = str(ancestor / "runs/.eef_session.lock")
            if legacy not in state["additional_lock_files"]:
                state["additional_lock_files"].append(legacy)
            break
    if config.get("model"):
        model = config["model"]
        if not isinstance(model.get("urdf"), str) or not model["urdf"].strip():
            raise ValueError("model.urdf must point to the deployment's URDF")
        model["urdf"] = resolve(model["urdf"])
        model["package_dirs"] = [resolve(p) for p in model.get("package_dirs", [])]
    return config
