"""Standing-robot simulation host: decoupled WBC control loop + MuJoCo + pen and paper.

This is run_g1_control_loop.py without the keyboard: it reads upper-body goals from the same
ROS 2 topic, so g1d_draw talks to it exactly as it will talk to the real control loop.
Run it with the GR00T-WholeBodyControl environment (see run_wbc_pen_demo.py for the command).

Before it reports ready it does what the operator does on the real robot: start the leg
policy, release the support band, close the right hand on the pen. The arms stay in the start
posture of WBC (arms at the sides); g1d_draw moves them. Then the operator acts on a signal:
  SIGUSR1  put the table in front of the robot (after g1d_draw has raised the arms)
  SIGUSR2  take the table away (before g1d_draw lowers the arms again)

After the table is placed it also publishes the pose of the torso in the table layout frame
(`--torso-pose-topic`); g1d_draw uses it for `device.wbc.base_tracking`. `--pose-source`:
  truth  the simulator's own torso pose, every control step.
  tags   the head camera image is rendered, noise is added, and src/tag_pose.py finds the pose
         from the A4 tag sheets on the table. This is what runs on the real robot, with real
         images. The sheets lie a few millimetres off their nominal places; the tracker first
         measures where they are (tag_survey.json), then it sends poses.
"""

import argparse
import json
import queue
import signal
import threading
import time
from pathlib import Path

import cv2
import mujoco
import numpy as np

from decoupled_wbc.control.envs.g1.g1_env import G1Env
from decoupled_wbc.control.main.constants import CONTROL_GOAL_TOPIC
from decoupled_wbc.control.main.teleop.configs.configs import ControlLoopConfig
from decoupled_wbc.control.policy.wbc_policy_factory import get_wbc_policy
from decoupled_wbc.control.robot_model.instantiation.g1 import instantiate_g1_robot_model
from decoupled_wbc.control.utils.ros_utils import ROSMsgSubscriber

from skills.g1d_draw.mujoco_sim.build_assets import (
    D435_MUJOCO_IN_LINK,
    D435_OPTICAL_IN_LINK,
    DEX3_CLOSE_Q7,
    HEAD_CAMERA,
    TAG_REFERENCE_SHEET,
    TAG_SHEETS,
    WBC_LAYOUT_BASE_Z,
    WBC_STAND_CLOSER_M,
    build_wbc_scene,
    head_camera_matrix,
    sheet_true_transform,
    tag_sheets_layout,
)
from skills.g1d_draw.mujoco_sim.simulator import VirtualBrushCanvas
from skills.g1d_draw.src import tag_pose
from skills.g1d_draw.src.g1_wbc import _FINGERS_DDS, WBC_UPPER_BODY_JOINTS
from skills.g1d_draw.src.kinematics import ARM_JOINT_NAMES

# tip_*, tcp_* and torso_* (the true pose) are in the table layout frame; pelvis and feet are in
# the world frame. est_* (pose source tags): count of poses sent, tags used, reprojection error,
# and the tool position error (m, layout frame) that the pose error of that image causes.
# ub_*: measured upper-body joints in the order of g1_wbc.WBC_UPPER_BODY_JOINTS.
TRACE_COLUMNS = "unix_time,sim_time,tip_x,tip_y,tip_z,tcp_x,tcp_y,tcp_z,spring_m,pelvis_x,pelvis_y,pelvis_z,lfoot_x,lfoot_y,rfoot_x,rfoot_y,torso_x,torso_y,torso_z,torso_qw,torso_qx,torso_qy,torso_qz,est_seq,est_tags,est_rms_px,est_err_x,est_err_y,est_err_z," + ",".join(f"ub_{i}" for i in range(28))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--ready-file", type=Path, required=True)
    parser.add_argument("--domain-id", type=int, required=True, help="DDS domain of the simulated robot")
    parser.add_argument("--max-seconds", type=float, default=3600.0)
    parser.add_argument("--table-dz", type=float, default=0.0,
                        help="the real table is this much higher than the layout says (m); g1d_draw is not told")
    parser.add_argument("--torso-pose-topic", default="g1d_draw/torso_in_station")
    parser.add_argument("--pose-source", choices=("truth", "tags"), default="truth")
    parser.add_argument("--camera-in-torso", type=json.loads,
                        help="4x4 pose of d435_link in the URDF torso frame, JSON (pose source tags)")
    parser.add_argument("--camera-every", type=int, default=3, help="control steps per camera image (3 = 16.7 Hz)")
    parser.add_argument("--pose-delay-s", type=float, default=0.06, help="image to pose delay of the tracker")
    parser.add_argument("--image-noise", type=float, default=2.0, help="grey level noise (standard deviation)")
    parser.add_argument("--torso-in-pelvis", type=json.loads, required=True,
                        help="4x4 pose of the g1d_draw URDF torso frame in the pelvis at waist zero, JSON")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    config = ControlLoopConfig(interface="sim", sim_sync_mode=True, enable_onscreen=False, enable_waist=False)
    wbc_config = config.load_wbc_yaml()
    wbc_config["ROBOT_SCENE"] = str(build_wbc_scene())
    wbc_config["DOMAIN_ID"] = args.domain_id
    robot_model = instantiate_g1_robot_model(waist_location="lower_body", high_elbow_pose=config.high_elbow_pose)
    upper = list(robot_model.get_joint_group_indices("upper_body"))
    names = {robot_model.dof_index(n): n for n in robot_model.joint_names}
    assert tuple(names[i] for i in upper) == WBC_UPPER_BODY_JOINTS, "g1_wbc.WBC_UPPER_BODY_JOINTS is out of date"

    env = G1Env(env_name=config.env_name, robot_model=robot_model, config=wbc_config, wbc_version=config.wbc_version)
    policy = get_wbc_policy("g1", robot_model, wbc_config, config.upper_body_joint_speed)
    goals = ROSMsgSubscriber(CONTROL_GOAL_TOPIC)
    from geometry_msgs.msg import PoseStamped

    torso_publisher = goals.node.create_publisher(PoseStamped, args.torso_pose_topic, 1)
    sim = env.sim.sim_env
    model, data = sim.mj_model, sim.mj_data
    canvas = VirtualBrushCanvas(model, brush_width_m=0.0008, pen=True)
    tip_site, tcp_site = model.site("pen_tip").id, model.site("brush_tip").id
    spring = int(model.jnt_qposadr[model.joint("pen_spring").id])
    feet = [model.body(f"{side}_ankle_roll_link").id for side in ("left", "right")]
    station = int(model.body("painting_station").mocapid[0])
    torso = model.body("torso_link").id
    # The GR00T model puts the torso_link origin 10 mm above the one in the g1d_draw URDF (the
    # arms are in the same place). Publish the URDF frame: find it once, at waist zero.
    zero = mujoco.MjData(model)
    mujoco.mj_forward(model, zero)
    pelvis_rotation = zero.xmat[model.body("pelvis").id].reshape(3, 3)
    sim_torso = np.eye(4)
    sim_torso[:3, :3] = pelvis_rotation.T @ zero.xmat[torso].reshape(3, 3)
    sim_torso[:3, 3] = pelvis_rotation.T @ (zero.xpos[torso] - zero.xpos[model.body("pelvis").id])
    urdf_torso = np.linalg.inv(sim_torso) @ np.asarray(args.torso_in_pelvis, dtype=float)  # in the sim torso body
    assert np.abs(urdf_torso[:3, 3]).max() < 0.02, "torso frames of the URDF and the simulation model differ too much"

    def pose_message(pose):
        message, quat = PoseStamped(), np.zeros(4)
        mujoco.mju_mat2Quat(quat, np.ascontiguousarray(pose[:3, :3]).flatten())
        message.header.frame_id = "station"
        position, orientation = message.pose.position, message.pose.orientation
        position.x, position.y, position.z = (float(v) for v in pose[:3, 3])
        orientation.w, orientation.x, orientation.y, orientation.z = (float(v) for v in quat)
        return message, quat

    # Tag tracker (pose source tags). Images are rendered here; a worker thread finds the pose.
    images, estimate = queue.Queue(maxsize=1), {"seq": 0, "tags": 0, "rms": 0.0, "err": np.zeros(3), "tried": 0}
    head, last_view = None, None
    if args.pose_source == "tags":
        link = np.asarray(args.camera_in_torso, dtype=float)
        optical_in_torso, mujoco_in_torso = link.copy(), link.copy()
        optical_in_torso[:3, :3] = link[:3, :3] @ np.array(D435_OPTICAL_IN_LINK)
        mujoco_in_torso[:3, :3] = link[:3, :3] @ np.array(D435_MUJOCO_IN_LINK)
        camera = model.camera("head_camera").id
        in_body = urdf_torso @ mujoco_in_torso
        model.cam_pos[camera] = in_body[:3, 3]
        mujoco.mju_mat2Quat(model.cam_quat[camera], np.ascontiguousarray(in_body[:3, :3]).flatten())
        head = mujoco.Renderer(model, HEAD_CAMERA["height"], HEAD_CAMERA["width"])

        # The tracker's station frame is the layout frame as the reference sheet shows it. That
        # sheet is off its nominal place too, so the true pose is moved into that frame for est_err.
        reference_real = sheet_true_transform(TAG_REFERENCE_SHEET)
        layout_in_station = np.linalg.inv(reference_real)
        layout_in_station[2, 3] = -args.table_dz  # the sheets lie on the real table

        def track():
            detector, matrix, sheets = tag_pose.make_detector(), head_camera_matrix(), tag_sheets_layout()
            rng = np.random.default_rng(0)
            frames, tags = [], None  # survey detections; tag corners once the survey is done
            while True:
                item = images.get()
                if item is None:
                    return
                rgb, captured, truth, tool_in_torso = item
                gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) + rng.normal(0.0, args.image_noise, rgb.shape[:2])
                found = tag_pose.detect(np.clip(gray, 0, 255).astype(np.uint8), detector)
                estimate["tried"] += 1
                if tags is None:
                    # Survey: ten images with every sheet in view (the arms are in the rest posture).
                    if all(sum(tag_id in found for tag_id in sheet) >= 2 for sheet in sheets.values()):
                        frames.append(found)
                    elif estimate["tried"] % 50 == 0:
                        print(f"tag survey waits: tags in view {sorted(found)}", flush=True)
                    if len(frames) == 10:
                        tags, placement = tag_pose.survey(frames, matrix, sheets, TAG_REFERENCE_SHEET)
                        true = {}
                        for name in TAG_SHEETS:
                            relative = layout_in_station @ sheet_true_transform(name)
                            centre = np.r_[np.mean([quad for quad in sheets[name].values()], axis=(0, 1)), 1.0]
                            true[name] = [*((relative @ centre)[:2] - centre[:2]), float(np.arctan2(relative[1, 0], relative[0, 0]))]
                        (args.output_dir / "tag_survey.json").write_text(json.dumps(
                            {"found_dx_dy_turn": placement, "true_dx_dy_turn": true}, indent=2))
                    continue
                result = tag_pose.torso_in_station(found, matrix, tags, optical_in_torso)
                if result is None:  # no pose is sent; g1d_draw stops the job if this lasts
                    reason = "bad_fit" if sum(tag_id in tags for tag_id in found) >= 3 else "few_tags"
                    estimate[reason] = estimate.get(reason, 0) + 1
                    cv2.imwrite(str(args.output_dir / f"head_camera_{reason}.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                    continue
                time.sleep(max(0.0, captured + args.pose_delay_s - time.monotonic()))
                torso_publisher.publish(pose_message(result[0])[0])
                estimate.update(seq=estimate["seq"] + 1, tags=result[1], rms=result[2],
                                err=((result[0] - layout_in_station @ truth) @ tool_in_torso)[:3])

        threading.Thread(target=track, name="tag-tracker", daemon=True).start()
    origin, yaw_matrix = None, np.eye(3)  # table pose; set when the table is placed

    def in_layout(point):
        """World point -> table layout frame (the frame of build_assets.uv_to_pelvis_xyz)."""
        return yaw_matrix.T @ (point - origin) if origin is not None else np.zeros(3)
    steps_per_action = int(wbc_config["REWARD_DT"] / wbc_config["SIMULATE_DT"])
    period = 1.0 / config.control_frequency

    stop = False

    def on_signal(_sig, _frame):
        nonlocal stop
        stop = True

    table = {"request": None, "present": False}
    signal.signal(signal.SIGUSR1, lambda _sig, _frame: table.update(request="place"))
    signal.signal(signal.SIGUSR2, lambda _sig, _frame: table.update(request="remove"))
    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)

    trace = open(args.output_dir / "trace.csv", "w", buffering=1)
    trace.write(TRACE_COLUMNS + "\n")
    # The robot keeps turning after the band is released (10 degrees in the first minute, most
    # of it early). The operator waits until it stands still before placing the table.
    prep = {1.0: "policy", 4.0: "band", 7.0: "posture", 45.0: "ready"}
    start = time.monotonic()
    fell, steps = False, 0
    try:
        while not stop and time.monotonic() - start < args.max_seconds:
            t_now = time.monotonic()
            for _ in range(steps_per_action):
                sim.sim_step()
                if table["present"]:
                    canvas.step(in_layout(data.site_xpos[tip_site]), model.opt.timestep, data.time,
                                bool(data.qpos[spring] > 3e-4))
            obs = env.observe()
            policy.set_observation(obs)

            goal = goals.get_msg()
            for due in [d for d in prep if t_now - start >= d]:
                step = prep.pop(due)
                if step == "policy":
                    policy.activate_policy()  # the "]" key
                elif step == "band" and sim.elastic_band is not None:
                    sim.elastic_band.enable = False  # the "9" key
                elif step == "posture":
                    pose = dict(zip(WBC_UPPER_BODY_JOINTS, robot_model.get_initial_upper_body_pose(), strict=True))
                    pose.update({f"right_hand_{f}_joint": q for f, q in zip(_FINGERS_DDS, DEX3_CLOSE_Q7["right"], strict=True)})
                    goal = {"target_upper_body_pose": np.array([pose[n] for n in WBC_UPPER_BODY_JOINTS]),
                            "target_time": t_now + 3.0}
                elif step == "ready":  # the robot stands still; g1d_draw may take the arms
                    hands = {n: round(float(q), 4) for n, q in zip(WBC_UPPER_BODY_JOINTS, obs["q"][upper], strict=True) if "_hand_" in n}
                    args.ready_file.write_text(json.dumps({"ready": True, "domain_id": args.domain_id, "hand_q": hands}))
            if table["request"] == "remove":
                table.update(request=None, present=False)
                data.mocap_pos[station] = [0.0, 0.0, -5.0]
                args.ready_file.with_suffix(".table").unlink(missing_ok=True)
            elif table["request"] == "place":
                table.update(request=None, present=True)
                # The operator puts the table in front of the standing robot, square to its pelvis,
                # WBC_STAND_CLOSER_M nearer than the layout says. Its height is off by --table-dz.
                w, x, y, z = data.qpos[3:7]
                yaw = float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
                c, s = np.cos(yaw), np.sin(yaw)
                yaw_matrix = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
                origin = np.array([data.qpos[0] - WBC_STAND_CLOSER_M * c, data.qpos[1] - WBC_STAND_CLOSER_M * s,
                                   data.qpos[2]])
                data.mocap_pos[station] = [origin[0], origin[1], origin[2] - WBC_LAYOUT_BASE_Z + args.table_dz]
                data.mocap_quat[station] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
                args.ready_file.with_suffix(".table").write_text("placed")
            if goal:
                goal = dict(goal)
                goal["interpolation_garbage_collection_time"] = t_now - 2 * period
                policy.set_goal(goal)
            env.queue_action(policy.get_action(time=t_now))

            tip, tcp = in_layout(data.site_xpos[tip_site]), in_layout(data.site_xpos[tcp_site])
            torso_pose = np.zeros(7)
            if table["present"]:
                torso_rotation = data.xmat[torso].reshape(3, 3)
                truth = np.eye(4)
                truth[:3, :3] = yaw_matrix.T @ torso_rotation @ urdf_torso[:3, :3]
                truth[:3, 3] = in_layout(data.xpos[torso] + torso_rotation @ urdf_torso[:3, 3])
                message, quat = pose_message(truth)
                torso_pose = np.r_[truth[:3, 3], quat]
                if head is None:
                    torso_publisher.publish(message)
                elif steps % args.camera_every == 0 and not images.full():
                    head.update_scene(data, camera="head_camera")
                    last_view = head.render().copy()
                    images.put_nowait((last_view, t_now, truth, np.linalg.inv(truth) @ np.r_[tcp, 1.0]))
            steps += 1
            trace.write(",".join(f"{v:.6f}" for v in (time.time(), data.time, *tip, *tcp, data.qpos[spring], *data.qpos[:3], *data.xpos[feet[0]][:2], *data.xpos[feet[1]][:2], *torso_pose, estimate["seq"], estimate["tags"], estimate["rms"], *estimate["err"], *obs["q"][upper])) + "\n")
            if data.qpos[2] < 0.5:
                fell = True
                break
            time.sleep(max(0.0, period - (time.monotonic() - t_now)))
    finally:
        trace.close()
        canvas.save_png(args.output_dir / "painted_canvas.png")
        (args.output_dir / "deposits.json").write_text(json.dumps(canvas.deposits))
        if last_view is not None:
            cv2.imwrite(str(args.output_dir / "head_camera_view.png"), cv2.cvtColor(last_view, cv2.COLOR_RGB2BGR))
        try:
            renderer = mujoco.Renderer(model, height=480, width=640)
            mujoco.mjr_uploadTexture(model, renderer._mjr_context, canvas.tex_id)
            for camera in ("overview_camera", "canvas_top_camera"):
                renderer.update_scene(data, camera=camera)
                cv2.imwrite(str(args.output_dir / f"final_{camera}.png"), cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR))
        except Exception as exc:  # pictures are optional; the scores do not need them
            print(f"final render skipped: {exc}")
        summary = {"sim_time_s": round(float(data.time), 3), "fell": fell,
                   "real_time_factor": round(float(data.time) / (time.monotonic() - start), 3), "pelvis_z_m": float(data.qpos[2]),
                   "stroke_pixels_drawn": canvas.stroke_pixels_drawn, "pose_source": args.pose_source,
                   "tag_images": estimate["tried"], "tag_poses_sent": estimate["seq"],
                   "tag_images_few_tags": estimate.get("few_tags", 0), "tag_images_bad_fit": estimate.get("bad_fit", 0)}
        (args.output_dir / "sim_summary.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary))
        env.close()
    return 1 if fell else 0


if __name__ == "__main__":
    raise SystemExit(main())
