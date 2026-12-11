"""Measure how much the pen tip moves in the world while decoupled WBC balances a standing G1.

Run with the GR00T-WholeBodyControl simulation environment, not the g1d_draw one:
    cd ~/work/GR00T-WholeBodyControl && .venv_sim/bin/python \
        ~/work/unitree_robotskills/skills/g1d_draw/wbc/measure_sway.py --output sway.json

The loop is run_g1_control_loop.py without keyboard and ROS goal input, in sync mode
(simulation steps are driven by this loop, so the result does not depend on wall-clock load).
"sway" = tip position in the world minus where the tip would be with a rigid, fixed pelvis
and zero waist, for the same measured arm joints. This is the error g1d_draw cannot see.
"""

import argparse
import json

import mujoco
import numpy as np

from decoupled_wbc.control.envs.g1.g1_env import G1Env
from decoupled_wbc.control.main.teleop.configs.configs import ControlLoopConfig
from decoupled_wbc.control.policy.wbc_policy_factory import get_wbc_policy
from decoupled_wbc.control.robot_model.instantiation.g1 import instantiate_g1_robot_model

TIP_IN_WRIST = np.array([0.13, 0.0, -0.095])  # same as PEN_TOOL_TIP in mujoco_sim/build_assets.py
RIGHT_ARM = [f"right_{n}_joint" for n in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")]
WAIST = ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]
# Right-arm half of DEFAULT_WORK_Q14 in src/postures.py (the drawing posture).
WORK_RIGHT = np.array([0.23186180293560027, -0.7953037351369858, -0.248862624168396, -0.048300623707473275, 0.838913744688034, 0.07691475637257099, 1.103063428401947])
DT = 0.02


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--enable-waist", action="store_true", help="upper body owns the waist (commanded 0)")
    parser.add_argument("--speed", type=float, default=0.1, help="arm joint speed in the moving phase, rad/s")
    args = parser.parse_args()

    config = ControlLoopConfig(
        interface="sim", sim_sync_mode=True, enable_onscreen=False, enable_waist=args.enable_waist,
        keyboard_dispatcher_type="raw",
    )
    wbc_config = config.load_wbc_yaml()
    robot_model = instantiate_g1_robot_model(
        waist_location="lower_and_upper_body" if config.enable_waist else "lower_body",
        high_elbow_pose=config.high_elbow_pose,
    )
    env = G1Env(env_name=config.env_name, robot_model=robot_model, config=wbc_config, wbc_version=config.wbc_version)
    policy = get_wbc_policy("g1", robot_model, wbc_config, config.upper_body_joint_speed)
    sim = env.sim.sim_env
    model, data = sim.mj_model, sim.mj_data
    ref = mujoco.MjData(model)  # rigid-pelvis reference

    upper = list(robot_model.get_joint_group_indices("upper_body"))
    arm_in_upper = [upper.index(robot_model.dof_index(n)) for n in RIGHT_ARM]
    wrist = model.body("right_wrist_yaw_link").id
    qadr = lambda names: [int(model.jnt_qposadr[model.joint(n).id]) for n in names]
    arm_adr, waist_adr = qadr(RIGHT_ARM), qadr(WAIST)

    def tip(d):
        return d.xpos[wrist] + d.xmat[wrist].reshape(3, 3) @ TIP_IN_WRIST

    target = None
    rows = []  # t, phase, tip(3), rigid tip(3), pelvis pos(3), waist(3), arm tracking error (max rad)
    pelvis0 = None

    def step(t, phase, goal_arm=None):
        nonlocal target, pelvis0
        env.step_simulator()
        obs = env.observe()
        policy.set_observation(obs)
        if target is None:
            target = obs["q"][upper].copy()
        if goal_arm is not None:
            target[arm_in_upper] = goal_arm
        policy.set_goal({"target_upper_body_pose": target.copy(), "target_time": t + DT,
                         "interpolation_garbage_collection_time": t - 2 * DT})
        env.queue_action(policy.get_action(time=t))
        if phase and pelvis0 is None:
            pelvis0 = data.qpos[:7].copy()
        if phase:
            ref.qpos[:] = data.qpos
            ref.qpos[:7] = pelvis0
            ref.qpos[waist_adr] = 0.0
            mujoco.mj_kinematics(model, ref)
            rows.append(np.r_[t, tip(data), tip(ref), data.qpos[:3], data.qpos[waist_adr],
                              np.max(np.abs(data.qpos[arm_adr] - target[arm_in_upper]))])
            phases.append(phase)

    phases = []
    t = 0.0
    def run(seconds, phase=None, goal=None):
        nonlocal t
        for i in range(int(seconds / DT)):
            step(t, phase, goal(i * DT) if goal else None)
            t += DT

    run(1.0)
    policy.activate_policy()  # same as pressing "]"
    run(3.0)
    if sim.elastic_band is not None:
        sim.elastic_band.enable = False  # same as pressing "9": the robot now stands by itself
    run(5.0)
    start = data.qpos[arm_adr].copy()
    reach = float(np.max(np.abs(WORK_RIGHT - start))) / 0.5
    run(reach + 2.0, goal=lambda s: start + (WORK_RIGHT - start) * min(1.0, s / reach))
    run(15.0, "hold")
    # Drawing-like motion: shoulder pitch and elbow swing +-0.1 rad at the drawing joint speed.
    amp, w = 0.1, args.speed / 0.1
    delta = np.zeros(7); delta[[0, 3]] = amp
    run(30.0, "draw", goal=lambda s: WORK_RIGHT + delta * np.sin(w * s))

    rows = np.array(rows)
    result = {"enable_waist": args.enable_waist, "fell": bool(data.qpos[2] < 0.5), "pelvis_z_end": float(data.qpos[2])}
    for phase in ("hold", "draw"):
        r = rows[np.array(phases) == phase]
        sway = (r[:, 1:4] - r[:, 4:7]) * 1000  # mm
        result[phase] = {
            "tip_sway_mean_mm": sway.mean(0).round(2).tolist(),  # steady offset (x, y, z)
            "tip_sway_std_mm": sway.std(0).round(2).tolist(),
            "tip_sway_peak_to_peak_mm": np.ptp(sway, axis=0).round(2).tolist(),
            "pelvis_peak_to_peak_mm": (np.ptp(r[:, 7:10], axis=0) * 1000).round(2).tolist(),
            "waist_peak_to_peak_rad": np.ptp(r[:, 10:13], axis=0).round(4).tolist(),
            "arm_tracking_error_max_rad": round(float(r[:, 13].max()), 4),
        }
    np.save(args.output.replace(".json", ".npy"), rows)
    with open(args.output, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))
    env.close()


if __name__ == "__main__":
    main()
