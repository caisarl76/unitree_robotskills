"""Hardware-in-the-loop MuJoCo simulator for Unitree G1 + Dex1 painting (`g1d_draw`).

Speaks the exact real-robot protocols expected by `g1d_draw`:
  1. Unitree SDK2 / CycloneDDS (`rt/lowstate` @ 250 Hz, `rt/lowcmd` subscriber with CRC check):
     - Slots 0..11   : Legs (held at standing reference)
     - Slots 12..14  : Waist [yaw, roll, pitch]
     - Slots 15..28  : Left 7 + Right 7 arm joints (PD + feedforward torque control)
     - Slots 31, 33  : Internal Dex1 left/right grippers (0..5.45 native units <-> 0..0.041 m)
  2. TeleImager-compatible ZMQ camera service:
     - REQ/REP discovery on `tcp://127.0.0.1:<config_port>` (`GET_DATA`)
     - ZMQ PUB single-message JPEG streams for `head_camera`, `left_wrist_camera`, `right_wrist_camera`
  3. Physical brush-loading, water-washing, and watercolor canvas deposition:
     - Tracks 3D `brush_tip` site in MuJoCo world coordinates on every physics step
     - Loads pigment when dipped into a palette well; washes clean when dipped into water for >= 2.5 s
     - Deposits paint strokes onto the 900x600 canvas texture whenever the loaded brush touches paper,
       uploading the updated texture live to MuJoCo cameras and saving MP4 + PNG outputs on exit.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import sys
import threading
import time
from pathlib import Path

# Configure headless NVIDIA EGL automatically before importing mujoco unless viewer/GL is overridden
if "MUJOCO_GL" not in os.environ:
    os.environ["MUJOCO_GL"] = "egl"
if (
    os.environ.get("MUJOCO_GL") == "egl"
    and "__EGL_VENDOR_LIBRARY_FILENAMES" not in os.environ
    and Path("/usr/share/glvnd/egl_vendor.d/10_nvidia.json").is_file()
):
    os.environ["__EGL_VENDOR_LIBRARY_FILENAMES"] = "/usr/share/glvnd/egl_vendor.d/10_nvidia.json"

import cv2
import imageio.v2 as imageio
import mujoco
import numpy as np
import zmq

from skills.g1d_draw.mujoco_sim.build_assets import (
    CANVAS_TEX_H,
    CANVAS_TEX_W,
    DEX3_CLOSE_Q7,
    DEX3_JOINT_NAMES,
    DEX3_OPEN_Q7,
    PALETTE_HEX,
    PEN_INK_HEX,
    PAPER_SIZE_UV_M,
    PAPER_SURFACE_PELVIS_Z,
    PELVIS_WORLD_Z,
    STATIONS_PELVIS,
    build_all,
    hex_to_rgb01,
    pelvis_xy_to_uv,
)
from skills.g1d_draw.src.kinematics import ARM_JOINT_NAMES
from skills.g1d_draw.src.postures import default_grip_q2, default_rest_q14

LEG_JOINT_NAMES = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
)
WAIST_JOINT_NAMES = ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")
SLOT_JOINT_NAMES = LEG_JOINT_NAMES + WAIST_JOINT_NAMES + ARM_JOINT_NAMES  # slots 0..28

DEX1_MAX_NATIVE = 5.45
DEX1_MAX_SLIDE_M = 0.041
MODE_MACHINE_ID = 5


class VirtualBrushCanvas:
    """Simulates brush pigment loading, water washing, bristle tinting, and canvas painting."""

    def __init__(self, mj_model: mujoco.MjModel, brush_width_m: float = 0.005, pen: bool = False):
        self.model = mj_model
        self.tex_id = mj_model.texture("canvas_tex").id
        self.tex_adr = int(mj_model.tex_adr[self.tex_id])
        self.h = int(mj_model.tex_height[self.tex_id])
        self.w = int(mj_model.tex_width[self.tex_id])
        self.nc = int(mj_model.tex_nchannel[self.tex_id])
        self.tex_rgb = self.model.tex_data[
            self.tex_adr : self.tex_adr + self.h * self.w * self.nc
        ].reshape(self.h, self.w, self.nc)
        self.pen = pen
        self.bristle_geom_id = None if pen else mj_model.geom("brush_bristles").id

        self.brush_width_m = brush_width_m
        self.loaded_color: str | None = None
        self.loaded_rgb255: tuple[int, int, int] | None = None
        self.paint_remaining_m = 0.0
        # Sim-only number. It must cover reload_every (5) x max stroke length (0.14 m) of the demo plan.
        self.max_paint_capacity_m = 0.75
        self.water_dwell_s = 0.0
        self.dirty = True
        self._prev_px: tuple[int, int] | None = None
        self.stroke_pixels_drawn = 0
        self.load_events: list[dict] = []
        self.wash_events: list[dict] = []
        # Ground truth for scoring: (u, v, color) of the tip while it deposits, one point per 0.3 mm.
        self.deposits: list[tuple[float, float, str]] = []
        if pen:  # a pen is always loaded and never runs out
            self.loaded_color = "ink"
            self.loaded_rgb255 = tuple(int(round(c * 255)) for c in hex_to_rgb01(PEN_INK_HEX))
            self.paint_remaining_m = math.inf

    def _set_bristle_rgba(self, r: float, g: float, b: float) -> None:
        self.model.geom_rgba[self.bristle_geom_id] = [r, g, b, 1.0]

    def step(self, tip_pelvis_xyz: np.ndarray, dt: float, sim_time: float, touching: bool | None = None) -> None:
        """`touching` is the physical paper contact (pen). None = use the brush height window."""
        x, y, z = float(tip_pelvis_xyz[0]), float(tip_pelvis_xyz[1]), float(tip_pelvis_xyz[2])

        # 1. Check pigment & water stations
        in_water = False
        for name, (sx, sy, sz) in ({} if self.pen else STATIONS_PELVIS).items():
            dist_xy = math.hypot(x - sx, y - sy)
            if name == "water":
                if dist_xy <= 0.022 and abs(z - sz) <= 0.014:
                    in_water = True
                    self.water_dwell_s += dt
                    if self.loaded_color is not None and self.water_dwell_s >= 1.5:
                        self.wash_events.append({"time_s": round(sim_time, 3), "cleaned": self.loaded_color})
                        self.loaded_color = None
                        self.loaded_rgb255 = None
                        self.paint_remaining_m = 0.0
                        self._set_bristle_rgba(0.92, 0.88, 0.78)
            else:
                if dist_xy <= 0.018 and abs(z - sz) <= 0.012:
                    if self.loaded_color != name or self.paint_remaining_m < self.max_paint_capacity_m * 0.9:
                        if self.loaded_color != name:
                            self.load_events.append({"time_s": round(sim_time, 3), "color": name})
                        self.loaded_color = name
                        r01, g01, b01 = hex_to_rgb01(PALETTE_HEX[name])
                        self.loaded_rgb255 = (int(round(r01 * 255)), int(round(g01 * 255)), int(round(b01 * 255)))
                        self.paint_remaining_m = self.max_paint_capacity_m
                        self._set_bristle_rgba(r01, g01, b01)

        if not in_water:
            self.water_dwell_s = 0.0

        # 2. Check paper contact (within 4.5 mm of paper surface Z)
        u, v = pelvis_xy_to_uv(x, y)
        on_paper_xy = 0.0 <= u <= PAPER_SIZE_UV_M[0] and 0.0 <= v <= PAPER_SIZE_UV_M[1]
        if touching is None:
            touching = PAPER_SURFACE_PELVIS_Z - 0.008 <= z <= PAPER_SURFACE_PELVIS_Z + 0.0045
        touching_paper = on_paper_xy and touching

        if touching_paper and self.loaded_rgb255 is not None and self.paint_remaining_m > 0.0:
            col = int(np.clip(round(u / PAPER_SIZE_UV_M[0] * (self.w - 1)), 0, self.w - 1))
            row = int(np.clip(round(v / PAPER_SIZE_UV_M[1] * (self.h - 1)), 0, self.h - 1))
            radius_px = max(2, int(round((self.brush_width_m / 2.0) / PAPER_SIZE_UV_M[0] * self.w)))

            # Watercolor soft-blend onto existing paper pixels for realistic layered strokes
            last = self.deposits[-1] if self._prev_px is not None and self.deposits else None
            if last is None or math.hypot(u - last[0], v - last[1]) >= 0.0003:
                self.deposits.append((round(u, 5), round(v, 5), self.loaded_color))
            if self._prev_px == (col, row):
                return  # no movement: nothing new to draw
            # Draw only inside the bounding box of this segment. A full-canvas mask on every
            # physics step made the simulator fall behind real time while the tool touched paper.
            start = self._prev_px or (col, row)
            pad = radius_px + 2
            x0, y0 = max(0, min(start[0], col) - pad), max(0, min(start[1], row) - pad)
            x1, y1 = min(self.w, max(start[0], col) + pad + 1), min(self.h, max(start[1], row) + pad + 1)
            mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
            if self._prev_px is not None:
                cv2.line(mask, (start[0] - x0, start[1] - y0), (col - x0, row - y0), 255,
                         thickness=radius_px * 2, lineType=cv2.LINE_AA)
                dist_px = math.hypot(col - start[0], row - start[1])
                self.paint_remaining_m = max(0.0, self.paint_remaining_m - dist_px * (PAPER_SIZE_UV_M[0] / self.w))
            else:
                cv2.circle(mask, (col - x0, row - y0), radius_px, 255, thickness=-1, lineType=cv2.LINE_AA)

            window = self.tex_rgb[y0:y1, x0:x1]
            alpha = (mask.astype(np.float32) / 255.0 * 0.88)[..., None]
            nz = mask > 0
            if np.any(nz):
                color_arr = np.array(self.loaded_rgb255, dtype=np.float32)
                blended = window[nz].astype(np.float32) * (1.0 - alpha[nz]) + color_arr * alpha[nz]
                window[nz] = np.clip(blended, 0, 255).astype(np.uint8)
                self.dirty = True
                self.stroke_pixels_drawn += int(np.count_nonzero(nz))
            self._prev_px = (col, row)
        else:
            self._prev_px = None

    def save_png(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), cv2.cvtColor(self.tex_rgb, cv2.COLOR_RGB2BGR))


class G1PaintMuJoCoSim:
    """Full DDS + TeleImager ZMQ + MuJoCo physics simulator for G1-D painting."""

    def __init__(
        self,
        *,
        interface: str = "lo",
        domain_id: int = 0,
        camera_config_port: int = 60000,
        head_port: int = 55555,
        left_wrist_port: int = 55556,
        right_wrist_port: int = 55557,
        output_dir: Path | None = None,
        record_video: bool = True,
        camera_fps: float = 12.0,
        video_fps: int = 30,
        use_viewer: bool = False,
        speedup: float = 1.0,
        hand: str = "dex1",
    ):
        self.hand = hand
        _, mjcf_path = build_all(hand)
        self.mj_model = mujoco.MjModel.from_xml_path(str(mjcf_path))
        self.mj_data = mujoco.MjData(self.mj_model)
        self.dt = float(self.mj_model.opt.timestep)  # 0.002 s (500 Hz)
        self.interface = interface
        self.domain_id = domain_id
        self.output_dir = Path(output_dir).resolve() if output_dir else None
        self.record_video = record_video and self.output_dir is not None
        self.camera_fps = camera_fps
        self.video_fps = video_fps
        self.use_viewer = use_viewer
        self.speedup = max(0.25, float(speedup))

        self.camera_ports = {
            "head_camera": head_port,
            "left_wrist_camera": left_wrist_port,
            "right_wrist_camera": right_wrist_port,
        }
        self.camera_config_port = camera_config_port

        # Map joints & actuators
        self.slot_qpos_adr = [int(self.mj_model.jnt_qposadr[self.mj_model.joint(n).id]) for n in SLOT_JOINT_NAMES]
        self.slot_dof_adr = [int(self.mj_model.jnt_dofadr[self.mj_model.joint(n).id]) for n in SLOT_JOINT_NAMES]
        self.slot_act_id = [int(self.mj_model.actuator(n).id) for n in SLOT_JOINT_NAMES]

        # Hand joints/actuators per side: 2 Dex1 slides, or 7 Dex3 joints in DDS motor order.
        hand_names = DEX3_JOINT_NAMES if hand == "dex3" else {
            side: [f"{side}_dex1_finger_joint_1", f"{side}_dex1_finger_joint_2"] for side in ("left", "right")
        }
        self.dex_joints = {side: [self.mj_model.joint(n).id for n in names] for side, names in hand_names.items()}
        self.dex_acts = {side: [self.mj_model.actuator(n).id for n in names] for side, names in hand_names.items()}
        if hand == "dex3":
            self.tip_site_id = self.mj_model.site("pen_tip").id
            self.pen_spring_adr = int(self.mj_model.jnt_qposadr[self.mj_model.joint("pen_spring").id])
            self.canvas = VirtualBrushCanvas(self.mj_model, brush_width_m=0.0008, pen=True)
        else:
            self.tip_site_id = self.mj_model.site("brush_tip").id
            self.pen_spring_adr = None
            self.canvas = VirtualBrushCanvas(self.mj_model, brush_width_m=0.005)

        # Initialize robot at exact default_rest_q14, waist=[0,0,0], grip=[0,0]
        rest_q14 = default_rest_q14()
        grip_q2 = default_grip_q2()
        for i, val in enumerate(rest_q14):
            self.mj_data.qpos[self.slot_qpos_adr[15 + i]] = val
        # Dex3: the right hand starts closed on the (welded) pen, the left hand open.
        self._hand_init = {"left": np.array(DEX3_OPEN_Q7["left"]), "right": np.array(DEX3_CLOSE_Q7["right"])}
        self._hand_cmd = {}  # side -> (q7, kp7, kd7), written by the HandCmd_ callbacks
        for s_idx, side in enumerate(("left", "right")):
            slide_m = float(np.clip(grip_q2[s_idx] / DEX1_MAX_NATIVE * DEX1_MAX_SLIDE_M, 0.0, DEX1_MAX_SLIDE_M))
            for j_idx, jid in enumerate(self.dex_joints[side]):
                self.mj_data.qpos[self.mj_model.jnt_qposadr[jid]] = (
                    self._hand_init[side][j_idx] if hand == "dex3" else slide_m
                )
        mujoco.mj_forward(self.mj_model, self.mj_data)

        # Latest LowCmd state (protected by lock)
        self._cmd_lock = threading.Lock()
        self._cmd_received = False
        self._cmd_modes = np.zeros(35, dtype=np.int32)
        self._cmd_q = np.zeros(35, dtype=np.float64)
        self._cmd_dq = np.zeros(35, dtype=np.float64)
        self._cmd_tau = np.zeros(35, dtype=np.float64)
        self._cmd_kp = np.zeros(35, dtype=np.float64)
        self._cmd_kd = np.zeros(35, dtype=np.float64)
        self._initial_q29 = np.array([self.mj_data.qpos[adr] for adr in self.slot_qpos_adr], dtype=np.float64)
        self._initial_grip = np.array(grip_q2, dtype=np.float64)

        self._stop_event = threading.Event()
        self._tick = 0

    def _on_lowcmd(self, msg) -> None:
        crc_calc = self._crc.Crc(msg)
        if int(msg.crc) != int(crc_calc):
            return
        with self._cmd_lock:
            for idx in range(min(35, len(msg.motor_cmd))):
                mc = msg.motor_cmd[idx]
                self._cmd_modes[idx] = int(mc.mode)
                self._cmd_q[idx] = float(mc.q)
                self._cmd_dq[idx] = float(mc.dq)
                self._cmd_tau[idx] = float(mc.tau)
                self._cmd_kp[idx] = float(mc.kp)
                self._cmd_kd[idx] = float(mc.kd)
            self._cmd_received = True

    def _setup_dds(self) -> None:
        from unitree_sdk2py.core.channel import (
            ChannelFactoryInitialize,
            ChannelPublisher,
            ChannelSubscriber,
        )
        from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowState_
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
        from unitree_sdk2py.utils.crc import CRC

        self._crc = CRC()
        ChannelFactoryInitialize(self.domain_id, self.interface)
        self._state_msg = unitree_hg_msg_dds__LowState_()
        self._state_msg.mode_pr = 0
        self._state_msg.mode_machine = MODE_MACHINE_ID
        self._state_pub = ChannelPublisher("rt/lowstate", LowState_)
        self._state_pub.Init()
        self._cmd_sub = ChannelSubscriber("rt/lowcmd", LowCmd_)
        self._cmd_sub.Init(self._on_lowcmd, 10)
        if self.hand == "dex3":
            from unitree_sdk2py.idl.default import unitree_hg_msg_dds__HandState_
            from unitree_sdk2py.idl.unitree_hg.msg.dds_ import HandCmd_, HandState_

            self._hand_state_msg, self._hand_pub, self._hand_sub = {}, {}, {}
            for side in ("left", "right"):
                self._hand_state_msg[side] = unitree_hg_msg_dds__HandState_()
                self._hand_pub[side] = ChannelPublisher(f"rt/dex3/{side}/state", HandState_)
                self._hand_pub[side].Init()
                self._hand_sub[side] = ChannelSubscriber(f"rt/dex3/{side}/cmd", HandCmd_)
                self._hand_sub[side].Init(lambda msg, side=side: self._on_handcmd(side, msg), 10)

    def _on_handcmd(self, side: str, msg) -> None:
        mc = msg.motor_cmd
        cmd = tuple(np.array([float(getattr(mc[i], k)) for i in range(7)]) for k in ("q", "kp", "kd"))
        with self._cmd_lock:
            self._hand_cmd[side] = cmd

    def _setup_zmq(self) -> None:
        self._zmq_ctx = zmq.Context()
        self._cfg_rep = self._zmq_ctx.socket(zmq.REP)
        self._cfg_rep.setsockopt(zmq.LINGER, 0)
        self._cfg_rep.bind(f"tcp://127.0.0.1:{self.camera_config_port}")

        self._cam_pubs = {}
        for cam_name, port in self.camera_ports.items():
            pub = self._zmq_ctx.socket(zmq.PUB)
            pub.setsockopt(zmq.LINGER, 0)
            pub.setsockopt(zmq.SNDHWM, 1)
            pub.bind(f"tcp://127.0.0.1:{port}")
            self._cam_pubs[cam_name] = pub

        self._cfg_thread = threading.Thread(target=self._serve_camera_config, daemon=True)
        self._cfg_thread.start()

    def _serve_camera_config(self) -> None:
        payload = {
            name: {"enable_zmq": True, "zmq_port": port, "image_shape": [480, 640, 3]}
            for name, port in self.camera_ports.items()
        }
        poller = zmq.Poller()
        poller.register(self._cfg_rep, zmq.POLLIN)
        while not self._stop_event.is_set():
            try:
                events = dict(poller.poll(100))
                if self._cfg_rep in events:
                    req = self._cfg_rep.recv()
                    if req == b"GET_DATA":
                        self._cfg_rep.send_json(payload)
                    else:
                        self._cfg_rep.send_json({"error": "unsupported request"})
            except zmq.ZMQError:
                break

    def _apply_control(self) -> None:
        with self._cmd_lock:
            modes = self._cmd_modes.copy()
            cmd_q = self._cmd_q.copy()
            cmd_dq = self._cmd_dq.copy()
            cmd_tau = self._cmd_tau.copy()
            cmd_kp = self._cmd_kp.copy()
            cmd_kd = self._cmd_kd.copy()

        # Slots 0..28 (legs 0..11, waist 12..14, arms 15..28)
        for slot in range(29):
            q = float(self.mj_data.qpos[self.slot_qpos_adr[slot]])
            dq = float(self.mj_data.qvel[self.slot_dof_adr[slot]])
            bias = float(self.mj_data.qfrc_bias[self.slot_dof_adr[slot]])
            if slot < 12 or modes[slot] == 0:
                # Hold non-enabled joints (legs, unactuated waist_roll slot 14, or pre-acquisition arms) stiffly
                kp_hold = 250.0 if slot < 15 else 120.0
                kd_hold = 6.0 if slot < 15 else 4.0
                tau = kp_hold * (self._initial_q29[slot] - q) - kd_hold * dq + bias
            else:
                # Execute actual LowCmd PD + RNEA gravity torque from G1DDSBackend!
                tau = cmd_kp[slot] * (cmd_q[slot] - q) + cmd_kd[slot] * (cmd_dq[slot] - dq) + cmd_tau[slot]
            self.mj_data.ctrl[self.slot_act_id[slot]] = tau

        if self.hand == "dex3":
            with self._cmd_lock:
                hand_cmd = dict(self._hand_cmd)
            for side in ("left", "right"):
                # Before the first HandCmd_ the hand holds its start pose.
                q_t, kp, kd = hand_cmd.get(side, (self._hand_init[side], np.full(7, 4.0), np.full(7, 0.2)))
                for i, (jid, aid) in enumerate(zip(self.dex_joints[side], self.dex_acts[side], strict=True)):
                    dof = self.mj_model.jnt_dofadr[jid]
                    q_f = float(self.mj_data.qpos[self.mj_model.jnt_qposadr[jid]])
                    self.mj_data.ctrl[aid] = (
                        kp[i] * (q_t[i] - q_f) - kd[i] * float(self.mj_data.qvel[dof]) + float(self.mj_data.qfrc_bias[dof])
                    )
            return

        # Dex1 internal grippers (slots 31 = left, 33 = right)
        # Convert native-unit PD gains (kp ~ 5 Nm/rad on leadscrew) to linear slide force (N/m):
        # gear_ratio = DEX1_MAX_NATIVE / DEX1_MAX_SLIDE_M ~= 133 rad/m -> linear stiffness >= 1500 N/m!
        for s_idx, (side, slot) in enumerate((("left", 31), ("right", 33))):
            target_native = cmd_q[slot] if modes[slot] == 1 else self._initial_grip[s_idx]
            kp_slide = max(1500.0, cmd_kp[slot] * 350.0) if modes[slot] == 1 else 1500.0
            kd_slide = max(25.0, cmd_kd[slot] * 500.0) if modes[slot] == 1 else 25.0
            target_slide = float(np.clip(target_native / DEX1_MAX_NATIVE * DEX1_MAX_SLIDE_M, 0.0, DEX1_MAX_SLIDE_M))
            for jid, aid in zip(self.dex_joints[side], self.dex_acts[side], strict=False):
                q_s = float(self.mj_data.qpos[self.mj_model.jnt_qposadr[jid]])
                dq_s = float(self.mj_data.qvel[self.mj_model.jnt_dofadr[jid]])
                bias_s = float(self.mj_data.qfrc_bias[self.mj_model.jnt_dofadr[jid]])
                self.mj_data.ctrl[aid] = kp_slide * (target_slide - q_s) - kd_slide * dq_s + bias_s

    def _publish_lowstate(self) -> None:
        self._tick = (self._tick + 1) & 0xFFFFFFFF
        self._state_msg.tick = self._tick
        self._state_msg.mode_machine = MODE_MACHINE_ID
        for slot in range(29):
            ms = self._state_msg.motor_state[slot]
            ms.mode = 1
            ms.q = float(self.mj_data.qpos[self.slot_qpos_adr[slot]])
            ms.dq = float(self.mj_data.qvel[self.slot_dof_adr[slot]])
            ms.tau_est = float(self.mj_data.ctrl[self.slot_act_id[slot]])
            ms.motorstate = 0

        for side in ("left", "right") if self.hand == "dex3" else ():
            for i, jid in enumerate(self.dex_joints[side]):
                ms = self._hand_state_msg[side].motor_state[i]
                ms.q = float(self.mj_data.qpos[self.mj_model.jnt_qposadr[jid]])
                ms.dq = float(self.mj_data.qvel[self.mj_model.jnt_dofadr[jid]])
            self._hand_pub[side].Write(self._hand_state_msg[side])

        for side, slot in () if self.hand == "dex3" else (("left", 31), ("right", 33)):
            jids = self.dex_joints[side]
            q_slide = 0.5 * sum(float(self.mj_data.qpos[self.mj_model.jnt_qposadr[j]]) for j in jids)
            dq_slide = 0.5 * sum(float(self.mj_data.qvel[self.mj_model.jnt_dofadr[j]]) for j in jids)
            ms = self._state_msg.motor_state[slot]
            ms.mode = 1
            ms.q = float(q_slide / DEX1_MAX_SLIDE_M * DEX1_MAX_NATIVE)
            ms.dq = float(dq_slide / DEX1_MAX_SLIDE_M * DEX1_MAX_NATIVE)
            ms.motorstate = 0

        self._state_msg.crc = self._crc.Crc(self._state_msg)
        self._state_pub.Write(self._state_msg)

    def run(self, max_seconds: float | None = None, ready_file: Path | None = None) -> dict:
        self._setup_dds()
        self._setup_zmq()

        cam_renderer = mujoco.Renderer(self.mj_model, height=480, width=640)
        vid_renderer = mujoco.Renderer(self.mj_model, height=720, width=1280) if self.record_video else None

        video_writer = None
        video_path = None
        if self.record_video and self.output_dir is not None:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            video_path = self.output_dir / "simulation_painting.mp4"
            video_writer = imageio.get_writer(
                str(video_path),
                fps=self.video_fps,
                codec="libx264",
                quality=8,
                macro_block_size=16,
            )

        viewer_ctx = None
        if self.use_viewer:
            from mujoco import viewer as mj_viewer

            viewer_ctx = mj_viewer.launch_passive(self.mj_model, self.mj_data)

        def _handle_sig(_sig, _frame):
            self._stop_event.set()

        prev_int = signal.signal(signal.SIGINT, _handle_sig)
        prev_term = signal.signal(signal.SIGTERM, _handle_sig)

        cam_every_steps = max(1, int(round(1.0 / (min(self.camera_fps, 5.0) * self.dt))))
        # Record 8 sim-fps video frames -> played back at 30 fps for a smooth ~3.75x sped-up demo video!
        vid_every_steps = max(50, int(round((1.0 / 8.0) / self.dt)))
        dds_every_steps = 2  # 500 Hz / 2 = 250 Hz LowState publish rate

        step_count = 0
        lag_s = 0.0  # wall time the physics fell behind and never caught up
        trace: list[np.ndarray] = []
        wall_start = time.monotonic()
        frames_written = 0

        try:
            # Publish a few initial states and camera frames before signaling ready
            for _ in range(15):
                self._apply_control()
                mujoco.mj_step(self.mj_model, self.mj_data)
                self._publish_lowstate()
            self._publish_cameras(cam_renderer)

            if ready_file is not None:
                ready_file.parent.mkdir(parents=True, exist_ok=True)
                ready_file.write_text(
                    json.dumps(
                        {
                            "ready": True,
                            "pid": os.getpid(),
                            "interface": self.interface,
                            "domain_id": self.domain_id,
                            "camera_config_port": self.camera_config_port,
                            "camera_ports": self.camera_ports,
                        },
                        indent=2,
                    )
                    + "\n",
                    encoding="utf-8",
                )

            while not self._stop_event.is_set():
                if viewer_ctx is not None and not viewer_ctx.is_running():
                    break
                if max_seconds is not None and (time.monotonic() - wall_start) >= max_seconds:
                    break

                self._apply_control()
                mujoco.mj_step(self.mj_model, self.mj_data)
                step_count += 1

                tip_world = self.mj_data.site_xpos[self.tip_site_id]
                tip_pelvis = tip_world - np.array([0.0, 0.0, PELVIS_WORLD_Z])
                # Pen: the ink flows only while the spring is pushed in, i.e. the ball presses on the paper.
                touching = None if self.pen_spring_adr is None else bool(self.mj_data.qpos[self.pen_spring_adr] > 3e-4)
                self.canvas.step(tip_pelvis, self.dt, self.mj_data.time, touching)
                if step_count % 10 == 0:  # 50 Hz diagnostic trace: time, tip xyz (pelvis), arm cmd q, arm q
                    with self._cmd_lock:
                        cmd_arm = self._cmd_q[15:29].copy()
                    arm_q = [self.mj_data.qpos[adr] for adr in self.slot_qpos_adr[15:29]]
                    trace.append(np.r_[self.mj_data.time, tip_pelvis, cmd_arm, arm_q])

                if step_count % dds_every_steps == 0:
                    self._publish_lowstate()

                if step_count % cam_every_steps == 0:
                    self._publish_cameras(cam_renderer)

                if video_writer is not None and step_count % vid_every_steps == 0:
                    frame = self._render_composite_frame(vid_renderer)
                    video_writer.append_data(frame)
                    frames_written += 1

                if viewer_ctx is not None and step_count % 16 == 0:
                    viewer_ctx.sync()

                # Pace simulation relative to wall clock (divided by speedup)
                target_wall = wall_start + (step_count * self.dt) / self.speedup
                sleep_s = target_wall - time.monotonic()
                if sleep_s > 0.0005:
                    time.sleep(sleep_s)
                elif sleep_s < -0.05:
                    # Resync immediately after any EGL render frame so physics never bursts ahead of DDS!
                    lag_s += -sleep_s
                    wall_start = time.monotonic() - (step_count * self.dt) / self.speedup

        finally:
            signal.signal(signal.SIGINT, prev_int)
            signal.signal(signal.SIGTERM, prev_term)
            self._stop_event.set()

            summary = {
                "sim_time_s": round(float(self.mj_data.time), 3),
                "wall_time_s": round(time.monotonic() - wall_start, 3),
                "lag_s": round(lag_s, 3),  # large value = the run was slower than the requested speed
                "steps": step_count,
                "video_frames": frames_written,
                "stroke_pixels_drawn": self.canvas.stroke_pixels_drawn,
                "load_events": self.canvas.load_events,
                "wash_events": self.canvas.wash_events,
            }

            if self.output_dir is not None:
                self.output_dir.mkdir(parents=True, exist_ok=True)
                canvas_png = self.output_dir / "painted_canvas.png"
                self.canvas.save_png(canvas_png)
                summary["painted_canvas_png"] = str(canvas_png)
                np.save(self.output_dir / "trace.npy", np.array(trace))
                (self.output_dir / "deposits.json").write_text(json.dumps(self.canvas.deposits), encoding="utf-8")

                # Save final camera snapshots
                self._upload_canvas_if_dirty(cam_renderer)
                for cam_name in ("overview_camera", "head_camera", "right_wrist_camera", "canvas_top_camera"):
                    cam_renderer.update_scene(self.mj_data, camera=cam_name)
                    self._upload_canvas(cam_renderer)
                    rgb = cam_renderer.render()
                    snap_path = self.output_dir / f"final_{cam_name}.png"
                    cv2.imwrite(str(snap_path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                if video_path is not None:
                    summary["video_mp4"] = str(video_path)
                (self.output_dir / "sim_summary.json").write_text(
                    json.dumps(summary, indent=2) + "\n", encoding="utf-8"
                )

            if video_writer is not None:
                video_writer.close()
            if vid_renderer is not None:
                vid_renderer.close()
            cam_renderer.close()
            if viewer_ctx is not None:
                viewer_ctx.close()
            for pub in self._cam_pubs.values():
                pub.close(linger=0)
            self._cfg_rep.close(linger=0)
            self._zmq_ctx.term()

        return summary

    def _upload_canvas(self, renderer: mujoco.Renderer) -> None:
        mujoco.mjr_uploadTexture(self.mj_model, renderer._mjr_context, self.canvas.tex_id)

    def _upload_canvas_if_dirty(self, renderer: mujoco.Renderer) -> None:
        if self.canvas.dirty:
            self._upload_canvas(renderer)
            self.canvas.dirty = False

    def _publish_cameras(self, renderer: mujoco.Renderer) -> None:
        need_upload = self.canvas.dirty
        for idx, (cam_name, pub) in enumerate(self._cam_pubs.items()):
            renderer.update_scene(self.mj_data, camera=cam_name)
            if idx == 0 and need_upload:
                self._upload_canvas(renderer)
                self.canvas.dirty = False
            rgb = renderer.render()
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            ok, jpg = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
            if ok:
                pub.send(jpg.tobytes(), flags=zmq.NOBLOCK)

    def _render_composite_frame(self, vid_renderer: mujoco.Renderer) -> np.ndarray:
        """Render 1280x720 overview with live picture-in-picture top-down canvas inset."""
        vid_renderer.update_scene(self.mj_data, camera="overview_camera")
        self._upload_canvas(vid_renderer)
        main_rgb = vid_renderer.render().copy()

        # Inset: crisp live canvas texture (resized to 330x220) in top-right corner
        inset_w, inset_h = 330, 220
        canvas_small = cv2.resize(self.canvas.tex_rgb, (inset_w, inset_h), interpolation=cv2.INTER_AREA)
        x0, y0 = 1280 - inset_w - 20, 20
        cv2.rectangle(main_rgb, (x0 - 4, y0 - 26), (x0 + inset_w + 4, y0 + inset_h + 4), (28, 30, 34), -1)
        main_rgb[y0 : y0 + inset_h, x0 : x0 + inset_w] = canvas_small
        color_label = self.canvas.loaded_color or "clean"
        cv2.putText(
            main_rgb,
            f"Live Canvas | Brush: {color_label} | t={self.mj_data.time:.1f}s",
            (x0 + 4, y0 - 7),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (240, 240, 245),
            1,
            cv2.LINE_AA,
        )
        return main_rgb


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interface", default="lo", help="DDS network interface (default: lo)")
    parser.add_argument("--domain-id", type=int, default=0, help="DDS domain ID (default: 0)")
    parser.add_argument("--camera-config-port", type=int, default=60000)
    parser.add_argument("--head-port", type=int, default=55555)
    parser.add_argument("--left-wrist-port", type=int, default=55556)
    parser.add_argument("--right-wrist-port", type=int, default=55557)
    parser.add_argument("--output-dir", type=Path, help="Directory for MP4 video and canvas PNG")
    parser.add_argument("--no-video", action="store_true", help="Disable MP4 recording")
    parser.add_argument("--viewer", action="store_true", help="Open interactive MuJoCo GUI viewer")
    parser.add_argument("--speedup", type=float, default=1.0, help="Physics clock speedup factor")
    parser.add_argument("--max-seconds", type=float, default=None, help="Optional wall-clock timeout")
    parser.add_argument("--ready-file", type=Path, default=None, help="Write JSON when DDS & ZMQ are ready")
    parser.add_argument("--hand", choices=("dex1", "dex3"), default="dex1", help="dex1 = Dex1 + brush, dex3 = Dex3 + pen")
    args = parser.parse_args(argv)

    if args.viewer:
        os.environ["MUJOCO_GL"] = "glfw"

    sim = G1PaintMuJoCoSim(
        interface=args.interface,
        domain_id=args.domain_id,
        camera_config_port=args.camera_config_port,
        head_port=args.head_port,
        left_wrist_port=args.left_wrist_port,
        right_wrist_port=args.right_wrist_port,
        output_dir=args.output_dir,
        record_video=not args.no_video,
        use_viewer=args.viewer,
        speedup=args.speedup,
        hand=args.hand,
    )
    summary = sim.run(max_seconds=args.max_seconds, ready_file=args.ready_file)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
