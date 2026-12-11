"""Standing G1 Edu transport: arm goals go to decoupled WBC, which owns every motor.

This backend reads state from DDS (`rt/lowstate`, Dex3 hand state) like `G1DDSBackend`, but it
never publishes `rt/lowcmd` or a hand command. A second `rt/lowcmd` writer would fight the
leg balance policy. Arm and hand targets are sent as an upper-body goal on the ROS 2 topic
that `decoupled_wbc/control/main/teleop/run_g1_control_loop.py` reads.

Limits of this transport:
  - WBC takes positions only and adds no gravity torque, so the arms sag by torque / kp.
    Each goal is shifted by gravity_torque / `wbc.arm_kp` to cancel that sag.
  - WBC owns the waist (run it with `enable_waist=False`). The waist target of a job is not
    commanded and the waist is not watched.
  - `target_time` uses `time.monotonic()`, so this process must run on the same computer as
    the WBC control loop.
  - The hands must already be at the grip targets (WBC or the operator closes them).
  - The arm gains of WBC are soft. A slow integrator (`wbc.arm_trim_*`) moves each goal until the
    measured joint matches the joint that g1d_draw sent.
  - Take-over without a jump: this backend reads the arm command that WBC sends now
    (`rt/lowcmd`, read only) and starts its own goals from exactly that command. Without it the
    first goal would be "measured posture + computed sag", which moved the arm by up to 0.02 rad.

Base tracking (`device.wbc.base_tracking`): the standing robot drifts over the floor, so the
plan's base frame moves against the paper. With a measured pose of the torso in the station
frame, this backend moves the drawing arm so the tool stays where the plan put it. The rest
of g1d_draw sees a robot whose base does not move: arm goals go out shifted, and measured arm
joints come back with the shift taken out.
"""

from __future__ import annotations

import threading
import time

import numpy as np

from .g1 import ARM_SLOTS, SIDES, G1DDSBackend, _vector
from .kinematics import ARM_JOINT_NAMES, PinocchioKinematics

_FINGERS_WBC = ("index_0", "index_1", "middle_0", "middle_1", "thumb_0", "thumb_1", "thumb_2")
# Hand motor order that decoupled WBC uses on DDS (g1_supplemental_info.py), both sides.
_FINGERS_DDS = ("thumb_0", "thumb_1", "thumb_2", "index_0", "index_1", "middle_0", "middle_1")
# Order of `target_upper_body_pose` with waist_location="lower_body" (28 values).
WBC_UPPER_BODY_JOINTS = tuple(
    name
    for side_index, side in enumerate(SIDES)
    for name in (
        *ARM_JOINT_NAMES[side_index * 7 : side_index * 7 + 7],
        *(f"{side}_hand_{finger}_joint" for finger in _FINGERS_WBC),
    )
)


def pack_goal(pose, target_time):
    """Encode one goal like decoupled_wbc ROSMsgPublisher (msgpack + msgpack_numpy array)."""
    import msgpack

    pose = np.asarray(pose, dtype=np.float64)
    array = {b"nd": True, b"type": pose.dtype.str, b"kind": b"", b"shape": pose.shape, b"data": pose.tobytes()}
    return msgpack.packb({"target_upper_body_pose": array, "target_time": float(target_time)})


class G1WBCBackend(G1DDSBackend):
    def __init__(self, config: dict):
        super().__init__(config)
        if not self._dex3:
            raise ValueError("control_interface wbc needs gripper_interface dex3")
        self._wbc = self.device["wbc"]
        # WBC turns the waist against the pelvis to keep the torso direction (0.1 rad seen in
        # simulation), so a waist drift limit would only stop good runs.
        self.motion["waist_tolerance_rad"] = float("inf")
        self._ros = None
        self._trim = np.zeros(14)
        self._wbc_command = None  # (arm command of WBC from rt/lowcmd, monotonic receive time)
        self._trim_mask = np.repeat([side in self._wbc["arm_trim_hands"] for side in SIDES], 7)
        self._track = self._wbc["base_tracking"]
        if self._track:
            self._kinematics = PinocchioKinematics(self.config)
            self._torso_in_base = self._kinematics.frame_pose(self._track["frame"])
            self._torso_pose = None  # (torso in station 4x4, monotonic receive time)
            self._shift, self._shift_time = None, None  # filtered correction as an se3 vector
            self._wire_q = None  # last shifted arm goal
            self._track_stats = {"max_shift_m": 0.0, "max_turn_rad": 0.0, "max_left_over_m": 0.0}

    def _receive(self, name, message):
        if name != "wbc_command":
            return super()._receive(name, message)
        try:
            self._wbc_command = (_vector([message.motor_cmd[i].q for i in ARM_SLOTS], 14, "WBC arm command"),
                                 time.monotonic())
        except BaseException:  # a bad sample only means: no take-over reference from this message
            pass

    def _on_torso_pose(self, message):
        import pinocchio as pin

        p, o = message.pose.position, message.pose.orientation
        pose = np.eye(4)
        pose[:3, :3] = pin.Quaternion(o.w, o.x, o.y, o.z).normalized().toRotationMatrix()
        pose[:3, 3] = (p.x, p.y, p.z)
        if np.isfinite(pose).all():
            self._torso_pose = (pose, time.monotonic())

    def _base_shift(self):
        """Transform that moves a planned tool pose (base frame) to where the base is now."""
        import pinocchio as pin

        if self._torso_pose is None:
            raise RuntimeError("no torso pose was received for base tracking")
        pose, received = self._torso_pose
        now = time.monotonic()
        if now - received > float(self._track["timeout_s"]):
            raise RuntimeError(f"torso pose for base tracking is {now - received:.2f} s old")
        # The plan assumes base frame == station frame. base-in-station = torso-in-station * torso-in-base^-1.
        raw = pin.log6(pin.SE3(self._torso_in_base @ np.linalg.inv(pose))).vector
        shift_m, turn_rad = float(np.linalg.norm(raw[:3])), float(np.linalg.norm(raw[3:]))
        if shift_m > self._track["max_shift_m"] or turn_rad > self._track["max_turn_rad"]:
            raise RuntimeError(f"base moved too far to follow: {shift_m:.3f} m, {turn_rad:.3f} rad")
        if self._shift is None or not self._track["filter_s"]:
            self._shift = raw
        else:
            self._shift += (1.0 - np.exp(-(now - self._shift_time) / self._track["filter_s"])) * (raw - self._shift)
        self._shift_time = now
        stats = self._track_stats
        stats["max_shift_m"], stats["max_turn_rad"] = max(stats["max_shift_m"], shift_m), max(stats["max_turn_rad"], turn_rad)
        return pin.exp6(self._shift).homogeneous

    def _snapshot_locked(self):
        state = super()._snapshot_locked()
        if self._track:  # report the arm as the plan sees it: on a base that does not move
            state["q14"], _ = self._kinematics.shift_base(
                state["q14"], np.linalg.inv(self._base_shift()), self._track["hand"]
            )
        return state

    def _start_ros(self):
        import rclpy
        from rclpy.executors import SingleThreadedExecutor

        context = rclpy.Context()
        rclpy.init(context=context)
        node = rclpy.create_node("g1d_draw_wbc_goal", context=context)
        self._ros = {"context": context, "node": node}
        if self._track:
            from geometry_msgs.msg import PoseStamped

            node.create_subscription(PoseStamped, self._track["topic"], self._on_torso_pose, 1)
            executor = SingleThreadedExecutor(context=context)
            executor.add_node(node)
            self._ros["executor"] = executor
            self._ros["thread"] = threading.Thread(target=executor.spin, name="g1-wbc-torso-pose", daemon=True)
            self._ros["thread"].start()

    def connect(self):
        """DDS state as in the parent. With base tracking, also await the first torso pose."""
        super().connect()
        try:
            self._subscribe(self.device["lowcmd_topic"], self._sdk.LowCmd, "wbc_command")  # read only
            if not self._track:
                return
            self._start_ros()
            deadline = time.monotonic() + float(self.motion["connect_timeout_s"])
            while self._torso_pose is None:
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"timed out awaiting a torso pose on {self._track['topic']}")
                time.sleep(0.01)
        except BaseException:
            self.close()
            raise

    def health(self):
        result = super().health()
        if self._track:
            result["base_tracking"] = dict(self._track_stats)
        return result

    def _upper_body_pose(self, q14):
        values = dict(zip(ARM_JOINT_NAMES, q14, strict=True))
        for index, side in enumerate(SIDES):
            spec = self.device["dex3_hands"][side]
            open_q7, close_q7 = np.asarray(spec["open_q7"]), np.asarray(spec["close_q7"])
            alpha = float(np.clip(self._grip_target[index] / 5.45, 0.0, 1.0))
            for finger, q in zip(_FINGERS_DDS, open_q7 + alpha * (close_q7 - open_q7), strict=True):
                values[f"{side}_hand_{finger}_joint"] = float(q)
        return np.array([values[name] for name in WBC_UPPER_BODY_JOINTS])

    def acquire(self, grip_q2, waist_q3, tau14):
        """Start sending goals from the measured arm posture. `waist_q3` is not commanded."""
        grip = _vector(grip_q2, 2, "gripper target")
        tau = _vector(tau14, 14, "arm feedforward torque")
        with self._lock:
            if self._acquired or self._acquiring or self._stopped or self._closed:
                raise RuntimeError("backend is already acquired, acquiring, closed or stopped")
            self._acquiring = True
        try:
            from std_msgs.msg import ByteMultiArray

            if self._ros is None:
                self._start_ros()
            self._ros["publisher"] = self._ros["node"].create_publisher(ByteMultiArray, self._wbc["goal_topic"], 1)
            self._ros["message"] = ByteMultiArray
            with self._lock:
                state = self.read()
                if np.max(np.abs(state["grip_q2"] - grip)) > self.motion["grip_tolerance"]:
                    raise ValueError("measured grippers differ from acquisition targets")
                self._grip_target = grip
                self._waist_target = state["waist_q3"].copy()
                self._mode_machine = self._samples["arm"]["mode_machine"]
                self._initial_q, self._initial_tau = state["q14"].copy(), tau.copy()
                self._target_q, self._target_tau = self._initial_q.copy(), tau.copy()
                # Start from the command that WBC holds now, so the first goal moves nothing.
                first = self._initial_q
                if self._track:
                    first = self._kinematics.shift_base(first, self._base_shift(), self._track["hand"])[0]
                first = first + tau / np.asarray(self._wbc["arm_kp"])
                deadline = time.monotonic() + 0.5
                while self._wbc_command is None and time.monotonic() < deadline:
                    time.sleep(0.01)
                held, step = self._wbc_command, None
                if held is not None and time.monotonic() - held[1] <= self._timeout:
                    limit = float(self._wbc["arm_trim_limit_rad"])
                    self._trim = np.clip(held[0] - first, -limit, limit)
                    step = float(np.max(np.abs(held[0] - first - self._trim)))
                self._acquisition = {
                    "takeover_step_rad": step,  # None: no WBC command was seen; the first goal is an estimate
                    "initial_q14": state["q14"].tolist(),
                    "latest_q14": state["q14"].tolist(),
                    "max_arm_delta_rad": 0.0,
                    "rebase_accepted": True,
                    "transport": "decoupled_wbc",
                    "base_tracking": bool(self._track),
                    "waist_at_acquisition_q3": state["waist_q3"].tolist(),
                }
                self._acquired, self._acquiring = True, False
                self._thread = threading.Thread(
                    target=self._publish_loop, name="g1-wbc-goal-publisher", daemon=True
                )
                self._thread.start()
        except BaseException:
            self.close()
            raise

    def _publish_once(self):
        with self._lock:
            if self._shutdown.is_set():
                return
            state = None
            try:
                state = self._snapshot_locked()
                self._check_tracking_locked(state, time.monotonic())
            except BaseException as exc:
                self._fault_locked(exc)
            if self._last_sent_q is None and self._fault is not None:
                return
            if self._last_sent_q is None:
                q = self._initial_q.copy()
            elif self._stopped:
                q = self._last_sent_q.copy()
            else:
                increment = float(self.motion["max_speed_rad_s"]) * self._period
                delta = self._target_q - self._last_sent_q
                q = self._last_sent_q + delta / max(1.0, float(np.max(np.abs(delta))) / increment)
            if state is not None and self._last_sent_q is not None:
                speed = float(np.max(np.abs(q - self._last_sent_q))) / self._period
                if speed <= float(self._wbc["arm_trim_max_speed_rad_s"]):
                    limit = float(self._wbc["arm_trim_limit_rad"])
                    step = float(self._wbc["arm_trim_gain_per_s"]) * self._period
                    error = (self._last_sent_q - state["q14"]) * self._trim_mask
                    self._trim = np.clip(self._trim + step * error, -limit, limit)
            # An arm without the trim keeps its take-over offset only for a moment (2 s).
            self._trim = np.where(self._trim_mask, self._trim, self._trim * (1.0 - self._period / 2.0))
            wire = q
            if self._track:
                try:
                    wire, left_over = self._kinematics.shift_base(q, self._base_shift(), self._track["hand"])
                    self._track_stats["max_left_over_m"] = max(self._track_stats["max_left_over_m"], left_over)
                    if left_over > self._track["max_left_over_m"]:  # never send a posture that missed its target
                        raise RuntimeError(f"arm cannot follow the base: tool would miss by {left_over:.4f} m")
                    self._wire_q = wire
                except BaseException as exc:  # no usable pose: stop the job, keep the arm where it is
                    self._fault_locked(exc)
                    wire = q if self._wire_q is None else self._wire_q
            sag = self._target_tau / np.asarray(self._wbc["arm_kp"])
            payload = pack_goal(
                self._upper_body_pose(wire + sag + self._trim), time.monotonic() + float(self._wbc["goal_horizon_s"])
            )
            message = self._ros["message"]()
            message.data = tuple(bytes([b]) for b in payload)
            self._ros["publisher"].publish(message)
            self._last_sent_q, self._last_sent_tau = q.copy(), self._target_tau.copy()
            self._last_publish = time.monotonic()

    def close(self):
        """Stop sending goals. WBC keeps the last goal; nothing here powers down a motor."""
        super().close()
        ros, self._ros = self._ros, None
        if ros is not None:
            try:
                if "executor" in ros:
                    # Join the spin thread: a process that exits while it still runs aborts (SIGABRT).
                    ros["executor"].shutdown(timeout_sec=1.0)
                    ros["thread"].join(timeout=2.0)
                ros["node"].destroy_node()
                ros["context"].try_shutdown()
            except BaseException as exc:
                self._close_errors.append(f"{type(exc).__name__}: {exc}")
