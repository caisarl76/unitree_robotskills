"""Arm tools for the standing robot (`control_interface: wbc`): move between postures without
a jump, find the table height by touch, and an in-air arm check.

    python -m skills.g1d_draw.src.standing move       --config C --grip L R --to '[q14, ...]'
    python -m skills.g1d_draw.src.standing find-table --config C --grip L R --above '[q14]'
    python -m skills.g1d_draw.src.standing air-check  --config C --grip L R --rest '[q14]'

Every motion starts from the posture that the robot has now. Paths are minimum-jerk in joint
space: speed and acceleration are zero at both ends. Ctrl-C stops the arms where they are; WBC
keeps holding the last goal. The last line printed is a JSON result.
"""

from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np

from .config import load_config
from .g1 import make_backend
from .kinematics import PinocchioKinematics


def min_jerk_path(start, target, peak_speed_rad_s, hz):
    """Joint waypoints from start to target with zero speed and acceleration at both ends."""
    start, target = np.asarray(start, dtype=float), np.asarray(target, dtype=float)
    duration = max(0.5, 1.875 * float(np.max(np.abs(target - start))) / peak_speed_rad_s)  # 1.875 = peak / mean speed
    s = np.arange(1, math.ceil(duration * hz) + 1) / math.ceil(duration * hz)
    return start + np.outer(10 * s**3 - 15 * s**4 + 6 * s**5, target - start)


class Arms:
    """A connected, acquired backend that starts from the measured posture."""

    def __init__(self, config: dict, grip_q2):
        self.kinematics = PinocchioKinematics(config)
        self.backend = make_backend(config)
        self.hz = float(config["motion"]["command_hz"])
        self.speed = 0.9 * float(config["motion"]["max_speed_rad_s"])  # below the backend's own rate limit
        self.arrival = float(config["motion"]["arrival_tolerance_rad"])
        self.grip = grip_q2
        self.max_error = 0.0

    def inside(self, q14):
        """A measured posture can be a hair outside a URDF limit; FK and gravity refuse that."""
        return np.clip(q14, self.kinematics.lower, self.kinematics.upper)

    def __enter__(self):
        self.backend.connect()
        state = self.backend.read()
        self.start = self.q = self.inside(state["q14"])
        self.backend.acquire(self.grip, state["waist_q3"], self.kinematics.gravity(self.q))
        return self

    def __exit__(self, kind, _error, _trace):
        if kind is not None:
            try:
                self.backend.hold()  # stop where the arms are
            except BaseException:
                pass
        self.backend.close()

    def measured(self):
        health = self.backend.health()
        if health["fault"]:
            raise RuntimeError(f"device fault: {health['fault']}")
        return self.inside(self.backend.read()["q14"])

    def command(self, q14):
        self.backend.command(q14, self.kinematics.gravity(q14))
        time.sleep(1.0 / self.hz)
        self.q = np.asarray(q14, dtype=float)
        self.max_error = max(self.max_error, float(np.max(np.abs(self.measured() - self.q))))

    def move_to(self, target_q14, speed=None):
        for q in min_jerk_path(self.q, target_q14, speed or self.speed, self.hz):
            self.command(q)
        deadline = time.monotonic() + 5.0
        while np.max(np.abs(self.measured() - self.q)) > self.arrival:
            if time.monotonic() > deadline:
                raise RuntimeError("the arms did not arrive at the posture")
            time.sleep(1.0 / self.hz)

    def move_tool(self, base_q14, hand, shift_xyz, speed_m_s):
        """Straight tool move: from the tool pose of `base_q14` shifted as it is now, to `shift_xyz`."""
        here = self.kinematics.fk(self.q, hand)[:3, 3] - self.kinematics.fk(base_q14, hand)[:3, 3]
        shift = np.asarray(shift_xyz, dtype=float)
        steps = max(2, math.ceil(1.875 * float(np.linalg.norm(shift - here)) / speed_m_s * self.hz))
        for s in np.arange(1, steps + 1) / steps:
            delta = np.eye(4)
            delta[:3, 3] = here + (10 * s**3 - 15 * s**4 + 6 * s**5) * (shift - here)
            q, left_over = self.kinematics.shift_base(base_q14, delta, hand)
            if left_over > 1e-3:
                raise RuntimeError(f"the arm cannot reach the tool move: {left_over * 1000:.1f} mm short")
            self.command(q)


def find_table(arms: Arms, hand: str, *, tool_give_m=0.0, speed_m_s=0.005, max_travel_m=0.10, stall_m=0.003):
    """Lower the tool straight down from the posture of now until the table stops it.

    Returns the height of the surface (frame of the plan, metres). No force sensor is used: the
    arm is soft, so when the tool can go no further the measured tool height stays behind the
    commanded one. The stop is at `stall_m` more than the normal lag, which is a push of a few
    newtons. `tool_give_m`: how far the tool tip sits above the tool point when the tool is
    pushed in all the way (a spring pen: travel - preload; a rigid tool: 0).
    """
    above = arms.q.copy()
    z0 = arms.kinematics.fk(above, hand)[2, 3]
    normal_lag, travel, surface, history = [], 0.0, None, []
    while travel < max_travel_m:
        travel += speed_m_s / arms.hz
        delta = np.eye(4)
        delta[2, 3] = -travel
        q, left_over = arms.kinematics.shift_base(above, delta, hand)
        if left_over > 1e-3:
            break
        arms.command(q)
        tool_z = arms.kinematics.fk(arms.measured(), hand)[2, 3]
        lag = tool_z - (z0 - travel)
        if travel < 0.01:
            normal_lag.append(lag)  # the first 10 mm are in the air
            continue
        history.append((lag - float(np.median(normal_lag)), tool_z))
        if history[-1][0] > stall_m:
            # The tool stopped earlier than now: take the height where it began to stay behind
            # (a quarter of the limit). The push since then bends the arm and the tool mount.
            began = max(i for i, (extra, _) in enumerate(history) if extra <= stall_m / 4) if history[0][0] <= stall_m / 4 else 0
            surface = history[began][1] + tool_give_m
            break
    arms.move_tool(above, hand, (0.0, 0.0, 0.0), 0.03)
    if surface is None:
        raise RuntimeError(f"no surface within {travel * 1000:.0f} mm below the start posture")
    return {"surface_z_m": float(surface), "start_tool_z_m": float(z0), "travel_m": float(travel)}


def air_check(arms: Arms, hand: str, rest_q14):
    """Start posture -> rest posture -> a 60 x 40 mm rectangle and a 30 mm dip in the air -> back."""
    arms.move_to(rest_q14)
    for shift in ((0.04, 0, 0), (0.04, -0.06, 0), (0, -0.06, 0), (0, 0, 0), (0, 0, -0.03), (0, 0, 0)):
        arms.move_tool(rest_q14, hand, shift, 0.03)
    arms.move_to(arms.start)
    return {}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("move", "find-table", "air-check"))
    parser.add_argument("--config", required=True)
    parser.add_argument("--grip", type=float, nargs=2, required=True, metavar=("LEFT", "RIGHT"),
                        help="hand targets as in a job (0 = open, 5.45 = closed); the hands must be there already")
    parser.add_argument("--hand", choices=("left", "right"), default="right")
    parser.add_argument("--to", type=json.loads, help="move: JSON list of q14 postures, in order")
    parser.add_argument("--above", type=json.loads, help="find-table: JSON q14 with the tool above the table")
    parser.add_argument("--tool-give-m", type=float, default=0.0)
    parser.add_argument("--rest", type=json.loads, help="air-check: JSON q14 of the rest posture")
    parser.add_argument("--yes", action="store_true", help="air-check: do not ask before the arms move")
    args = parser.parse_args(argv)
    arms = Arms(load_config(args.config), args.grip)
    with arms:
        result = {"start_q14": arms.start.tolist()}
        if args.command == "air-check" and not args.yes:
            print("Arm posture now (rad):", np.round(arms.start, 3).tolist())
            if input("The arms will move to the rest posture, draw in the air, and come back. Type go: ").strip() != "go":
                print(json.dumps({"ok": False, "reason": "not confirmed"}))
                return 1
        try:
            if args.command == "move":
                for target in args.to:
                    arms.move_to(target)
            elif args.command == "find-table":
                arms.move_to(args.above)
                result.update(find_table(arms, args.hand, tool_give_m=args.tool_give_m))
                arms.move_to(arms.start)
            else:
                result.update(air_check(arms, args.hand, args.rest))
        except KeyboardInterrupt:
            arms.backend.hold()
            print(json.dumps({"ok": False, "reason": "stopped by the operator; the arms hold their posture"}))
            return 1
        health = arms.backend.health()
        result.update(ok=True, max_tracking_error_rad=round(arms.max_error, 4),
                      takeover_step_rad=health["acquisition"].get("takeover_step_rad"))
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
