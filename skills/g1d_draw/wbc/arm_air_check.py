"""In-air arm check for the real standing G1 Edu. No table, no pen, no tags.

Start decoupled WBC first (decoupled_wbc/control/main/teleop/run_g1_control_loop.py), with the
robot standing and the leg policy on. Then run scripts/standing_arm_check.sh on the same
computer. The arms go from the posture they have -> the g1d_draw rest posture -> a 60 x 40 mm
rectangle and a 30 mm dip in the air -> back to the first posture. Ctrl-C stops the arms where
they are.

This sends joint-angle goals on ControlPolicy/upper_body_pose. That is the input of decoupled
WBC. SONIC (gear_sonic_deploy) listens on the same topic name for a different message; do not
run this while SONIC listens.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from skills.g1d_draw.mujoco_sim.run_wbc_pen_demo import SKILL, standing_task
from skills.g1d_draw.src import standing


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--interface", required=True, help="network interface to the robot, e.g. enp4s0 (lo = simulation)")
    parser.add_argument("--domain-id", type=int, default=0, help="DDS domain of rt/lowstate (robot: 0)")
    parser.add_argument("--workspace", type=Path, default=SKILL / "local/real_air_check")
    parser.add_argument("--grip", type=float, nargs=2, default=[0.0, 0.0], metavar=("LEFT", "RIGHT"),
                        help="hand targets; default: both hands open, as WBC starts them")
    parser.add_argument("--yes", action="store_true", help="do not ask before the arms move")
    args = parser.parse_args(argv)
    # A new task folder for every run: init-task refuses a folder that exists, and nothing is deleted.
    task_dir = args.workspace.expanduser().resolve() / time.strftime("task-%Y%m%d-%H%M%S")
    task_dir.parent.mkdir(parents=True, exist_ok=True)
    meta, _ = standing_task(task_dir, args.interface, args.domain_id, base_tracking=False)
    return standing.main(["air-check", "--config", str(task_dir / "device_free.json"), "--grip", *map(str, args.grip),
                          "--rest", json.dumps(meta["rest_q14"]), *(["--yes"] if args.yes else [])])


if __name__ == "__main__":
    raise SystemExit(main())
