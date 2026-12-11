#!/usr/bin/env bash
# In-air arm check for the real standing G1 Edu (see wbc/arm_air_check.py).
#   1. Start decoupled WBC; the robot stands, the leg policy is on. NOT SONIC.
#   2. On the same computer:  scripts/standing_arm_check.sh --interface <NIC to the robot>
# ROS_DOMAIN_ID must be the one that WBC uses. Ctrl-C stops the arms where they are.
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
unset LD_LIBRARY_PATH PYTHONPATH  # a conda environment in these breaks rclpy
source /opt/ros/humble/setup.bash
set -euo pipefail
cd "$REPO"
PYTHONPATH="$REPO:${PYTHONPATH:-}" exec skills/g1d_draw/.venv/bin/python -m skills.g1d_draw.wbc.arm_air_check "$@"
