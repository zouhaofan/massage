#!/usr/bin/env bash
set -e
cd "$(dirname "${BASH_SOURCE[0]}")"
source /opt/ros/humble/setup.bash
source robots/fairino/fairino_ros2/frcobot_ros2-master/install/setup.bash
export BACK_LOCK_HORIZONTAL=0
exec env/.venv/bin/python tools/dmd_bak_gui_worker.py "$@"
