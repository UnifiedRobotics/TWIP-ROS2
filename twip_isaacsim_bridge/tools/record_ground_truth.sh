#!/usr/bin/env bash
# Records the topics needed to evaluate the state estimator against simulator ground truth.
# Run while `ros2 launch twip bringup.launch.py use_sim_time:=true sim_config:=<config>` is up,
# with joint_state_bridge.publish_odom: true in that config (adds /ground_truth/odom).
#   tools/record_ground_truth.sh [output_dir]
# Then: python3 twip_state_estimator/tools/replay_estimator.py <output_dir>
set -euo pipefail
out="${1:-twip_gt_$(date +%Y%m%d_%H%M%S)}"
exec ros2 bag record -o "$out" /clock /imu /joint_states /ground_truth/odom /body_states /joint_commands
