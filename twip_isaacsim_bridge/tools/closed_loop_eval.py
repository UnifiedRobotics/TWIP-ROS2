#!/usr/bin/env python3
"""Closed-loop check of the sim stack against simulator ground truth.

Run while `ros2 launch twip bringup.launch.py use_sim_time:=true sim_config:=<config>` is up
with joint_state_bridge.publish_odom: true (adds /ground_truth/odom). Waits for /body_states,
holds a zero command for --hold seconds, then drives forward at --speed m/s for --drive seconds
(publishing /cmd_vel_joy), and reports:

  * when the policy stopped (all-zero /joint_commands) and whether the robot was really
    falling then (true tilt) or the /imu orientation tripped the fall check (false fall)
  * max true tilt, RMS / max /imu tilt error while up, forward distance (ground truth)

    python3 tools/closed_loop_eval.py [--hold 10] [--drive 20] [--speed 0.3]
"""

import argparse
import math
import time

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import Imu, JointState
from twip_msgs.msg import StateEstimate


def tilt_deg(q):
    return math.degrees(math.acos(max(-1.0, min(1.0, 1.0 - 2.0 * (q.x * q.x + q.y * q.y)))))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hold", type=float, default=10.0)
    ap.add_argument("--drive", type=float, default=20.0)
    ap.add_argument("--speed", type=float, default=0.3)
    ap.add_argument("--startup-timeout", type=float, default=300.0)
    args = ap.parse_args()

    rclpy.init()
    node = Node("closed_loop_eval", parameter_overrides=[rclpy.parameter.Parameter("use_sim_time", value=True)])
    s = {"true_tilt": None, "pos": None, "start_pos": None, "errs": [], "true_max": 0.0,
         "stopped_at": None, "tilt_at_stop": None, "nonzero_seen": False, "zero_run": 0, "t0": None}

    def on_gt(m):
        s["true_tilt"] = tilt_deg(m.pose.pose.orientation)
        s["pos"] = (m.pose.pose.position.x, m.pose.pose.position.y)

    def on_body(m):
        if s["t0"] is None:
            s["t0"] = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9

    def on_imu(m):
        if s["t0"] is not None and s["true_tilt"] is not None and s["stopped_at"] is None:
            s["errs"].append(tilt_deg(m.orientation) - s["true_tilt"])
            s["true_max"] = max(s["true_max"], s["true_tilt"])

    def on_cmd(m):
        if s["stopped_at"] is not None or s["t0"] is None:
            return
        if any(abs(v) > 0.0 for v in m.velocity):
            s["nonzero_seen"], s["zero_run"] = True, 0
        elif s["nonzero_seen"]:
            s["zero_run"] += 1
            if s["zero_run"] >= 5:  # policy disabled itself (it publishes exact zeros)
                stamp = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
                s["stopped_at"], s["tilt_at_stop"] = stamp - s["t0"], s["true_tilt"]

    node.create_subscription(Odometry, "/ground_truth/odom", on_gt, 50)
    node.create_subscription(StateEstimate, "/body_states", on_body, 50)
    node.create_subscription(Imu, "/imu", on_imu, 50)
    node.create_subscription(JointState, "/joint_commands", on_cmd, 50)
    pub = node.create_publisher(Twist, "/cmd_vel_joy", 10)

    deadline = time.monotonic() + args.startup_timeout
    while s["t0"] is None and time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.1)
    if s["t0"] is None:
        raise SystemExit("No /body_states received; is the sim stack running?")

    def phase(seconds, speed):
        end = node.get_clock().now().nanoseconds * 1e-9 + seconds
        while node.get_clock().now().nanoseconds * 1e-9 < end:
            msg = Twist()
            msg.linear.x = speed
            pub.publish(msg)
            rclpy.spin_once(node, timeout_sec=0.02)

    phase(args.hold, 0.0)
    s["start_pos"] = s["pos"]
    phase(args.drive, args.speed)

    errs = np.array(s["errs"])
    if s["stopped_at"] is None:
        print(f"policy ran the whole test ({args.hold:.0f} s hold + {args.drive:.0f} s at {args.speed} m/s)")
    else:
        kind = "real fall" if (s["tilt_at_stop"] or 0.0) > 30.0 else "FALSE fall (not a tilt: stale input?)"
        print(f"policy stopped after {s['stopped_at']:.1f} s sim time; true tilt then "
              f"{s['tilt_at_stop']:.1f} deg -> {kind}")
    print(f"max true tilt while running: {s['true_max']:.1f} deg")
    if len(errs):
        print(f"/imu tilt error while running: RMS {np.sqrt(np.mean(errs ** 2)):.2f} deg, "
              f"max {np.max(np.abs(errs)):.2f} deg")
    if s["start_pos"] is not None and s["pos"] is not None:
        print(f"distance driven (ground truth): {math.dist(s['start_pos'], s['pos']):.2f} m")
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
