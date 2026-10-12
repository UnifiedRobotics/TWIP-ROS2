#!/usr/bin/env python3
"""Measures the control loop's rates and latencies on a running system (sim or real robot).

Subscribes for --seconds to /clock (if present), /imu, /joint_states, /body_states and
/joint_commands and reports:

  * topic rates (per second of message stamps and of wall time) and, in sim, the real-time factor
  * IMU message -> /body_states   (wall time; /body_states carries its IMU sample's stamp)
  * /body_states -> /joint_commands  (wall time)
  * IMU sample -> /joint_commands publish  (in the robot's clock: sim time with use_sim_time)

Run it next to the stack, e.g. `python3 tools/measure_latency.py --seconds 20`. All wall
times are this process's receive times, so they include DDS delivery.
"""

import argparse
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Imu, JointState
from twip_msgs.msg import StateEstimate

QOS = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=100)


def stamp_sec(msg) -> float:
    return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9


def pct(values, unit=1e3):
    v = np.asarray(values) * unit
    return f"median {np.median(v):6.2f}  p90 {np.percentile(v, 90):6.2f}  max {v.max():6.2f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seconds", type=float, default=20.0, help="Wall-clock measurement window.")
    ap.add_argument("--startup-timeout", type=float, default=300.0)
    args = ap.parse_args()

    rclpy.init()
    node = Node("measure_latency")
    rx = {"clock": [], "imu": [], "joint_states": [], "body_states": [], "joint_commands": []}

    def rec(key):
        def cb(msg):
            if key == "clock":
                rx[key].append((msg.clock.sec + msg.clock.nanosec * 1e-9, time.monotonic()))
            else:
                rx[key].append((stamp_sec(msg), time.monotonic()))
        return cb

    node.create_subscription(Clock, "/clock", rec("clock"), QOS)
    node.create_subscription(Imu, "/imu", rec("imu"), QOS)
    node.create_subscription(JointState, "/joint_states", rec("joint_states"), QOS)
    node.create_subscription(StateEstimate, "/body_states", rec("body_states"), QOS)
    node.create_subscription(JointState, "/joint_commands", rec("joint_commands"), QOS)

    deadline = time.monotonic() + args.startup_timeout
    while not rx["body_states"] and time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.1)
    if not rx["body_states"]:
        raise SystemExit("No /body_states received; is the stack running?")
    for v in rx.values():
        v.clear()
    end = time.monotonic() + args.seconds
    while time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=0.01)
    node.destroy_node()
    rclpy.shutdown()

    data = {k: np.array(v) for k, v in rx.items() if len(v) > 2}
    print(f"rates over {args.seconds:.0f} s:")
    for k, v in data.items():
        span_stamp = v[-1, 0] - v[0, 0]
        stamp_rate = f"{(len(v) - 1) / span_stamp:7.1f} Hz (stamps)" if span_stamp > 0 else ""
        print(f"  {k:<15}{(len(v) - 1) / (v[-1, 1] - v[0, 1]):7.1f} Hz (wall)  {stamp_rate}")
    if "clock" in data:
        c = data["clock"]
        print(f"  sim real-time factor: {(c[-1, 0] - c[0, 0]) / (c[-1, 1] - c[0, 1]):.2f}x")

    if "imu" in data and "body_states" in data:
        imu_rx = {round(t, 6): w for t, w in data["imu"]}
        d = [w - imu_rx[round(t, 6)] for t, w in data["body_states"] if round(t, 6) in imu_rx]
        if d:
            print(f"IMU -> /body_states (wall ms):            {pct(d)}")
    if "body_states" in data and "joint_commands" in data:
        b = data["body_states"]
        d_wall, d_clock = [], []
        for c_stamp, c_wall in data["joint_commands"]:
            j = np.searchsorted(b[:, 1], c_wall) - 1  # last /body_states received before it
            if j >= 0:
                d_wall.append(c_wall - b[j, 1])
                d_clock.append(c_stamp - b[j, 0])
        if d_wall:
            print(f"/body_states -> /joint_commands (wall ms): {pct(d_wall)}")
            print(f"IMU sample -> command publish (clock ms):  {pct(d_clock)}")


if __name__ == "__main__":
    main()
