#!/usr/bin/env python3
"""Offline accuracy comparison of the orientation-estimator options against ground truth.

Reads a bag recorded with twip_isaacsim_bridge/tools/record_ground_truth.sh and feeds the same
/imu + /joint_states stream through each variant of twip_state_estimator.estimation, replicating
state_estimator_node's logic (one IMU sample per 1/control_rate tick for gyro_integration=tick,
every sample for every_sample). The estimated body tilt and pitch are compared with
/ground_truth/odom (the simulator's chassis orientation) until the robot really falls, so every
variant sees identical input and no closed-loop effects.

    python3 tools/replay_estimator.py <bag_dir> [--kp 0 0.5 1 2] [--ki 0] [--control-rate 30]
                                              [--motion-comp forward turn lever_arm]

With --motion-comp, every_sample variants are also scored with those motion-compensation terms
(wheel speed from /joint_states, as the node does).
"""

import argparse
import math
import os
import sys

import numpy as np
import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from twip_state_estimator.estimation import (  # noqa: E402
    OrientationEstimator,
    imu_motion_acceleration,
    wheel_forward_speed,
)

JOINT_NAMES = ["left_wheel_joint", "right_wheel_joint"]


def stamp(msg) -> float:
    return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9


def tilt_and_pitch(q):
    """q = (x, y, z, w) body->world. Tilt = angle body-up to world-up; pitch = about body X."""
    x, y, z, w = q
    tilt = math.acos(max(-1.0, min(1.0, 1.0 - 2.0 * (x * x + y * y))))
    pitch = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    return math.degrees(tilt), math.degrees(pitch)


def read_bag(path):
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=path, storage_id=""), rosbag2_py.ConverterOptions("", ""))
    types = {t.name: get_message(t.type) for t in reader.get_all_topics_and_types()}
    imu, gt, js = [], [], []
    while reader.has_next():
        topic, data, _ = reader.read_next()
        if topic == "/imu":
            m = deserialize_message(data, types[topic])
            imu.append((stamp(m), np.array([m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z]),
                        np.array([m.linear_acceleration.x, m.linear_acceleration.y, m.linear_acceleration.z])))
        elif topic == "/joint_states":
            m = deserialize_message(data, types[topic])
            try:
                idx = [m.name.index(n) for n in JOINT_NAMES]
            except ValueError:
                continue
            js.append((stamp(m), float(np.mean([m.velocity[i] for i in idx]))))
        elif topic == "/ground_truth/odom":
            m = deserialize_message(data, types[topic])
            o = m.pose.pose.orientation
            gt.append((stamp(m), (o.x, o.y, o.z, o.w)))
    imu.sort(key=lambda r: r[0])
    gt.sort(key=lambda r: r[0])
    js.sort(key=lambda r: r[0])
    return imu, gt, js


def run_variant(imu, integration, kp, ki, gate, control_dt, init_up_b=None, js=(), motion_comp=(),
                radius=0.05, imu_offset=(0.0, 0.0626, 0.087)):
    """Returns [(t, q_wb)] at each tick, mirroring state_estimator_node. init_up_b (body-frame
    world-up from ground truth) replaces the accelerometer initialisation, so only drift is
    compared instead of a startup error the first sample happens to carry."""
    orient = OrientationEstimator(tilt_kp=kp, bias_ki=ki, accel_gate=gate)
    if init_up_b is not None:
        orient.initialize_orientation_from_accel(np.asarray(init_up_b) * 9.81)
    out, next_tick, last_tick_t, last_sample_t = [], None, None, None
    # wheel state as the node sees it: latest /joint_states at or before each IMU sample
    js_i, wheel_qd, wheel_acc, last_js_t, prev_gyro = 0, 0.0, 0.0, None, None
    for t, gyro, acc in imu:
        while js_i < len(js) and js[js_i][0] <= t:
            jt, qd = js[js_i]
            wheel_acc = 0.0 if last_js_t is None or jt <= last_js_t else -(qd - wheel_qd) * radius / (jt - last_js_t)
            wheel_qd, last_js_t = qd, jt
            js_i += 1
        if integration == "every_sample":
            prev, prev_gyro = prev_gyro, gyro
            if not orient.orientation_initialized:
                orient.initialize_orientation_from_accel(acc)
            elif last_sample_t is not None and t > last_sample_t:
                dt = min(t - last_sample_t, control_dt)
                motion = None
                if motion_comp:
                    gyro_dot = np.zeros(3) if prev is None else (gyro - prev) / dt
                    motion = imu_motion_acceleration(
                        orient.q_wb, gyro, gyro_dot, wheel_forward_speed(wheel_qd, gyro[0], radius),
                        wheel_acc - gyro_dot[0] * radius, np.asarray(imu_offset),
                        forward="forward" in motion_comp, turn="turn" in motion_comp, lever_arm="lever_arm" in motion_comp,
                    )
                orient.integrate_gyro(gyro, dt, acc, motion)
            last_sample_t = t
        # A tick fires on the first sample at or after each 1/control_rate boundary, like the
        # node's timer picking up the latest /imu message.
        if next_tick is None:
            next_tick = t
        if t + 1e-9 < next_tick:
            continue
        while next_tick <= t + 1e-9:
            next_tick += control_dt
        if integration == "tick":
            dt = control_dt if last_tick_t is None else float(np.clip(t - last_tick_t, 0.5 * control_dt, 2 * control_dt))
            orient.step_orientation(acc, gyro, dt)
        last_tick_t = t
        out.append((t, orient.q_wb.copy()))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bag")
    ap.add_argument("--kp", type=float, nargs="+", default=[0.0, 0.5, 1.0, 2.0])
    ap.add_argument("--ki", type=float, default=0.0)
    ap.add_argument("--gate", type=float, default=2.0)
    ap.add_argument("--control-rate", type=float, default=30.0)
    ap.add_argument("--init", choices=["accel", "ground-truth"], default="accel",
                    help="Initialise tilt from the first accelerometer sample (as the node does) or from ground truth.")
    ap.add_argument("--motion-comp", nargs="*", default=[], choices=["forward", "turn", "lever_arm"],
                    help="Also score every_sample variants with these motion-compensation terms.")
    ap.add_argument("--fall-deg", type=float, default=40.0, help="Stop scoring once the TRUE tilt exceeds this.")
    args = ap.parse_args()

    imu, gt, js = read_bag(args.bag)
    if not imu or not gt:
        sys.exit(f"Need /imu and /ground_truth/odom in {args.bag} (got {len(imu)} imu, {len(gt)} ground-truth msgs)")
    gt_t = np.array([r[0] for r in gt])
    gt_tp = np.array([tilt_and_pitch(r[1]) for r in gt])

    # Score only while the robot is really up.
    fallen = np.nonzero(gt_tp[:, 0] > args.fall_deg)[0]
    t_end = gt_t[fallen[0]] if len(fallen) else gt_t[-1]
    t0 = max(imu[0][0], gt_t[0])
    print(f"bag: {len(imu)} imu samples ({len(imu) / (imu[-1][0] - imu[0][0]):.0f} Hz), scoring "
          f"{t_end - t0:.1f} s of sim time{' (until the true fall)' if len(fallen) else ''}\n")
    init_up_b = None
    if args.init == "ground-truth":
        x, y, z, w = gt[int(np.clip(np.searchsorted(gt_t, imu[0][0]), 0, len(gt) - 1))][1]
        # Third row of R(q) = world-up expressed in the body frame.
        init_up_b = [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]
    print(f"initialised from: {args.init}")
    print(f"{'variant':<34}{'RMS tilt err':>14}{'max tilt err':>14}{'pitch drift':>14}")
    configs = [("tick", ()), ("every_sample", ())]
    if args.motion_comp:
        configs.append(("every_sample", tuple(args.motion_comp)))
    for integration, motion_comp in configs:
        for kp in args.kp:
            rows = [(t, tilt_and_pitch(q)) for t, q in run_variant(imu, integration, kp, args.ki, args.gate,
                                                                  1.0 / args.control_rate, init_up_b, js, motion_comp)
                    if t0 <= t <= t_end]
            if len(rows) < 3:
                continue
            t = np.array([r[0] for r in rows])
            est = np.array([r[1] for r in rows])
            idx = np.clip(np.searchsorted(gt_t, t), 0, len(gt_t) - 1)
            tilt_err = est[:, 0] - gt_tp[idx, 0]
            pitch_err = est[:, 1] - gt_tp[idx, 1]
            drift = np.polyfit(t - t[0], pitch_err, 1)[0]
            name = f"{integration}, kp={kp:g}" + (f", ki={args.ki:g}" if args.ki else "") + (", +mc" if motion_comp else "")
            print(f"{name:<34}{np.sqrt(np.mean(tilt_err ** 2)):>12.2f} °{np.max(np.abs(tilt_err)):>12.2f} °"
                  f"{drift:>10.2f} °/s")


if __name__ == "__main__":
    main()
