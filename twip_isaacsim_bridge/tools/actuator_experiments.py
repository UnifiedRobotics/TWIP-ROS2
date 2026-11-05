#!/usr/bin/env python3
"""Fixed-command experiments on the sim stack, recording the wheel actuators.

Run while `ros2 launch twip bringup.launch.py use_sim_time:=true` is up. Each experiment:
/twip_sim/reset (respawn upright, estimator reset, policy re-enabled) -> wait for the policy ->
--settle s at zero command (not recorded) -> --duration s at the experiment's command, recording
every /joint_states message (one per physics step). Commands go out on --cmd-topic at 50 Hz.

    stationary  (0,    0)       balance only
    forward     (vx,   0)       pure forward
    yaw         (0,    wz)      pure yaw
    full        (vx,   wz)      full forward + yaw

Output, one CSV + JSON per experiment, with the same columns as TWIP-RL's
scripts/skrl/run_experiments.py (Isaac Lab):

    <out>/<stamp>_ros/<i>_<name>.csv   t, cmd_vx, cmd_wz, {left,right}_{pos,vel,acc,vel_target,effort}, est_vx
    <out>/<stamp>_ros/<i>_<name>.json  command, timing, fall

effort is /joint_states effort: the PhysX measured joint force (projected joint forces), which the
bridge's JointStatePublisher fills in (wheel_drive.get_joint_efforts()); NaN if the source sends none.
acc is the velocity difference between consecutive /joint_states over their stamp difference.
vel_target is the latest /joint_commands. A fall (the policy disabling itself: exact-zero
/joint_commands) ends the experiment early and is marked in the JSON.

    python3 tools/actuator_experiments.py [--vx 1.0 --wz 2.0 --duration 10 --settle 2] \\
        [--experiments stationary,full] [--out ~/Projects/Twip/logs/experiments]
"""

import argparse
import csv
import json
import os
import time
from datetime import datetime

import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_srvs.srv import Trigger
from twip_msgs.msg import StateEstimate

WHEELS = ["left_wheel_joint", "right_wheel_joint"]
SIDES = ("left", "right")
EXPERIMENTS = ("stationary", "forward", "yaw", "full")
CMD_RATE = 50.0
RESET_WAIT_S = 1.0  # sim time after /twip_sim/reset before waiting for the policy


def stamp_s(msg):
    return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9


class Recorder(Node):
    def __init__(self, cmd_topic):
        super().__init__("actuator_experiments",
                         parameter_overrides=[rclpy.parameter.Parameter("use_sim_time", value=True)])
        self.pub = self.create_publisher(Twist, cmd_topic, 10)
        self.reset_cli = self.create_client(Trigger, "/twip_sim/reset")
        self.create_subscription(JointState, "/joint_states", self._on_joint_states, 50)
        self.create_subscription(JointState, "/joint_commands", self._on_joint_commands, 50)
        self.create_subscription(StateEstimate, "/body_states", self._on_body_states, 50)
        self.target = [0.0, 0.0]
        self.est_vx = float("nan")
        self.prev = None  # (stamp, velocities) of the last /joint_states
        self.recording = False
        self.cmd = (0.0, 0.0)
        self.rows = []
        self.t0 = 0.0
        self.nonzero_seen = False
        self.zero_run = 0

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def _on_joint_states(self, msg):
        try:
            idx = [msg.name.index(n) for n in WHEELS]
        except ValueError:
            return
        t = stamp_s(msg)
        vel = [msg.velocity[i] for i in idx]
        pos = [msg.position[i] for i in idx]
        effort = [msg.effort[i] for i in idx] if len(msg.effort) == len(msg.name) else [float("nan")] * 2
        prev, self.prev = self.prev, (t, vel)
        if prev is not None and t > prev[0]:
            acc = [(v - pv) / (t - prev[0]) for v, pv in zip(vel, prev[1])]
        else:
            acc = [float("nan")] * 2
        if not self.recording:
            return
        row = {"t": round(t - self.t0, 6) + 0.0, "cmd_vx": self.cmd[0], "cmd_wz": self.cmd[1]}
        for i, side in enumerate(SIDES):
            row.update({f"{side}_pos": pos[i], f"{side}_vel": vel[i], f"{side}_acc": acc[i],
                        f"{side}_vel_target": self.target[i], f"{side}_effort": effort[i]})
        row["est_vx"] = self.est_vx
        self.rows.append(row)

    def _on_joint_commands(self, msg):
        try:
            self.target = [msg.velocity[msg.name.index(n)] for n in WHEELS]
        except ValueError:
            return
        if any(abs(v) > 0.0 for v in self.target):
            self.nonzero_seen, self.zero_run = True, 0
        elif self.nonzero_seen:
            self.zero_run += 1

    def _on_body_states(self, msg):
        self.est_vx = msg.linear_velocity.x

    @property
    def policy_stopped(self):
        """The policy publishes exact zeros once it disables itself (fall)."""
        return self.nonzero_seen and self.zero_run >= 5

    def publish(self, cmd):
        msg = Twist()
        msg.linear.x, msg.angular.z = float(cmd[0]), float(cmd[1])
        self.pub.publish(msg)

    def run_for(self, seconds, cmd, stop_on_fall=False):
        """Publish cmd at CMD_RATE for `seconds` of sim time; returns the sim time of a fall, or None."""
        start = self.now()
        next_pub = start
        while self.now() - start < seconds:
            if self.now() >= next_pub:
                self.publish(cmd)
                next_pub += 1.0 / CMD_RATE
            rclpy.spin_once(self, timeout_sec=0.005)
            if stop_on_fall and self.policy_stopped:
                return self.now() - start
        return None

    def reset_robot(self, timeout):
        """Respawn via the bridge and wait until the policy is driving again."""
        if not self.reset_cli.wait_for_service(timeout_sec=timeout):
            raise SystemExit("/twip_sim/reset not available; is the sim stack running?")
        future = self.reset_cli.call_async(Trigger.Request())
        # The bridge's response can get lost (rmw "failed to send response"): don't depend on it.
        response_deadline = time.monotonic() + 5.0
        while not future.done() and time.monotonic() < response_deadline:
            rclpy.spin_once(self, timeout_sec=0.05)
        # Hold, estimator reset, policy enable and release take ~0.2-1 s of sim time.
        self.run_for(RESET_WAIT_S, (0.0, 0.0))
        self.nonzero_seen, self.zero_run = False, 0
        deadline = time.monotonic() + timeout
        while not self.nonzero_seen and time.monotonic() < deadline:
            self.publish((0.0, 0.0))
            rclpy.spin_once(self, timeout_sec=0.02)
        if not self.nonzero_seen:
            raise SystemExit("The policy did not resume after /twip_sim/reset (no nonzero /joint_commands).")


def write_experiment(folder, index, name, rows, meta):
    stem = os.path.join(folder, f"{index}_{name}")
    with open(f"{stem}.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["t"])
        writer.writeheader()
        writer.writerows(rows)
    with open(f"{stem}.json", "w") as f:
        json.dump({**meta, "rows": len(rows)}, f, indent=2)
    return stem


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiments", default=",".join(EXPERIMENTS), help=f"comma-separated subset of {', '.join(EXPERIMENTS)}")
    ap.add_argument("--vx", type=float, default=1.0, help="forward command [m/s]")
    ap.add_argument("--wz", type=float, default=2.0, help="yaw-rate command [rad/s]")
    ap.add_argument("--duration", type=float, default=10.0, help="recorded sim time per experiment [s]")
    ap.add_argument("--settle", type=float, default=2.0, help="zero-command balancing before each recording [s]")
    ap.add_argument("--cmd-topic", default="/cmd_vel_joy", help="twist_mux input to publish on")
    ap.add_argument("--out", default="logs/experiments", help="output directory")
    ap.add_argument("--timeout", type=float, default=60.0, help="wall-clock wait for the reset / policy [s]")
    args = ap.parse_args()

    commands = {"stationary": (0.0, 0.0), "forward": (args.vx, 0.0), "yaw": (0.0, args.wz), "full": (args.vx, args.wz)}
    selected = [e.strip() for e in args.experiments.split(",") if e.strip()]
    unknown = [e for e in selected if e not in commands]
    if unknown:
        raise SystemExit(f"Unknown experiments {unknown}; choose from {list(commands)}")

    rclpy.init()
    node = Recorder(args.cmd_topic)
    folder = os.path.join(os.path.expanduser(args.out), datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + "_ros")
    os.makedirs(folder, exist_ok=True)
    try:
        for index, name in enumerate(selected, start=1):
            cmd = commands[name]
            node.reset_robot(args.timeout)
            fell_settling = node.run_for(args.settle, (0.0, 0.0), stop_on_fall=True) is not None
            node.rows, node.cmd = [], cmd
            fall_t = None
            if not fell_settling:
                node.t0, node.recording = node.now(), True  # t = sim time since the command was applied
                fall_t = node.run_for(args.duration, cmd, stop_on_fall=True)
                node.recording = False
            node.publish((0.0, 0.0))
            meta = {"experiment": name, "source": "ros", "cmd_vx": cmd[0], "cmd_wz": cmd[1],
                    "duration_s": args.duration, "settle_s": args.settle, "cmd_topic": args.cmd_topic,
                    "fell": fell_settling or fall_t is not None, "fall_t": 0.0 if fell_settling else fall_t}
            stem = write_experiment(folder, index, name, node.rows, meta)
            status = "FELL while settling" if fell_settling else (f"FELL at {fall_t:.2f}s" if fall_t else "ok")
            print(f"[experiment] {index}/{len(selected)} {name:<10} v_x={cmd[0]:+.2f} w_z={cmd[1]:+.2f}: "
                  f"{len(node.rows)} rows, {status} -> {stem}.csv", flush=True)
    finally:
        node.publish((0.0, 0.0))
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
