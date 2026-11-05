"""Live plot of commanded vs. estimated vs. ground-truth body velocity and lean (the ROS
counterpart of TWIP-RL's `--plot`, Twip.utils.velocity_plot.VelocityPlot).

Three panels over a rolling window:

  forward speed  command   /cmd_vel linear.x (zero after cmd_vel_timeout, as twip_policy sees it)
                 estimate  /body_states linear_velocity.x (what the policy observes)
                 truth     from /ground_truth/odom: the chassis displacement between samples,
                           projected onto its forward axis. Independent of the frame the
                           odometry twist is expressed in.
  yaw rate       command   /cmd_vel angular.z
                 IMU       /imu angular_velocity.z
                 truth     /ground_truth/odom twist.angular.z
  lean           IMU       /imu orientation (TM151 on-board fusion; the sim's exact orientation)
                 truth     /ground_truth/odom orientation
                 Signed pitch about the wheel axle in degrees, + = leaning forward.

Body frame: base_link (X forward, Y left, Z up). The ground truth is the pose of the sim's
articulation root link; `ground_truth_body_yaw_deg` is base_link's yaw relative to it: 0 for the v2
asset, whose root body_link is base_link-aligned (default). The sim logs that rotation at startup
(imu_link has base_link's axes).

Ground truth exists only in Isaac Sim: bringup.launch.py plot:=true enables it there (or set
`joint_state_bridge.publish_odom: true` in the sim config). Without it (e.g. on the real robot)
the plot shows command and estimate only.

Samples are kept at full rate; the figure is redrawn at `redraw_hz` so plotting stays cheap.

    ros2 run twip_state_estimator velocity_plot --ros-args -p use_sim_time:=true
    (or bringup.launch.py ... plot:=true)
"""

import time
from collections import deque

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Imu
from twip_msgs.msg import StateEstimate

# Keep every sample (the figure is redrawn only a few times a second, meanwhile messages queue).
PLOT_QOS = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=100)

SERIES = ("cmd_v", "est_v", "true_v", "cmd_w", "imu_w", "true_w", "imu_lean", "true_lean")


def _stamp_to_sec(stamp) -> float:
    return stamp.sec + stamp.nanosec * 1e-9


def _quat(q, yaw: float = 0.0):
    """XYZW of q * Rz(yaw): a root-link orientation turned into the base_link orientation."""
    x, y, z, w = q.x, q.y, q.z, q.w
    bz, bw = np.sin(0.5 * yaw), np.cos(0.5 * yaw)
    return x * bw + y * bz, y * bw - x * bz, w * bz + z * bw, w * bw - z * bz


def forward_axis(q, yaw: float = 0.0) -> np.ndarray:
    """Body +X (forward) in the world/odom frame: first column of R(q * Rz(yaw))."""
    x, y, z, w = _quat(q, yaw)
    return np.array([1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + z * w), 2.0 * (x * z - y * w)])


def forward_lean_deg(q, yaw: float = 0.0) -> float:
    """Signed lean about the wheel axle (body Y) of orientation q * Rz(yaw), in degrees,
    + = leaning forward. From gravity in the body frame, g_b = R^T (0, 0, -1)."""
    x, y, z, w = _quat(q, yaw)
    g_x = -2.0 * (x * z - y * w)
    g_z = -(1.0 - 2.0 * (x * x + y * y))
    return float(np.degrees(np.arctan2(g_x, -g_z)))


class VelocityPlotNode(Node):
    def __init__(self):
        super().__init__("velocity_plot")
        self.declare_parameter("window_s", 10.0)
        self.declare_parameter("redraw_hz", 5.0)
        self.declare_parameter("cmd_vel_timeout", 0.5)
        self.declare_parameter("cmd_vel_topic", "/cmd_vel")
        self.declare_parameter("body_state_topic", "/body_states")
        self.declare_parameter("imu_topic", "/imu")
        self.declare_parameter("ground_truth_topic", "/ground_truth/odom")
        self.declare_parameter("ground_truth_body_yaw_deg", 0.0)

        p = self.get_parameter
        self.window_s = float(p("window_s").value)
        self.redraw_period = 1.0 / float(p("redraw_hz").value)
        self._cmd_timeout = float(p("cmd_vel_timeout").value)
        self._gt_yaw = np.radians(float(p("ground_truth_body_yaw_deg").value))

        self.series = {k: deque() for k in SERIES}
        self.has_ground_truth = False
        self._t0 = None
        self._cmd = (0.0, 0.0)
        self._cmd_rx = None
        self._prev_odom = None  # (stamp, position)

        self.create_subscription(Twist, p("cmd_vel_topic").value, self._on_cmd_vel, PLOT_QOS)
        self.create_subscription(StateEstimate, p("body_state_topic").value, self._on_body_state, PLOT_QOS)
        self.create_subscription(Imu, p("imu_topic").value, self._on_imu, PLOT_QOS)
        self.create_subscription(Odometry, p("ground_truth_topic").value, self._on_odom, PLOT_QOS)

    def _now(self) -> float:
        """Node-clock seconds since the first sample (sim time with use_sim_time)."""
        now = self.get_clock().now().nanoseconds * 1e-9
        if self._t0 is None:
            self._t0 = now
        return now - self._t0

    def _append(self, key: str, t: float, value: float):
        d = self.series[key]
        d.append((t, value))
        while d and d[0][0] < t - self.window_s:
            d.popleft()

    def _on_cmd_vel(self, msg: Twist):
        self._cmd = (msg.linear.x, msg.angular.z)
        self._cmd_rx = self._now()

    def _on_body_state(self, msg: StateEstimate):
        t = self._now()
        # The command as twip_policy uses it at this control step.
        fresh = self._cmd_rx is not None and t - self._cmd_rx <= self._cmd_timeout
        cmd_v, cmd_w = self._cmd if fresh else (0.0, 0.0)
        self._append("cmd_v", t, cmd_v)
        self._append("cmd_w", t, cmd_w)
        self._append("est_v", t, msg.linear_velocity.x)

    def _on_imu(self, msg: Imu):
        t = self._now()
        self._append("imu_w", t, msg.angular_velocity.z)
        self._append("imu_lean", t, forward_lean_deg(msg.orientation))

    def _on_odom(self, msg: Odometry):
        t = self._now()
        stamp = _stamp_to_sec(msg.header.stamp)
        pos = np.array([msg.pose.pose.position.x, msg.pose.pose.position.y, msg.pose.pose.position.z])
        prev, self._prev_odom = self._prev_odom, (stamp, pos)
        self.has_ground_truth = True
        self._append("true_w", t, msg.twist.twist.angular.z)
        self._append("true_lean", t, forward_lean_deg(msg.pose.pose.orientation, self._gt_yaw))
        if prev is None or stamp <= prev[0] or stamp - prev[0] > 0.5:
            return
        v = float(np.dot(pos - prev[1], forward_axis(msg.pose.pose.orientation, self._gt_yaw)) / (stamp - prev[0]))
        self._append("true_v", t, v)


def main():
    import matplotlib.pyplot as plt

    rclpy.init()
    node = VelocityPlotNode()

    plt.ion()
    fig, (ax_v, ax_w, ax_lean) = plt.subplots(3, 1, figsize=(8, 8.5), sharex=True)
    fig.suptitle("commanded vs. estimated vs. true")
    lines = {
        "cmd_v": ax_v.plot([], [], "--", label="command v_x")[0],
        "est_v": ax_v.plot([], [], label="estimated v_x (/body_states)")[0],
        "true_v": ax_v.plot([], [], label="true v_x (no /ground_truth/odom)")[0],
        "cmd_w": ax_w.plot([], [], "--", label="command yaw rate")[0],
        "imu_w": ax_w.plot([], [], label="IMU yaw rate (/imu)")[0],
        "true_w": ax_w.plot([], [], label="true yaw rate (no /ground_truth/odom)")[0],
        "imu_lean": ax_lean.plot([], [], label="IMU lean (/imu)")[0],
        "true_lean": ax_lean.plot([], [], label="true lean (no /ground_truth/odom)")[0],
    }
    ax_v.set_ylabel("forward speed [m/s]")
    ax_w.set_ylabel("yaw rate [rad/s]")
    ax_lean.set_ylabel("lean [deg] (+ forward)")
    ax_lean.set_xlabel("time [s]")
    axes = (ax_v, ax_w, ax_lean)
    for ax in axes:
        ax.grid(True)
        ax.legend(loc="upper left", fontsize="small")
    fig.tight_layout()

    gt_labelled = False
    last_draw = 0.0
    try:
        while rclpy.ok() and plt.fignum_exists(fig.number):
            # Drain queued callbacks, then redraw at most every redraw_period (wall time).
            deadline = time.monotonic() + 0.02
            while time.monotonic() < deadline:
                rclpy.spin_once(node, timeout_sec=0.005)
            if time.monotonic() - last_draw < node.redraw_period:
                continue
            last_draw = time.monotonic()
            if node.has_ground_truth and not gt_labelled:
                lines["true_v"].set_label("true v_x (ground truth)")
                lines["true_w"].set_label("true yaw rate (ground truth)")
                lines["true_lean"].set_label("true lean (ground truth)")
                for ax in axes:
                    ax.legend(loc="upper left", fontsize="small")
                gt_labelled = True
            for key, line in lines.items():
                data = node.series[key]
                line.set_data([s[0] for s in data], [s[1] for s in data])
            for ax in axes:
                ax.relim()
                ax.autoscale_view()
            fig.canvas.draw_idle()
            fig.canvas.flush_events()
    except KeyboardInterrupt:
        pass
    finally:
        plt.close(fig)
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
