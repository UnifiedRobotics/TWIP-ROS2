"""State estimator node: /imu + /joint_states -> /body_states (for the policy) and /odom (+ TF).

Runs at `control_rate` (the policy's rate, e.g. 50 Hz) on /imu samples arriving at `sensor_rate`
(e.g. 100 Hz), using the /joint_states sample whose stamp is nearest each /imu sample's.
Orientation is not estimated: /imu carries the IMU's own (TM151 on-board fusion, or the
simulator's), used to gravity-compensate the accelerometer. Two velocity estimates:

  /body_states  twip_msgs/StateEstimate in `base_link` (body frame, ROS REP 103: X forward, Y left,
               Z up): linear_velocity = (v_x, 0, v_z) from a numerically faithful port of the
               training repo's WheelImuVelocityKalmanFilter, stamped with the /imu sample it was
               computed from. The policy takes gyro, acceleration and orientation from that same
               /imu sample.
  /odom        nav_msgs/Odometry (+ TF odom -> base_link): full 6-DoF pose and twist from the
               extended BodyVelocityKalmanFilter (see estimation.py), expressed in base_link.
               The IMU's yaw is zeroed at startup and on ~/reset, so odom starts at heading 0.

Wheel speed measurement: v = mean(joint_vel) * wheel_radius. In urdf/v2 both wheel joints turn
about +Y, so a positive joint velocity rolls the robot forward; /joint_states must use that
convention (or set `wheel_sign` per wheel).
"""

from collections import deque

import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Imu, JointState
from std_srvs.srv import Trigger
from tf2_ros import TransformBroadcaster
from twip_msgs.msg import StateEstimate

from twip_state_estimator.estimation import (
    BodyVelocityKalmanFilter,
    WheelImuVelocityKalmanFilter,
    compensate_gravity,
    quat_from_z_angle,
    quat_mul,
    tilt_angle,
    yaw_angle,
)


# Newest-sample-only QoS for the high-rate inputs: a queued, older sample is never wanted, and
# best effort also accepts reliable publishers.
SENSOR_QOS = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=1)

# Tolerance when deciding whether an IMU stamp has reached the next control tick.
_TICK_EPS = 1e-4


# /joint_states samples kept for stamp matching (~0.1 s at 100 Hz).
_JS_BUFFER = 10


def _stamp_to_sec(stamp) -> float:
    return stamp.sec + stamp.nanosec * 1e-9


def nearest_by_stamp(samples, stamp_sec: float, max_skew: float):
    """The (stamp_sec, value) sample closest to stamp_sec, or None if none is within max_skew."""
    best = min(samples, key=lambda s: abs(s[0] - stamp_sec), default=None)
    return best if best is not None and abs(best[0] - stamp_sec) <= max_skew else None


class StateEstimatorNode(Node):
    def __init__(self):
        super().__init__("state_estimator")

        self.declare_parameter("imu_topic", "/imu")
        self.declare_parameter("joint_states_topic", "/joint_states")
        self.declare_parameter("body_state_topic", "/body_states")
        self.declare_parameter("odom_topic", "/odom")
        self.declare_parameter("control_rate", 50.0)
        # Expected /imu and /joint_states rate [Hz]; must be a whole multiple of control_rate.
        self.declare_parameter("sensor_rate", 100.0)
        # Max |/joint_states stamp - /imu stamp| for the two to count as the same instant [s].
        # 0 = 1.5 sensor periods. If the wheel driver doesn't stamp its messages, set
        # sync_joint_states: false to use the latest sample instead.
        self.declare_parameter("max_stamp_skew", 0.0)
        self.declare_parameter("sync_joint_states", True)
        # "imu": run each control tick inside the /imu callback, on the first sample at or after
        # each 1/control_rate boundary (lowest latency). "timer": a separate timer picks up the
        # latest sample (adds up to one tick of delay).
        self.declare_parameter("trigger", "imu")
        self.declare_parameter("stale_timeout", 0.2)
        self.declare_parameter("wheel_radius", 0.05)
        self.declare_parameter("joint_names", ["left_wheel_joint", "right_wheel_joint"])
        self.declare_parameter("wheel_sign", [1.0, 1.0])
        self.declare_parameter("fall_limit_deg", 40.0)
        # Policy filter: values the policy was trained with. Do not change without retraining.
        self.declare_parameter("process_noise_velocity", 0.05)
        self.declare_parameter("process_noise_bias", 0.001)
        self.declare_parameter("measurement_noise", 0.05)
        # Odometry filter extras.
        self.declare_parameter("lateral_noise", 0.1)
        self.declare_parameter("vertical_noise", 0.05)
        self.declare_parameter("odom_frame", "odom")
        self.declare_parameter("base_frame", "base_link")
        self.declare_parameter("publish_tf", True)
        # Constant placeholders, not computed values: dead-reckoning uncertainty grows without bound.
        self.declare_parameter("pose_covariance_diag", [0.05, 0.05, 0.05, 0.05, 0.05, 0.1])
        self.declare_parameter("angular_twist_variance", 1e-3)

        p = self.get_parameter
        control_rate, sensor_rate = float(p("control_rate").value), float(p("sensor_rate").value)
        ratio = sensor_rate / control_rate
        if abs(ratio - round(ratio)) > 1e-6 or round(ratio) < 1:
            raise ValueError(f"sensor_rate ({sensor_rate:g} Hz) must be a whole multiple of control_rate ({control_rate:g} Hz)")
        self._nominal_dt = 1.0 / control_rate
        self._sensor_dt = 1.0 / sensor_rate
        self._max_skew = float(p("max_stamp_skew").value) or 1.5 * self._sensor_dt
        self._sync_js = bool(p("sync_joint_states").value)
        self._stale = float(p("stale_timeout").value)
        self._radius = float(p("wheel_radius").value)
        self._joint_names = list(p("joint_names").value)
        self._wheel_sign = np.array(p("wheel_sign").value, dtype=float)
        self._fall_limit = np.radians(float(p("fall_limit_deg").value))
        self._odom_frame = p("odom_frame").value
        self._base_frame = p("base_frame").value
        self._publish_tf = bool(p("publish_tf").value)
        self._pose_cov_diag = list(p("pose_covariance_diag").value)
        self._ang_var = float(p("angular_twist_variance").value)

        self._policy_kf = WheelImuVelocityKalmanFilter(
            process_noise_velocity=float(p("process_noise_velocity").value),
            process_noise_bias=float(p("process_noise_bias").value),
            measurement_noise=float(p("measurement_noise").value),
        )
        self._odom_kf = BodyVelocityKalmanFilter(
            process_noise_velocity=float(p("process_noise_velocity").value),
            process_noise_bias=float(p("process_noise_bias").value),
            wheel_noise=float(p("measurement_noise").value),
            lateral_noise=float(p("lateral_noise").value),
            vertical_noise=float(p("vertical_noise").value),
        )

        self._imu_msg = None
        self._imu_rx = 0.0  # node-clock receive time
        self._wheel_v = None
        self._js = deque(maxlen=_JS_BUFFER)  # (stamp_sec, wheel_v), newest last
        self._js_rx = 0.0
        self._imu_period = None  # measured /imu period, from stamps
        self._last_stamp_sec = None
        self._q_odom = None  # rotation removing the IMU's yaw at startup/reset, for /odom
        self._warned_missing = False

        self.create_subscription(Imu, p("imu_topic").value, self._on_imu, SENSOR_QOS)
        self.create_subscription(JointState, p("joint_states_topic").value, self._on_joint_states, SENSOR_QOS)
        self._body_state_pub = self.create_publisher(StateEstimate, p("body_state_topic").value, 1)
        self._odom_pub = self.create_publisher(Odometry, p("odom_topic").value, 1)
        self._tf = TransformBroadcaster(self) if self._publish_tf else None
        self.create_service(Trigger, "~/reset", self._on_reset)

        trigger = p("trigger").value
        if trigger not in ("imu", "timer"):
            raise ValueError(f"trigger must be 'imu' or 'timer', got {trigger!r}")
        self._imu_trigger = trigger == "imu"
        self._next_tick_sec = None  # imu trigger: stamp of the next control tick
        self._last_imu_sec = None
        if not self._imu_trigger:
            self.create_timer(self._nominal_dt, self._tick)
        self.get_logger().info(
            f"State estimator running at {1.0 / self._nominal_dt:.0f} Hz: "
            f"{p('imu_topic').value} + {p('joint_states_topic').value} -> "
            f"{p('body_state_topic').value}, {p('odom_topic').value} "
            f"(trigger={trigger}, sensors {sensor_rate:g} Hz, joint states "
            + (f"matched to the /imu stamp within {self._max_skew * 1e3:.0f} ms)" if self._sync_js else "latest)")
        )

    def _on_reset(self, request, response):
        """Re-initialise everything: velocity filters, and /odom back to the origin with the
        current heading as 0 (e.g. after Isaac Sim respawns the robot, or after the real robot is
        picked up and set down)."""
        self._policy_kf.reset()
        self._odom_kf.reset()
        self._last_stamp_sec = None
        self._q_odom = None
        response.success = True
        response.message = "State estimate and odometry reset."
        self.get_logger().info(response.message)
        return response

    def _now(self) -> float:
        """Node-clock seconds: /clock (Isaac Sim) when use_sim_time is set, wall time otherwise."""
        return self.get_clock().now().nanoseconds * 1e-9

    # ------------------------------------------------------------------ inputs

    def _on_imu(self, msg: Imu):
        if msg.orientation_covariance[0] == -1.0:
            self.get_logger().error(
                "/imu has no orientation (orientation_covariance[0] = -1); the estimator needs the IMU's own.",
                throttle_duration_sec=5.0,
            )
            return
        self._check_imu_rate(_stamp_to_sec(msg.header.stamp))
        self._imu_msg = msg
        self._imu_rx = self._now()
        if self._imu_trigger:
            self._maybe_tick(_stamp_to_sec(msg.header.stamp))

    def _check_imu_rate(self, stamp_sec: float):
        last = self._imu_msg and _stamp_to_sec(self._imu_msg.header.stamp)
        if not last or not 0.0 < stamp_sec - last < self._stale:
            return
        dt = stamp_sec - last
        self._imu_period = dt if self._imu_period is None else 0.95 * self._imu_period + 0.05 * dt
        if abs(self._imu_period - self._sensor_dt) > 0.25 * self._sensor_dt:
            self.get_logger().warn(
                f"/imu arrives every {self._imu_period * 1e3:.1f} ms, expected {self._sensor_dt * 1e3:.1f} ms "
                "(sensor_rate): set the IMU / sim rate and sensor_rate to match",
                throttle_duration_sec=10.0,
            )

    def _maybe_tick(self, stamp_sec: float):
        """imu trigger: run a control tick on the first sample at or after each tick boundary."""
        last, self._last_imu_sec = self._last_imu_sec, stamp_sec
        if self._next_tick_sec is None or last is None or stamp_sec - last > self._stale:
            self._last_stamp_sec = None  # first sample or a gap: re-anchor the tick grid and dt
            self._next_tick_sec = stamp_sec
        if stamp_sec + _TICK_EPS < self._next_tick_sec:
            return
        while self._next_tick_sec <= stamp_sec + _TICK_EPS:
            self._next_tick_sec += self._nominal_dt
        self._tick()

    def _on_joint_states(self, msg: JointState):
        try:
            idx = [msg.name.index(n) for n in self._joint_names]
        except ValueError:
            if not self._warned_missing:
                self.get_logger().warn(f"/joint_states is missing one of {self._joint_names}; got {list(msg.name)}")
                self._warned_missing = True
            return
        vel = np.array([msg.velocity[i] for i in idx], dtype=float) * self._wheel_sign
        # urdf/v2: a positive joint velocity (about +Y) rolls the robot forward.
        self._wheel_v = float(vel.mean()) * self._radius
        self._js.append((_stamp_to_sec(msg.header.stamp), self._wheel_v))
        self._js_rx = self._now()

    # ------------------------------------------------------------------ estimation tick

    def _tick(self):
        """One control step on the newest /imu sample (from the timer, or from _maybe_tick)."""
        msg = self._imu_msg
        if msg is None or self._wheel_v is None:
            return
        now = self._now()
        if now - self._imu_rx > self._stale or now - self._js_rx > self._stale:
            self._last_stamp_sec = None  # re-anchor dt once data resumes
            return

        stamp_sec = _stamp_to_sec(msg.header.stamp)
        if self._last_stamp_sec is not None and stamp_sec <= self._last_stamp_sec:
            return  # no new IMU sample since the last tick
        wheel_v = self._wheel_v
        if self._sync_js:
            match = nearest_by_stamp(self._js, stamp_sec, self._max_skew)
            if match is None:
                self.get_logger().warn(
                    f"No /joint_states within {self._max_skew * 1e3:.0f} ms of the /imu stamp; skipping the tick "
                    "(if the wheel driver doesn't stamp its messages, set sync_joint_states: false)",
                    throttle_duration_sec=5.0,
                )
                return
            wheel_v = match[1]
        if self._last_stamp_sec is None:
            dt = self._nominal_dt
        else:
            dt = float(np.clip(stamp_sec - self._last_stamp_sec, 0.5 * self._nominal_dt, 2.0 * self._nominal_dt))
        self._last_stamp_sec = stamp_sec

        accel = np.array([msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z])
        gyro = np.array([msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z])
        q_wb = np.array([msg.orientation.x, msg.orientation.y, msg.orientation.z, msg.orientation.w])
        if self._q_odom is None:
            self._q_odom = quat_from_z_angle(-yaw_angle(q_wb))
        q_odom = quat_mul(self._q_odom, q_wb)  # body -> odom: the IMU's orientation, yaw zeroed at reset

        # Gravity compensation is yaw-independent, so both filters share it.
        linear_acc_b = compensate_gravity(q_wb, accel)
        v_x, v_z = self._policy_kf.kalman_update(linear_acc_b[[0, 2]], wheel_v, dt)
        self._odom_kf.update(linear_acc_b, gyro, wheel_v, q_odom, dt)

        self._publish_body_state(msg.header.stamp, v_x, v_z)
        self._publish_odom(msg.header.stamp, gyro, q_odom)

        if tilt_angle(q_wb) > self._fall_limit:
            self._policy_kf.reset()
            self._odom_kf.reset_velocity()
            self.get_logger().warn(
                f"Fall detected (tilt > {np.degrees(self._fall_limit):.0f} deg) -- resetting the velocity estimate.",
                throttle_duration_sec=1.0,
            )

    # ------------------------------------------------------------------ outputs

    def _publish_body_state(self, stamp, v_x, v_z):
        out = StateEstimate()
        out.header.stamp = stamp
        out.header.frame_id = self._base_frame
        out.linear_velocity.x = float(v_x)
        out.linear_velocity.z = float(v_z)
        self._body_state_pub.publish(out)

    def _publish_odom(self, stamp, gyro, q_odom):
        # The body frame is base_link: no frame change needed.
        q_base = q_odom
        pos = self._odom_kf.position
        v_base = self._odom_kf.velocity_b
        w_base = gyro

        odom = Odometry()
        odom.header.stamp = stamp
        odom.header.frame_id = self._odom_frame
        odom.child_frame_id = self._base_frame
        odom.pose.pose.position.x, odom.pose.pose.position.y, odom.pose.pose.position.z = map(float, pos)
        (
            odom.pose.pose.orientation.x,
            odom.pose.pose.orientation.y,
            odom.pose.pose.orientation.z,
            odom.pose.pose.orientation.w,
        ) = map(float, q_base)
        odom.twist.twist.linear.x, odom.twist.twist.linear.y, odom.twist.twist.linear.z = map(float, v_base)
        odom.twist.twist.angular.x, odom.twist.twist.angular.y, odom.twist.twist.angular.z = map(float, w_base)

        pose_cov = [0.0] * 36
        for i, var in enumerate(self._pose_cov_diag):
            pose_cov[i * 6 + i] = float(var)
        odom.pose.covariance = pose_cov

        twist_cov = [0.0] * 36
        P_lin = self._odom_kf.P[0:3, 0:3]
        for i in range(3):
            for j in range(3):
                twist_cov[i * 6 + j] = float(P_lin[i, j])
            twist_cov[(i + 3) * 6 + (i + 3)] = self._ang_var
        odom.twist.covariance = twist_cov
        self._odom_pub.publish(odom)

        if self._tf is not None:
            tf = TransformStamped()
            tf.header.stamp = stamp
            tf.header.frame_id = self._odom_frame
            tf.child_frame_id = self._base_frame
            tf.transform.translation.x, tf.transform.translation.y, tf.transform.translation.z = map(float, pos)
            (
                tf.transform.rotation.x,
                tf.transform.rotation.y,
                tf.transform.rotation.z,
                tf.transform.rotation.w,
            ) = map(float, q_base)
            self._tf.sendTransform(tf)


def main():
    rclpy.init()
    node = StateEstimatorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
