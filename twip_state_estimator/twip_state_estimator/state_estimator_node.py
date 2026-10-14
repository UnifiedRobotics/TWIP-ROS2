"""State estimator node: /imu + /joint_states -> /body_states (for the policy) and /odom (+ TF).

Runs at `control_rate` (30 Hz, the rate the policy was trained at) on the latest /imu sample,
and produces two velocity estimates from one shared orientation estimate:

  /body_states  twip_msgs/StateEstimate in `chassis_link` (sim body frame: X lateral, Y forward,
               Z up): linear_velocity = (0, v_y, v_z) from a numerically faithful port of the
               training repo's WheelImuVelocityKalmanFilter, plus the gyro, proper acceleration
               and estimated orientation of the same /imu sample (whose stamp it carries). This
               is everything the policy needs from the body, already time-aligned.
  /odom        nav_msgs/Odometry (+ TF odom -> base_link): full 6-DoF pose and twist from the
               extended BodyVelocityKalmanFilter (see estimation.py), expressed in base_link.

Wheel speed measurement, as in the sim: v = -mean(joint_vel) * wheel_radius (a positive joint
velocity rolls the robot backward), so /joint_states must use the sim's sign convention
(or set `wheel_sign`).
"""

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
    OrientationEstimator,
    WheelImuVelocityKalmanFilter,
    imu_motion_acceleration,
    wheel_forward_speed,
    quat_from_z_angle,
    quat_mul,
    rot_z,
)


# Newest-sample-only QoS for the high-rate inputs: a queued, older sample is never wanted, and
# best effort also accepts reliable publishers.
SENSOR_QOS = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=1)

# Tolerance when deciding whether an IMU stamp has reached the next control tick.
_TICK_EPS = 1e-4


def _stamp_to_sec(stamp) -> float:
    return stamp.sec + stamp.nanosec * 1e-9


class StateEstimatorNode(Node):
    def __init__(self):
        super().__init__("state_estimator")

        self.declare_parameter("imu_topic", "/imu")
        self.declare_parameter("joint_states_topic", "/joint_states")
        self.declare_parameter("body_state_topic", "/body_states")
        self.declare_parameter("odom_topic", "/odom")
        self.declare_parameter("control_rate", 30.0)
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
        # Orientation options. The defaults (every_sample, tilt_kp 2.0, all motion compensation)
        # match TWIP-RL's training sensor sync (TwipEnvCfg.sensor_sync): 1.9 deg mean tilt
        # error while balancing and driving in sim, vs 6 deg for kp 0.5 without compensation
        # (TWIP-RL scripts/tools/eval_tilt_estimator.py). gyro_integration "tick" + tilt_kp 0
        # reproduces the estimator the 2026-09-04 policy was trained on exactly.
        #   gyro_integration: "tick" integrates one IMU sample per control tick (legacy training),
        #   "every_sample" integrates every /imu message with its own stamp dt.
        #   tilt_kp / bias_ki / accel_gate: accelerometer tilt correction (0 = off), see
        #   estimation.OrientationEstimator.
        #   motion_comp: robot acceleration terms removed from the accelerometer before the tilt
        #   correction ("forward", "turn", "lever_arm"; every_sample mode only), with the IMU at
        #   imu_offset [m] from the wheel axle in the body frame.
        self.declare_parameter("gyro_integration", "every_sample")
        self.declare_parameter("tilt_kp", 2.0)
        self.declare_parameter("bias_ki", 0.0)
        self.declare_parameter("accel_gate", 2.0)
        self.declare_parameter("motion_comp", ["forward", "turn", "lever_arm"])
        self.declare_parameter("imu_offset", [0.0, 0.0626, 0.087])
        # Odometry filter extras.
        self.declare_parameter("lateral_noise", 0.1)
        self.declare_parameter("vertical_noise", 0.05)
        # Must equal chassis_joint's yaw in urdf/robot_core.xacro (see ros_odom.py in the sim).
        self.declare_parameter("chassis_yaw_offset", float(np.pi / 2))
        self.declare_parameter("odom_frame", "odom")
        self.declare_parameter("base_frame", "base_link")
        self.declare_parameter("chassis_frame", "chassis_link")
        self.declare_parameter("publish_tf", True)
        # Constant placeholders, not computed values: dead-reckoning uncertainty grows without bound.
        self.declare_parameter("pose_covariance_diag", [0.05, 0.05, 0.05, 0.05, 0.05, 0.1])
        self.declare_parameter("angular_twist_variance", 1e-3)

        p = self.get_parameter
        self._nominal_dt = 1.0 / float(p("control_rate").value)
        self._stale = float(p("stale_timeout").value)
        self._radius = float(p("wheel_radius").value)
        self._joint_names = list(p("joint_names").value)
        self._wheel_sign = np.array(p("wheel_sign").value, dtype=float)
        self._fall_limit = np.radians(float(p("fall_limit_deg").value))
        self._yaw_offset = float(p("chassis_yaw_offset").value)
        self._odom_frame = p("odom_frame").value
        self._base_frame = p("base_frame").value
        self._chassis_frame = p("chassis_frame").value
        self._publish_tf = bool(p("publish_tf").value)
        self._pose_cov_diag = list(p("pose_covariance_diag").value)
        self._ang_var = float(p("angular_twist_variance").value)

        self._every_sample = p("gyro_integration").value == "every_sample"
        if p("gyro_integration").value not in ("tick", "every_sample"):
            raise ValueError(f"gyro_integration must be 'tick' or 'every_sample', got {p('gyro_integration').value!r}")
        self._motion_comp = {t for t in p("motion_comp").value if t}
        unknown = self._motion_comp - {"forward", "turn", "lever_arm"}
        if unknown:
            raise ValueError(f"Unknown motion_comp terms: {sorted(unknown)}")
        self._imu_offset = np.array(p("imu_offset").value, dtype=float)
        self._orientation = OrientationEstimator(
            tilt_kp=float(p("tilt_kp").value),
            bias_ki=float(p("bias_ki").value),
            accel_gate=float(p("accel_gate").value),
        )
        self._policy_kf = WheelImuVelocityKalmanFilter(
            orientation=self._orientation,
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
        # Rz(offset): chassis-frame vector -> base_link-frame vector (chassis_joint yaw = offset).
        self._R_base_chassis = rot_z(self._yaw_offset)
        self._q_correction = quat_from_z_angle(-self._yaw_offset)

        self._imu_msg = None
        self._imu_rx = 0.0  # node-clock receive time
        self._wheel_v = None
        self._wheel_qd = 0.0  # mean wheel joint velocity (sim sign convention) [rad/s]
        self._wheel_acc = 0.0  # d/dt of -wheel_qd * radius, from /joint_states stamps [m/s^2]
        self._last_js_sec = None
        self._prev_gyro = None  # every_sample mode: previous integrated sample's gyro, for gyro_dot
        self._js_rx = 0.0
        self._last_stamp_sec = None
        self._last_sample_sec = None  # every_sample mode: stamp of the last integrated /imu sample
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
            f"(trigger={trigger}, gyro_integration={p('gyro_integration').value}, tilt_kp={self._orientation.tilt_kp}, "
            f"bias_ki={self._orientation.bias_ki}, motion_comp={sorted(self._motion_comp) or 'off'})"
        )

    def _on_reset(self, request, response):
        """Re-initialise everything: orientation from the next accelerometer sample, velocity
        filters, and /odom back to the origin (e.g. after Isaac Sim respawns the robot, or after
        the real robot is picked up and set down)."""
        self._policy_kf.reset()  # also resets the shared orientation estimator
        self._odom_kf.reset()
        self._last_stamp_sec = None
        self._last_sample_sec = None
        self._prev_gyro = None
        response.success = True
        response.message = "State estimate and odometry reset."
        self.get_logger().info(response.message)
        return response

    def _now(self) -> float:
        """Node-clock seconds: /clock (Isaac Sim) when use_sim_time is set, wall time otherwise."""
        return self.get_clock().now().nanoseconds * 1e-9

    # ------------------------------------------------------------------ inputs

    def _on_imu(self, msg: Imu):
        self._imu_msg = msg
        self._imu_rx = self._now()
        if self._every_sample:
            self._integrate_sample(msg)
        if self._imu_trigger:
            self._maybe_tick(_stamp_to_sec(msg.header.stamp))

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

    def _integrate_sample(self, msg: Imu):
        """every_sample mode: advance the shared orientation by this sample, dt from stamps."""
        stamp_sec = _stamp_to_sec(msg.header.stamp)
        accel = np.array([msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z])
        gyro = np.array([msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z])
        last = self._last_sample_sec
        self._last_sample_sec = stamp_sec
        prev_gyro, self._prev_gyro = self._prev_gyro, gyro
        if not self._orientation.orientation_initialized:
            self._orientation.initialize_orientation_from_accel(accel)
            return
        if last is None or stamp_sec <= last or stamp_sec - last > self._stale:
            return  # first sample, duplicate stamp, or a gap: re-anchor without integrating
        dt = min(stamp_sec - last, self._nominal_dt)
        motion_acc = None
        if self._motion_comp:
            # Same as the training sensor sync's per-sample finite differences; the wheel part of
            # d(v_fwd)/dt comes from /joint_states (its own stamps), the pitch-rate part from here.
            gyro_dot = np.zeros(3) if prev_gyro is None else (gyro - prev_gyro) / dt
            v_fwd = wheel_forward_speed(self._wheel_qd, gyro[0], self._radius)
            v_fwd_dot = self._wheel_acc - gyro_dot[0] * self._radius
            motion_acc = imu_motion_acceleration(
                self._orientation.q_wb, gyro, gyro_dot, v_fwd, v_fwd_dot, self._imu_offset,
                forward="forward" in self._motion_comp, turn="turn" in self._motion_comp,
                lever_arm="lever_arm" in self._motion_comp,
            )
        self._orientation.integrate_gyro(gyro, dt, accel, motion_acc)

    def _on_joint_states(self, msg: JointState):
        try:
            idx = [msg.name.index(n) for n in self._joint_names]
        except ValueError:
            if not self._warned_missing:
                self.get_logger().warn(f"/joint_states is missing one of {self._joint_names}; got {list(msg.name)}")
                self._warned_missing = True
            return
        vel = np.array([msg.velocity[i] for i in idx], dtype=float) * self._wheel_sign
        # Same as the sim: a positive joint velocity rolls the robot backward.
        qd = float(vel.mean())
        self._wheel_v = -qd * self._radius
        stamp_sec = _stamp_to_sec(msg.header.stamp)
        last, self._last_js_sec = self._last_js_sec, stamp_sec
        if last is None or stamp_sec <= last or stamp_sec - last > self._stale:
            self._wheel_acc = 0.0
        else:
            self._wheel_acc = -(qd - self._wheel_qd) * self._radius / (stamp_sec - last)
        self._wheel_qd = qd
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
        if self._last_stamp_sec is None:
            dt = self._nominal_dt
        else:
            dt = float(np.clip(stamp_sec - self._last_stamp_sec, 0.5 * self._nominal_dt, 2.0 * self._nominal_dt))
        self._last_stamp_sec = stamp_sec

        accel = np.array([msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z])
        gyro = np.array([msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z])
        wheel_v = self._wheel_v

        # One orientation step shared by both filters (already integrated per sample in
        # every_sample mode, so only gravity compensation is left).
        if self._every_sample:
            if not self._orientation.orientation_initialized:
                self._orientation.initialize_orientation_from_accel(accel)
            linear_acc_b = self._orientation.compensate_gravity(accel)
        else:
            linear_acc_b = self._orientation.step_orientation(accel, gyro, dt)
        v_y, v_z = self._policy_kf.kalman_update(linear_acc_b[1:3], wheel_v, dt)
        self._odom_kf.update(linear_acc_b, gyro, wheel_v, self._orientation.q_wb, dt)

        self._publish_body_state(msg.header.stamp, gyro, accel, v_y, v_z)
        self._publish_odom(msg.header.stamp, gyro)

        if self._orientation.tilt_angle() > self._fall_limit:
            self._policy_kf.reset()  # also resets the shared orientation estimator
            self._odom_kf.reset_velocity()
            self.get_logger().warn(
                f"Fall detected (tilt > {np.degrees(self._fall_limit):.0f} deg) -- resetting the filters' "
                "orientation/velocity estimate."
            )

    # ------------------------------------------------------------------ outputs

    def _publish_body_state(self, stamp, gyro, accel, v_y, v_z):
        out = StateEstimate()
        out.header.stamp = stamp
        out.header.frame_id = self._chassis_frame
        out.linear_velocity.y = float(v_y)
        out.linear_velocity.z = float(v_z)
        out.angular_velocity.x, out.angular_velocity.y, out.angular_velocity.z = map(float, gyro)
        out.linear_acceleration.x, out.linear_acceleration.y, out.linear_acceleration.z = map(float, accel)
        (
            out.orientation.x,
            out.orientation.y,
            out.orientation.z,
            out.orientation.w,
        ) = map(float, self._orientation.q_wb)
        self._body_state_pub.publish(out)

    def _publish_odom(self, stamp, gyro):
        q_base = quat_mul(self._orientation.q_wb, self._q_correction)
        pos = self._odom_kf.position
        R = self._R_base_chassis
        v_base = R @ self._odom_kf.velocity_b
        w_base = R @ gyro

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
        P_lin = R @ self._odom_kf.P[0:3, 0:3] @ R.T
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
