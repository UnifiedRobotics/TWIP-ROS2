"""Publishes the SYD TM151 IMU as sensor_msgs/Imu on /imu, in the Twip sim's body frame.

TM151 sensor frame (right-handed): +X out of the front face, +Z out of the metal housing, +Y to
the left seen from behind. Its accelerometer reports the *gravity vector*, i.e. minus the specific
force: -1 g on the axis pointing up at rest, and a push along +X first reads negative. The sim's
IMU (Isaac Lab) reports specific force (+9.8 on Z when upright and still, a push along +X reads
positive), so the raw accelerometer is multiplied by `accel_scale` = -9.8158 (m/s^2 per g, sign
flip included). Angular velocity is the raw gyro (rad/s); the gyro needs no sign change. Both are
rotated by the `imu_to_body` parameter into the body frame (base_link, ROS REP 103: X forward,
Y left/wheel axle, Z up). Mounted housing up with its front face forward, the TM151's frame already
is the body frame (identity), as imu_link in urdf/v2.

Orientation is the TM151's own on-board fusion (its Quaternion object, streamed alongside the
raw data): W-first, sensor -> device world, where the device world is Z-up like the sim's. It is
re-expressed as body -> world (`imu_world_to_world` is identity unless the device is configured
otherwise):

    R_wb = imu_world_to_world @ R(q_sensor) @ imu_to_body^T

The policy and the state estimator use it directly. Yaw is whatever the device reports; the
state estimator zeroes it for /odom. The first published sample is checked against the
accelerometer (both must agree on "up" while still), which catches a wrong imu_to_body or
imu_world_to_world.

Rate: the TM151 streams its output profile (Raw Sensor Data and Quaternion must be in it) at its
configured output rate, 50/100/200/400 Hz, set on the device (SYD's configuration tool). Polling
can't go faster: a request only re-sends the latest sample. `rate` is the output rate the device
is set to; the node checks the measured /imu rate against it and warns on a mismatch.

A gyro bias is estimated over the first `gyro_calib_s` seconds and subtracted from the published
angular velocity -- keep the robot still at startup. (The sim's gyro had no bias.)
"""

import threading
import time

import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Imu

from twip_state_estimator.estimation import quat_from_matrix, quat_to_matrix, tilt_angle
from twip_state_estimator.tm151.protocol import GRAVITY_MS2
from twip_state_estimator.tm151.serial_reader import SerialReader

# A raw sample is published with the latest quaternion only if that arrived at most this long ago
# (host time: the TM151's own frame timestamps are not reliable, they can stay frozen for seconds).
_MAX_QUAT_AGE_S = 0.1
# Output rates the TM151 supports [Hz].
_RATES_HZ = (50, 100, 200, 400)
# Warn when the measured /imu rate is off `rate` by more than this fraction.
_RATE_TOLERANCE = 0.1
# Startup check: orientation "up" vs. accelerometer "up" disagreeing by more than this is a config error.
_UP_CHECK_DEG = 10.0


class Tm151Node(Node):
    def __init__(self):
        super().__init__("tm151_node")

        self.declare_parameter("port", "/dev/ttyACM0")
        self.declare_parameter("baud", 115200)
        # The TM151's configured output rate [Hz] (50, 100, 200 or 400), i.e. the /imu rate. Set on
        # the device itself; this node only checks that the stream matches.
        self.declare_parameter("rate", 100)
        self.declare_parameter("frame_id", "imu_link")
        self.declare_parameter("topic", "/imu")
        # Row-major 3x3 rotation taking sensor-frame vectors into the sim body frame.
        self.declare_parameter("imu_to_body", [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0])
        # Row-major 3x3 rotation taking the TM151's world frame into the sim world (both Z up).
        self.declare_parameter("imu_world_to_world", [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0])
        self.declare_parameter("gyro_calib_s", 2.0)
        # m/s^2 per g. Negative: the TM151 reports the gravity vector (-specific force), the sim
        # reports specific force.
        self.declare_parameter("accel_scale", -GRAVITY_MS2)

        self._frame_id = self.get_parameter("frame_id").value
        self._accel_scale = float(self.get_parameter("accel_scale").value)
        self._calib_s = float(self.get_parameter("gyro_calib_s").value)

        self._R = self._rotation_param("imu_to_body")
        self._R_world = self._rotation_param("imu_world_to_world")

        self._pub = self.create_publisher(Imu, self.get_parameter("topic").value, 10)

        self._lock = threading.Lock()
        self._gyro_bias = np.zeros(3)
        self._calib_sum = np.zeros(3)
        self._calib_n = 0
        self._calib_start = None
        self._calibrated = self._calib_s <= 0.0
        self._first_sample_logged = False
        self._quat = None  # latest (host receive time, sensor -> device-world rotation matrix)
        self._rate_window = (None, 0)  # (start time, raw samples since) for the rate check

        rate = int(self.get_parameter("rate").value)
        if rate not in _RATES_HZ:
            raise ValueError(f"rate must be one of {_RATES_HZ} Hz, got {rate}")
        self._rate = rate
        self._reader = SerialReader(
            self.get_parameter("port").value,
            int(self.get_parameter("baud").value),
            self._on_object,
            on_error=self._on_reader_error,
        )
        self._reader.start()
        self.get_logger().info(
            f"Reading TM151 on {self._reader.port} @ {self._reader.baud} baud, "
            + f"expecting the device's {rate} Hz output stream (Raw Sensor Data + Quaternion)"
            + (f"; keep the robot still for {self._calib_s:.1f} s (gyro bias calibration)." if not self._calibrated else "")
        )

    def _rotation_param(self, name):
        R = np.array(self.get_parameter(name).value, dtype=float).reshape(3, 3)
        if not np.allclose(R @ R.T, np.eye(3), atol=1e-6):
            raise ValueError(f"{name} must be orthonormal, got:\n{R}")
        if np.linalg.det(R) < 0:
            self.get_logger().warn(f"{name} is a reflection (det < 0); gyro signs and orientation will be wrong.")
        return R

    def _on_object(self, obj):
        # Runs in the serial reader thread.
        if obj["type"] == "quaternion":
            w, x, y, z = obj["q"]  # TM151 order: scalar first
            self._quat = (time.monotonic(), quat_to_matrix(np.array([x, y, z, w], dtype=float)))
            return
        if obj["type"] != "raw":
            return
        self._check_rate()

        gyro = self._R @ np.array(obj["gyro"], dtype=float)
        accel = self._R @ (np.array(obj["accel"], dtype=float) * self._accel_scale)

        if not self._calibrated:
            now = time.monotonic()
            if self._calib_start is None:
                self._calib_start = now
            self._calib_sum += gyro
            self._calib_n += 1
            if now - self._calib_start >= self._calib_s:
                self._gyro_bias = self._calib_sum / max(self._calib_n, 1)
                self._calibrated = True
                self.get_logger().info(
                    f"Gyro bias (body frame, rad/s): {np.array2string(self._gyro_bias, precision=5)}"
                    f" from {self._calib_n} samples."
                )
            return

        gyro = gyro - self._gyro_bias

        if self._quat is None or time.monotonic() - self._quat[0] > _MAX_QUAT_AGE_S:
            self.get_logger().warn(
                "No recent orientation from the TM151 (Quaternion object); not publishing /imu.",
                throttle_duration_sec=5.0,
            )
            return
        q_wb = quat_from_matrix(self._R_world @ self._quat[1] @ self._R.T)

        msg = Imu()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self._frame_id
        msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z = map(float, gyro)
        msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z = map(float, accel)
        msg.orientation.x, msg.orientation.y, msg.orientation.z, msg.orientation.w = map(float, q_wb)
        self._pub.publish(msg)

        if not self._first_sample_logged:
            self._first_sample_logged = True
            self._check_first_sample(accel, q_wb)

    def _check_rate(self):
        """Every 5 s: compare the raw sample rate with `rate` (the device's configured output rate)."""
        now = time.monotonic()
        start, n = self._rate_window
        if start is None:
            self._rate_window = (now, 0)
            return
        self._rate_window = (start, n + 1)
        if now - start >= 5.0:
            measured = n / (now - start)
            if abs(measured - self._rate) > _RATE_TOLERANCE * self._rate:
                self.get_logger().warn(
                    f"TM151 streams raw data at {measured:.1f} Hz, but rate is {self._rate} Hz: set the device's "
                    "output rate (and its output profile: Raw Sensor Data + Quaternion) with SYD's configuration "
                    "tool, or set rate to match."
                )
            self._rate_window = (now, 0)

    def _check_first_sample(self, accel, q_wb):
        up_from_q = quat_to_matrix(q_wb)[2, :]  # world +Z in the body frame
        up_from_accel = accel / max(np.linalg.norm(accel), 1e-6)
        mismatch = np.degrees(np.arccos(np.clip(up_from_q @ up_from_accel, -1.0, 1.0)))
        self.get_logger().info(
            f"First /imu sample: accel = {np.array2string(accel, precision=2)} m/s^2 "
            f"(expect ~(0, 0, +9.8) when upright and still), tilt = {np.degrees(tilt_angle(q_wb)):.1f} deg."
        )
        if mismatch > _UP_CHECK_DEG:
            self.get_logger().error(
                f"Orientation and accelerometer disagree on 'up' by {mismatch:.0f} deg: check imu_to_body and "
                "imu_world_to_world (or the robot moved during startup)."
            )

    def _on_reader_error(self, exc):
        self.get_logger().fatal(f"TM151 serial reader stopped: {exc}")
        rclpy.try_shutdown()

    def destroy_node(self):
        self._reader.stop()
        super().destroy_node()


def main():
    rclpy.init()
    node = Tm151Node()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
