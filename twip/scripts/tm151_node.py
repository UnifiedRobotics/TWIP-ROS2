#!/usr/bin/env python3
"""Publishes the SYD TM151 IMU as sensor_msgs/Imu on /imu, in the Twip sim's body frame.

Angular velocity is the raw gyro (rad/s); linear acceleration is the raw accelerometer
converted from g to m/s^2, i.e. *proper* acceleration (reads +9.8 on Z when upright and still),
exactly like the sim's /imu. Both are rotated by the `imu_to_body` parameter into the sim/policy
body frame (X lateral/wheel axle, Y forward, Z up). No orientation is published
(orientation_covariance[0] = -1): the Kalman filter node estimates it.

A gyro bias is estimated over the first `gyro_calib_s` seconds and subtracted afterwards --
keep the robot still at startup. The Kalman filter integrates the gyro for orientation, and the
sim's gyro had no bias, so an uncorrected real one would tilt the estimate steadily.
"""

import threading
import time

import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Imu

from twip.twip.src.tm151.protocol import CMD_RAW_SENSOR, GRAVITY_MS2
from twip.twip.src.tm151.serial_reader import SerialReader


class Tm151Node(Node):
    def __init__(self):
        super().__init__("tm151_node")

        self.declare_parameter("port", "/dev/ttyACM0")
        self.declare_parameter("baud", 115200)
        # 0 = rely on the device's own auto-streamed output profile including Raw Sensor Data.
        self.declare_parameter("poll_hz", 100.0)
        self.declare_parameter("frame_id", "imu_link")
        self.declare_parameter("topic", "/imu")
        # Row-major 3x3 rotation taking sensor-frame vectors into the sim body frame.
        self.declare_parameter("imu_to_body", [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0])
        self.declare_parameter("gyro_calib_s", 2.0)
        self.declare_parameter("accel_scale", GRAVITY_MS2)  # m/s^2 per g

        self._frame_id = self.get_parameter("frame_id").value
        self._accel_scale = float(self.get_parameter("accel_scale").value)
        self._calib_s = float(self.get_parameter("gyro_calib_s").value)

        R = np.array(self.get_parameter("imu_to_body").value, dtype=float).reshape(3, 3)
        if not np.allclose(R @ R.T, np.eye(3), atol=1e-6):
            raise ValueError(f"imu_to_body must be orthonormal, got:\n{R}")
        if np.linalg.det(R) < 0:
            self.get_logger().warn("imu_to_body is a reflection (det < 0); gyro signs will be wrong.")
        self._R = R

        self._pub = self.create_publisher(Imu, self.get_parameter("topic").value, 10)

        self._lock = threading.Lock()
        self._gyro_bias = np.zeros(3)
        self._calib_sum = np.zeros(3)
        self._calib_n = 0
        self._calib_start = None
        self._calibrated = self._calib_s <= 0.0
        self._first_sample_logged = False

        poll_hz = float(self.get_parameter("poll_hz").value)
        self._reader = SerialReader(
            self.get_parameter("port").value,
            int(self.get_parameter("baud").value),
            self._on_object,
            request_cmds=[CMD_RAW_SENSOR],
            request_hz=poll_hz,
            on_error=self._on_reader_error,
        )
        self._reader.start()
        self.get_logger().info(
            f"Reading TM151 on {self._reader.port} @ {self._reader.baud} baud"
            + (f"; keep the robot still for {self._calib_s:.1f} s (gyro bias calibration)." if not self._calibrated else "")
        )

    def _on_object(self, obj):
        # Runs in the serial reader thread.
        if obj["type"] != "raw":
            return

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

        msg = Imu()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self._frame_id
        msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z = map(float, gyro)
        msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z = map(float, accel)
        msg.orientation_covariance[0] = -1.0  # no orientation estimate
        self._pub.publish(msg)

        if not self._first_sample_logged:
            self._first_sample_logged = True
            self.get_logger().info(
                f"First /imu sample: accel = {np.array2string(accel, precision=2)} m/s^2 "
                "(expect ~(0, 0, +9.8) when upright and still)."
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
