# SPDX-License-Identifier: BSD-3-Clause

"""Publishes ``sensor_msgs/Imu`` to ROS 2 from a caller-supplied IMU reading.

Orientation, angular velocity and linear (proper) acceleration are passed in directly each call,
in the robot root link's frame, and published in the ROS body frame (base_link, REP 103: X forward,
Y left, Z up), tagged ``frame_id="imu_link"`` and stamped with simulation time. ``mount_quat`` is
imu_link's rotation relative to the root link (XYZW, from twip_imu.imu_mount_quat; imu_link has
base_link's axes), so the output doesn't depend on which link the asset uses as its root. Like the real TM151 driver
(twip_state_estimator/tm151_node), the orientation is body -> world (Z up), XYZW; here it is the
simulator's exact orientation, where the TM151 reports its on-board fusion.

Must be constructed after the ``isaacsim.ros2.bridge`` extension has been enabled.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import torch


class ImuPublisher:
    """Publishes ``sensor_msgs/Imu`` on *topic*, tagged with *frame_id*."""

    def __init__(self, topic: str = "/imu", frame_id: str = "imu_link", mount_quat=(0.0, 0.0, 0.0, 1.0)):
        import rclpy
        from rclpy.node import Node
        from sensor_msgs.msg import Imu

        self._Imu = Imu
        self._frame_id = frame_id
        bx, by, bz, bw = (float(c) for c in mount_quat)
        self._q_mount = (bx, by, bz, bw)
        # R(q_mount)^T: root-frame vector -> imu_link-frame vector.
        self._R_T = np.array([
            [1 - 2 * (by * by + bz * bz), 2 * (bx * by - bz * bw), 2 * (bx * bz + by * bw)],
            [2 * (bx * by + bz * bw), 1 - 2 * (bx * bx + bz * bz), 2 * (by * bz - bx * bw)],
            [2 * (bx * bz - by * bw), 2 * (by * bz + bx * bw), 1 - 2 * (bx * bx + by * by)],
        ]).T

        if not rclpy.ok():
            rclpy.init()

        self._node = Node("twip_imu_publisher")
        self._pub = self._node.create_publisher(Imu, topic, 10)

    def publish(self, quat_w: "torch.Tensor", ang_vel_b: "torch.Tensor", lin_acc_b: "torch.Tensor") -> None:
        from sim_time import stamp_now

        msg = self._Imu()
        msg.header.stamp = stamp_now()
        msg.header.frame_id = self._frame_id

        # imu_link orientation q_root * q_mount; imu_link-frame vectors R(q_mount)^T v_root.
        x, y, z, w = (c.item() for c in quat_w[0])
        bx, by, bz, bw = self._q_mount
        msg.orientation.x = w * bx + x * bw + y * bz - z * by
        msg.orientation.y = w * by - x * bz + y * bw + z * bx
        msg.orientation.z = w * bz + x * by - y * bx + z * bw
        msg.orientation.w = w * bw - x * bx - y * by - z * bz

        gyro = self._R_T @ np.array([v.item() for v in ang_vel_b[0]])
        acc = self._R_T @ np.array([v.item() for v in lin_acc_b[0]])
        msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z = map(float, gyro)
        msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z = map(float, acc)

        self._pub.publish(msg)

    def close(self) -> None:
        self._node.destroy_node()
