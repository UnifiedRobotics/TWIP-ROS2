# SPDX-License-Identifier: BSD-3-Clause

"""Publishes ``sensor_msgs/Imu`` to ROS 2 from a caller-supplied IMU reading.

Angular velocity and linear (proper) acceleration are passed in directly each call, in the sim's
native body-frame convention (X=lateral, Y=forward, Z=up), tagged ``frame_id="imu_link"`` and
stamped with simulation time. Like the real TM151 driver (twip_state_estimator/tm151_node), no
orientation is published (``orientation_covariance[0] = -1``): the ROS-side state_estimator node
estimates it.

Must be constructed after the ``isaacsim.ros2.bridge`` extension has been enabled.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


class ImuPublisher:
    """Publishes ``sensor_msgs/Imu`` on *topic*, tagged with *frame_id*."""

    def __init__(self, topic: str = "/imu", frame_id: str = "imu_link"):
        import rclpy
        from rclpy.node import Node
        from sensor_msgs.msg import Imu

        self._Imu = Imu
        self._frame_id = frame_id

        if not rclpy.ok():
            rclpy.init()

        self._node = Node("twip_imu_publisher")
        self._pub = self._node.create_publisher(Imu, topic, 10)

    def publish(self, ang_vel_b: "torch.Tensor", lin_acc_b: "torch.Tensor") -> None:
        from sim_time import stamp_now

        msg = self._Imu()
        msg.header.stamp = stamp_now()
        msg.header.frame_id = self._frame_id

        ang = ang_vel_b[0]
        acc = lin_acc_b[0]
        msg.angular_velocity.x = ang[0].item()
        msg.angular_velocity.y = ang[1].item()
        msg.angular_velocity.z = ang[2].item()

        msg.linear_acceleration.x = acc[0].item()
        msg.linear_acceleration.y = acc[1].item()
        msg.linear_acceleration.z = acc[2].item()

        # ROS convention for "no orientation estimate", same as tm151_node.
        msg.orientation_covariance[0] = -1.0

        self._pub.publish(msg)

    def close(self) -> None:
        self._node.destroy_node()
