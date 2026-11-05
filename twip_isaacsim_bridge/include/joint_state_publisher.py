# SPDX-License-Identifier: BSD-3-Clause

"""Publishes the wheels' sensor_msgs/JointState from the main sim loop, after each physics step.

Replaces the OmniGraph IsaacReadJointState publisher for /joint_states: that node is evaluated
before the physics step, so it published the previous step's velocity under the current stamp,
and it went out after /imu. Together that gave the state estimator and the policy wheel velocity
two physics steps older than the IMU sample they were paired with, an inconsistency the policy
never saw in training (Isaac Lab samples both from the same step), which made it chatter
(tools/lockstep_eval.py --omnigraph-joints --stale-wheels reproduces it).

Publishing here, right before the IMU sample of the same step, gives the state estimator
matching wheel data when the IMU triggers its control tick. Positions are unwrapped (the
articulation reports continuous joints wrapped to +-2 pi), like a real wheel encoder count.
"""

import math


class JointStatePublisher:
    """Publishes ``sensor_msgs/JointState`` for ``joint_names`` on *topic*, stamped with sim time."""

    def __init__(self, joint_names, topic: str = "/joint_states"):
        import rclpy
        from rclpy.node import Node
        from sensor_msgs.msg import JointState

        self._JointState = JointState
        self._names = list(joint_names)
        self._unwrapped = None
        self._last_raw = None

        if not rclpy.ok():
            rclpy.init()

        self._node = Node("twip_joint_state_publisher")
        self._pub = self._node.create_publisher(JointState, topic, 10)

    def _unwrap(self, raw):
        if self._last_raw is None:
            self._unwrapped = list(raw)
        else:
            for i, (now, last) in enumerate(zip(raw, self._last_raw)):
                delta = (now - last + math.pi) % (2.0 * math.pi) - math.pi
                self._unwrapped[i] += delta
        self._last_raw = list(raw)
        return self._unwrapped

    def reset(self) -> None:
        """Forget the unwrapping history (e.g. after a respawn teleports the robot)."""
        self._unwrapped = self._last_raw = None

    def publish(self, positions, velocities, efforts=None) -> None:
        from sim_time import stamp_now

        msg = self._JointState()
        msg.header.stamp = stamp_now()
        msg.name = self._names
        import numpy as np

        msg.position = [float(p) for p in self._unwrap([float(p) for p in np.ravel(positions)])]
        msg.velocity = [float(v) for v in np.ravel(velocities)]
        if efforts is not None:
            msg.effort = [float(e) for e in np.ravel(efforts)]
        self._pub.publish(msg)

    def describe(self, topic: str) -> None:
        print(f"[INFO] Joint states (post-step, unwrapped positions) on sensor_msgs/JointState {topic}")
