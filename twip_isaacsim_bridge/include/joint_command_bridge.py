# SPDX-License-Identifier: BSD-3-Clause

"""Minimal ROS 2 /joint_commands subscriber: the sim-side stand-in for the wheel hardware node.

Receives ``sensor_msgs/JointState`` from twip_policy (twip_controller), looks up the configured
joints by name, and stores their target velocities [rad/s] in that order. Like a hardware
watchdog, ``velocities()`` returns zeros if no command arrived within ``timeout`` seconds
(wall clock: the policy publishes at ~30 Hz whenever the sim is producing sensor data).

Must be constructed after the isaacsim.ros2.bridge extension has been enabled, since rclpy
here is the Omniverse-compiled build that extension provides, not the system rclpy.

The node is spun by its own executor rather than ``rclpy.spin_once(node)``, which shares one
global executor across every node in the process: another node with a constantly-ready
subscription can starve this one, so that messages are mostly never delivered.
"""

import time


class JointCommandSubscriber:
    def __init__(self, joint_names, topic: str = "/joint_commands", timeout: float = 0.5):
        import rclpy
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.node import Node
        from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
        from sensor_msgs.msg import JointState

        self._joint_names = list(joint_names)
        self._timeout = timeout
        self._velocities = [0.0] * len(self._joint_names)
        self._last_rx = None
        self._warned_missing = False

        if not rclpy.ok():
            rclpy.init()

        outer = self

        class _Subscriber(Node):
            def __init__(self) -> None:
                super().__init__("twip_isaacsim_joint_command_bridge")
                # Only the latest command matters: depth 1, best effort (also accepts reliable
                # publishers), like the ROS-side nodes' sensor inputs.
                qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=1)
                self.create_subscription(JointState, topic, self._on_cmd, qos)

            def _on_cmd(self, msg: JointState) -> None:
                try:
                    idx = [list(msg.name).index(n) for n in outer._joint_names]
                    outer._velocities = [float(msg.velocity[i]) for i in idx]
                except (ValueError, IndexError):
                    if not outer._warned_missing:
                        self.get_logger().warn(
                            f"{topic} needs velocities for {outer._joint_names}; got names {list(msg.name)}"
                        )
                        outer._warned_missing = True
                    return
                outer._last_rx = time.monotonic()

        self._node = _Subscriber()
        self._executor = SingleThreadedExecutor()
        self._executor.add_node(self._node)

    def spin(self) -> None:
        """Process any pending ROS 2 messages without blocking."""
        self._executor.spin_once(timeout_sec=0.0)

    def velocities(self) -> list:
        """Latest commanded velocities [rad/s] in joint_names order, or zeros if stale."""
        if self._last_rx is None or time.monotonic() - self._last_rx > self._timeout:
            return [0.0] * len(self._joint_names)
        return list(self._velocities)

    def close(self) -> None:
        self._executor.remove_node(self._node)
        self._node.destroy_node()
