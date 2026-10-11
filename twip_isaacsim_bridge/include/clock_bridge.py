# SPDX-License-Identifier: BSD-3-Clause

"""Publishes Isaac Sim's simulation time on ROS 2 /clock via an OmniGraph, for nodes that
run with `use_sim_time:=true` (robot_state_publisher, pointcloud_to_laserscan, slam_toolbox,
nav2, ...). Each consumer must set that parameter itself; this node only publishes the topic.

Must only be imported after a SimulationApp has been constructed, with isaacsim.ros2.bridge
already enabled.
"""

import omni.graph.core as og


class ClockBridge:
    def __init__(self, *, topic_name: str = "clock", graph_path: str = "/Graph/ROS_ClockBridge"):
        self.topic_name = topic_name
        self.graph_path = graph_path

    def create(self) -> None:
        """Author the OmniGraph. Safe to call once; re-running would create a second graph."""
        keys = og.Controller.Keys

        nodes = [
            ("OnPlaybackTick", "omni.graph.action.OnPlaybackTick"),
            ("Context", "isaacsim.ros2.bridge.ROS2Context"),
            ("ReadSimTime", "isaacsim.core.nodes.IsaacReadSimulationTime"),
            ("PublishClock", "isaacsim.ros2.bridge.ROS2PublishClock"),
        ]
        connections = [
            ("OnPlaybackTick.outputs:tick", "PublishClock.inputs:execIn"),
            ("Context.outputs:context", "PublishClock.inputs:context"),
            ("ReadSimTime.outputs:simulationTime", "PublishClock.inputs:timeStamp"),
        ]
        values = [
            ("PublishClock.inputs:topicName", self.topic_name),
        ]

        og.Controller.edit(
            {"graph_path": self.graph_path, "evaluator_name": "execution"},
            {keys.CREATE_NODES: nodes, keys.CONNECT: connections, keys.SET_VALUES: values},
        )

    def describe(self) -> None:
        print(f"[INFO] Clock bridge publishing rosgraph_msgs/Clock on /{self.topic_name}")
        print("[INFO] Downstream ROS2 nodes (robot_state_publisher, pointcloud_to_laserscan, "
              "slam_toolbox, nav2) need their own use_sim_time:=true to actually use it.")
