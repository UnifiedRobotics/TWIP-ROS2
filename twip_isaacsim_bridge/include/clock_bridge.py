# SPDX-License-Identifier: BSD-3-Clause

"""Publishes Isaac Sim's simulation time on ROS 2 /clock via an OmniGraph, for nodes that
run with `use_sim_time:=true` (robot_state_publisher, pointcloud_to_laserscan, slam_toolbox,
nav2, ...). Each consumer must set that parameter itself; this node only publishes the topic.

Must only be imported after a SimulationApp has been constructed, with isaacsim.ros2.bridge
already enabled.
"""

import omni.graph.core as og

# OmniGraph node that drives a bridge graph: "render" ticks once per app update (rendered
# frame), "physics" once per physics step -- needed when physics runs faster than rendering.
TICK_NODES = {
    "render": ("omni.graph.action.OnPlaybackTick", "outputs:tick"),
    "physics": ("isaacsim.core.nodes.OnPhysicsStep", "outputs:step"),
}


def graph_spec(graph_path: str, trigger: str) -> dict:
    """og.Controller.edit graph settings. Physics-step graphs must compute on demand: Isaac Sim
    only fires OnPhysicsStep in on-demand graphs, then evaluates them once per physics step."""
    spec = {"graph_path": graph_path, "evaluator_name": "execution"}
    if trigger == "physics":
        spec["pipeline_stage"] = og.GraphPipelineStage.GRAPH_PIPELINE_STAGE_ONDEMAND
    return spec


class ClockBridge:
    def __init__(self, *, topic_name: str = "clock", graph_path: str = "/Graph/ROS_ClockBridge", trigger: str = "render"):
        self.topic_name = topic_name
        self.graph_path = graph_path
        self.trigger = trigger
        self.tick_type, self.tick_out = TICK_NODES[trigger]

    def create(self) -> None:
        """Author the OmniGraph. Safe to call once; re-running would create a second graph."""
        keys = og.Controller.Keys

        nodes = [
            ("Tick", self.tick_type),
            ("Context", "isaacsim.ros2.bridge.ROS2Context"),
            ("ReadSimTime", "isaacsim.core.nodes.IsaacReadSimulationTime"),
            ("PublishClock", "isaacsim.ros2.bridge.ROS2PublishClock"),
        ]
        connections = [
            (f"Tick.{self.tick_out}", "PublishClock.inputs:execIn"),
            ("Context.outputs:context", "PublishClock.inputs:context"),
            ("ReadSimTime.outputs:simulationTime", "PublishClock.inputs:timeStamp"),
        ]
        values = [
            ("PublishClock.inputs:topicName", self.topic_name),
        ]

        og.Controller.edit(
            graph_spec(self.graph_path, self.trigger),
            {keys.CREATE_NODES: nodes, keys.CONNECT: connections, keys.SET_VALUES: values},
        )

    def describe(self) -> None:
        print(f"[INFO] Clock bridge publishing rosgraph_msgs/Clock on /{self.topic_name}")
        print("[INFO] Downstream ROS2 nodes (robot_state_publisher, pointcloud_to_laserscan, "
              "slam_toolbox, nav2) need their own use_sim_time:=true to actually use it.")
