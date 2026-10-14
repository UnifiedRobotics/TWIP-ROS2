# SPDX-License-Identifier: BSD-3-Clause

"""Joint state + TF bridge between Isaac Sim and ROS 2, built from isaacsim.ros2.bridge /
isaacsim.core.nodes OmniGraph nodes.

Optionally publishes /joint_states (sensor_msgs/JointState) from the articulation's joint state
(publish_joint_states; off in launch_twip_isaacsim.py, which publishes post-step joint states
itself, see joint_state_publisher.py: IsaacReadJointState reports the previous physics step), and,
if publish_odom, odom -> base_link TF plus nav_msgs/Odometry via IsaacComputeOdometry.

Takes the articulation's exact PhysicsArticulationRootAPI prim path and frame ids as
arguments; not tied to any specific robot.

Must only be imported after a SimulationApp has been constructed, with isaacsim.ros2.bridge
already enabled.
"""

import omni.graph.core as og
import usdrt.Sdf

from clock_bridge import TICK_NODES, graph_spec


class JointStateBridge:
    """Creates an OmniGraph publishing /joint_states, and optionally odom -> base_link TF and
    nav_msgs/Odometry, for one articulated robot.
    """

    def __init__(
        self,
        articulation_root_path: str,
        *,
        base_frame_id: str = "base_link",
        odom_frame_id: str = "odom",
        joint_states_topic: str = "joint_states",
        odom_topic: str = "odom",
        tf_topic: str = "tf",
        publish_odom: bool = True,
        publish_joint_states: bool = True,
        graph_path: str = "/Graph/ROS_JointStateBridge",
        trigger: str = "render",
    ):
        self.articulation_root_path = articulation_root_path
        self.base_frame_id = base_frame_id
        self.odom_frame_id = odom_frame_id
        self.joint_states_topic = joint_states_topic
        self.odom_topic = odom_topic
        self.tf_topic = tf_topic
        self.publish_odom = publish_odom
        self.publish_joint_states = publish_joint_states
        self.graph_path = graph_path
        self.trigger = trigger
        self.tick_type, self.tick_out = TICK_NODES[trigger]

    def create(self) -> None:
        """Author the OmniGraph. Safe to call once; re-running would create a second graph."""
        if not (self.publish_joint_states or self.publish_odom):
            return
        keys = og.Controller.Keys

        nodes = [
            ("Tick", self.tick_type),
            ("Context", "isaacsim.ros2.bridge.ROS2Context"),
            ("ReadSimTime", "isaacsim.core.nodes.IsaacReadSimulationTime"),
        ]
        connections = []
        values = []
        if self.publish_joint_states:
            nodes += [
                ("ReadJointState", "isaacsim.sensors.physics.IsaacReadJointState"),
                ("PublishJointState", "isaacsim.ros2.bridge.ROS2PublishJointState"),
            ]
            connections += [
                (f"Tick.{self.tick_out}", "ReadJointState.inputs:execIn"),
                ("ReadJointState.outputs:execOut", "PublishJointState.inputs:execIn"),
                ("ReadJointState.outputs:jointNames", "PublishJointState.inputs:jointNames"),
                ("ReadJointState.outputs:jointPositions", "PublishJointState.inputs:jointPositions"),
                ("ReadJointState.outputs:jointVelocities", "PublishJointState.inputs:jointVelocities"),
                ("ReadJointState.outputs:jointEfforts", "PublishJointState.inputs:jointEfforts"),
                ("ReadJointState.outputs:jointDofTypes", "PublishJointState.inputs:jointDofTypes"),
                ("ReadJointState.outputs:stageMetersPerUnit", "PublishJointState.inputs:stageMetersPerUnit"),
                ("ReadJointState.outputs:sensorTime", "PublishJointState.inputs:sensorTime"),
                ("Context.outputs:context", "PublishJointState.inputs:context"),
            ]
            values += [
                ("ReadJointState.inputs:prim", [usdrt.Sdf.Path(self.articulation_root_path)]),
                ("PublishJointState.inputs:topicName", self.joint_states_topic),
            ]

        if self.publish_odom:
            nodes += [
                ("ComputeOdometry", "isaacsim.core.nodes.IsaacComputeOdometry"),
                ("PublishOdometry", "isaacsim.ros2.bridge.ROS2PublishOdometry"),
                ("TFOdomToRobot", "isaacsim.ros2.bridge.ROS2PublishRawTransformTree"),
            ]
            connections += [
                (f"Tick.{self.tick_out}", "ComputeOdometry.inputs:execIn"),
                ("ComputeOdometry.outputs:execOut", "PublishOdometry.inputs:execIn"),
                ("ComputeOdometry.outputs:execOut", "TFOdomToRobot.inputs:execIn"),
                ("ComputeOdometry.outputs:position", "PublishOdometry.inputs:position"),
                ("ComputeOdometry.outputs:orientation", "PublishOdometry.inputs:orientation"),
                ("ComputeOdometry.outputs:linearVelocity", "PublishOdometry.inputs:linearVelocity"),
                ("ComputeOdometry.outputs:angularVelocity", "PublishOdometry.inputs:angularVelocity"),
                ("ComputeOdometry.outputs:position", "TFOdomToRobot.inputs:translation"),
                ("ComputeOdometry.outputs:orientation", "TFOdomToRobot.inputs:rotation"),
                ("Context.outputs:context", "PublishOdometry.inputs:context"),
                ("Context.outputs:context", "TFOdomToRobot.inputs:context"),
                ("ReadSimTime.outputs:simulationTime", "PublishOdometry.inputs:timeStamp"),
                ("ReadSimTime.outputs:simulationTime", "TFOdomToRobot.inputs:timeStamp"),
            ]
            values += [
                ("ComputeOdometry.inputs:chassisPrim", [usdrt.Sdf.Path(self.articulation_root_path)]),
                ("PublishOdometry.inputs:topicName", self.odom_topic),
                ("PublishOdometry.inputs:odomFrameId", self.odom_frame_id),
                ("PublishOdometry.inputs:chassisFrameId", self.base_frame_id),
                ("TFOdomToRobot.inputs:topicName", self.tf_topic),
                ("TFOdomToRobot.inputs:parentFrameId", self.odom_frame_id),
                ("TFOdomToRobot.inputs:childFrameId", self.base_frame_id),
            ]

        og.Controller.edit(
            graph_spec(self.graph_path, self.trigger),
            {keys.CREATE_NODES: nodes, keys.CONNECT: connections, keys.SET_VALUES: values},
        )

    def describe(self) -> None:
        """Print the active topics and matching robot_state_publisher / rviz2 setup instructions."""
        if self.publish_joint_states:
            print(f"[INFO] Joint state bridge publishing sensor_msgs/JointState on /{self.joint_states_topic}")
            print("[INFO] Launch robot_state_publisher (fed by this topic) to get the robot's internal TF tree.")
        if self.publish_odom:
            print(f"[INFO] Publishing nav_msgs/Odometry on /{self.odom_topic} and "
                  f"{self.odom_frame_id} -> {self.base_frame_id} on /{self.tf_topic}")
            print(f"[INFO] In rviz2: set Fixed Frame to '{self.odom_frame_id}' (or 'map', once "
                  "slam_toolbox/nav2 is running and publishing map -> odom) and add a RobotModel display.")
        else:
            print(f"[INFO] Ground-truth odometry disabled -- {self.odom_frame_id} -> {self.base_frame_id} "
                  "comes from the ROS-side state_estimator (twip_state_estimator), as on the real robot.")
