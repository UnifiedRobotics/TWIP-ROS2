#!/usr/bin/env python3
"""RL policy node: builds the 17-dim observation, runs the trained policy, publishes /joint_cmd.

Same observation as the sim (scripts/isaacsim/src/launch_twip_isaacsim.py), in this order:

    ang_vel_b(3)  lin_acc_b(3)  [v_y, v_z](2)  [0, cmd_vel.linear.x, cmd_vel.angular.z](3)
    joint_pos(2)  joint_vel(2)  last_action(2)

  * ang_vel_b / lin_acc_b : /imu (raw gyro and proper acceleration, sim body frame)
  * v_y, v_z              : /lin_vel (the policy's Kalman filter output)
  * command               : /cmd_vel from twist_mux
  * joint state           : /joint_states, [left_wheel_joint, right_wheel_joint]
  * last_action           : the raw (unscaled) previous policy output

One policy step runs per exactly-synchronised (/imu, /lin_vel) pair, i.e. once per Kalman tick
(30 Hz). Output is twip_msgs/JointCmd on /joint_cmd with velocity = action * action_scale [rad/s].

Safety: this drives hardware, so the node publishes zero commands until enabled
(`ros2 service call /twip_policy/enable std_srvs/srv/SetBool "{data: true}"`, or auto_start),
and goes back to zero + disabled if the robot tilts past `fall_limit_deg` or any input goes stale.
Wheel positions are zeroed at enable time (the sim starts within +-0.2 rad; real encoders don't).
"""

import os
import time

import message_filters
import numpy as np
import rclpy
from geometry_msgs.msg import Twist, TwistStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import Imu, JointState
from std_srvs.srv import SetBool

from twip.twip.src.estimation import quat_to_matrix

try:
    from twip.twip.src.policy import TwipPolicy
except ImportError as exc:  # torch missing on the ROS python
    raise SystemExit(
        f"twip_policy_node needs a CPU torch on this Python ({exc}). Create a venv with "
        "`python3 -m venv --system-site-packages ~/twip_venv`, `pip install torch --index-url "
        "https://download.pytorch.org/whl/cpu`, and activate it before launching."
    ) from exc

# change me, has to be a package path, not absolute path
_DEFAULT_CHECKPOINT = "~/Projects/Twip/logs/skrl/twip/2026-09-04_13-15-40_ppo_torch/checkpoints/best_agent.pt"


class TwipPolicyNode(Node):
    def __init__(self):
        super().__init__("twip_policy")

        self.declare_parameter("checkpoint", _DEFAULT_CHECKPOINT)
        self.declare_parameter("device", "cpu")
        self.declare_parameter("action_scale", 30.0)
        self.declare_parameter("joint_names", ["left_wheel_joint", "right_wheel_joint"])
        self.declare_parameter("wheel_sign", [1.0, 1.0])
        self.declare_parameter("imu_topic", "/imu")
        self.declare_parameter("lin_vel_topic", "/lin_vel")
        self.declare_parameter("odom_topic", "/odom")
        self.declare_parameter("joint_states_topic", "/joint_states")
        self.declare_parameter("cmd_vel_topic", "/cmd_vel")
        self.declare_parameter("joint_cmd_topic", "/joint_cmd")
        self.declare_parameter("cmd_vel_timeout", 0.5)
        self.declare_parameter("stale_timeout", 0.2)
        self.declare_parameter("fall_limit_deg", 40.0)
        self.declare_parameter("auto_start", False)

        p = self.get_parameter
        self._scale = float(p("action_scale").value)
        self._joint_names = list(p("joint_names").value)
        self._sign = np.array(p("wheel_sign").value, dtype=float)
        self._cmd_timeout = float(p("cmd_vel_timeout").value)
        self._stale = float(p("stale_timeout").value)
        self._fall_limit = np.radians(float(p("fall_limit_deg").value))

        checkpoint = os.path.expanduser(p("checkpoint").value)
        self.get_logger().info(f"Loading policy checkpoint: {checkpoint}")
        self._policy = TwipPolicy(checkpoint, device=p("device").value)
        if self._policy.obs_dim != 17 or self._policy.action_dim != len(self._joint_names):
            raise ValueError(
                f"Policy is {self._policy.obs_dim}->{self._policy.action_dim}; expected 17 -> {len(self._joint_names)}"
            )

        self._enabled = bool(p("auto_start").value)
        self._last_action = np.zeros(self._policy.action_dim)
        self._joint_pos = None
        self._joint_vel = None
        self._joint_pos_offset = np.zeros(2)
        self._js_rx = 0.0
        self._tilt = None
        self._odom_rx = 0.0
        self._cmd = (0.0, 0.0)
        self._cmd_rx = 0.0
        self._announced_stale = False

        self.create_subscription(JointState, p("joint_states_topic").value, self._on_joint_states, 10)
        self.create_subscription(Odometry, p("odom_topic").value, self._on_odom, 10)
        self.create_subscription(Twist, p("cmd_vel_topic").value, self._on_cmd_vel, 1)
        self._pub = self.create_publisher(JointCmd, p("joint_cmd_topic").value, 10)
        self.create_service(SetBool, "~/enable", self._on_enable)

        imu_sub = message_filters.Subscriber(self, Imu, p("imu_topic").value)
        vel_sub = message_filters.Subscriber(self, TwistStamped, p("lin_vel_topic").value)
        # /lin_vel copies its stamp from the /imu sample it was computed from -> exact match.
        self._sync = message_filters.TimeSynchronizer([imu_sub, vel_sub], queue_size=50)
        self._sync.registerCallback(self._on_step)

        self.get_logger().info(
            f"Policy loaded (obs {self._policy.obs_dim}, action {self._policy.action_dim}). "
            + ("Enabled (auto_start)." if self._enabled else "DISABLED: publishing zeros until /twip_policy/enable is called.")
        )

    # ------------------------------------------------------------------ inputs

    def _on_joint_states(self, msg: JointState):
        try:
            idx = [msg.name.index(n) for n in self._joint_names]
        except ValueError:
            return
        self._joint_pos = np.array([msg.position[i] for i in idx], dtype=float) * self._sign
        self._joint_vel = np.array([msg.velocity[i] for i in idx], dtype=float) * self._sign
        self._js_rx = time.monotonic()

    def _on_odom(self, msg: Odometry):
        q = msg.pose.pose.orientation
        # Angle between body Z and world Z. base_link and chassis_link share the Z axis, so
        # this equals the sim's acos(-projected_gravity_b.z) termination measure.
        R = quat_to_matrix(np.array([q.x, q.y, q.z, q.w]))
        self._tilt = float(np.arccos(np.clip(R[2, 2], -1.0, 1.0)))
        self._odom_rx = time.monotonic()

    def _on_cmd_vel(self, msg: Twist):
        self._cmd = (msg.linear.x, msg.angular.z)
        self._cmd_rx = time.monotonic()

    def _on_enable(self, request, response):
        if request.data:
            if self._joint_pos is None or time.monotonic() - self._js_rx > self._stale:
                response.success = False
                response.message = "No fresh /joint_states; cannot zero wheel positions."
                return response
            self._joint_pos_offset = self._joint_pos.copy()
            self._last_action[:] = 0.0
            self._announced_stale = False
            self._enabled = True
            response.message = "Policy enabled."
        else:
            self._enabled = False
            response.message = "Policy disabled."
        response.success = True
        self.get_logger().info(response.message)
        return response

    # ------------------------------------------------------------------ control step

    def _on_step(self, imu: Imu, lin_vel: TwistStamped):
        if not self._enabled:
            self._publish(np.zeros(self._policy.action_dim))
            return

        now = time.monotonic()
        reason = None
        if self._joint_pos is None or now - self._js_rx > self._stale:
            reason = "/joint_states is stale"
        elif self._tilt is None or now - self._odom_rx > self._stale:
            reason = "/odom is stale"
        elif self._tilt > self._fall_limit:
            reason = f"tilt {np.degrees(self._tilt):.0f} deg > {np.degrees(self._fall_limit):.0f} deg"
        if reason is not None:
            self._enabled = False
            self._publish(np.zeros(self._policy.action_dim))
            self.get_logger().error(f"Policy disabled, commanding zero: {reason}. Re-enable via the service.")
            return

        cmd_x, cmd_wz = self._cmd if now - self._cmd_rx <= self._cmd_timeout else (0.0, 0.0)

        obs = np.concatenate(
            [
                [imu.angular_velocity.x, imu.angular_velocity.y, imu.angular_velocity.z],
                [imu.linear_acceleration.x, imu.linear_acceleration.y, imu.linear_acceleration.z],
                [lin_vel.twist.linear.y, lin_vel.twist.linear.z],
                [0.0, cmd_x, cmd_wz],
                self._joint_pos - self._joint_pos_offset,
                self._joint_vel,
                self._last_action,
            ]
        )
        action = self._policy.act(obs)
        self._last_action = action.astype(float)
        self._publish(action * self._scale)

    def _publish(self, wheel_velocity_sim):
        """wheel_velocity_sim: rad/s in the sim's sign convention; wheel_sign maps it back to
        the hardware's."""
        msg = JointCmd()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = self._joint_names
        msg.velocity = [float(v) for v in (np.asarray(wheel_velocity_sim) * self._sign)]
        self._pub.publish(msg)


def main():
    rclpy.init()
    node = TwipPolicyNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        # Leave the wheels commanded to zero on the way out.
        try:
            node._publish(np.zeros(node._policy.action_dim))
        except Exception:
            pass
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
