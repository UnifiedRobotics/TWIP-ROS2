"""RL policy node: builds the 17-dim observation, runs the trained policy, publishes /joint_commands.

Same observation as the sim (scripts/isaacsim/src/launch_twip_isaacsim.py), in this order:

    ang_vel_b(3)  lin_acc_b(3)  [v_y, v_z](2)  [0, cmd_vel.linear.x, cmd_vel.angular.z](3)
    joint_pos(2)  joint_vel(2)  last_action(2)

  * ang_vel_b, lin_acc_b, v_y, v_z : /body_states (twip_msgs/StateEstimate from twip_state_estimator:
                                     gyro, proper acceleration and Kalman-filtered velocity of one
                                     IMU sample, sim body frame)
  * command                        : /cmd_vel from twist_mux
  * joint state                    : /joint_states, [left_wheel_joint, right_wheel_joint]
  * last_action                    : the raw (unscaled) previous policy output

One policy step runs per /body_states message, i.e. once per estimator tick (30 Hz). Output is
sensor_msgs/JointState on /joint_commands with velocity = action * action_scale [rad/s]
(position/effort left empty); the hardware node turns it into wheel commands.

The checkpoint is looked up in this package's policy/ directory (share/twip_controller/policy):
the `checkpoint` parameter is a file name relative to it, e.g. `best_agent.pt`. An absolute path
is used as-is.

Safety: this drives hardware, so the node publishes zero commands until enabled
(`ros2 service call /twip_policy/enable std_srvs/srv/SetBool "{data: true}"`, or auto_start),
and goes back to zero + disabled if the robot tilts past `fall_limit_deg` or /joint_states goes
stale. Wheel positions are zeroed at enable time (the sim starts within +-0.2 rad; real encoders
don't).
"""

import glob
import os
import time

import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import Twist
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState
from std_srvs.srv import SetBool
from twip_msgs.msg import StateEstimate

try:
    from twip_controller.policy import TwipPolicy
except ImportError as exc:  # torch missing on the ROS python
    raise SystemExit(
        f"twip_policy needs a CPU torch on this Python ({exc}). Create a venv with "
        "`python3 -m venv --system-site-packages ~/twip_venv`, `pip install torch --index-url "
        "https://download.pytorch.org/whl/cpu`, and activate it before launching."
    ) from exc

import torch  # noqa: E402  (available once the import above succeeded)

# One intra-op thread: the network is tiny (~35 us per step), and the default thread pool only
# competes with the estimator / simulator for CPU, which shows up as timing jitter.
torch.set_num_threads(1)

# Newest-sample-only QoS for the high-rate inputs (best effort also accepts reliable publishers).
SENSOR_QOS = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=1)

_DEFAULT_CHECKPOINT = "best_agent.pt"


def resolve_checkpoint(checkpoint: str) -> str:
    """Absolute paths are used as-is; anything else is relative to share/twip_controller/policy."""
    policy_dir = os.path.join(get_package_share_directory("twip_controller"), "policy")
    path = os.path.join(policy_dir, os.path.expanduser(checkpoint))  # join keeps an absolute path as-is
    if not os.path.isfile(path):
        available = sorted(os.path.relpath(f, policy_dir) for f in glob.glob(os.path.join(policy_dir, "**", "*.pt"), recursive=True))
        raise FileNotFoundError(
            f"Policy checkpoint not found: {path}. Put the .pt file in twip_controller/policy/ and rebuild "
            f"(or build with --symlink-install). Installed checkpoints: {available or 'none'}"
        )
    return path


def tilt_from_quat(x: float, y: float, z: float, w: float) -> float:
    """Angle (rad) between body Z and world Z of an XYZW body->world quaternion. Equals the sim's
    acos(-projected_gravity_b.z) termination measure."""
    r22 = 1.0 - 2.0 * (x * x + y * y)
    return float(np.arccos(np.clip(r22, -1.0, 1.0)))


class TwipPolicyNode(Node):
    def __init__(self):
        super().__init__("twip_policy")

        self.declare_parameter("checkpoint", _DEFAULT_CHECKPOINT)
        self.declare_parameter("device", "cpu")
        self.declare_parameter("action_scale", 30.0)
        self.declare_parameter("joint_names", ["left_wheel_joint", "right_wheel_joint"])
        self.declare_parameter("wheel_sign", [1.0, 1.0])
        self.declare_parameter("body_state_topic", "/body_states")
        self.declare_parameter("joint_states_topic", "/joint_states")
        self.declare_parameter("cmd_vel_topic", "/cmd_vel")
        self.declare_parameter("joint_commands_topic", "/joint_commands")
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

        checkpoint = resolve_checkpoint(p("checkpoint").value)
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
        self._cmd = (0.0, 0.0)
        self._cmd_rx = 0.0

        self.create_subscription(JointState, p("joint_states_topic").value, self._on_joint_states, SENSOR_QOS)
        self.create_subscription(Twist, p("cmd_vel_topic").value, self._on_cmd_vel, 1)
        self.create_subscription(StateEstimate, p("body_state_topic").value, self._on_step, SENSOR_QOS)
        self._pub = self.create_publisher(JointState, p("joint_commands_topic").value, 1)
        self._last_step_stamp = None
        self._period = None  # control period, measured from /body_states stamps
        self.create_service(SetBool, "~/enable", self._on_enable)

        self.get_logger().info(
            f"Policy loaded (obs {self._policy.obs_dim}, action {self._policy.action_dim}). "
            + ("Enabled (auto_start)." if self._enabled else "DISABLED: publishing zeros until /twip_policy/enable is called.")
        )

    def _now(self) -> float:
        """Node-clock seconds: /clock (Isaac Sim) when use_sim_time is set, wall time otherwise."""
        return self.get_clock().now().nanoseconds * 1e-9

    # ------------------------------------------------------------------ inputs

    def _on_joint_states(self, msg: JointState):
        try:
            idx = [msg.name.index(n) for n in self._joint_names]
        except ValueError:
            return
        self._joint_pos = np.array([msg.position[i] for i in idx], dtype=float) * self._sign
        self._joint_vel = np.array([msg.velocity[i] for i in idx], dtype=float) * self._sign
        self._js_rx = self._now()

    def _on_cmd_vel(self, msg: Twist):
        self._cmd = (msg.linear.x, msg.angular.z)
        self._cmd_rx = self._now()

    def _on_enable(self, request, response):
        if request.data:
            if self._joint_pos is None or self._now() - self._js_rx > self._stale:
                response.success = False
                response.message = "No fresh /joint_states; cannot zero wheel positions."
                return response
            self._joint_pos_offset = self._joint_pos.copy()
            self._last_action[:] = 0.0
            self._enabled = True
            response.message = "Policy enabled."
        else:
            self._enabled = False
            response.message = "Policy disabled."
        response.success = True
        self.get_logger().info(response.message)
        return response

    # ------------------------------------------------------------------ control step

    def _on_step(self, state: StateEstimate):
        t_start = time.perf_counter()
        stamp = state.header.stamp.sec + state.header.stamp.nanosec * 1e-9
        if self._last_step_stamp is not None and stamp > self._last_step_stamp:
            dt = stamp - self._last_step_stamp
            self._period = dt if self._period is None else 0.95 * self._period + 0.05 * dt
        self._last_step_stamp = stamp
        self._step(state)
        elapsed = time.perf_counter() - t_start
        if self._period is not None and elapsed > 0.2 * self._period:
            self.get_logger().warn(
                f"Policy step took {elapsed * 1e3:.1f} ms, over 20% of the {self._period * 1e3:.1f} ms control period",
                throttle_duration_sec=5.0,
            )

    def _step(self, state: StateEstimate):
        if not self._enabled:
            self._publish(np.zeros(self._policy.action_dim))
            return

        now = self._now()
        q = state.orientation
        tilt = tilt_from_quat(q.x, q.y, q.z, q.w)
        reason = None
        if self._joint_pos is None or now - self._js_rx > self._stale:
            reason = "/joint_states is stale"
        elif tilt > self._fall_limit:
            reason = f"tilt {np.degrees(tilt):.0f} deg > {np.degrees(self._fall_limit):.0f} deg"
        if reason is not None:
            self._enabled = False
            self._publish(np.zeros(self._policy.action_dim))
            self.get_logger().error(f"Policy disabled, commanding zero: {reason}. Re-enable via the service.")
            return

        cmd_x, cmd_wz = self._cmd if now - self._cmd_rx <= self._cmd_timeout else (0.0, 0.0)

        w, a, v = state.angular_velocity, state.linear_acceleration, state.linear_velocity
        obs = np.concatenate(
            [
                [w.x, w.y, w.z],
                [a.x, a.y, a.z],
                [v.y, v.z],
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
        msg = JointState()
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
