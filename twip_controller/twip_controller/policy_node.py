"""RL policy node: builds the policy observation, runs the trained policy, publishes /joint_commands.

The observation is built exactly as the checkpoint was trained, from the training run's
params/env.yaml next to it (see obs_layout.py): the terms, their order, the action history, the
action scale and the control rate all come from there, so a checkpoint with a different
observation needs no change here. Sources:

  * gyro, acceleration (raw or    : /imu (sensor_msgs/Imu, sim body frame), the sample whose stamp
    gravity-compensated), gravity,  the /body_states message carries; gravity and compensation use
    orientation, heading error      the IMU's own orientation (formulas in obs_layout.py)
  * velocity                      : /body_states (twip_msgs/StateEstimate from twip_state_estimator:
                                    Kalman-filtered body velocity)
  * joint state                   : /joint_states, [left_wheel_joint, right_wheel_joint], the sample
                                    whose stamp is nearest the /imu sample's
  * command                       : /cmd_vel from twist_mux, as [0, linear.x, angular.z]
  * past actions                  : the raw (unscaled) previous policy outputs, oldest first

So every sensor term describes one instant. Commands are setpoints (latest /cmd_vel).

Body frame: base_link (X forward, Y left, Z up), as /imu and /body_states. A checkpoint trained in
the legacy Y-forward frame (detected from its velocity term, see obs_layout.py) gets its IMU terms
rotated into that frame and its wheel values mapped to that model's wheel naming and sign.

Wheel convention (urdf/v2): both wheel joints turn about +Y, so a positive velocity rolls forward.

Heading hold (`heading_hold`, the same law as TWIP-RL's TwipVelocityCommand): the commanded yaw
rate omega_ref is integrated into a target heading, and the policy is given
clip(omega_ref + heading_stiffness * wrap(target - heading), +-heading_max_rate) as its yaw-rate
command, so yaw-rate errors no longer accumulate into heading drift and a zero command holds heading. The heading is the IMU's
(`heading_source: imu`) or the gyro integrated about world Z (`gyro`); only its changes matter.
The target is reset to the current heading on enable/disable and kept within
heading_max_error of it (anti-windup).

A checkpoint without its env.yaml is only accepted if it has the legacy 17-value layout.

One policy step runs per /body_states message, i.e. once per estimator tick; the estimator's
control_rate must match the checkpoint's, and the /imu rate its sim.dt (mismatches are logged). Output is
sensor_msgs/JointState on /joint_commands with velocity = action * action_scale [rad/s]
(position/effort left empty); the hardware node turns it into wheel commands.

The checkpoint is looked up in this package's policy/ directory (share/twip_controller/policy):
the `checkpoint` parameter is a file name relative to it, e.g. `best_agent.pt`. An absolute path
is used as-is.

Safety: this drives hardware, so the node publishes zero commands until enabled
(`ros2 service call /twip_policy/enable std_srvs/srv/SetBool "{data: true}"`, or auto_start),
and goes back to zero + disabled if the robot tilts past `fall_limit_deg` (from the /imu
orientation) or /joint_states or /imu goes stale or out of sync. Wheel positions are zeroed at
enable time (the sim starts within +-0.2 rad; real encoders don't).
"""

import glob
import os
import time
from collections import deque

import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import Twist
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Imu, JointState
from std_srvs.srv import SetBool
from twip_msgs.msg import StateEstimate

from twip_controller.obs_layout import (
    compensated_acceleration,
    find_env_yaml,
    heading,
    legacy_layout,
    load_layout,
    projected_gravity,
    legacy_wheels,
    quat_to_y_forward,
    to_y_forward,
    wrap_angle,
)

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

# /imu and /joint_states samples kept for stamp matching (~0.1 s at 100 Hz).
_IMU_BUFFER = 10
_JS_BUFFER = 10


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


def _stamp_to_sec(stamp) -> float:
    return stamp.sec + stamp.nanosec * 1e-9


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
        # Normally taken from the checkpoint's env.yaml; set > 0 to override.
        self.declare_parameter("action_scale", 0.0)
        # The training run's params/env.yaml; "" = <run>/params/env.yaml next to the checkpoint.
        self.declare_parameter("env_yaml", "")
        self.declare_parameter("joint_names", ["left_wheel_joint", "right_wheel_joint"])
        self.declare_parameter("wheel_sign", [1.0, 1.0])
        self.declare_parameter("body_state_topic", "/body_states")
        self.declare_parameter("imu_topic", "/imu")
        self.declare_parameter("joint_states_topic", "/joint_states")
        self.declare_parameter("cmd_vel_topic", "/cmd_vel")
        self.declare_parameter("joint_commands_topic", "/joint_commands")
        self.declare_parameter("cmd_vel_timeout", 0.5)
        self.declare_parameter("stale_timeout", 0.2)
        self.declare_parameter("fall_limit_deg", 40.0)
        self.declare_parameter("auto_start", False)
        # Max |/joint_states stamp - /imu stamp| for the two to count as the same instant [s];
        # 0 = 1.5 training sensor periods (sim.dt). sync_joint_states: false uses the latest sample
        # (for a wheel driver that doesn't stamp its messages).
        self.declare_parameter("max_stamp_skew", 0.0)
        self.declare_parameter("sync_joint_states", True)
        # Heading hold (see module doc). stiffness, max_rate and max_error must equal the training
        # command's heading_stiffness, heading_max_rate and max_heading_error (TWIP-RL
        # TwipVelocityCommandCfg). max_error 0 = max_rate / stiffness.
        self.declare_parameter("heading_hold", False)
        self.declare_parameter("heading_source", "imu")
        self.declare_parameter("heading_stiffness", 1.0)
        self.declare_parameter("heading_max_rate", 1.0)
        self.declare_parameter("heading_max_error", 0.0)

        p = self.get_parameter
        self._joint_names = list(p("joint_names").value)
        self._sign = np.array(p("wheel_sign").value, dtype=float)
        self._cmd_timeout = float(p("cmd_vel_timeout").value)
        self._stale = float(p("stale_timeout").value)
        self._fall_limit = np.radians(float(p("fall_limit_deg").value))

        checkpoint = resolve_checkpoint(p("checkpoint").value)
        self.get_logger().info(f"Loading policy checkpoint: {checkpoint}")
        self._policy = TwipPolicy(checkpoint, device=p("device").value)
        if self._policy.action_dim != len(self._joint_names):
            raise ValueError(f"Policy has {self._policy.action_dim} actions; expected {len(self._joint_names)}")
        env_yaml = p("env_yaml").value or find_env_yaml(checkpoint)
        if env_yaml:
            self._layout = load_layout(env_yaml, self._policy.action_dim)
        elif self._policy.obs_dim == 17:
            self._layout = legacy_layout(self._policy.action_dim)
        else:
            raise FileNotFoundError(
                f"No params/env.yaml found for {checkpoint}: copy the whole training run folder (with params/) "
                "into twip_controller/policy/, or set the env_yaml parameter."
            )
        if self._layout.obs_dim != self._policy.obs_dim:
            raise ValueError(
                f"{self._layout.source} describes {self._layout.describe()}, but the checkpoint expects {self._policy.obs_dim}"
            )
        self._scale = float(p("action_scale").value) or self._layout.action_scale or 30.0
        self._max_skew = float(p("max_stamp_skew").value) or 1.5 * (self._layout.sensor_dt or 0.01)
        self._sync_js = bool(p("sync_joint_states").value)
        self._heading_hold = bool(p("heading_hold").value)
        self._heading_source = p("heading_source").value
        if self._heading_source not in ("imu", "gyro"):
            raise ValueError(f"heading_source must be 'imu' or 'gyro', got {self._heading_source!r}")
        self._k_heading = float(p("heading_stiffness").value)
        self._max_wz = float(p("heading_max_rate").value)
        self._max_heading_err = float(p("heading_max_error").value) or self._max_wz / max(self._k_heading, 1e-6)
        self._uses_heading = self._heading_hold or any(t.kind == "heading_error" for t in self._layout.terms)
        history = self._layout.action_history

        self._enabled = bool(p("auto_start").value)
        self._past_actions = np.zeros((history, self._policy.action_dim))  # oldest first
        self._joint_pos = None
        self._joint_vel = None
        self._joint_pos_offset = np.zeros(2)
        self._js_rx = 0.0
        self._cmd = (0.0, 0.0)
        self._cmd_rx = 0.0
        self._imu = deque(maxlen=_IMU_BUFFER)  # (msg, heading), newest last
        self._js = deque(maxlen=_JS_BUFFER)  # (stamp_sec, pos, vel), newest last
        self._imu_period = None  # measured /imu period, from stamps
        self._gyro_heading = 0.0  # heading_source gyro: integrated yaw rate [rad]
        self._heading_target = None

        # Created before the /body_states subscription: when both are ready, the /imu sample a
        # /body_states message refers to is then taken first.
        self.create_subscription(Imu, p("imu_topic").value, self._on_imu, SENSOR_QOS)
        self.create_subscription(JointState, p("joint_states_topic").value, self._on_joint_states, SENSOR_QOS)
        self.create_subscription(Twist, p("cmd_vel_topic").value, self._on_cmd_vel, 1)
        self.create_subscription(StateEstimate, p("body_state_topic").value, self._on_step, SENSOR_QOS)
        self._pub = self.create_publisher(JointState, p("joint_commands_topic").value, 1)
        self._last_step_stamp = None
        self._period = None  # control period, measured from /body_states stamps
        self.create_service(SetBool, "~/enable", self._on_enable)

        rate = f"control {1.0 / self._layout.control_dt:.0f} Hz; " if self._layout.control_dt else ""
        self.get_logger().info(
            f"Policy loaded: obs {self._layout.describe()}; action {self._policy.action_dim} x {self._scale:g} rad/s; "
            f"{rate}layout from {self._layout.source}. "
            + ("Legacy Y-forward body frame (IMU terms rotated). " if self._layout.y_forward else "")
            + (f"Heading hold on ({self._heading_source}, k {self._k_heading:g}, max {self._max_wz:g} rad/s). "
               if self._heading_hold else "")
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
        self._js.append((_stamp_to_sec(msg.header.stamp), self._joint_pos, self._joint_vel))
        self._js_rx = self._now()

    def _on_imu(self, msg: Imu):
        if msg.orientation_covariance[0] == -1.0:
            self.get_logger().error(
                "/imu has no orientation (orientation_covariance[0] = -1); the policy needs the IMU's own.",
                throttle_duration_sec=5.0,
            )
            return
        q, w = msg.orientation, msg.angular_velocity
        stamp = _stamp_to_sec(msg.header.stamp)
        dt = stamp - _stamp_to_sec(self._imu[-1][0].header.stamp) if self._imu else None
        if dt is not None and 0.0 < dt < self._stale:
            self._imu_period = dt if self._imu_period is None else 0.95 * self._imu_period + 0.05 * dt
            sensor_dt = self._layout.sensor_dt
            if sensor_dt and abs(self._imu_period - sensor_dt) > 0.25 * sensor_dt:
                self.get_logger().warn(
                    f"/imu arrives every {self._imu_period * 1e3:.1f} ms but the policy was trained with "
                    f"{sensor_dt * 1e3:.1f} ms sensor samples: set the sensor rate to {1.0 / sensor_dt:.0f} Hz",
                    throttle_duration_sec=10.0,
                )
            # World-Z yaw rate = third row of R(q) . gyro.
            yaw_rate = (2.0 * (q.x * q.z - q.y * q.w) * w.x + 2.0 * (q.y * q.z + q.x * q.w) * w.y
                        + (1.0 - 2.0 * (q.x * q.x + q.y * q.y)) * w.z)
            self._gyro_heading = wrap_angle(self._gyro_heading + yaw_rate * dt)
        psi = heading(q.x, q.y, q.z, q.w) if self._heading_source == "imu" else self._gyro_heading
        self._imu.append((msg, psi))

    def _imu_for(self, stamp):
        """(msg, heading) of the /imu sample a /body_states message was computed from (same stamp),
        else the newest."""
        for sample in reversed(self._imu):
            if sample[0].header.stamp == stamp:
                return sample
        if self._imu:
            self.get_logger().warn(
                "No /imu sample with the /body_states stamp; using the newest.", throttle_duration_sec=10.0
            )
            return self._imu[-1]
        return None

    def _joint_state_for(self, stamp_sec: float):
        """(pos, vel) of the /joint_states sample nearest stamp_sec (within max_stamp_skew), or None."""
        if not self._sync_js:
            return (self._joint_pos, self._joint_vel) if self._joint_pos is not None else None
        best = min(self._js, key=lambda s: abs(s[0] - stamp_sec), default=None)
        if best is None or abs(best[0] - stamp_sec) > self._max_skew:
            return None
        return best[1], best[2]

    def _heading_error(self, psi: float, cmd_wz: float, dt: float) -> float:
        """Advance the target heading by the commanded yaw rate; returns wrap(target - heading),
        clamped to +-heading_max_error (the target is pulled along when clamped)."""
        if self._heading_target is None:
            self._heading_target = psi
        err = wrap_angle(self._heading_target + cmd_wz * dt - psi)
        err = float(np.clip(err, -self._max_heading_err, self._max_heading_err))
        self._heading_target = wrap_angle(psi + err)
        return err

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
            self._past_actions[:] = 0.0
            self._heading_target = None
            self._enabled = True
            response.message = "Policy enabled."
        else:
            self._enabled = False
            self._heading_target = None
            response.message = "Policy disabled."
        response.success = True
        self.get_logger().info(response.message)
        return response

    # ------------------------------------------------------------------ control step

    def _on_step(self, state: StateEstimate):
        t_start = time.perf_counter()
        stamp = _stamp_to_sec(state.header.stamp)
        if self._last_step_stamp is not None and stamp > self._last_step_stamp:
            dt = stamp - self._last_step_stamp
            self._period = dt if self._period is None else 0.95 * self._period + 0.05 * dt
        self._last_step_stamp = stamp
        if (self._period is not None and self._layout.control_dt
                and abs(self._period - self._layout.control_dt) > 0.25 * self._layout.control_dt):
            self.get_logger().warn(
                f"/body_states arrives every {self._period * 1e3:.1f} ms but the policy was trained at "
                f"{self._layout.control_dt * 1e3:.1f} ms: set the state estimator's control_rate to "
                f"{1.0 / self._layout.control_dt:.0f}",
                throttle_duration_sec=10.0,
            )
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
        stamp = _stamp_to_sec(state.header.stamp)
        sample = self._imu_for(state.header.stamp)
        imu, psi = sample if sample is not None else (None, 0.0)
        imu_fresh = imu is not None and abs(_stamp_to_sec(imu.header.stamp) - stamp) <= self._stale
        joints = self._joint_state_for(stamp)
        q = imu.orientation if imu_fresh else None
        tilt = tilt_from_quat(q.x, q.y, q.z, q.w) if imu_fresh else 0.0
        reason = None
        if self._joint_pos is None or now - self._js_rx > self._stale:
            reason = "/joint_states is stale"
        elif not imu_fresh:
            reason = "/imu is stale"
        elif joints is None:
            reason = f"no /joint_states within {self._max_skew * 1e3:.0f} ms of the /imu stamp"
        elif tilt > self._fall_limit:
            reason = f"tilt {np.degrees(tilt):.0f} deg > {np.degrees(self._fall_limit):.0f} deg"
        if reason is not None:
            self._enabled = False
            self._heading_target = None
            self._publish(np.zeros(self._policy.action_dim))
            self.get_logger().error(f"Policy disabled, commanding zero: {reason}. Re-enable via the service.")
            return
        joint_pos, joint_vel = joints

        cmd_x, cmd_wz = self._cmd if now - self._cmd_rx <= self._cmd_timeout else (0.0, 0.0)
        heading_err = 0.0
        if self._uses_heading:
            dt = self._layout.control_dt or self._period or 0.0
            heading_err = self._heading_error(psi, cmd_wz, dt)
            if self._heading_hold:
                cmd_wz = float(np.clip(cmd_wz + self._k_heading * heading_err, -self._max_wz, self._max_wz))

        w, a, v = imu.angular_velocity, imu.linear_acceleration, state.linear_velocity
        # Body-frame vectors, in the checkpoint's body frame.
        frame = to_y_forward if self._layout.y_forward else list
        wheels = legacy_wheels if self._layout.y_forward else list
        quat = [q.x, q.y, q.z, q.w]
        if self._layout.y_forward:
            quat = quat_to_y_forward(*quat)
        if quat[3] < 0.0:
            quat = [-c for c in quat]
        sources = {
            "gyro": lambda: frame([w.x, w.y, w.z]),
            "accel": lambda: frame([a.x, a.y, a.z]),
            "accel_comp": lambda: frame(compensated_acceleration([a.x, a.y, a.z], q.x, q.y, q.z, q.w)),
            "vel_fwd": lambda: [v.x],
            "vel_fwd_z": lambda: [v.x, v.z],
            "gravity": lambda: frame(projected_gravity(q.x, q.y, q.z, q.w)),
            "quat": lambda: quat,
            "heading_error": lambda: [np.sin(heading_err), np.cos(heading_err)],
            # base_link checkpoints: [v_x, 0, yaw rate]; legacy Y-forward ones: [0, v_y, yaw rate]
            "command": lambda: [0.0, cmd_x, cmd_wz] if self._layout.y_forward else [cmd_x, 0.0, cmd_wz],
            "joint_pos": lambda: wheels(joint_pos - self._joint_pos_offset),
            "joint_vel": lambda: wheels(joint_vel),
            "actions": lambda: self._past_actions.ravel(),
        }
        obs = np.concatenate([np.asarray(sources[t.kind](), dtype=float) for t in self._layout.terms])
        action = self._policy.act(obs)
        self._past_actions = np.roll(self._past_actions, -1, axis=0)
        self._past_actions[-1] = action
        self._publish(wheels(action * self._scale))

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
