"""In-process check of twip_controller/policy_node.py: observation assembly from /imu + /body_states
+ /joint_states (matched by stamp), the new IMU terms and heading hold, wheel-position offset, action scaling, cmd_vel timeout, and the safety trips -- compared against an
independent computation with twip_controller.policy.TwipPolicy.

Uses the default checkpoint (best_agent.pt in the installed twip_controller/policy/ directory), or
the one given as the first argument (a file name in that directory, or an absolute path). Run it
for both a legacy (17-value) and a current checkpoint: the observation layout differs.

Needs torch + rclpy on one Python. With no system torch, use the Isaac Lab python with ROS and
the workspace sourced (any Python 3.12 that has torch works):
    source /opt/ros/jazzy/setup.bash && source ~/ros2_ws/install/setup.bash
    ~/IsaacLab/env_isaaclab/bin/python test/verify_policy_node.py
"""
import os
import sys
import tempfile

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from sensor_msgs.msg import Imu, JointState
from std_srvs.srv import SetBool
from twip_msgs.msg import StateEstimate

import twip_controller.policy_node as mod

CKPT = mod.resolve_checkpoint(sys.argv[1] if len(sys.argv) > 1 else mod._DEFAULT_CHECKPOINT)
failures = []
NODE = None  # stamps joint states with the node clock


def check(name, cond, detail=""):
    print(f"{'PASS' if cond else 'FAIL'}  {name} {detail}")
    if not cond:
        failures.append(name)


def step(node, gyro, acc, v_x, v_z, tilt_rad=0.05, yaw_rad=0.0):
    """One control tick: the /imu sample, then the /body_states computed from it (same stamp).
    Body frame base_link (X forward, Y left, Z up); orientation = Rz(yaw) Ry(tilt), i.e. leaning
    forward by tilt about the axle."""
    stamp = node.get_clock().now().to_msg()
    imu = Imu()
    imu.header.stamp = stamp
    imu.angular_velocity.x, imu.angular_velocity.y, imu.angular_velocity.z = gyro
    imu.linear_acceleration.x, imu.linear_acceleration.y, imu.linear_acceleration.z = acc
    sy, cy, sz, cz = np.sin(tilt_rad / 2), np.cos(tilt_rad / 2), np.sin(yaw_rad / 2), np.cos(yaw_rad / 2)
    imu.orientation.x, imu.orientation.y = float(-sz * sy), float(cz * sy)
    imu.orientation.z, imu.orientation.w = float(sz * cy), float(cz * cy)
    node._on_imu(imu)
    s = StateEstimate()
    s.header.stamp = stamp
    s.linear_velocity.x, s.linear_velocity.z = v_x, v_z
    node._on_step(s)


def joint_state(pos, vel, age_s=0.0):
    js = JointState()
    js.header.stamp = (NODE.get_clock().now() - rclpy.duration.Duration(seconds=age_s)).to_msg()
    js.name = ["right_wheel_joint", "left_wheel_joint"]  # deliberately reversed: lookup must be by name
    js.position = [pos[1], pos[0]]
    js.velocity = [vel[1], vel[0]]
    return js


NEW_ENV_YAML = """\
sim:
  dt: 0.01
decimation: 2
actions:
  joint_velocity:
    scale: 30.0
observations:
  policy:
    concatenate_terms: true
    imu_angular_velocity: {func: "Twip.mdp:synced_imu_ang_vel"}
    imu_linear_acceleration: {func: "Twip.mdp:synced_imu_lin_acc_comp"}
    projected_gravity: {func: "Twip.mdp:synced_projected_gravity"}
    orientation: {func: "Twip.mdp:synced_imu_quat"}
    heading: {func: "Twip.mdp:heading_error"}
    lin_vel: {func: "Twip.mdp:synced_lin_vel_x"}
    velocity_commands: {func: "isaaclab.envs.mdp:generated_commands"}
    joint_vel: {func: "Twip.mdp:synced_joint_vel"}
    actions: {func: "isaaclab.envs.mdp:last_action", history_length: 2}
"""


class RecordingPolicy:
    action_dim = 2

    def __init__(self):
        self.obs = []

    def act(self, obs):
        self.obs.append(np.asarray(obs, dtype=float))
        return np.zeros(2)


def new_terms_and_heading_hold(node):
    """The layout the user is moving to (100 Hz sensors / 50 Hz control, compensated accel,
    quaternion, heading error), checked term by term on a recording stand-in for the network."""
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "env.yaml")
        with open(path, "w") as f:
            f.write(NEW_ENV_YAML)
        layout = mod.load_layout(path, 2)
    check("new layout: 100 Hz sensors, 50 Hz control", abs(layout.sensor_dt - 0.01) < 1e-12 and abs(layout.control_dt - 0.02) < 1e-12)
    check("new layout size", layout.obs_dim == 3 + 3 + 3 + 4 + 2 + 1 + 3 + 2 + 4, layout.describe())
    node._layout, node._policy = layout, RecordingPolicy()
    node._uses_heading = True
    node._past_actions = np.zeros((layout.action_history, 2))
    node._on_joint_states(joint_state(pos=(0.0, 0.0), vel=(1.0, -1.0)))
    node._on_enable(SetBool.Request(data=True), SetBool.Response())
    node._cmd_rx = node._now()
    node._cmd = (0.3, 0.0)

    tilt, yaw, g = 0.1, 0.4, 9.81
    acc = (0.5 - g * np.sin(tilt), 0.0, g * np.cos(tilt))  # specific force at rest + 0.5 m/s^2 forward
    step(node, (0.1, 0.0, -0.2), acc, 0.05, 0.3, tilt_rad=tilt, yaw_rad=yaw)
    obs = node._policy.obs[-1]
    off = {t.name: sum(u.size for u in layout.terms[:i]) for i, t in enumerate(layout.terms)}
    seg = lambda name, n: obs[off[name]:off[name] + n]  # noqa: E731
    check("gravity-compensated accel = (0.5, 0, 0)", np.allclose(seg("imu_linear_acceleration", 3), [0.5, 0, 0], atol=1e-9),
          np.round(seg("imu_linear_acceleration", 3), 4))
    check("projected gravity, leaning forward", np.allclose(seg("projected_gravity", 3), [np.sin(tilt), 0, -np.cos(tilt)], atol=1e-9))
    check("quaternion term w >= 0, unit", seg("orientation", 4)[3] >= 0 and abs(np.linalg.norm(seg("orientation", 4)) - 1) < 1e-9)
    check("heading error starts at 0 (target = current heading)", np.allclose(seg("heading", 2), [0.0, 1.0], atol=1e-9))
    check("v_x and wheel velocities (no remapping)", np.allclose(seg("lin_vel", 1), [0.05]) and np.allclose(seg("joint_vel", 2), [1.0, -1.0]))

    # Heading hold: the robot yawed +0.1 rad with no turn command -> commanded back at k * error.
    node._heading_hold, node._k_heading, node._max_wz, node._max_heading_err = True, 1.0, 1.0, 1.0
    node._on_joint_states(joint_state(pos=(0.0, 0.0), vel=(1.0, -1.0)))
    step(node, (0.1, 0.0, -0.2), acc, 0.05, 0.3, tilt_rad=tilt, yaw_rad=yaw + 0.1)
    obs = node._policy.obs[-1]
    check("heading hold: yaw-rate command = k * (target - heading) = -0.1", abs(seg("velocity_commands", 3)[2] + 0.1) < 1e-6,
          np.round(seg("velocity_commands", 3), 4))
    check("heading error term = sin/cos(-0.1)", np.allclose(seg("heading", 2), [np.sin(-0.1), np.cos(-0.1)], atol=1e-6))
    # A turn command moves the target (+0.5 rad/s for one 20 ms tick -> target +0.01) and is fed
    # forward: 0.5 + k * (-0.09) = 0.41.
    node._cmd = (0.3, 0.5)
    node._on_joint_states(joint_state(pos=(0.0, 0.0), vel=(1.0, -1.0)))
    step(node, (0.1, 0.0, -0.2), acc, 0.05, 0.3, tilt_rad=tilt, yaw_rad=yaw + 0.1)
    check("heading hold: feedforward + integrated target", abs(seg_last(node, off, "velocity_commands")[2] - 0.41) < 1e-6,
          np.round(seg_last(node, off, "velocity_commands"), 4))
    check("base_link checkpoint: command is [v_x, 0, yaw rate]", seg_last(node, off, "velocity_commands")[0] == 0.3
          and seg_last(node, off, "velocity_commands")[1] == 0.0)
    # Anti-windup: a 2 rad heading error is clamped to heading_max_error, saturating the command.
    node._cmd = (0.0, 0.0)
    node._on_joint_states(joint_state(pos=(0.0, 0.0), vel=(1.0, -1.0)))
    step(node, (0.1, 0.0, -0.2), acc, 0.05, 0.3, tilt_rad=tilt, yaw_rad=yaw + 2.1)
    check("heading error clamped (anti-windup)", abs(seg_last(node, off, "velocity_commands")[2] + 1.0) < 1e-6)


def seg_last(node, off, name):
    return node._policy.obs[-1][off[name]:off[name] + 3]


def main():
    global NODE
    rclpy.init(args=["--ros-args", "-p", f"checkpoint:={CKPT}"])
    node = NODE = mod.TwipPolicyNode()
    sent = []
    node._pub.publish = sent.append
    ref = mod.TwipPolicy(CKPT)
    layout = node._layout
    history = layout.action_history
    print(f"checkpoint {CKPT}: {layout.describe()} (from {layout.source})")
    check("layout matches the checkpoint size", layout.obs_dim == ref.obs_dim)
    tilt = 0.05  # step()'s default: leaning forward about the axle (base_link Y)
    legacy = layout.y_forward
    print(f"checkpoint body frame: {'legacy Y-forward (adapted)' if legacy else 'base_link'}")

    def make_obs(cmd, joint_pos, joint_vel, past_actions):
        """Independent observation assembly (gyro/accel/velocity/orientation from `state` below).
        A legacy checkpoint's frame is X right, Y forward, Z up, and its wheel values are
        [-right, -left] of urdf/v2's."""
        past = np.zeros((history, ref.action_dim))
        for i, a in enumerate(reversed(past_actions[-history:])):
            past[history - 1 - i] = a
        if legacy:
            imu = {"gyro": [0.0, 0.1, -0.2], "accel": [-0.5, 0.0, 9.8], "gravity": [0.0, np.sin(tilt), -np.cos(tilt)]}
            joint_pos, joint_vel = [-joint_pos[1], -joint_pos[0]], [-joint_vel[1], -joint_vel[0]]
        else:
            g = [np.sin(tilt), 0.0, -np.cos(tilt)]
            imu = {"gyro": [0.1, 0.0, -0.2], "accel": [0.0, 0.5, 9.8], "gravity": g,
                   "accel_comp": [0.0 + 9.81 * g[0], 0.5, 9.8 + 9.81 * g[2]],  # f + 9.81 g
                   "quat": [0.0, np.sin(tilt / 2), 0.0, np.cos(tilt / 2)]}
        values = {
            **imu, "vel_fwd_z": [0.05, 0.3], "vel_fwd": [0.05],
            "command": [0.0, *cmd] if legacy else [cmd[0], 0.0, cmd[1]],
            "joint_pos": joint_pos, "joint_vel": joint_vel, "actions": past.ravel(),
        }
        return np.concatenate([np.asarray(values[t.kind], dtype=float) for t in layout.terms])

    def expected_cmd(a):
        return np.array([-a[1], -a[0]]) * 30.0 if legacy else a * 30.0

    # 1. Disabled by default: zeros.
    state = ((0.1, 0.0, -0.2), (0.0, 0.5, 9.8), 0.05, 0.3)
    step(node, *state)
    check("disabled publishes zeros", list(sent[-1].velocity) == [0.0, 0.0] and list(sent[-1].name) == ["left_wheel_joint", "right_wheel_joint"])

    # 2. Enable is refused without fresh joint states.
    resp = node._on_enable(SetBool.Request(data=True), SetBool.Response())
    check("enable refused with no /joint_states", not resp.success)

    # 3. Enable, then step: wheel positions are offset to 0 at enable time.
    node._on_joint_states(joint_state(pos=(5.0, 5.2), vel=(1.0, -1.0)))
    node._on_cmd_vel(Twist(linear=Twist().linear.__class__(x=0.3), angular=Twist().angular.__class__(z=0.2)))
    resp = node._on_enable(SetBool.Request(data=True), SetBool.Response())
    check("enable accepted", resp.success)

    node._on_joint_states(joint_state(pos=(5.0, 5.2), vel=(1.0, -1.0)))
    step(node, *state)
    obs1 = make_obs((0.3, 0.2), (0.0, 0.0), (1.0, -1.0), [])
    a1 = ref.act(obs1)
    check("step 1 matches independent obs -> action x 30", np.allclose(sent[-1].velocity, expected_cmd(a1), atol=1e-5),
          f"(got {np.round(sent[-1].velocity, 3)}, expected {np.round(expected_cmd(a1), 3)})")
    check("step 1 output is non-trivial", np.abs(a1).max() > 1e-3)

    # 4. Second step: last_action feedback (raw, unscaled) and moving wheels.
    node._on_joint_states(joint_state(pos=(5.5, 5.1), vel=(2.0, 1.5)))
    step(node, *state)
    obs2 = make_obs((0.3, 0.2), (0.5, -0.1), (2.0, 1.5), [a1])
    a2 = ref.act(obs2)
    check("step 2 includes past actions + offset positions", np.allclose(sent[-1].velocity, expected_cmd(a2), atol=1e-5),
          f"(got {np.round(sent[-1].velocity, 3)}, expected {np.round(expected_cmd(a2), 3)})")

    # 5. Stale /cmd_vel counts as zero command.
    node._cmd_rx = node._now() - 10.0
    node._on_joint_states(joint_state(pos=(5.5, 5.1), vel=(2.0, 1.5)))
    step(node, *state)
    obs3 = make_obs((0.0, 0.0), (0.5, -0.1), (2.0, 1.5), [a1, a2])
    a3 = ref.act(obs3)
    check("stale cmd_vel -> zero command", np.allclose(sent[-1].velocity, expected_cmd(a3), atol=1e-5))

    # 6. Tilt past the limit: zeros and self-disable.
    step(node, *state, tilt_rad=np.radians(50))
    check("tilt > limit -> zeros", list(sent[-1].velocity) == [0.0, 0.0])
    check("tilt > limit -> disabled", not node._enabled)

    # 7. Stale joint states also trip it.
    node._on_joint_states(joint_state(pos=(0.0, 0.0), vel=(0.0, 0.0)))
    resp = node._on_enable(SetBool.Request(data=True), SetBool.Response())
    node._js_rx = node._now() - 5.0
    step(node, *state)
    check("stale /joint_states -> zeros and disabled", list(sent[-1].velocity) == [0.0, 0.0] and not node._enabled)

    # 8a. A /joint_states sample too far from the /imu stamp trips it too.
    node._on_joint_states(joint_state(pos=(0.0, 0.0), vel=(0.0, 0.0)))
    node._on_enable(SetBool.Request(data=True), SetBool.Response())
    node._js.clear()
    node._on_joint_states(joint_state(pos=(0.0, 0.0), vel=(0.0, 0.0), age_s=0.1))
    step(node, *state)
    check("/joint_states 100 ms off the /imu stamp -> zeros and disabled",
          list(sent[-1].velocity) == [0.0, 0.0] and not node._enabled)

    # 8b. No /imu sample near the /body_states stamp also trips it.
    node._on_joint_states(joint_state(pos=(0.0, 0.0), vel=(0.0, 0.0)))
    node._on_enable(SetBool.Request(data=True), SetBool.Response())
    node._imu.clear()
    late = StateEstimate()
    late.header.stamp = node.get_clock().now().to_msg()
    node._on_step(late)
    check("missing /imu -> zeros and disabled", list(sent[-1].velocity) == [0.0, 0.0] and not node._enabled)

    # 9. wheel_sign maps sim-convention commands back to hardware sign.
    node._sign = np.array([1.0, -1.0])
    node._publish(np.array([3.0, 3.0]))
    check("wheel_sign applied to output", list(sent[-1].velocity) == [3.0, -3.0])
    node._sign = np.array([1.0, 1.0])

    new_terms_and_heading_hold(node)

    node.destroy_node()
    rclpy.try_shutdown()
    sys.exit(1 if failures else 0)


main()
