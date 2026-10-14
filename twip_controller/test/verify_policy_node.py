"""In-process check of twip_controller/policy_node.py: observation assembly from /body_states,
wheel-position offset, action scaling, cmd_vel timeout, and the safety trips -- compared against an
independent computation with twip_controller.policy.TwipPolicy.

Uses the default checkpoint (best_agent.pt in the installed twip_controller/policy/ directory), or
the one given as the first argument (a file name in that directory, or an absolute path). Run it
for both a legacy (17-value) and a current checkpoint: the observation layout differs.

Needs torch + rclpy on one Python. With no system torch, use the Isaac Lab python with ROS and
the workspace sourced (any Python 3.12 that has torch works):
    source /opt/ros/jazzy/setup.bash && source ~/ros2_ws/install/setup.bash
    ~/IsaacLab/env_isaaclab/bin/python test/verify_policy_node.py
"""
import sys

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from sensor_msgs.msg import JointState
from std_srvs.srv import SetBool
from twip_msgs.msg import StateEstimate

import twip_controller.policy_node as mod

CKPT = mod.resolve_checkpoint(sys.argv[1] if len(sys.argv) > 1 else mod._DEFAULT_CHECKPOINT)
failures = []


def check(name, cond, detail=""):
    print(f"{'PASS' if cond else 'FAIL'}  {name} {detail}")
    if not cond:
        failures.append(name)


def body_state(gyro, acc, v_y, v_z, tilt_rad=0.05):
    s = StateEstimate()
    s.angular_velocity.x, s.angular_velocity.y, s.angular_velocity.z = gyro
    s.linear_acceleration.x, s.linear_acceleration.y, s.linear_acceleration.z = acc
    s.linear_velocity.y, s.linear_velocity.z = v_y, v_z
    s.orientation.x = float(np.sin(tilt_rad / 2))
    s.orientation.w = float(np.cos(tilt_rad / 2))
    return s


def joint_state(pos, vel):
    js = JointState()
    js.name = ["right_wheel_joint", "left_wheel_joint"]  # deliberately reversed: lookup must be by name
    js.position = [pos[1], pos[0]]
    js.velocity = [vel[1], vel[0]]
    return js


def main():
    rclpy.init(args=["--ros-args", "-p", f"checkpoint:={CKPT}"])
    node = mod.TwipPolicyNode()
    sent = []
    node._pub.publish = sent.append
    ref = mod.TwipPolicy(CKPT)
    layout = node._layout
    history = layout.action_history
    print(f"checkpoint {CKPT}: {layout.describe()} (from {layout.source})")
    check("layout matches the checkpoint size", layout.obs_dim == ref.obs_dim)
    tilt = 0.05  # body_state's default: rotation about body X

    def make_obs(cmd, joint_pos, joint_vel, past_actions):
        """Independent observation assembly (gyro/accel/velocity/orientation from `state` below)."""
        past = np.zeros((history, ref.action_dim))
        for i, a in enumerate(reversed(past_actions[-history:])):
            past[history - 1 - i] = a
        values = {
            "gyro": [0.1, 0.0, -0.2], "accel": [0.0, 0.5, 9.8], "vel_yz": [0.05, 0.3], "vel_y": [0.05],
            "gravity": [0.0, -np.sin(tilt), -np.cos(tilt)],  # R_x(tilt)^T (0, 0, -1)
            "command": [0.0, *cmd], "joint_pos": joint_pos, "joint_vel": joint_vel, "actions": past.ravel(),
        }
        return np.concatenate([np.asarray(values[t.kind], dtype=float) for t in layout.terms])

    # 1. Disabled by default: zeros.
    state = body_state((0.1, 0.0, -0.2), (0.0, 0.5, 9.8), 0.05, 0.3)
    node._on_step(state)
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
    node._on_step(state)
    obs1 = make_obs((0.3, 0.2), (0.0, 0.0), (1.0, -1.0), [])
    a1 = ref.act(obs1)
    check("step 1 matches independent obs -> action x 30", np.allclose(sent[-1].velocity, a1 * 30.0, atol=1e-5),
          f"(got {np.round(sent[-1].velocity, 3)}, expected {np.round(a1 * 30.0, 3)})")
    check("step 1 output is non-trivial", np.abs(a1).max() > 1e-3)

    # 4. Second step: last_action feedback (raw, unscaled) and moving wheels.
    node._on_joint_states(joint_state(pos=(5.5, 5.1), vel=(2.0, 1.5)))
    node._on_step(state)
    obs2 = make_obs((0.3, 0.2), (0.5, -0.1), (2.0, 1.5), [a1])
    a2 = ref.act(obs2)
    check("step 2 includes past actions + offset positions", np.allclose(sent[-1].velocity, a2 * 30.0, atol=1e-5),
          f"(got {np.round(sent[-1].velocity, 3)}, expected {np.round(a2 * 30.0, 3)})")

    # 5. Stale /cmd_vel counts as zero command.
    node._cmd_rx = node._now() - 10.0
    node._on_joint_states(joint_state(pos=(5.5, 5.1), vel=(2.0, 1.5)))
    node._on_step(state)
    obs3 = make_obs((0.0, 0.0), (0.5, -0.1), (2.0, 1.5), [a1, a2])
    a3 = ref.act(obs3)
    check("stale cmd_vel -> zero command", np.allclose(sent[-1].velocity, a3 * 30.0, atol=1e-5))

    # 6. Tilt past the limit: zeros and self-disable.
    node._on_step(body_state((0.1, 0.0, -0.2), (0.0, 0.5, 9.8), 0.05, 0.3, tilt_rad=np.radians(50)))
    check("tilt > limit -> zeros", list(sent[-1].velocity) == [0.0, 0.0])
    check("tilt > limit -> disabled", not node._enabled)

    # 7. Stale joint states also trip it.
    node._on_joint_states(joint_state(pos=(0.0, 0.0), vel=(0.0, 0.0)))
    resp = node._on_enable(SetBool.Request(data=True), SetBool.Response())
    node._js_rx = node._now() - 5.0
    node._on_step(state)
    check("stale /joint_states -> zeros and disabled", list(sent[-1].velocity) == [0.0, 0.0] and not node._enabled)

    # 8. wheel_sign maps sim-convention commands back to hardware sign.
    node._sign = np.array([1.0, -1.0])
    node._publish(np.array([3.0, 3.0]))
    check("wheel_sign applied to output", list(sent[-1].velocity) == [3.0, -3.0])

    node.destroy_node()
    rclpy.try_shutdown()
    sys.exit(1 if failures else 0)


main()
