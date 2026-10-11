"""In-process check of scripts/twip_policy_node.py: observation assembly, wheel-position offset,
action scaling, cmd_vel timeout, and the safety trips -- compared against an independent
computation with twip.policy.TwipPolicy.

Needs torch + rclpy on one Python. With no system torch, use the Isaac Lab python with ROS and
the workspace sourced (any Python 3.12 that has torch works):
    source /opt/ros/jazzy/setup.bash && source ~/ros2_ws/install/setup.bash
    ~/IsaacLab/env_isaaclab/bin/python test/verify_policy_node.py
"""
import importlib.util
import os
import sys
import time

import numpy as np
import rclpy
from geometry_msgs.msg import Twist, TwistStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Imu, JointState
from std_srvs.srv import SetBool

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("policy_node", os.path.join(HERE, "..", "scripts", "twip_policy_node.py"))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

CKPT = os.path.expanduser(mod._DEFAULT_CHECKPOINT)
failures = []


def check(name, cond, detail=""):
    print(f"{'PASS' if cond else 'FAIL'}  {name} {detail}")
    if not cond:
        failures.append(name)


def make_msgs(gyro, acc, v_y, v_z):
    imu, vel = Imu(), TwistStamped()
    imu.angular_velocity.x, imu.angular_velocity.y, imu.angular_velocity.z = gyro
    imu.linear_acceleration.x, imu.linear_acceleration.y, imu.linear_acceleration.z = acc
    vel.twist.linear.y, vel.twist.linear.z = v_y, v_z
    return imu, vel


def joint_state(pos, vel):
    js = JointState()
    js.name = ["right_wheel_joint", "left_wheel_joint"]  # deliberately reversed: lookup must be by name
    js.position = [pos[1], pos[0]]
    js.velocity = [vel[1], vel[0]]
    return js


def odom_with_tilt(tilt_rad):
    o = Odometry()
    o.pose.pose.orientation.x = float(np.sin(tilt_rad / 2))
    o.pose.pose.orientation.w = float(np.cos(tilt_rad / 2))
    return o


def main():
    rclpy.init()
    node = mod.TwipPolicyNode()
    sent = []
    node._pub.publish = sent.append
    ref = mod.TwipPolicy(CKPT)

    # 1. Disabled by default: zeros.
    imu, vel = make_msgs((0.1, 0.0, -0.2), (0.0, 0.5, 9.8), 0.05, 0.3)
    node._on_step(imu, vel)
    check("disabled publishes zeros", list(sent[-1].velocity) == [0.0, 0.0] and list(sent[-1].name) == ["left_wheel_joint", "right_wheel_joint"])

    # 2. Enable is refused without fresh joint states.
    resp = node._on_enable(SetBool.Request(data=True), SetBool.Response())
    check("enable refused with no /joint_states", not resp.success)

    # 3. Enable, then step: wheel positions are offset to 0 at enable time.
    node._on_joint_states(joint_state(pos=(5.0, 5.2), vel=(1.0, -1.0)))
    node._on_odom(odom_with_tilt(0.05))
    node._on_cmd_vel(Twist(linear=Twist().linear.__class__(x=0.3), angular=Twist().angular.__class__(z=0.2)))
    resp = node._on_enable(SetBool.Request(data=True), SetBool.Response())
    check("enable accepted", resp.success)

    node._on_joint_states(joint_state(pos=(5.0, 5.2), vel=(1.0, -1.0)))
    node._on_odom(odom_with_tilt(0.05))
    node._on_step(imu, vel)
    obs1 = np.array([0.1, 0.0, -0.2, 0.0, 0.5, 9.8, 0.05, 0.3, 0.0, 0.3, 0.2, 0.0, 0.0, 1.0, -1.0, 0.0, 0.0])
    a1 = ref.act(obs1)
    check("step 1 matches independent obs -> action x 30", np.allclose(sent[-1].velocity, a1 * 30.0, atol=1e-5),
          f"(got {np.round(sent[-1].velocity, 3)}, expected {np.round(a1 * 30.0, 3)})")
    check("step 1 output is non-trivial", np.abs(a1).max() > 1e-3)

    # 4. Second step: last_action feedback (raw, unscaled) and moving wheels.
    node._on_joint_states(joint_state(pos=(5.5, 5.1), vel=(2.0, 1.5)))
    node._on_odom(odom_with_tilt(0.05))
    node._on_step(imu, vel)
    obs2 = obs1.copy()
    obs2[11:15] = [0.5, -0.1, 2.0, 1.5]
    obs2[15:17] = a1
    a2 = ref.act(obs2)
    check("step 2 includes last_action + offset positions", np.allclose(sent[-1].velocity, a2 * 30.0, atol=1e-5),
          f"(got {np.round(sent[-1].velocity, 3)}, expected {np.round(a2 * 30.0, 3)})")

    # 5. Stale /cmd_vel counts as zero command.
    node._cmd_rx = time.monotonic() - 10.0
    node._on_joint_states(joint_state(pos=(5.5, 5.1), vel=(2.0, 1.5)))
    node._on_odom(odom_with_tilt(0.05))
    node._on_step(imu, vel)
    obs3 = obs2.copy()
    obs3[9:11] = 0.0
    obs3[15:17] = a2
    a3 = ref.act(obs3)
    check("stale cmd_vel -> zero command", np.allclose(sent[-1].velocity, a3 * 30.0, atol=1e-5))

    # 6. Tilt past the limit: zeros and self-disable.
    node._on_odom(odom_with_tilt(np.radians(50)))
    node._on_step(imu, vel)
    check("tilt > limit -> zeros", list(sent[-1].velocity) == [0.0, 0.0])
    check("tilt > limit -> disabled", not node._enabled)

    # 7. Stale joint states also trip it.
    node._on_joint_states(joint_state(pos=(0.0, 0.0), vel=(0.0, 0.0)))
    resp = node._on_enable(SetBool.Request(data=True), SetBool.Response())
    node._js_rx = time.monotonic() - 5.0
    node._on_odom(odom_with_tilt(0.0))
    node._on_step(imu, vel)
    check("stale /joint_states -> zeros and disabled", list(sent[-1].velocity) == [0.0, 0.0] and not node._enabled)

    # 8. wheel_sign maps sim-convention commands back to hardware sign.
    node._sign = np.array([1.0, -1.0])
    node._publish(np.array([3.0, 3.0]))
    check("wheel_sign applied to output", list(sent[-1].velocity) == [3.0, -3.0])

    node.destroy_node()
    rclpy.try_shutdown()
    sys.exit(1 if failures else 0)


main()
