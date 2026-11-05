#!/usr/bin/env python3
"""Lock-step evaluation of a policy in the bridge's Isaac Sim scene, without ROS.

Builds the same scene, robot, physics properties and IMU as src/launch_twip_isaacsim.py, and runs
the deployed estimator (twip_state_estimator.estimation, configured from twip_real.yaml, with the
simulator's orientation as the bridge's /imu publishes it) and policy
(twip_controller, observation layout from the checkpoint's params/env.yaml) in-process, one
physics step at a time, like Isaac Lab does. Comparing this with the ROS stack separates physics
differences from ROS-loop (timing) effects; switches change one physics setting at a time.

    ~/IsaacLab/env_isaaclab/bin/python tools/lockstep_eval.py --checkpoint <run>/checkpoints/best_agent.pt \\
        [--plane] [--armature 0.0005] [--no-ccd] [--action-delay 0]

Reports per phase (still, spin): true lean, wheel chatter (wheel-velocity change per control
step), wheel slip (|wheel speed - body speed|), and falls.
"""

import argparse
import math
import os
import sys
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # twip_isaacsim_bridge
SRC = ROOT.parent  # TWIP-ROS2
sys.path.insert(0, str(ROOT / "include"))
sys.path.insert(0, str(SRC / "twip_state_estimator"))
sys.path.insert(0, str(SRC / "twip_controller"))

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--config", default=str(ROOT / "config" / "twip_60hz.yaml"))
parser.add_argument("--params", default=str(SRC / "twip" / "config" / "real" / "twip_real.yaml"),
                    help="state_estimator parameters (the deployed estimator configuration)")
parser.add_argument("--phase-s", type=float, default=15.0, help="seconds per phase (still, then spin)")
parser.add_argument("--spin", type=float, default=2.0, help="yaw-rate command of the spin phase [rad/s]")
parser.add_argument("--plane", action="store_true", help="flat ground plane instead of the config's environment")
parser.add_argument("--armature", type=float, default=None, help="wheel joint armature (training: 1e-4..1e-3)")
parser.add_argument("--no-ccd", action="store_true", help="disable CCD (Isaac Lab default)")
parser.add_argument("--bounce", type=float, default=None, help="physics scene bounce threshold (Isaac Lab: 0.5)")
parser.add_argument("--action-delay", type=int, default=0, help="extra physics steps before an action applies")
parser.add_argument("--omnigraph-joints", action="store_true",
                    help="read wheel velocities from an IsaacReadJointState OmniGraph node ticked on physics steps "
                         "(what the bridge publishes on /joint_states) instead of the articulation API")
parser.add_argument("--start-delay", type=float, default=0.0,
                    help="seconds of zero wheel commands before the policy starts (the robot tips meanwhile), "
                         "as when the ROS nodes come up after the sim")
parser.add_argument("--render-every", type=int, default=0,
                    help="like launch_twip_isaacsim.py: every N-th step advance with simulation_app.update() "
                         "(physics + render) instead of a single physics step (0 = never)")
parser.add_argument("--stale-wheels", action="store_true",
                    help="mimic ROS ordering: /joint_states arrives after /imu, so the estimator tick and the policy "
                         "use the previous physics step's wheel velocity")
parser.add_argument("--ros-safety", action="store_true",
                    help="mimic the ROS nodes' safety logic: past 40 deg of tilt the estimator resets its "
                         "velocity filter, and the policy commands zero from then until the respawn")
args = parser.parse_args()

import yaml  # noqa: E402

from sim_config import load_config  # noqa: E402

cfg = load_config(Path(args.config))

from isaacsim import SimulationApp  # noqa: E402

simulation_app = SimulationApp({"headless": True})

import numpy as np  # noqa: E402
import isaacsim.core.api as core_api  # noqa: E402
import isaacsim.core.experimental.utils.stage as stage_utils  # noqa: E402
from isaacsim.storage.native import get_assets_root_path  # noqa: E402

from ground_plane import add_ground_plane  # noqa: E402
from physx_properties import apply_twip_physx_properties  # noqa: E402
from twip_imu import TwipImu, imu_mount_quat  # noqa: E402
from wheel_drive import WheelDrive  # noqa: E402

from twip_controller.obs_layout import (  # noqa: E402
    compensated_acceleration,
    find_env_yaml,
    legacy_wheels,
    load_layout,
    projected_gravity,
    quat_to_y_forward,
    to_y_forward,
)
from twip_controller.policy import TwipPolicy  # noqa: E402
from twip_state_estimator.estimation import WheelImuVelocityKalmanFilter, compensate_gravity, tilt_angle  # noqa: E402

# ---------------------------------------------------------------- scene (as launch_twip_isaacsim.py)
stage = stage_utils.get_current_stage(backend="usd")
env_cfg = cfg.get("environment", {})
if args.plane or not env_cfg.get("usd", ""):
    gp = env_cfg.get("ground_plane", {})
    add_ground_plane(stage, static_friction=float(gp.get("static_friction", 0.5)),
                     dynamic_friction=float(gp.get("dynamic_friction", 0.5)),
                     restitution=float(gp.get("restitution", 0.0)), z=float(gp.get("z", 0.0)))
    scene_name = "ground plane"
else:
    stage_utils.add_reference_to_stage(get_assets_root_path() + env_cfg["usd"], "/background")
    scene_name = env_cfg["usd"]
simulation_app.update()
robot_cfg = cfg["robot"]
stage_utils.add_reference_to_stage(str(ROOT / robot_cfg["usd_path"]), robot_cfg["prim_path"])
simulation_app.update()
apply_twip_physx_properties(stage_utils.get_current_stage(backend="usd"), robot_cfg["prim_path"])

dt = float(cfg.get("physics_dt", 1.0 / 60.0))
sim = core_api.SimulationContext(physics_dt=dt, rendering_dt=dt, backend="torch", device="cpu")
simulation_app.update()
scene_prim = next((p for p in stage.Traverse() if p.GetTypeName() == "PhysicsScene"), None)
if scene_prim is not None:
    if args.no_ccd:
        scene_prim.GetAttribute("physxScene:enableCCD").Set(False)
    if args.bounce is not None:
        scene_prim.GetAttribute("physxScene:bounceThreshold").Set(float(args.bounce))
simulation_app.update()
sim.reset()
simulation_app.update()
sim.play()
simulation_app.update()

og_vel_attr = og_names_attr = None
if args.omnigraph_joints:
    import isaacsim.core.experimental.utils.app as app_utils
    for ext in ("isaacsim.core.nodes", "isaacsim.sensors.physics"):
        app_utils.enable_extension(ext)
    simulation_app.update()
    import omni.graph.core as og
    import usdrt.Sdf
    keys = og.Controller.Keys
    og.Controller.edit(
        {"graph_path": "/LockstepJointState", "evaluator_name": "execution",
         "pipeline_stage": og.GraphPipelineStage.GRAPH_PIPELINE_STAGE_ONDEMAND},
        {keys.CREATE_NODES: [("Tick", "isaacsim.core.nodes.OnPhysicsStep"),
                             ("ReadJointState", "isaacsim.sensors.physics.IsaacReadJointState")],
         keys.CONNECT: [("Tick.outputs:step", "ReadJointState.inputs:execIn")],
         keys.SET_VALUES: [("ReadJointState.inputs:prim",
                            [usdrt.Sdf.Path(robot_cfg["prim_path"] + "/" + robot_cfg["articulation_root_path"])])]},
    )
    og_vel_attr = og.Controller.attribute("/LockstepJointState/ReadJointState.outputs:jointVelocities")
    og_names_attr = og.Controller.attribute("/LockstepJointState/ReadJointState.outputs:jointNames")
    simulation_app.update()

wheels = WheelDrive(robot_cfg["prim_path"])
robot = wheels.robot
if args.armature is not None:
    robot.set_dof_armatures(float(args.armature), dof_indices=wheels.dof_indices())
imu = TwipImu(robot, root_link_name=robot_cfg["root_link_name"], imu_link_name=robot_cfg["imu_link_name"])
spawn_pos, spawn_quat = (np.asarray(x).copy() for x in robot.get_world_poses())

# ---------------------------------------------------------------- estimator + policy (as deployed)
with open(args.params) as f:
    se = yaml.safe_load(f)["state_estimator"]["ros__parameters"]
radius = float(se.get("wheel_radius", 0.05))
# The bridge publishes /imu in imu_link (= base_link) axes, rotated from the root link as in the USD.
q_root_body = imu_mount_quat(stage, robot_cfg["prim_path"], robot_cfg["root_link_name"], robot_cfg["imu_link_name"])
_bx, _by, _bz, _bw = q_root_body
R_body_root = np.array([
    [1 - 2 * (_by * _by + _bz * _bz), 2 * (_bx * _by - _bz * _bw), 2 * (_bx * _bz + _by * _bw)],
    [2 * (_bx * _by + _bz * _bw), 1 - 2 * (_bx * _bx + _bz * _bz), 2 * (_by * _bz - _bx * _bw)],
    [2 * (_bx * _bz - _by * _bw), 2 * (_by * _bz + _bx * _bw), 1 - 2 * (_bx * _bx + _by * _by)],
]).T  # R(q)^T: root-frame vector -> body-frame vector


def quat_mul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz])

policy = TwipPolicy(args.checkpoint)
layout = load_layout(find_env_yaml(args.checkpoint), policy.action_dim)
assert layout.obs_dim == policy.obs_dim, (layout.describe(), policy.obs_dim)
decimation = max(1, round(layout.control_dt / dt))
control_dt = decimation * dt


def make_estimator():
    return WheelImuVelocityKalmanFilter(
        process_noise_velocity=float(se.get("process_noise_velocity", 0.05)),
        process_noise_bias=float(se.get("process_noise_bias", 0.001)),
        measurement_noise=float(se.get("measurement_noise", 0.05)))


def wheel_forward_speed(wheel_joint_vel_mean, gyro_b):
    """Axle forward speed from the wheels, including the body's pitch rate (the wheel joint
    velocity is relative to the body, about the +Y axle; a positive rolling rate moves the axle
    forward, urdf/v2)."""
    return (wheel_joint_vel_mean + gyro_b[1]) * radius


def body_quat(q_wxyz):
    """Ground-truth root orientation (WXYZ) -> base_link orientation (XYZW)."""
    w, x, y, z = q_wxyz
    return quat_mul(np.array([x, y, z, w]), q_root_body)


def lean_wxyz(q):
    """Signed lean about the axle, + forward, of the ground-truth root orientation."""
    g = projected_gravity(*body_quat(q))
    return math.degrees(math.atan2(g[0], -g[2]))


def tilt_wxyz(q):
    w, x, y, z = q
    return math.degrees(math.acos(max(-1.0, min(1.0, 1 - 2 * (x * x + y * y)))))


def forward_axis_wxyz(q):
    x, y, z, w = body_quat(q)
    return np.array([1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w)])


print(f"LOCKSTEP scene: {scene_name}; dt {dt:.5f} s, control every {decimation} steps; armature "
      f"{args.armature}; CCD {'off' if args.no_ccd else 'config'}; action delay {args.action_delay} steps; "
      f"obs {layout.describe()}{' (legacy Y-forward)' if layout.y_forward else ''}; imu_link rotation "
      f"from the root (XYZW) {np.round(q_root_body, 4).tolist()}")

# ---------------------------------------------------------------- lock-step loop
kf = make_estimator()
past = np.zeros((layout.action_history, policy.action_dim))
queue = deque([np.zeros(policy.action_dim)] * (args.action_delay + 1))
target = np.zeros(policy.action_dim)
cmd = (0.0, 0.0)
rows = []
falls = 0
fall_steps = 0
est_resets = 0
render_advances = {}
og_cmp = []
policy_enabled = True
step = 0
start_steps = int(args.start_delay / dt)
for phase, wz in (("still", 0.0), ("spin", args.spin)):
    cmd = (0.0, wz)
    prev_qd_ctrl = None
    for _ in range(int(args.phase_s / dt)):
        wheels.set_velocity_targets(target * layout.action_scale)
        if args.render_every and step % args.render_every == 0:
            t_before = sim.current_time
            simulation_app.update()  # physics + render, as the bridge does on render frames
            n_adv = round((sim.current_time - t_before) / dt)
            render_advances[n_adv] = render_advances.get(n_adv, 0) + 1
        else:
            sim.step(render=False)
        imu.update(dt=dt)
        gyro = R_body_root @ imu.ang_vel_b[0].numpy().astype(float)
        accel = R_body_root @ imu.lin_acc_b[0].numpy().astype(float)
        _, qd_now = wheels.get_joint_state()
        qd_now = np.asarray(qd_now, dtype=float).reshape(-1)
        if og_vel_attr is not None:
            names = [str(n) for n in og_names_attr.get()]
            og_v = np.asarray(og_vel_attr.get(), dtype=float)
            qd_og = np.array([og_v[names.index(n)] for n in ("left_wheel_joint", "right_wheel_joint")]) if names else qd_now
            og_cmp.append((qd_now.copy(), qd_og.copy()))
            qd_now = qd_og
        if args.stale_wheels:
            qd = qd_prev_step if "qd_prev_step" in dir() and qd_prev_step is not None else qd_now
            qd_prev_step = qd_now
        else:
            qd = qd_now
        qd_mean = float(qd.mean())
        q_wb = quat_mul(imu.quat_w[0].numpy().astype(float), q_root_body)  # as the bridge publishes on /imu
        step += 1

        # ground truth + fall handling (respawn upright, like the bridge)
        _, quat = robot.get_world_poses()
        quat = np.asarray(quat)[0]
        if tilt_wxyz(quat) > 40.0:
            fall_steps += 1
            if fall_steps * dt >= 1.0:
                falls += 1
                fall_steps = 0
                robot.set_world_poses(positions=spawn_pos, orientations=spawn_quat)
                robot.set_velocities(linear_velocities=np.zeros((1, 3)), angular_velocities=np.zeros((1, 3)))
                imu.reset()
                kf = make_estimator()
                past[:] = 0.0
                target[:] = 0.0
                prev_qd_ctrl = None
                queue = deque([np.zeros(policy.action_dim)] * (args.action_delay + 1))
                policy_enabled = True
            continue
        fall_steps = 0

        if step % decimation:
            continue
        if step <= start_steps:  # policy not running yet: zero commands, estimator already running
            lin_acc = compensate_gravity(q_wb, accel)
            kf.kalman_update(lin_acc[[0, 2]], qd_mean * radius, control_dt)
            target = np.zeros(policy.action_dim)
            continue
        # control tick (state_estimator_node._tick + twip_policy._step)
        lin_acc = compensate_gravity(q_wb, accel)
        v = kf.kalman_update(lin_acc[[0, 2]], qd_mean * radius, control_dt)
        # as twip_policy: body-frame terms in the checkpoint's body frame
        frame = to_y_forward if layout.y_forward else list
        wheel_map = legacy_wheels if layout.y_forward else list
        quat = quat_to_y_forward(*q_wb) if layout.y_forward else list(q_wb)
        values = {
            "gyro": frame(gyro), "accel": frame(accel), "accel_comp": frame(compensated_acceleration(accel, *q_wb)),
            "vel_fwd_z": v, "vel_fwd": v[:1], "gravity": frame(projected_gravity(*q_wb)),
            "quat": quat if quat[3] >= 0 else [-c for c in quat],
            "command": [0.0, cmd[0], cmd[1]] if layout.y_forward else [cmd[0], 0.0, cmd[1]],
            "joint_pos": np.zeros(2), "joint_vel": wheel_map(qd), "actions": past.ravel(),
        }
        obs = np.concatenate([np.asarray(values[t.kind], dtype=float) for t in layout.terms])
        action = policy.act(obs).astype(float)
        if args.ros_safety:
            # twip_policy: disables itself (zeros) on a tilt past the fall limit, until the respawn
            # re-enables it; state_estimator: resets its velocity filter on the same condition.
            if tilt_angle(q_wb) > math.radians(40.0):
                policy_enabled = False
                kf.reset()
                est_resets += 1
            if not policy_enabled:
                action = np.zeros(policy.action_dim)
        past = np.roll(past, -1, axis=0)
        past[-1] = action
        queue.append(np.asarray(wheel_map(action), dtype=float))
        target = queue.popleft()

        lin_w, _ = robot.get_velocities()
        v_true = float(np.dot(np.asarray(lin_w)[0], forward_axis_wxyz(quat)))
        v_wheel = wheel_forward_speed(qd_mean, gyro)
        chatter = 0.0 if prev_qd_ctrl is None else float(np.abs(qd - prev_qd_ctrl).mean())
        prev_qd_ctrl = qd.copy()
        rows.append((phase, lean_wxyz(quat), abs(v_wheel - v_true), chatter))

print(f"LOCKSTEP falls: {falls}; estimator self-resets: {est_resets}; physics steps per render update: {render_advances}")
if og_cmp:
    api = np.array([c[0] for c in og_cmp]); ogv = np.array([c[1] for c in og_cmp])
    for lag in (0, 1, 2):
        a, b = (api, ogv) if lag == 0 else (api[:-lag], ogv[lag:])
        print(f"LOCKSTEP omnigraph vs API wheel velocity, OG lagging by {lag} step(s): "
              f"RMS diff {np.sqrt(np.mean((a - b) ** 2)):.3f} rad/s, corr {np.corrcoef(a[:, 0], b[:, 0])[0, 1]:.3f}")
for phase in ("still", "spin"):
    r = [x for x in rows if x[0] == phase]
    r = np.array([x[1:] for x in r[len(r) // 5:]])
    if not len(r):
        print(f"LOCKSTEP [{phase}] no samples")
        continue
    true, slip, chat = r.T
    print(f"LOCKSTEP [{phase}] true lean {true.mean():6.2f} (|.| p95 {np.percentile(np.abs(true), 95):5.1f}) "
          f"slip {slip.mean():.3f} m/s  wheel chatter {chat.mean():.2f} rad/s/step")
simulation_app.close()
