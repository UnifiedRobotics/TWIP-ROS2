# SPDX-License-Identifier: BSD-3-Clause

"""Runs the Twip robot in a raw Isaac Sim SimulationApp as a stand-in for the real hardware,
bridged to ROS 2 through the same topics the real robot uses:

    publishes   /clock          sim time (use_sim_time:=true on every ROS node)
                /imu            raw gyro + proper acceleration, sim body frame (= tm151_node)
                /joint_states   wheel joint state (= URCAN_ROS)
                /point_cloud    RTX lidar (and/or /scan for 2D lidar configs)
    subscribes  /joint_commands wheel velocity targets [rad/s] (= URCAN_ROS)
    service     /twip_sim/reset respawn the robot upright at its spawn pose (also automatic
                                after a real fall; see reset_bridge.py)

Nothing else runs here: state estimation (twip_state_estimator), the RL policy
(twip_controller), teleop and odometry are the regular ROS 2 nodes, identical for sim and
hardware. Launch the whole stack with `ros2 launch twip bringup.launch.py use_sim_time:=true`.

Spawns the robot and background environment USDs, builds the RTX lidar, joint-state, clock and
IMU bridges, then free-runs physics at 60 Hz, applying the latest /joint_commands each step.
Reads --config for the isaacsim YAML config (default: config/twip.yaml in this package).
"""

import argparse
import sys
from pathlib import Path

# Anchor paths off this package's root (source tree or install share directory).
_PACKAGE_ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(_PACKAGE_ROOT / "include"))
from sim_config import load_config  # noqa: E402 -- no isaacsim/carb imports, safe pre-SimulationApp

# Robot-specific settings come from --config's YAML; flags here only control run mode.
parser = argparse.ArgumentParser(description="Run the Twip robot in raw Isaac Sim as ROS 2 hardware.")
parser.add_argument("--test", default=False, action="store_true", help="Exit after 60 physics steps (smoke test).")
parser.add_argument("--headless", default=False, action="store_true", help="Run without a viewport window.")
parser.add_argument(
    "--ground-truth",
    default=False,
    action="store_true",
    help="Publish simulator ground truth on /ground_truth/odom (+ /ground_truth/tf), overriding the config's "
    "joint_state_bridge.publish_odom.",
)
parser.add_argument(
    "--config",
    type=str,
    default=None,
    help="Path to the isaacsim YAML config (default: config/twip.yaml in this package).",
)
parser.add_argument(
    "--physics-rate",
    type=float,
    default=0.0,
    help="Physics (and IMU / joint state publish) rate [Hz], overriding the config's physics_dt. 0 = use the config.",
)
args, _ = parser.parse_known_args()

config_path = Path(args.config) if args.config else _PACKAGE_ROOT / "config" / "twip.yaml"
cfg = load_config(config_path)

from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": args.headless})

# Deliberately no `isaaclab_tasks` / `isaaclab.sim` import (the Twip-RL version imported
# Twip.tasks and isaaclab.sim): either swaps SimulationManager for isaaclab_physx's PhysxManager,
# after which Isaac Sim's simulation time -- the source of /clock and every OmniGraph/lidar
# stamp -- advances twice per physics step, so every ROS node on use_sim_time would run at double
# rate. physx_properties.py replaces the isaaclab.sim schema helpers.
import carb
import isaacsim.core.api as core_api
import isaacsim.core.experimental.utils.app as app_utils
import isaacsim.core.experimental.utils.stage as stage_utils
from isaacsim.storage.native import get_assets_root_path

from clock_bridge import ClockBridge
from joint_state_bridge import JointStateBridge
from joint_state_publisher import JointStatePublisher
from rtx_lidar_bridge import RtxLidarBridge

from imu_bridge import ImuPublisher
from joint_command_bridge import JointCommandSubscriber
from ground_plane import add_ground_plane
from physx_properties import apply_twip_physx_properties
from reset_bridge import ResetBridge
from robot_respawn import RobotRespawner
from twip_imu import TwipImu, imu_mount_quat
from wheel_drive import WHEEL_JOINT_NAMES, WheelDrive

# Enable the ROS 2 bridge so the RtxLidar*ROS2Publish* writers and rclpy are available.
app_utils.enable_extension("isaacsim.ros2.bridge")
simulation_app.update()

# Find the Isaac Sim assets root, needed to load the background environment.
assets_root_path = get_assets_root_path()
if assets_root_path is None:
    carb.log_error("Could not find Isaac Sim assets folder")
    simulation_app.close()
    sys.exit()

# Background environment (walls/obstacles for the lidar) and/or a flat ground plane with the
# training scene's contact material.
env_cfg = cfg.get("environment", {})
environment_usd = env_cfg.get("usd", "")
if environment_usd:
    stage_utils.add_reference_to_stage(assets_root_path + environment_usd, "/background")
    simulation_app.update()
ground_cfg = env_cfg.get("ground_plane", {})
if ground_cfg.get("enabled", False):
    add_ground_plane(
        stage_utils.get_current_stage(backend="usd"),
        static_friction=float(ground_cfg.get("static_friction", 0.5)),
        dynamic_friction=float(ground_cfg.get("dynamic_friction", 0.5)),
        restitution=float(ground_cfg.get("restitution", 0.0)),
        z=float(ground_cfg.get("z", 0.0)),
    )
    simulation_app.update()

# Spawn the robot from this package's own copy of the USD.
robot_cfg = cfg["robot"]
robot_prim_path = robot_cfg["prim_path"]
robot_usd = _PACKAGE_ROOT / robot_cfg["usd_path"]
stage_utils.add_reference_to_stage(str(robot_usd), robot_prim_path)
simulation_app.update()

# Applies TWIP_CFG's rigid-body/articulation-root PhysX properties (twip_articu_cfg.py),
# which twip.usd does not carry on its own.
apply_twip_physx_properties(stage_utils.get_current_stage(backend="usd"), robot_prim_path)

# Author the lidar prim and apply elevation/channel-count settings, before setup_simulation().
lidar_cfg = cfg["lidar"]
lidar = RtxLidarBridge(
    prim_path=f"{robot_prim_path}/{robot_cfg['lidar_mount_relative_path']}/RtxLidar",
    config=lidar_cfg["config"],
    frame_id=lidar_cfg["frame_id"],
    tick_rate=lidar_cfg.get("tick_rate", 10.0),
    translation=tuple(lidar_cfg.get("translation_offset", (0.0, 0.0, 0.0))),
    elevation_range_deg=lidar_cfg.get("elevation_range_deg"),
    elevation_step_deg=lidar_cfg.get("elevation_step_deg"),
    debug_vis=lidar_cfg.get("debug_vis", True),
)
lidar.create()

# The ROS-side state_estimator owns /odom + odom -> base_link TF, exactly as on the real robot.
# publish_odom=True adds simulator ground truth for debugging; keep its odom/TF topics separate
# (e.g. ground_truth/odom, ground_truth/tf) so they don't clash with the estimator's.
# Physics runs every loop iteration; only every RENDER_EVERY-th step renders (the viewport and
# the RTX lidar run on rendered frames, so they don't need the physics rate). When steps are
# skipped, the OmniGraph bridges must tick on physics steps instead of rendered frames.
PHYSICS_DT = 1.0 / args.physics_rate if args.physics_rate > 0 else float(cfg.get("physics_dt", 1.0 / 60.0))
RENDER_HZ = float(cfg.get("render_hz", 0.0))
RENDER_EVERY = max(1, round(1.0 / (PHYSICS_DT * RENDER_HZ))) if RENDER_HZ > 0 else 1
GRAPH_TRIGGER = "physics" if RENDER_EVERY > 1 else "render"

jsb_cfg = cfg.get("joint_state_bridge", {})
articulation_root_path = f"{robot_prim_path}/{robot_cfg['articulation_root_path']}"
joint_state_bridge = JointStateBridge(
    articulation_root_path,
    base_frame_id=jsb_cfg.get("base_frame_id", "base_link"),
    odom_frame_id=jsb_cfg.get("odom_frame_id", "odom"),
    joint_states_topic=jsb_cfg.get("joint_states_topic", "joint_states"),
    odom_topic=jsb_cfg.get("odom_topic", "ground_truth/odom"),
    tf_topic=jsb_cfg.get("tf_topic", "ground_truth/tf"),
    publish_odom=args.ground_truth or jsb_cfg.get("publish_odom", False),
    # /joint_states is published from the main loop (post-step, see joint_state_publisher.py);
    # the graph's IsaacReadJointState reports the previous physics step.
    publish_joint_states=False,
    trigger=GRAPH_TRIGGER,
)
joint_state_bridge.create()

# Publishes /clock so the ROS 2 nodes (all launched with use_sim_time:=true) run on sim time.
clock_bridge = ClockBridge(trigger=GRAPH_TRIGGER)
clock_bridge.create()

# Uses SimulationContext instead of SimulationManager.setup_simulation(), since the latter
# was replaced above and no longer has that method.
sim_context = core_api.SimulationContext(
    physics_dt=PHYSICS_DT, rendering_dt=PHYSICS_DT, backend="torch", device="cpu"
)
simulation_app.update()

# Create the render product and attach the ROS 2 writer, now that the sim is set up.
lidar.attach_writers()
simulation_app.update()

sim_context.reset()
simulation_app.update()
sim_context.play()
# An update() after play() is required before constructing any Articulation view, or its
# physics tensor entity fails to initialize.
simulation_app.update()

# Wraps the wheel joints for velocity targets (and joint-state reads).
wheel_drive = WheelDrive(robot_prim_path)

# Raw IMU reading, replicating Isaac Lab's Imu sensor kernel against the same Articulation.
twip_imu = TwipImu(
    wheel_drive.robot,
    root_link_name=robot_cfg["root_link_name"],
    imu_link_name=robot_cfg["imu_link_name"],
)

lidar.describe()
joint_state_bridge.describe()
clock_bridge.describe()

joint_states_topic = jsb_cfg.get("joint_states_topic", "joint_states")
joint_state_pub = JointStatePublisher(WHEEL_JOINT_NAMES, topic=joint_states_topic)
joint_state_pub.describe(joint_states_topic)

imu_cfg = cfg.get("imu", {})
imu_mount = imu_mount_quat(
    stage_utils.get_current_stage(backend="usd"), robot_prim_path, robot_cfg["root_link_name"], robot_cfg["imu_link_name"]
)
imu_pub = ImuPublisher(**imu_cfg, mount_quat=imu_mount)
print(f"[INFO] IMU publishing sensor_msgs/Imu on {imu_cfg.get('topic', '/imu')} in {robot_cfg['imu_link_name']} axes "
      f"(rotation from {robot_cfg['root_link_name']}, XYZW: {[round(float(c), 4) for c in imu_mount]})")

cmd_cfg = cfg.get("joint_commands", {})
joint_cmd = JointCommandSubscriber(
    WHEEL_JOINT_NAMES,
    topic=cmd_cfg.get("topic", "/joint_commands"),
    timeout=float(cmd_cfg.get("timeout", 0.5)),
)
print(f"[INFO] Wheel velocity targets from sensor_msgs/JointState on {cmd_cfg.get('topic', '/joint_commands')}")

respawn_cfg = cfg.get("respawn", {})
respawner = RobotRespawner(
    wheel_drive,
    twip_imu,
    PHYSICS_DT,
    fall_tilt_deg=float(respawn_cfg.get("fall_tilt_deg", 40.0)),
    fall_hold_s=float(respawn_cfg.get("fall_hold_s", 1.0)),
)
reset_bridge = ResetBridge(
    respawner,
    PHYSICS_DT,
    auto=bool(respawn_cfg.get("auto", True)),
    service=respawn_cfg.get("service", "/twip_sim/reset"),
    estimator_reset_service=respawn_cfg.get("estimator_reset_service", "/state_estimator/reset"),
    policy_enable_service=respawn_cfg.get("policy_enable_service", "/twip_policy/enable"),
    settle_s=float(respawn_cfg.get("settle_s", 0.2)),
    rearm_timeout_s=float(respawn_cfg.get("rearm_timeout_s", 1.0)),
)
print(f"[INFO] Physics at {1.0 / PHYSICS_DT:.0f} Hz, rendering every {RENDER_EVERY} step(s) "
      f"({1.0 / (PHYSICS_DT * RENDER_EVERY):.0f} Hz); bridge graphs tick on {GRAPH_TRIGGER}")
print(f"[INFO] Respawn service on {respawn_cfg.get('service', '/twip_sim/reset')} "
      f"(automatic after a fall: {bool(respawn_cfg.get('auto', True))})")

step_count = 0
try:
    while simulation_app.is_running():
        # Hardware loop, one physics step per iteration: apply the latest wheel command, step,
        # then publish the IMU sample (the OmniGraph bridges publish /clock and /joint_states).
        joint_cmd.spin()
        # While a respawn holds the robot upright, the held state replaces the wheel command.
        if not reset_bridge.step():
            wheel_drive.set_velocity_targets(joint_cmd.velocities())

        if step_count % RENDER_EVERY == 0:
            simulation_app.update()  # physics step + render (viewport, RTX lidar)
        else:
            sim_context.step(render=False)

        # Updated once per physics step, matching the training-time Imu sensor's
        # finite-difference window.
        twip_imu.update(dt=PHYSICS_DT)
        # Joint states first: the state estimator ticks on /imu and must already have the wheel
        # data of the same physics step (as Isaac Lab samples both together).
        joint_state_pub.publish(*wheel_drive.get_joint_state(), wheel_drive.get_joint_efforts())
        imu_pub.publish(twip_imu.quat_w, twip_imu.ang_vel_b, twip_imu.lin_acc_b)

        step_count += 1
        if args.test and step_count >= 60:
            break
except KeyboardInterrupt:
    pass
finally:
    joint_cmd.close()
    reset_bridge.close()
    imu_pub.close()

# Cleanup and shutdown.
sim_context.stop()
simulation_app.close()
