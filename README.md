# TWIP-ROS2

ROS 2 software for **Twip**, a two-wheeled inverted pendulum (self-balancing) robot. A
reinforcement-learning policy trained in Isaac Lab keeps the robot balanced and driving.
This repo has the robot description, the IMU driver and state estimation, the policy
inference node, and the teleop and navigation launch and config files.

Training and the Isaac Sim / Isaac Lab bridges live in a separate package.
For more information, see https://github.com/UnifiedRobotics/TWIP-RL.git

## Repository structure

```
TWIP-ROS2/
├── twip/                          # Robot description, launch files, configuration
│   ├── config/
│   │   ├── nav/                   # slam_toolbox, Nav2 and twist_mux parameters
│   │   ├── real/                  # twip_real.yaml: tm151_node, state_estimator, twip_policy params
│   │   ├── rviz/                  # RViz configs (rsp, nav, Isaac Sim odometry)
│   │   └── teleop/                # Gamepad mappings for joy + teleop_twist_joy
│   ├── launch/
│   │   ├── include/               # robot_state_publisher, RViz model viewer
│   │   ├── nav2/                  # SLAM + Nav2 bringup
│   │   ├── real/                  # real_robot, state_estimation, policy
│   │   └── teleop/                # joystick / keyboard teleop
│   ├── meshes/                    # STL meshes: body, chassis, wheel, IMU, lidar
│   └── urdf/
├── twip_msgs/                     # Custom messages
│   └── msg/StateEstimate.msg
├── twip_state_estimator/          # Sensor integration: TM151 driver + Kalman filter
│   ├── test/
│   └── twip_state_estimator/
│       ├── estimation.py          # Orientation estimator + Kalman filters (numpy)
│       ├── state_estimator_node.py
│       ├── tm151_node.py
│       └── tm151/                 # TM151 EasyProtocol parser + serial reader
└── twip_controller/               # RL policy inference
    ├── policy/                    # Training checkpoints (.pt), installed with the package
    ├── test/
    └── twip_controller/
        ├── policy.py              # Runs the skrl PPO checkpoint with plain torch
        └── policy_node.py
```

## Packages

### `twip`

Bringup for the robot. It has no nodes of its own.

- **Robot description.** The xacro model has links `base_link → chassis_link → body_link`,
  continuous joints `left_wheel_joint` and `right_wheel_joint`, and fixed `lidar_link` and
  `imu_link`. `robot_state_publisher` publishes it.
- **Real-robot launch.** Starts the state estimator, the policy, teleop and `twist_mux`.
- **Teleop.** Gamepad (PS4 or Xbox) or keyboard teleop. In the real-robot launch it publishes
  to `/cmd_vel_joy`, and `twist_mux` combines that with `/cmd_vel_nav` into `/cmd_vel`.
- **Navigation.** slam_toolbox in continuous online-async mapping mode, plus Nav2, set up for
  the Isaac Sim lidar with `use_sim_time:=true`.

### `twip_msgs`

Holds `StateEstimate`, the time-aligned body state the estimator gives the policy:

```
std_msgs/Header header                      # stamp = source /imu sample, frame_id = chassis_link
geometry_msgs/Vector3 linear_velocity       # (0, v_y, v_z), Kalman-filtered [m/s]
geometry_msgs/Vector3 angular_velocity      # bias-corrected gyro [rad/s]
geometry_msgs/Vector3 linear_acceleration   # proper acceleration [m/s^2]
geometry_msgs/Quaternion orientation        # estimated world → body (tilt / fall check)
```

### `twip_state_estimator`

Sensor integration. It holds the TM151 IMU driver and the state estimator, which fuses `/imu`
and `/joint_states` into `/body_state` and `/odom`. The filters are deliberately exact ports
of the training repo's filters, because the policy was trained on their output.
`test/verify_kf_parity.py` checks that they still match.

### `twip_controller`

RL policy inference. It runs the trained policy on `/body_state`, `/joint_states` and
`/cmd_vel` and publishes wheel velocity commands on `/joint_commands`. Checkpoints go in
`policy/`. The `checkpoint` parameter is a file name in that directory (default
`best_agent.pt`). After adding a checkpoint, rebuild, or build with `--symlink-install`.

## Nodes

| Node name | Executable | Package | Subscribes | Publishes | Services |
|---|---|---|---|---|---|
| `tm151_node` | `tm151_node` | `twip_state_estimator` | (TM151 over serial, default `/dev/ttyACM0`) | `/imu` (`sensor_msgs/Imu`) | — |
| `state_estimator` | `state_estimator` | `twip_state_estimator` | `/imu`, `/joint_states` | `/body_state` (`twip_msgs/StateEstimate`), `/odom` (`nav_msgs/Odometry`), TF `odom → base_link` | — |
| `twip_policy` | `twip_policy` | `twip_controller` | `/body_state`, `/joint_states`, `/cmd_vel` | `/joint_commands` (`sensor_msgs/JointState`) | `~/enable` (`std_srvs/SetBool`) |

**`tm151_node`** reads raw gyro and accelerometer data from the TM151 and rotates it into the
sim body frame (X lateral, Y forward, Z up) using the `imu_to_body` parameter. It converts
acceleration from g to m/s², estimates and removes gyro bias over the first `gyro_calib_s`
seconds (so keep the robot still at startup), and publishes without orientation.

**`state_estimator`** runs at 30 Hz, the rate the policy was trained at. Each tick it takes
the latest IMU sample and wheel speed, then publishes:

- `/body_state`: the policy's velocity estimate plus the gyro, acceleration and orientation
  from the same IMU sample, all under that sample's timestamp.
- `/odom` and TF: a full 6-DoF pose and twist from an extended body-velocity filter, used by
  navigation.

**`twip_policy`** runs one step per `/body_state` message. It builds the 17-dim observation
(gyro, acceleration, `v_y`/`v_z`, command, wheel positions and velocities, last action) and
publishes a `JointState` with wheel velocities of `action × action_scale` rad/s. Position and
effort are left empty. For safety, it publishes zeros until you enable it:

```bash
ros2 service call /twip_policy/enable std_srvs/srv/SetBool "{data: true}"
```

You can also launch it with `auto_start:=true`. The node disables itself if the robot tilts
past `fall_limit_deg` or if `/joint_states` goes stale.

### Third-party nodes started by the launch files

| Node | Package | Started by | Purpose |
|---|---|---|---|
| `robot_state_publisher` | `robot_state_publisher` | `include/rsp.launch.py` | Publishes the URDF and TF |
| `joint_state_publisher_gui` | `joint_state_publisher_gui` | `include/rviz_sim.launch.py` | Sliders for the wheel joints |
| `rviz2` | `rviz2` | `rviz_sim`, `teleop`, `nav_bringup` | Visualisation |
| `joy_node` | `joy` | `teleop/joystick.launch.py` | Gamepad → `/joy` |
| `teleop_node` | `teleop_twist_joy` | `teleop/joystick.launch.py` | `/joy` → Twist |
| `teleop_twist_keyboard` | `teleop_twist_keyboard` | `teleop/joystick.launch.py` (`use_keyboard:=true`) | Keyboard → Twist (in a new gnome-terminal) |
| `twist_mux` | `twist_mux` | `real_robot`, `nav_bringup` | Combines teleop and nav commands into `/cmd_vel` |
| slam_toolbox (online async) | `slam_toolbox` | `nav2/nav_bringup.launch.py` | Mapping + `map → odom` |
| `controller_server`, `smoother_server`, `planner_server`, `behavior_server`, `bt_navigator`, `waypoint_follower`, `velocity_smoother`, `lifecycle_manager_navigation` | Nav2 | `nav2/navigation_launch.py` | Navigation stack |

## Real-robot data flow

```
gamepad → joy_node → /joy → teleop_node → /cmd_vel_joy ─┐
                       navigation (/odom) → /cmd_vel_nav ─┴→ twist_mux → /cmd_vel ──────┐
TM151 → tm151_node → /imu ───────┐                                                       │
URCAN_ROS → /joint_states ───────┴→ state_estimator → /odom (+TF) → navigation           │
          │                                         → /body_state ───────────────────────┤
          └→ /joint_states ───────────────────────────────────────────────────────────────┤
                                                                                          ▼
URCAN_ROS ← /joint_commands ←──────────────────────────────────────────────── twip_policy
```

`URCAN_ROS`, the CAN ↔ ROS bridge for the wheel motors, is a separate custom node and is
**not** started by these launch files. It must publish `/joint_states` and subscribe to
`/joint_commands`.

## Usage

```bash
# Build
cd ~/ros2_ws && colcon build --packages-select twip_msgs twip_state_estimator twip_controller twip \
  && source install/setup.bash

# View the model
ros2 launch twip rviz_sim.launch.py

# Real robot (activate the torch venv first; see config/real/twip_real.yaml)
source ~/twip_venv/bin/activate
ros2 launch twip real_robot.launch.py port:=/dev/ttyACM0 gamepad:=ps4 checkpoint:=best_agent.pt

# Tests (pure numpy)
python3 -m pytest src/TWIP-ROS2/twip_state_estimator/test/test_estimation.py \
                  src/TWIP-ROS2/twip_state_estimator/test/test_tm151_protocol.py
```

`config/real/twip_real.yaml` lists the setup prerequisites: wheel sign convention, the torch
venv, checkpoint location, and the IMU mounting check.

## Known issues / work in progress

- `launch/nav2/nav_bringup.launch.py` uses paths from an older flat layout
  (`launch/rsp.launch.py`, `launch/lidar_2d.launch.py`, `config/nav2_params.yaml`, etc.).
  `lidar_2d.launch.py` doesn't exist in this repo.
- The ament flake8 and pep257 lint tests fail on the existing code style (double quotes, lines
  over 99 characters, docstring format).
