# TWIP-ROS2

ROS 2 software for **Twip**, a two-wheeled inverted pendulum (self-balancing) robot. A
reinforcement-learning policy trained in Isaac Lab keeps the robot balanced and driving.
This repo has the robot description, the real-robot drivers and state estimation, the policy
inference node, and the teleop and navigation launch and config files.

Training and the Isaac Sim / Isaac Lab bridges live in the separate Twip project
(`~/Projects/Twip`, under `scripts/isaacsim/`), not in this repo.

## Repository structure

```
TWIP-ROS2/
├── twip/                          # Main package (ament_cmake + Python library)
│   ├── CMakeLists.txt
│   ├── package.xml
│   ├── config/
│   │   ├── nav/                   # slam_toolbox, Nav2 and twist_mux parameters
│   │   │   ├── mapper_params_online_async.yaml
│   │   │   ├── nav2_params.yaml
│   │   │   └── twist_mux.yaml     # /cmd_vel_joy (priority 100), /cmd_vel_nav (priority 10)
│   │   ├── real/
│   │   │   └── twip_real.yaml     # Parameters for tm151_node, kalman_filter, twip_policy
│   │   ├── rviz/                  # RViz configs (rsp, nav, Isaac Sim odometry)
│   │   └── teleop/                # Gamepad mappings for joy + teleop_twist_joy
│   │       ├── joystick_ps4.yaml
│   │       └── joystick_xbox.yaml
│   ├── launch/
│   │   ├── include/
│   │   │   ├── rsp.launch.py          # robot_state_publisher from the xacro
│   │   │   └── rviz_sim.launch.py     # rsp + joint_state_publisher_gui + RViz
│   │   ├── nav2/
│   │   │   ├── nav_bringup.launch.py  # rsp, joystick, 2D lidar, SLAM, Nav2, twist_mux, RViz (sim time)
│   │   │   └── navigation_launch.py   # Nav2 servers + lifecycle manager
│   │   ├── real/
│   │   │   ├── real_robot.launch.py       # Full real-robot bringup (no navigation yet)
│   │   │   ├── state_estimation.launch.py # TM151 IMU driver + Kalman filter
│   │   │   └── policy.launch.py           # RL policy node
│   │   └── teleop/
│   │       ├── joystick.launch.py     # joy + teleop_twist_joy, or teleop_twist_keyboard
│   │       └── teleop.launch.py       # rsp + joystick + RViz for the Isaac Sim setup
│   ├── meshes/                    # STL meshes: body, chassis, wheel, IMU, lidar
│   ├── scripts/                   # ROS 2 node executables
│   │   ├── tm151_node.py
│   │   ├── kalman_filter_node.py
│   │   └── twip_policy_node.py
│   ├── src/                       # Python library used by the nodes
│   │   ├── estimation.py          # Orientation estimator + Kalman filters (numpy)
│   │   ├── policy.py              # Runs the skrl PPO checkpoint with plain torch
│   │   └── tm151/
│   │       ├── protocol.py        # SYD Dynamics TM151/TM171 EasyProtocol frame parser
│   │       └── serial_reader.py   # Background serial-reader thread
│   ├── test/
│   │   ├── test_estimation.py         # pytest: estimators on synthetic trajectories
│   │   ├── test_tm151_protocol.py     # pytest: frame encode/decode, resync, bad CRC
│   │   ├── verify_kf_parity.py        # Kalman filter port vs. original torch version
│   │   ├── verify_policy_parity.py    # TwipPolicy vs. the original skrl policy
│   │   └── verify_policy_node.py      # In-process check of twip_policy_node
│   └── urdf/
│       ├── robot.urdf.xacro       # Top-level xacro
│       ├── robot_core.xacro       # base, chassis, body, wheels
│       ├── sensors.xacro          # lidar_link, imu_link
│       ├── inertial_properties.xacro
│       └── robot.urdf             # Pre-generated URDF
└── twip_controller/               # Earlier ament_python RL controller (Isaac Sim example style)
    ├── package.xml
    ├── setup.py / setup.cfg
    ├── policy/                    # Expected location of twip_policy.pt (currently empty)
    ├── resource/
    ├── test/                      # Standard ament lint tests (flake8, pep257, copyright)
    └── twip_controller/
        └── twip_controller.py
```

## Packages

### `twip`

The main package for running the robot. It contains:

- **Robot description.** The xacro model has links `base_link → chassis_link → body_link`,
  continuous joints `left_wheel_joint` and `right_wheel_joint`, and fixed `lidar_link` and
  `imu_link`. `robot_state_publisher` publishes it.
- **Real-robot stack.** A driver for the SYD TM151 IMU, a Kalman filter that estimates
  velocity and odometry, and the RL policy node that sends wheel velocity commands.
- **Teleop.** Gamepad (PS4 or Xbox) or keyboard teleop. In the real-robot launch it publishes
  to `/cmd_vel_joy`, and `twist_mux` combines that with `/cmd_vel_nav` into `/cmd_vel`.
- **Navigation.** slam_toolbox in continuous online-async mapping mode, plus Nav2, set up for
  the Isaac Sim lidar with `use_sim_time:=true`.

The Python library in `src/` holds the estimation, policy and IMU protocol code. The nodes in
`scripts/` import it. The estimators are deliberately exact ports of the training repo's
filters, because the policy was trained on their output. The `verify_*` scripts check that
they still match.

Main dependencies: `robot_state_publisher`, `joy`, `teleop_twist_joy`,
`teleop_twist_keyboard`, `twist_mux`, `slam_toolbox`, `nav2_bringup`,
`pointcloud_to_laserscan`, `message_filters`, `python3-numpy`, `python3-serial`, `twip_msgs`,
and a CPU build of `torch` for the policy node. `twip_msgs` is not in this repo.

### `twip_controller`

An older, standalone RL controller node based on NVIDIA's Isaac Sim ROS 2 policy example. It
loads a TorchScript policy (`policy/twip_policy.pt`), takes `cmd_vel` and time-synchronised
`imu` + `joint_states`, and publishes `JointState` position targets on `joint_commands`. The
real-robot stack has replaced it with `twip_policy_node.py` in the `twip` package.

> Note: `package.xml` names this package `twip_rl_controller`, but `setup.py` uses
> `twip_controller`.

## Nodes

### Nodes created by this repo

| Node name | Executable | Package | Subscribes | Publishes | Services |
|---|---|---|---|---|---|
| `tm151_node` | `tm151_node.py` | `twip` | (TM151 over serial, default `/dev/ttyACM0`) | `/imu` (`sensor_msgs/Imu`) | — |
| `kalman_filter` | `kalman_filter_node.py` | `twip` | `/imu`, `/joint_states` | `/lin_vel` (`geometry_msgs/TwistStamped`), `/odom` (`nav_msgs/Odometry`), TF `odom → base_link` | — |
| `twip_policy` | `twip_policy_node.py` | `twip` | `/imu` + `/lin_vel` (time-synchronised), `/joint_states`, `/odom`, `/cmd_vel` | `/joint_cmd` (`twip_msgs/JointCmd`) | `~/enable` (`std_srvs/SetBool`) |
| `twip_controller` | `twip_controller` | `twip_controller` | `cmd_vel`, `imu` + `joint_states` (time-synchronised) | `joint_commands` (`sensor_msgs/JointState`) | — |

**`tm151_node`** reads raw gyro and accelerometer data from the TM151 and rotates it into the
sim body frame (X lateral, Y forward, Z up) using the `imu_to_body` parameter. It converts
acceleration from g to m/s², estimates and removes gyro bias over the first `gyro_calib_s`
seconds (so keep the robot still at startup), and publishes without orientation.

**`kalman_filter`** runs at 30 Hz, the rate the policy was trained at. It produces two
estimates:

- `/lin_vel`: the policy's velocity observation, `(0, v_y, v_z)` in `chassis_link`. It carries
  the timestamp of the `/imu` sample it was computed from.
- `/odom` and TF: a full 6-DoF pose and twist from an extended body-velocity filter.

**`twip_policy`** builds the 17-dim observation (IMU, `v_y`/`v_z`, command, wheel positions and
velocities, last action) and runs the policy. It publishes wheel velocities of
`action × action_scale` rad/s. For safety, it publishes zeros until you enable it:

```bash
ros2 service call /twip_policy/enable std_srvs/srv/SetBool "{data: true}"
```

You can also launch it with `auto_start:=true`. The node disables itself if the robot tilts
past `fall_limit_deg` or if any input goes stale.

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
                                    (Nav2) /cmd_vel_nav ─┴→ twist_mux → /cmd_vel ─┐
TM151 → tm151_node → /imu ─┬──────────────────────────────────────────────────────┤
                           └→ kalman_filter → /lin_vel, /odom ────────────────────┤
URCAN_ROS (wheel CAN bridge) → /joint_states → kalman_filter, twip_policy ────────┤
                                                                                   ▼
                                                 twip_policy → /joint_cmd → URCAN_ROS
```

`URCAN_ROS`, the CAN ↔ ROS bridge for the wheel motors, is external and is **not** started by
these launch files.

## Usage

```bash
# Build
cd ~/ros2_ws && colcon build --packages-select twip twip_controller && source install/setup.bash

# View the model
ros2 launch twip rviz_sim.launch.py

# Real robot (activate the torch venv first; see config/real/twip_real.yaml)
source ~/twip_venv/bin/activate
ros2 launch twip real_robot.launch.py port:=/dev/ttyACM0 gamepad:=ps4

# Tests (pure numpy, no ROS needed)
cd twip && python3 -m pytest test/test_estimation.py test/test_tm151_protocol.py
```

`config/real/twip_real.yaml` lists the setup prerequisites: wheel sign convention, the torch
venv, and the IMU mounting check.

## Known issues / work in progress

- The `install(PROGRAMS ...)` block for `scripts/*.py` in `twip/CMakeLists.txt` is commented
  out, so `ros2 run` / `ros2 launch` can't find the node executables yet.
- `launch/real/policy.launch.py` points to package `twip_bringup` instead of `twip`.
- `launch/nav2/nav_bringup.launch.py` uses paths from an older flat layout
  (`launch/rsp.launch.py`, `launch/lidar_2d.launch.py`, `config/nav2_params.yaml`, etc.).
  `lidar_2d.launch.py` doesn't exist in this repo.
- The nodes import `twip.twip.src...`, which only resolves from a particular source-tree layout.
- The default policy checkpoint is an absolute path on one machine (`~/Projects/Twip/logs/...`).
