# TWIP-ROS2

ROS 2 software for **Twip**, a two-wheeled inverted pendulum (self-balancing) robot. A
reinforcement-learning policy trained in Isaac Lab keeps the robot balanced and driving.
This repo has the robot description, the IMU driver and state estimation, the policy
inference node, an Isaac Sim stand-in for the hardware, and the teleop and navigation launch
and config files. The same ROS 2 stack runs on the real robot or in Isaac Sim, selected by
`use_sim_time`.

Training and the Isaac Sim / Isaac Lab bridges live in a separate package.
For more information, see https://github.com/UnifiedRobotics/TWIP-RL.git

## Repository structure

```
TWIP-ROS2/
├── twip/                          # Robot description, launch files, configuration
├── twip_msgs/                     # Custom messages
├── twip_state_estimator/          # Sensor integration: TM151 driver + Kalman filter
├── twip_controller/               # RL policy inference
└── twip_isaacsim_bridge/          # Isaac Sim as the hardware (robot USD, ROS 2 bridges)
```

## Packages

### `twip`

Bringup for the robot. It has no nodes of its own.

- **Robot description.** The xacro model has links `base_link → chassis_link → body_link`,
  continuous joints `left_wheel_joint` and `right_wheel_joint`, and fixed `lidar_link` and
  `imu_link`. `robot_state_publisher` publishes it.
- **Bringup.** `bringup.launch.py` starts the whole stack. `use_sim_time:=false` starts the
  real sensor drivers (`launch/real/hardware.launch.py`). `use_sim_time:=true` starts Isaac Sim
  instead. Both modes start the same state estimator, policy, teleop and `twist_mux`.
- **Teleop.** Gamepad (PS4 or Xbox) or keyboard teleop. In the real-robot launch it publishes
  to `/cmd_vel_joy`, and `twist_m
Bringup for the robot. It has no nodes of its own.

- **Robot description.** The xacro model has links `base_link → chassis_link → body_link`,
  continuous joints `left_wheel_joint` and `right_wheel_joint`, and fixed `lidar_link` and
  `imu_link`. `robot_state_publisher` publishes it.
- **Bringup.** `bringup.launch.pux` combines that with `/cmd_vel_nav` into `/cmd_vel`.
- **Navigation.** slam_toolbox in continuous online-async mapping mode, plus Nav2, set up for
  the Isaac Sim lidar with `use_sim_time:=true`.

### `twip_msgs`

Holds `StateEstimate`, the time-synced body state estimator given to the policy:

```
std_msgs/Header header                      # stamp = source /imu sample, frame_id = chassis_link
geometry_msgs/Vector3 linear_velocity       # (0, v_y, v_z), Kalman-filtered [m/s]
geometry_msgs/Vector3 angular_velocity      # bias-corrected gyro [rad/s]
geometry_msgs/Vector3 linear_acceleration   # proper acceleration [m/s^2]
geometry_msgs/Quaternion orientation        # estimated world → body (tilt / fall check)
```

### `twip_state_estimator`

Sensor integration. It holds the TM151 IMU driver and the state estimator, which fuses `/imu`
and `/joint_states` into `/body_states` and `/odom`. The filters are deliberately exact ports
of the training repo's filters, because the policy was trained on their output.
`test/verify_kf_parity.py` checks that they still match.

The training estimator gets tilt by integrating the gyro alone, with no correction, so it
drifts. The node enables two options that reduce the drift, by default and in `twip_real.yaml`:
`gyro_integration: every_sample` with `tilt_kp: 0.5`. In Isaac Sim this cut the tilt error from
17° to 3.3° RMS, and the policy stopped tripping false falls. The current policy was trained
without them, so retrain with the same estimator. `gyro_integration: tick` with `tilt_kp: 0.0`
reproduces the trained estimator exactly, and the `OrientationEstimator` class defaults stay at
those values so `verify_kf_parity.py` still checks the trained math:

| Param | Effect |
|---|---|
| `gyro_integration: every_sample` | Integrate every `/imu` message (60 Hz sim, 100 Hz TM151) instead of one per 30 Hz tick. The policy's chattering makes the rate change from sample to sample, and a 30 Hz tick sees only half of it. |
| `tilt_kp`, `bias_ki`, `accel_gate` | Accelerometer tilt correction (Mahony complementary filter). It pulls the estimated "up" toward the accelerometer's with time constant ~1/`tilt_kp` s. `bias_ki` learns gyro bias. Steps whose \|accel\| is more than `accel_gate` m/s² from g are skipped. |

Tools for measuring them against simulator ground truth:
- `twip_isaacsim_bridge/tools/record_ground_truth.sh` records a bag.
- `twip_state_estimator/tools/replay_estimator.py <bag>` scores every variant offline on the
  same data. Use `--init ground-truth` to compare drift only.
- `twip_isaacsim_bridge/tools/closed_loop_eval.py` scores a live sim run: when the policy
  stopped, whether that was a false fall, and the tilt error.

### `twip_controller`

RL policy inference. It runs the trained policy on `/body_states`, `/joint_states` and
`/cmd_vel` and publishes wheel velocity commands on `/joint_commands`. Checkpoints go in
`policy/`. The `checkpoint` parameter is a file name in that directory (default
`best_agent.pt`). After adding a checkpoint, rebuild, or build with `--symlink-install`.

### `twip_isaacsim_bridge`

Isaac Sim as a drop-in replacement for the hardware. It spawns the robot from its own copy of
the USD (`assets/twip.usd`) in the warehouse environment and exchanges exactly the real robot's
topics. It runs no estimation or policy of its own; those are the regular ROS 2 nodes. The
package is standalone: it needs Isaac Sim + Isaac Lab (the `env_isaaclab` venv), not the
TWIP-RL repo.

- `src/launch_twip_isaacsim.py`: the Isaac Sim process. It free-runs physics at 60 Hz and
  applies the latest `/joint_commands` each step.
- `include/`: the bridges. These are OmniGraph `/clock` and `/joint_states`, the RTX lidar, an
  IMU that replicates Isaac Lab's IMU sensor, and a `/joint_commands` subscriber that zeroes the
  wheels after 0.5 s without commands.
- `config/twip.yaml`: environment, robot prim paths, lidar, IMU and topic settings. Pass another
  file with `bringup.launch.py sim_config:=...`. Setting `joint_state_bridge.publish_odom: true`
  adds simulator ground truth on `/ground_truth/odom` and `/ground_truth/tf`, for checking the
  state estimator.
- **Respawn after a fall** (`respawn:` in `config/twip.yaml`). When the robot really falls
  (ground-truth tilt above 40° for 1 s), the sim puts it back upright at its spawn pose. You
  can also trigger this any time with
  `ros2 service call /twip_sim/reset std_srvs/srv/Trigger`. The robot is held upright while
  the sim calls `/state_estimator/reset`, waits 0.2 s, then calls `/twip_policy/enable`. It is
  released once the policy is running again. There's no need to relaunch.
- Don't import `isaaclab.sim` or `isaaclab_tasks` in the bridge. Either one makes Isaac Sim's
  simulation time (`/clock`) advance twice per physics step. That makes every node on sim time
  run at double rate. `include/physx_properties.py` replaces the `isaaclab.sim` schema helpers.
- `launch/isaacsim.launch.py`: starts the process; `bringup.launch.py` includes it.

## Nodes

| Node name | Executable | Package | Subscribes | Publishes | Services |
|---|---|---|---|---|---|
| `tm151_node` | `tm151_node` | `twip_state_estimator` | (TM151 over serial, default `/dev/ttyACM0`) | `/imu` (`sensor_msgs/Imu`) | — |
| `state_estimator` | `state_estimator` | `twip_state_estimator` | `/imu`, `/joint_states` | `/body_states` (`twip_msgs/StateEstimate`), `/odom` (`nav_msgs/Odometry`), TF `odom → base_link` | — |
| `twip_policy` | `twip_policy` | `twip_controller` | `/body_states`, `/joint_states`, `/cmd_vel` | `/joint_commands` (`sensor_msgs/JointState`) | `~/enable` (`std_srvs/SetBool`) |

**`tm151_node`** reads raw gyro and accelerometer data from the TM151 and rotates it into the
sim body frame (X lateral, Y forward, Z up) using the `imu_to_body` parameter. It converts
acceleration from g to m/s², estimates and removes gyro bias over the first `gyro_calib_s`
seconds (so keep the robot still at startup), and publishes without orientation.

**`state_estimator`** has a `~/reset` service (`std_srvs/Trigger`). It re-initializes the tilt from the next IMU sample and resets `/odom` to the origin, for example after setting the real robot back down. It runs at 30 Hz, the rate the policy was trained at. Each tick it takes
the latest IMU sample and wheel speed, then publishes:

- `/body_states`: the policy's velocity estimate plus the gyro, acceleration and orientation
  from the same IMU sample, all under that sample's timestamp.
- `/odom` and TF: a full 6-DoF pose and twist from an extended body-velocity filter, used by
  navigation.

**`twip_policy`** runs one step per `/body_states` message. It builds the 17-dim observation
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
| `twist_mux` | `twist_mux` | `bringup`, `nav_bringup` | Combines teleop and nav commands into `/cmd_vel` |
| slam_toolbox (online async) | `slam_toolbox` | `nav2/nav_bringup.launch.py` | Mapping + `map → odom` |
| `controller_server`, `smoother_server`, `planner_server`, `behavior_server`, `bt_navigator`, `waypoint_follower`, `velocity_smoother`, `lifecycle_manager_navigation` | Nav2 | `nav2/navigation_launch.py` | Navigation stack |

## Sim or hardware

`ros2 launch twip bringup.launch.py use_sim_time:=<true|false>` swaps only the hardware. Every
node gets `use_sim_time`, so in sim the whole stack runs on Isaac Sim's `/clock`.

| Topic | `use_sim_time:=true` | `use_sim_time:=false` |
|---|---|---|
| `/clock` | Isaac Sim | — |
| `/imu` | Isaac Sim (60 Hz) | `tm151_node` |
| `/joint_states` | Isaac Sim (60 Hz) | `ROS2_CAN_Node` |
| `/point_cloud` | Isaac Sim RTX lidar | (no real lidar driver yet) |
| `/joint_commands` → | Isaac Sim wheel velocity targets | `ROS2_CAN_Node` |

`auto_start` defaults to `use_sim_time`. In Isaac Sim the policy balances from the first step.
On the real robot it waits for the enable service.

## Data flow

```
gamepad → joy_node → /joy → teleop_node → /cmd_vel_joy ─┐
                       navigation (/odom) → /cmd_vel_nav ─┴→ twist_mux → /cmd_vel ──────┐
TM151 → tm151_node → /imu ───────┐                                                       │
ROS2_CAN_Node → /joint_states ───────┴→ state_estimator → /odom (+TF) → navigation       │
          │                                         → /body_states ───────────────────────┤
          └→ /joint_states ──────────────────────────────────────────────────────────────┤
                                                                                          ▼
ROS2_CAN_Node ← /joint_commands ←──────────────────────────────────────────────── twip_policy
```

`ROS2_CAN_Node`, the CAN ↔ ROS bridge for the wheel motors, is a separate custom node that can be found at :
https://github.com/UnifiedRobotics/ROS2_CAN_Node.git

## Usage

```bash
# Build
cd ~/ros2_ws && colcon build --symlink-install --packages-select twip_msgs twip_state_estimator twip_controller \
  twip_isaacsim_bridge twip && source install/setup.bash

# View the model
ros2 launch twip rviz_sim.launch.py

# Real robot (activate the torch venv first; see config/real/twip_real.yaml)
source ~/twip_venv/bin/activate
ros2 launch twip bringup.launch.py port:=/dev/ttyACM0 gamepad:=ps4 checkpoint:=best_agent.pt

# Isaac Sim (the Isaac Lab venv has torch too)
source ~/IsaacLab/env_isaaclab/bin/activate
ros2 launch twip bringup.launch.py use_sim_time:=true gamepad:=ps4 rviz:=true   # headless:=true for no viewport

# Isaac Sim alone, smoke test (exits after 60 physics steps)
python install/twip_isaacsim_bridge/share/twip_isaacsim_bridge/src/launch_twip_isaacsim.py --test --headless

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
