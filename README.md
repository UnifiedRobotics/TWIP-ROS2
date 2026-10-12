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

## Latency and control rate

Policy inference (~35 µs) and an estimator tick (~120 µs) are negligible. Latency comes from
how the loop is wired, so it's kept short like this:
- `state_estimator` runs each control tick **inside the `/imu` callback**
  (`trigger: imu`): on the first sample at or after each 1/`control_rate` boundary, and
  publishes right away. `trigger: timer` is the old behavior.
- The high-rate topics (`/imu`, `/joint_states`, `/body_states`, `/joint_commands`) use
  depth 1 with best-effort subscriptions, so a stale queued sample is never processed.
- `twip_policy` runs torch on one thread and warns when a step uses more than 20% of the
  control period.
- In sim, physics runs every step but rendering (viewport, RTX lidar) runs only at `render_hz`.
  The OmniGraph `/clock` and `/joint_states` bridges then tick on physics steps, in on-demand
  graphs.

Measured in Isaac Sim on an i9-14900HX / RTX 4060 Laptop:

| | 60 Hz physics, 30 Hz control (`twip.yaml`) | 120 Hz physics, 60 Hz control (`twip_60hz.yaml`) |
|---|---|---|
| IMU → `/body_states` (median) | 0.7 ms (was ~6 ms) | 0.6 ms |
| `/body_states` → `/joint_commands` (median) | 0.7 ms | 0.6 ms |
| Sim real-time factor | 1.53× (render 30 Hz) | 1.28× (render 10 Hz), 0.89× at 30 Hz |

Measure your own setup, sim or real robot, with
`python3 twip_isaacsim_bridge/tools/measure_latency.py --seconds 20`.

**Running at 60 Hz control** needs a checkpoint trained at 60 Hz (see *Training
recommendations*):

```bash
ros2 launch twip bringup.launch.py use_sim_time:=true control_rate:=60 \
  sim_config:=$(ros2 pkg prefix twip_isaacsim_bridge)/share/twip_isaacsim_bridge/config/twip_60hz.yaml
```

On the real robot, pass `control_rate:=60`. The sensors also need to keep up:
- **TM151:** stream at ≥120 Hz. 120 Hz uses about half of the 115200-baud link, since a
  raw-sensor frame is 49 B. Prefer the device's own output stream (`poll_hz: 0`) over
  request polling.
- **Wheel feedback:** ≥60 Hz from the CAN node.
- If timing jitter shows up on the robot's computer, try `rmw_cyclonedds_cpp` or
  `rmw_zenoh_cpp`, CPU pinning, or a PREEMPT_RT kernel, before porting the nodes to C++.

**Sim vs. hardware delay.** The sim checks for a new command right before each physics step.
A command that arrives about 1 ms after the IMU sample therefore takes effect one physics
step later (8–17 ms). On hardware, the motor gets it about 1–2 ms after the IMU sample. The
sim is pessimistic by up to one step, which is another reason to train with randomized delay.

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

## Training recommendations (TWIP-RL)

These are changes to make in the TWIP-RL training setup so the policy holds up in this ROS 2
stack and on hardware. They come from testing the checkpoint
`2026-09-04_13-15-40_ppo_torch/best_agent.pt` in Isaac Sim through this stack.

### Must fix

1. **Train with latency.** This is the main cause of the jitter seen outside Isaac Lab.
   - Randomize an action delay per episode, 0–3 physics steps (0–50 ms): buffer actions and
     apply each one *k* steps late.
   - Also delay observations by 0–1 physics step.
   - Feed the last 2–3 actions into the observation instead of just one, so the policy can
     infer the delay.
   - *Evidence:* in a synchronous loop in the raw sim, 1 step (17 ms) of delay made the
     actions 15× jumpier. 2 steps reproduced this ROS stack's jitter exactly (action change
     per step 0.38 vs 0.016 with no delay). Real hardware (IMU, estimator tick, CAN) will have
     at least this much.
2. **Penalize jerky actions.**
   - Add an action-rate penalty (‖aₜ − aₜ₋₁‖²) and possibly a wheel-acceleration penalty.
   - *Evidence:* even in Isaac Lab, the actions change sign on 6% of steps, and with delay
     that rose to 35–66%. The sign flipping drives both the fragility and the gyro aliasing
     that made the tilt estimate drift.
3. **Use the deployed estimator in training.**
   - Port the `state_estimator` defaults to TWIP-RL's `ImuOrientationEstimator`: gyro
     integration every physics step (`gyro_integration: every_sample`), accelerometer tilt
     correction (`tilt_kp: 0.5`, `accel_gate: 2.0`).
   - Then update `verify_kf_parity.py` to match.
   - *Evidence:* the trained estimator drifted to 17° RMS tilt error and caused false falls.
     With these options it's 2.3°, but the policy has never seen those observations.
4. **Retrain on the current robot model.**
   - The checkpoint was trained on an older `twip.usd`: the IMU path was
     `Geometry/world/...`, now it's `Geometry/base_link/...`.
   - Train on the same USD as `twip_isaacsim_bridge/assets/`, and keep the two copies in sync.

### Should fix

5. **Make the IMU realistic.**
   - Training noise is ±0.001, far below a real TM151.
   - Add realistic gyro and accel noise, a per-episode gyro bias plus a slow random walk,
     small scale errors, and a ±1–2° mounting misalignment.
   - A trained-in bias also lets `bias_ki` be tuned.
6. **Randomize the estimator's starting point.**
   - The first accelerometer sample can include motion: one sim run started 7° off from
     1.2 m/s² of acceleration.
   - Start episodes with small initial tilts and velocities, and initialize the estimator
     from a noisy sample.
7. **Fix the wheel-position observation.** `joint_pos` is absolute and grows without bound
   while driving (2 m ≈ 40 rad), which is out of distribution after long drives. Drop it, use
   `sin`/`cos`, or reset it per episode the way `twip_policy` zeroes it at enable time.
8. **Handle `v_z`.** The vertical velocity is integrated open-loop and drifts: mean 0.64 m/s
   in Isaac Lab, 2.5–3.3 m/s in the ROS runs. Remove it from the observation, clamp it, or
   give it a ground-contact pseudo-measurement.
9. **Match command ranges and how commands change.**
   - This checkpoint trained on forward ±0.8 m/s and yaw ±2.0 rad/s, but PS4 turbo asks for
     1.0 m/s. Either widen training to ±1.0 or cap the teleop scale in
     `config/teleop/joystick_*.yaml`.
   - Joystick commands change continuously. Resample faster than every 10 s and add smooth
     ramps.
   - Keep a share of standing commands.
10. **Widen the domain randomization.**
    - Mass and center-of-mass offset, wheel radius (the estimator assumes 0.05 m), and floor
      friction (training uses 0.5; real floors vary).
    - The motor: damping, effort limit (6 N·m), and a first-order response lag.
11. **Train recovery, not just balance.**
    - Keep random pushes on throughout training (play removes them).
    - Start some episodes tilted or moving.
    - Terminate on *true* tilt of 40°, matching `twip_policy`'s runtime fall check.

### Nice to have

12. **Match sensor rates.** The sim IMU runs at 60 Hz and the TM151 at 100 Hz. A 1/120 s
    physics step would bring training closer to the hardware rate. The tilt correction
    already reduces sensitivity to the rate.
13. **Acceptance tests before deploying a new checkpoint.**
    - A synchronous in-process sim loop with 0, 1 and 2 physics steps of injected action
      delay should stay smooth at 2 steps.
    - `twip_isaacsim_bridge/tools/closed_loop_eval.py` against this stack: no false falls,
      low tilt error, and the robot follows driving commands.
    - `twip_state_estimator/tools/replay_estimator.py` on a bag from
      `record_ground_truth.sh`, to check estimator accuracy.
14. **Measure the real robot's delay** (IMU → estimator → policy → CAN → motor) and set the
    training delay range to cover it with margin.

### Control rate

15. **Train at the deployed control rate.**
    - For 60 Hz: sim dt 1/120, decimation 2, estimator dt 1/60.
    - Rescale PPO so horizons stay the same in seconds: `discount_factor` 0.99 → ~0.995,
      `gae_lambda` 0.95 → ~0.975, `rollouts` 32 → ~64. Keep episode, command and push
      timings in seconds.
    - Isaac Lab ran at the same ~305k env-steps/s at 30 and 100 Hz control here, so a 60 Hz
      run costs about 2× the steps of a 30 Hz one (the last 23-min run → ~45 min).
