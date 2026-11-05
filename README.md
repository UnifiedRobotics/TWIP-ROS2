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

- **Robot description.** `urdf/v2`: links `base_link → body_link`, continuous joints
  `left_wheel_joint` (+Y side) and `right_wheel_joint` (−Y side), both turning about +Y so a
  positive velocity rolls forward, and fixed `imu_link` (same axes as `base_link`), `realsense_link`
  and `zed2_link`. `robot_state_publisher` publishes it. The whole stack uses `base_link`'s axes as
  the body frame (ROS REP 103): X forward, Y left, Z up.
- **Bringup.** `bringup.launch.py` starts the whole stack. `use_sim_time:=false` starts the
  real sensor drivers (`launch/real/hardware.launch.py`). `use_sim_time:=true` starts Isaac Sim
  instead. Both modes start the same state estimator, policy, teleop and `twist_mux`.
- **Teleop.** Gamepad (PS4 or Xbox) or keyboard teleop. In the real-robot launch it publishes
  to `/cmd_vel_joy`, and `twist_m
Bringup for the robot. It has no nodes of its own.

- **Robot description.** `urdf/v2`: links `base_link → body_link`, continuous joints
  `left_wheel_joint` (+Y side) and `right_wheel_joint` (−Y side), both turning about +Y so a
  positive velocity rolls forward, and fixed `imu_link` (same axes as `base_link`), `realsense_link`
  and `zed2_link`. `robot_state_publisher` publishes it. The whole stack uses `base_link`'s axes as
  the body frame (ROS REP 103): X forward, Y left, Z up.
- **Bringup.** `bringup.launch.pux` combines that with `/cmd_vel_nav` into `/cmd_vel`.
- **Navigation.** slam_toolbox in continuous online-async mapping mode, plus Nav2, set up for
  the Isaac Sim lidar with `use_sim_time:=true`.

### `twip_msgs`

Holds `StateEstimate`, the body velocity estimate given to the policy. Gyro, acceleration and
orientation aren't repeated in it: the policy takes them from the `/imu` sample whose stamp it
carries.

```
std_msgs/Header header                      # stamp = source /imu sample, frame_id = base_link
geometry_msgs/Vector3 linear_velocity       # (v_x, 0, v_z) in base_link, Kalman-filtered [m/s]
```

### `twip_state_estimator`

Sensor integration. It holds the TM151 IMU driver and the state estimator, which fuses `/imu`
and `/joint_states` into `/body_states` and `/odom`. Orientation isn't estimated here: it comes
from `/imu` (the TM151's on-board fusion, or the simulator's exact orientation in sim) and is
used to remove gravity from the accelerometer. The policy's velocity filter is deliberately an
exact port of the training repo's, because the policy was trained on its output.
`test/verify_kf_parity.py` checks that it still matches.

`twip_isaacsim_bridge/tools/closed_loop_eval.py` scores a live sim run: when the policy stopped,
and whether that was a false fall. `twip_isaacsim_bridge/tools/record_ground_truth.sh` records a
bag with simulator ground truth for offline checks.

### `twip_controller`

RL policy inference. It runs the trained policy on `/imu`, `/body_states`, `/joint_states` and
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
  IMU that replicates Isaac Lab's IMU sensor (plus the exact orientation on `/imu`, published in
  `imu_link`'s axes = `base_link`'s; the rotation from the root link is read from the USD at
  startup, so any root link works), and a `/joint_commands` subscriber that zeroes the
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
| `state_estimator` | `state_estimator` | `twip_state_estimator` | `/imu`, `/joint_states` | `/body_states` (`twip_msgs/StateEstimate`), `/odom` (`nav_msgs/Odometry`), TF `odom → base_link` | `~/reset` (`std_srvs/Trigger`) |
| `twip_policy` | `twip_policy` | `twip_controller` | `/imu`, `/body_states`, `/joint_states`, `/cmd_vel` | `/joint_commands` (`sensor_msgs/JointState`) | `~/enable` (`std_srvs/SetBool`) |

**`tm151_node`** polls the TM151 for raw gyro/accelerometer data and its on-board orientation
(Quaternion object), and rotates both into the body frame (`base_link`: X forward, Y left, Z up)
using `imu_to_body`: identity with the TM151 housing up and its front face forward, as `imu_link`
in `urdf/v2`. The TM151's accelerometer reports the gravity vector (−1 g on the axis pointing
up, i.e. minus the specific force), so the node converts it with `accel_scale: -9.8158` into
specific force in m/s², which is what the sim's IMU reports (+9.8 on Z upright). It estimates and removes gyro bias
over the first `gyro_calib_s` seconds (so keep the robot still at startup), and on the first
sample checks that the orientation and the accelerometer agree on "up".

**`state_estimator`** runs at 30 Hz, the rate the policy was trained at. Each tick it takes the
latest IMU sample (orientation included) and wheel speed, then publishes:

- `/body_states`: the policy's body-frame velocity estimate, under that IMU sample's timestamp.
- `/odom` and TF: a full 6-DoF pose and twist from an extended body-velocity filter, used by
  navigation. The IMU's heading is zeroed at startup, so odometry starts at yaw 0.

Its `~/reset` service (`std_srvs/Trigger`) resets the velocity filters and returns `/odom` to the
origin, for example after setting the real robot back down.

**`twip_policy`** runs one step per `/body_states` message. Every sensor term comes from one
instant: `/imu` with the same stamp, and the `/joint_states` sample stamped nearest it. It builds
the observation the checkpoint's `params/env.yaml` describes. Terms are matched by the training
function's name (`obs_layout.py` has the exact formulas TWIP-RL must use):

| Term | `env.yaml` func | From |
|---|---|---|
| gyro | `synced_imu_ang_vel` | `/imu` |
| acceleration, proper / gravity-compensated | `synced_imu_lin_acc` / `synced_imu_lin_acc_comp` | `/imu`, compensated with its orientation: f + 9.81·g_b |
| projected gravity | `synced_projected_gravity` | `/imu` orientation: R(q)ᵀ(0, 0, −1) |
| orientation | `synced_imu_quat` | `/imu`, XYZW, w ≥ 0 |
| heading error | `heading_error` | sin/cos of wrap(target heading − heading) |
| forward velocity | `synced_lin_vel_x` | `/body_states` (`linear_velocity.x`) |
| wheel velocities | `synced_joint_vel` | `/joint_states` |
| command | `generated_commands` | `/cmd_vel` (yaw rate from heading hold if enabled) |
| previous actions | `last_action` | the policy's own outputs |

Checkpoints trained before the switch to `base_link` (Y-forward body frame, old wheel naming: their
`left_wheel_joint` was the robot's right wheel, positive = backward) are recognised by their
`synced_lin_vel_y` / `kalman_body_lin_vel` term. `twip_policy` adapts them: IMU terms are rotated into
their frame, and wheel observations and commands are swapped and negated.

The TM151 has no gravity-compensated acceleration output. Its Gravity object is the projected
gravity of its own quaternion, so compensating with the quaternion of the same sample gives the
same numbers on one timestamp.

**Heading hold** (`heading_hold: true`, needs a checkpoint trained with Isaac Lab's
`heading_command=True` and the same stiffness and yaw-rate range). The joystick/nav yaw rate moves
a target heading, and the policy is commanded clip(`heading_stiffness` × heading error,
±`heading_max_rate`), so yaw-rate errors no longer add up to heading drift. Only heading changes
matter: `heading_source: imu` uses the TM151's fused yaw, `gyro` integrates the gyro instead (use
it if the motors disturb the magnetometer). The target resets to the current heading on enable,
and the error is clamped to `heading_max_error` (anti-windup).

It then publishes a `JointState` with wheel velocities of `action × action_scale` rad/s. Position and
effort are left empty. For safety, it publishes zeros until you enable it:

```bash
ros2 service call /twip_policy/enable std_srvs/srv/SetBool "{data: true}"
```

You can also launch it with `auto_start:=true`. The node disables itself if the robot tilts
past `fall_limit_deg` (from the `/imu` orientation) or if `/joint_states` or `/imu` goes stale.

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

**Sensor and control rates.** Two launch arguments set them for the whole stack. They must
match the checkpoint's training: `sim.dt` = 1/`sensor_rate` and `decimation` =
`sensor_rate`/`control_rate`. `twip_policy` warns when either is off.

| Argument | Default | Sets |
|---|---|---|
| `sensor_rate` | 100 Hz | TM151 `rate` (robot), physics step = `/imu` and `/joint_states` rate (Isaac Sim), the estimator's expected rate |
| `control_rate` | 50 Hz | estimator tick = `/body_states` = policy step. Must divide `sensor_rate` |

```bash
ros2 launch twip bringup.launch.py use_sim_time:=true sensor_rate:=100 control_rate:=50
# older checkpoints: 60 Hz sim / 30 Hz control (2026-09-04), 120 / 60 Hz (twip_60hz.yaml)
ros2 launch twip bringup.launch.py use_sim_time:=true sensor_rate:=60 control_rate:=30 checkpoint:=...
```

On the real robot:
- **TM151:** its output rate (50, 100, 200 or 400 Hz) is a setting stored on the device. Set it,
  and an output profile containing Raw Sensor Data and Quaternion, with SYD's configuration
  tool. Polling can't go faster: a request only re-sends the latest sample. `tm151_node`'s `rate`
  must equal the device setting, and it warns when the measured stream differs. Out of the box
  the device streams at 50 Hz.
- **Wheel feedback:** the CAN node must publish `/joint_states` at ≥ `sensor_rate`, stamped. The
  estimator and policy use the sample stamped nearest each `/imu` sample (within
  `max_stamp_skew`, default 1.5 sensor periods). An unstamped driver needs
  `sync_joint_states: false`.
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
TM151 → tm151_node → /imu ───────┬─────────────────────────────────────────────────────┤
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
     that rose to 35–66%. The sign flipping drives the fragility.
3. **Train on the deployed orientation.**
   - The deployed stack takes orientation from the IMU (TM151 fusion on the robot, exact in the
     bridge's sim) instead of TWIP-RL's `ImuOrientationEstimator`. Current checkpoints saw that
     estimator's output in `synced_projected_gravity`; retrain with the sim orientation plus a
     TM151-like error model (see 5) for the gravity observation and for gravity compensation in
     the velocity filter.
4. **Retrain on the current robot model.**
   - The checkpoint was trained on an older `twip.usd`: the IMU path was
     `Geometry/world/...`, now it's `Geometry/base_link/...`.
   - Train on the same USD as `twip_isaacsim_bridge/assets/`, and keep the two copies in sync.

### Should fix

5. **Make the IMU realistic.**
   - Training noise is ±0.001, far below a real TM151.
   - Add realistic gyro and accel noise, a per-episode gyro bias plus a slow random walk,
     small scale errors, and a ±1–2° mounting misalignment.
   - Add orientation error matching the TM151's fusion (a degree or two of tilt error, worse
     under acceleration).
6. **Randomize the starting point.** Start episodes with small initial tilts and velocities.
7. **Fix the wheel-position observation.** `joint_pos` is absolute and grows without bound
   while driving (2 m ≈ 40 rad), which is out of distribution after long drives. Drop it, use
   `sin`/`cos`, or reset it per episode the way `twip_policy` zeroes it at enable time.
8. **Handle `v_z`.** The vertical velocity is integrated open-loop and drifts: mean 0.64 m/s
   in Isaac Lab, 2.5–3.3 m/s in the ROS runs. Remove it from the observation, clamp it, or
   give it a ground-contact pseudo-measurement.
9. **Match how commands change.**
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
    physics step would bring training closer to the hardware rate.
13. **Acceptance tests before deploying a new checkpoint.**
    - A synchronous in-process sim loop with 0, 1 and 2 physics steps of injected action
      delay should stay smooth at 2 steps.
    - `twip_isaacsim_bridge/tools/closed_loop_eval.py` against this stack: no false falls,
      and the robot follows driving commands.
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
