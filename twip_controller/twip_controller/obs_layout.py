"""The policy's observation layout, read from the training run's params/env.yaml.

Isaac Lab saves the full env config next to every run (`<run>/params/env.yaml`, beside
`<run>/checkpoints/*.pt`). Its `observations.policy` section lists the observation terms in
order, with the function each one calls and its history length; this module maps those onto
what the robot provides, so `twip_policy` builds exactly the observation the checkpoint was
trained on, whatever terms it uses, without a per-checkpoint code change.

Supported term functions (by name, from TWIP-RL's mdp and isaaclab.envs.mdp):

    imu_ang_vel, synced_imu_ang_vel            gyro                       (3)
    imu_lin_acc, synced_imu_lin_acc            proper acceleration        (3)
    synced_imu_lin_acc_comp                    gravity-compensated accel  (3)
    synced_lin_vel_x                           [v_fwd]                    (1)
    kalman_body_lin_vel  (legacy, Y-forward)   [v_fwd, v_z]               (2)
    synced_lin_vel_y     (legacy, Y-forward)   [v_fwd]                    (1)
    synced_projected_gravity                   gravity direction, body    (3)
    synced_imu_quat                            orientation, XYZW, w >= 0  (4)
    heading_error                              [sin, cos] of heading err  (2)
    generated_commands                         [0, v_x cmd, yaw-rate cmd] (3)
    joint_pos                                  wheel positions            (2)
    joint_vel, synced_joint_vel                wheel velocities           (2)
    last_action                                past actions, oldest first (action_dim * history)

These are matched by function name, so renaming one of those functions in TWIP-RL needs the
new name added here. Every IMU term comes from one /imu sample (body frame = base_link, ROS REP
103: X forward, Y left, Z up; q = body -> world, XYZW), so TWIP-RL must compute them the same way:

    projected gravity   g_b = R(q)^T (0, 0, -1)                    (0, 0, -1) upright
    compensated accel   a_b = f_b + 9.81 * g_b                     f_b = proper acceleration
    heading error       e = wrap(psi_target - psi), psi = heading of body +X about world Z

Body frame of a checkpoint (`ObsLayout.y_forward`): checkpoints trained before the switch to
base_link used X lateral (right), Y forward, Z up. A layout using a legacy velocity term
(`synced_lin_vel_y`, `kalman_body_lin_vel`) is taken to be one of those. Their robot model also named
the wheels the other way round (its left_wheel_joint was on the robot's right) with a positive joint
velocity rolling backward. twip_policy adapts both: body-frame IMU terms are rotated into that frame
(`to_y_forward`), and wheel values swapped and negated both ways (`legacy_wheels`).

`sensor_dt` is the training physics step (`sim.dt`): the rate the IMU and joint states were
sampled at.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field

import yaml

# term function name -> (source kind, size); last_action's size is action_dim * history.
_SOURCES = {
    "imu_ang_vel": ("gyro", 3),
    "synced_imu_ang_vel": ("gyro", 3),
    "imu_lin_acc": ("accel", 3),
    "synced_imu_lin_acc": ("accel", 3),
    "synced_imu_lin_acc_comp": ("accel_comp", 3),
    "synced_imu_quat": ("quat", 4),
    "heading_error": ("heading_error", 2),
    "synced_lin_vel_x": ("vel_fwd", 1),
    "kalman_body_lin_vel": ("vel_fwd_z", 2),
    "synced_lin_vel_y": ("vel_fwd", 1),
    "synced_projected_gravity": ("gravity", 3),
    "generated_commands": ("command", 3),
    "joint_pos": ("joint_pos", 2),
    "joint_vel": ("joint_vel", 2),
    "synced_joint_vel": ("joint_vel", 2),
    "last_action": ("actions", None),
}

# Velocity terms only checkpoints trained in the legacy Y-forward body frame use.
_Y_FORWARD_FUNCS = {"synced_lin_vel_y", "kalman_body_lin_vel"}

# Group/term keys of an Isaac Lab ObservationGroupCfg that are settings, not terms.
_GROUP_SETTINGS = {
    "concatenate_terms", "concatenate_dim", "enable_corruption", "history_length", "flatten_history_dim",
}


@dataclass
class Term:
    name: str
    kind: str
    size: int
    history: int = 1


@dataclass
class ObsLayout:
    terms: list[Term] = field(default_factory=list)
    action_scale: float | None = None
    control_dt: float | None = None
    sensor_dt: float | None = None
    y_forward: bool = False
    source: str = ""

    @property
    def obs_dim(self) -> int:
        return sum(t.size for t in self.terms)

    @property
    def action_history(self) -> int:
        return max((t.history for t in self.terms if t.kind == "actions"), default=1)

    def describe(self) -> str:
        parts = [f"{t.name}({t.size})" for t in self.terms]
        return f"{self.obs_dim} values: " + " ".join(parts)


class _EnvYamlLoader(yaml.SafeLoader):
    """SafeLoader plus the two python tags Isaac Lab's env.yaml dumps contain."""


_EnvYamlLoader.add_constructor("tag:yaml.org,2002:python/tuple", lambda loader, node: loader.construct_sequence(node))
_EnvYamlLoader.add_multi_constructor("tag:yaml.org,2002:python/object/apply:", lambda loader, suffix, node: None)


def find_env_yaml(checkpoint: str) -> str | None:
    """`<run>/params/env.yaml` for a checkpoint at `<run>/checkpoints/<name>.pt` (or `<run>/<name>.pt`)."""
    ckpt_dir = os.path.dirname(os.path.abspath(checkpoint))
    for run_dir in (os.path.dirname(ckpt_dir), ckpt_dir):
        path = os.path.join(run_dir, "params", "env.yaml")
        if os.path.isfile(path):
            return path
    return None


def load_layout(env_yaml: str, action_dim: int) -> ObsLayout:
    with open(env_yaml) as f:
        cfg = yaml.load(f, Loader=_EnvYamlLoader)
    group = cfg["observations"]["policy"]
    if group.get("history_length"):
        raise ValueError(f"{env_yaml}: observation-group history is not supported")
    layout = ObsLayout(source=env_yaml)
    for name, term in group.items():
        if name in _GROUP_SETTINGS or not isinstance(term, dict) or "func" not in term:
            continue
        func = str(term["func"]).rsplit(":", 1)[-1]
        if func not in _SOURCES:
            raise ValueError(f"{env_yaml}: observation term '{name}' uses {term['func']}, which twip_policy can't build")
        for key in ("scale", "clip", "modifiers"):
            if term.get(key) is not None:
                raise ValueError(f"{env_yaml}: observation term '{name}' has {key}={term[key]!r}, not supported")
        kind, size = _SOURCES[func]
        history = int(term.get("history_length") or 0)
        if kind == "actions":
            history = max(history, 1)
            size = action_dim * history
        elif history > 0:
            raise ValueError(f"{env_yaml}: history on observation term '{name}' is not supported")
        layout.terms.append(Term(name, kind, size, max(history, 1)))
        if func in _Y_FORWARD_FUNCS:
            layout.y_forward = True

    actions = cfg.get("actions", {}).get("joint_velocity", {})
    if isinstance(actions.get("scale"), (int, float)):
        layout.action_scale = float(actions["scale"])
    sim_dt, decimation = cfg.get("sim", {}).get("dt"), cfg.get("decimation")
    if sim_dt:
        layout.sensor_dt = float(sim_dt)
    if sim_dt and decimation:
        layout.control_dt = float(sim_dt) * int(decimation)
    return layout


def legacy_layout(action_dim: int) -> ObsLayout:
    """The 2026-09-04 checkpoints' 17-value layout, for a checkpoint shipped without its env.yaml."""
    return ObsLayout(
        terms=[
            Term("imu_angular_velocity", "gyro", 3),
            Term("imu_linear_acceleration", "accel", 3),
            Term("lin_vel", "vel_fwd_z", 2),
            Term("velocity_commands", "command", 3),
            Term("joint_pos", "joint_pos", 2),
            Term("joint_vel", "joint_vel", 2),
            Term("actions", "actions", action_dim),
        ],
        action_scale=30.0,
        control_dt=1.0 / 30.0,
        sensor_dt=1.0 / 60.0,
        y_forward=True,
        source="built-in legacy layout",
    )


def projected_gravity(x: float, y: float, z: float, w: float) -> list[float]:
    """Gravity direction in the body frame for an XYZW body->world quaternion: R^T (0, 0, -1),
    i.e. minus the third row of R. Matches TWIP-RL's ImuOrientationEstimator.projected_gravity."""
    return [-2.0 * (x * z - y * w), -2.0 * (y * z + x * w), -(1.0 - 2.0 * (x * x + y * y))]


GRAVITY = 9.81


def compensated_acceleration(accel, x: float, y: float, z: float, w: float) -> list[float]:
    """Proper acceleration minus gravity (kinematic acceleration), body frame: f + 9.81 * g_b."""
    g_b = projected_gravity(x, y, z, w)
    return [a + GRAVITY * g for a, g in zip(accel, g_b)]


def heading(x: float, y: float, z: float, w: float) -> float:
    """Heading [rad] of body +X (forward) about world Z, measured from world +X."""
    fwd_x, fwd_y = 1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + z * w)
    return math.atan2(fwd_y, fwd_x)


# Legacy body frame (X right, Y forward, Z up) in base_link terms: legacy X = -base Y, legacy Y =
# base X. The rotation taking base_link axes to legacy axes is Rz(-90 deg).
_SQRT_HALF = math.sqrt(0.5)


def legacy_wheels(v):
    """[left, right] wheel values between urdf/v2 and the legacy model (its left joint was the
    physical right wheel, positive = backward): swap and negate. Its own inverse."""
    return [-v[1], -v[0]]


def to_y_forward(v) -> list[float]:
    """A base_link-frame vector expressed in the legacy Y-forward body frame."""
    return [-v[1], v[0], v[2]]


def quat_to_y_forward(x: float, y: float, z: float, w: float) -> list[float]:
    """q_wb (base_link body) -> q_wb' (legacy Y-forward body) = q_wb * Rz(-90 deg), XYZW."""
    bx, by, bz, bw = 0.0, 0.0, -_SQRT_HALF, _SQRT_HALF
    return [
        w * bx + x * bw + y * bz - z * by,
        w * by - x * bz + y * bw + z * bx,
        w * bz + x * by - y * bx + z * bw,
        w * bw - x * bx - y * by - z * bz,
    ]


def wrap_angle(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))
