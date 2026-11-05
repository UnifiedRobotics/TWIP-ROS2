"""Numpy, single-robot state estimators for the Twip real robot.

`WheelImuVelocityKalmanFilter` is a line-for-line port of the Kalman filter in the training repo's
`WheelImuVelocityKalmanFilter` (Twip/tasks/manager_based/twip/mdp/observations.py). The policy
was trained against exactly that filter's output, so it must not be "improved" here:
test/verify_kf_parity.py checks this port against the original.

`BodyVelocityKalmanFilter` is new: a 6-state body-velocity filter used for /odom only, so the
odometry can track all six axes without changing what the policy sees.

Orientation is not estimated here: both filters take the IMU's own orientation (/imu, from the
TM151's on-board fusion or the simulator) for gravity compensation.

Conventions (same as the sim):
  * Body frame = base_link (ROS REP 103): X forward, Y left (wheel axle), Z up.
  * Quaternions are XYZW (Isaac Lab 3.x); q_wb rotates body-frame vectors into the world.
  * Accelerometer input is *proper* acceleration (reads +g on Z at rest).
"""

from __future__ import annotations

import numpy as np

GRAVITY_W = np.array([0.0, 0.0, -9.81])
GRAVITY_DIR_W = np.array([0.0, 0.0, -1.0])


# --------------------------------------------------------------------------- quaternion math


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product a * b, XYZW."""
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ]
    )


def quat_to_matrix(q: np.ndarray) -> np.ndarray:
    """Rotation matrix R (body -> world) of a unit XYZW quaternion."""
    x, y, z, w = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def quat_from_matrix(R: np.ndarray) -> np.ndarray:
    """Unit XYZW quaternion of a rotation matrix (Shepperd's method), w >= 0."""
    t = np.trace(R)
    if t > 0.0:
        s = 2.0 * np.sqrt(1.0 + t)
        q = [(R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, 0.25 * s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        q = [0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s, (R[2, 1] - R[1, 2]) / s]
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        q = [(R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s, (R[0, 2] - R[2, 0]) / s]
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        q = [(R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s, (R[1, 0] - R[0, 1]) / s]
    q = np.array(q)
    q = q / np.linalg.norm(q)
    return q if q[3] >= 0.0 else -q


def quat_apply_inverse(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """R(q)^T v: express a world-frame vector in the body frame."""
    return quat_to_matrix(q).T @ v


def quat_from_z_angle(angle: float) -> np.ndarray:
    return np.array([0.0, 0.0, np.sin(0.5 * angle), np.cos(0.5 * angle)])


def rot_z(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def skew(w: np.ndarray) -> np.ndarray:
    return np.array([[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]])


# --------------------------------------------------------------------------- orientation helpers


def compensate_gravity(q_wb: np.ndarray, accel_b: np.ndarray) -> np.ndarray:
    """Proper acceleration f = a - g  ->  kinematic acceleration a = f + g_b, for body
    orientation q_wb."""
    return accel_b + quat_apply_inverse(q_wb, GRAVITY_W)


def tilt_angle(q_wb: np.ndarray) -> float:
    """Angle (rad) between body "up" and world-up; matches the sim's `bad_orientation` formula."""
    projected_gravity_b = quat_apply_inverse(q_wb, GRAVITY_DIR_W)
    return float(abs(np.arccos(np.clip(-projected_gravity_b[2], -1.0, 1.0))))


def yaw_angle(q_wb: np.ndarray) -> float:
    """Heading (rad) of the body's forward (+X) axis about world Z, measured from world +X."""
    forward_w = quat_to_matrix(q_wb)[:, 0]
    return float(np.arctan2(forward_w[1], forward_w[0]))


# --------------------------------------------------------------------------- policy filter


class WheelImuVelocityKalmanFilter:
    """Wheel + IMU body-frame velocity filter, identical to the one the policy was trained on.

    State x = [v_fwd, v_z, b_fwd, b_z]: forward velocity (corrected by the wheel measurement),
    vertical velocity (open-loop, IMU only), and per-axis accelerometer biases. The wheel
    measures only v_fwd, i.e. H = [1, 0, 0, 0]. Axis-agnostic: feed it the [forward, up]
    acceleration components (body X and Z here; the training repo's original used Y-forward).
    """

    NUM_STATES = 4

    def __init__(
        self,
        process_noise_velocity: float = 0.05,
        process_noise_bias: float = 0.001,
        measurement_noise: float = 0.05,
    ):
        self.measurement_noise = measurement_noise
        self.x = np.zeros(self.NUM_STATES)
        self._P_init = np.eye(self.NUM_STATES)
        self.P = self._P_init.copy()
        self._I = np.eye(self.NUM_STATES)
        self.Q = np.diag([process_noise_velocity, process_noise_velocity, process_noise_bias, process_noise_bias])

    def reset(self) -> None:
        self.x[:] = 0.0
        self.P = self._P_init.copy()

    def kalman_update(self, acceleration_yz: np.ndarray, wheel_velocity: float, dt: float) -> np.ndarray:
        """One predict + correct step given gravity-compensated body-frame [a_fwd, a_z]."""
        # Predict: propagate velocity via bias-corrected acceleration.
        self.x[0:2] = self.x[0:2] + (acceleration_yz - self.x[2:4]) * dt

        F = self._I.copy()
        F[0, 2] = -dt
        F[1, 3] = -dt
        self.P = F @ self.P @ F.T + self.Q

        # Correct: H = [1, 0, 0, 0].
        S = self.P[0, 0] + self.measurement_noise
        K = self.P[:, 0] / S
        innovation = wheel_velocity - self.x[0]
        self.x = self.x + K * innovation

        # Joseph-form covariance update specialised to H = [1, 0, 0, 0].
        KH = np.zeros_like(self.P)
        KH[:, 0] = K
        IKH = self._I - KH
        self.P = IKH @ self.P @ IKH.T + self.measurement_noise * np.outer(K, K)

        return self.x[0:2].copy()


# --------------------------------------------------------------------------- odometry filter


class BodyVelocityKalmanFilter:
    """Full body-frame velocity filter for /odom (6 axes: x/y/z position + orientation).

    State x = [v_x, v_y, v_z, b_ax, b_ay, b_az] in the body frame (forward, left, up).

    Predict: v += (a_lin_b - b - w x v) dt. The `w x v` term (body-frame Coriolis) is what
    the policy's filter omits; it matters once yaw rate and speed are both non-zero.

    Three scalar corrections:
      1. wheel speed -> v_x                       (same measurement as the policy's filter)
      2. no lateral slip -> v_y = 0               (differential drive)
      3. ground contact -> world-vertical velocity = 0, i.e. (R_wb v_b)_z = 0. Bounds z,
         which the policy's filter leaves as open-loop (drifting) integration.

    Position is dead-reckoned with the *full* 3D rotation, not a yaw-only projection.
    """

    NUM_STATES = 6

    def __init__(
        self,
        process_noise_velocity: float = 0.05,
        process_noise_bias: float = 0.001,
        wheel_noise: float = 0.05,
        lateral_noise: float = 0.1,
        vertical_noise: float = 0.05,
    ):
        self.wheel_noise = wheel_noise
        self.lateral_noise = lateral_noise
        self.vertical_noise = vertical_noise
        self.Q = np.diag([process_noise_velocity] * 3 + [process_noise_bias] * 3)
        self._I = np.eye(self.NUM_STATES)
        self.x = np.zeros(self.NUM_STATES)
        self.P = np.eye(self.NUM_STATES)
        self.position = np.zeros(3)  # world frame

    def reset_velocity(self) -> None:
        """Reset velocity/bias estimate and covariance; dead-reckoned position is kept."""
        self.x[:] = 0.0
        self.P = np.eye(self.NUM_STATES)

    def reset(self) -> None:
        """Full reset, including the dead-reckoned position (odom back to the origin)."""
        self.reset_velocity()
        self.position = np.zeros(3)

    @property
    def velocity_b(self) -> np.ndarray:
        return self.x[0:3]

    def _scalar_update(self, H: np.ndarray, z: float, r: float) -> None:
        S = H @ self.P @ H + r
        K = self.P @ H / S
        self.x = self.x + K * (z - H @ self.x)
        IKH = self._I - np.outer(K, H)
        self.P = IKH @ self.P @ IKH.T + r * np.outer(K, K)  # Joseph form

    def update(
        self,
        linear_acc_b: np.ndarray,
        gyro_b: np.ndarray,
        wheel_velocity: float,
        q_wb: np.ndarray,
        dt: float,
    ) -> None:
        """linear_acc_b: gravity-compensated body-frame acceleration (`compensate_gravity` with
        q_wb). q_wb: the body orientation, yaw relative to the odometry frame."""
        v = self.x[0:3]
        bias = self.x[3:6]
        self.x[0:3] = v + (linear_acc_b - bias - np.cross(gyro_b, v)) * dt

        F = self._I.copy()
        F[0:3, 0:3] = np.eye(3) - dt * skew(gyro_b)
        F[0:3, 3:6] = -dt * np.eye(3)
        self.P = F @ self.P @ F.T + self.Q

        H_wheel = np.zeros(self.NUM_STATES)
        H_wheel[0] = 1.0
        self._scalar_update(H_wheel, wheel_velocity, self.wheel_noise)

        H_lat = np.zeros(self.NUM_STATES)
        H_lat[1] = 1.0
        self._scalar_update(H_lat, 0.0, self.lateral_noise)

        R = quat_to_matrix(q_wb)
        H_vert = np.zeros(self.NUM_STATES)
        H_vert[0:3] = R[2, :]
        self._scalar_update(H_vert, 0.0, self.vertical_noise)

        self.position = self.position + R @ self.x[0:3] * dt
