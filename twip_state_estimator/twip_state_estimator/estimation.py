"""Numpy, single-robot state estimators for the Twip real robot.

`OrientationEstimator` and `WheelImuVelocityKalmanFilter` are line-for-line ports of
`ImuOrientationEstimator` / `WheelImuVelocityKalmanFilter` in the training repo
(Twip/tasks/manager_based/twip/mdp/observations.py). The policy was trained against exactly
that filter's output, so they must not be "improved" here: test/verify_kf_parity.py checks
this port against the original.

`BodyVelocityKalmanFilter` is new: a 6-state body-velocity filter used for /odom only, so the
odometry can track all six axes without changing what the policy sees.

Conventions (same as the sim):
  * Body frame: X lateral (wheel axle), Y forward, Z up.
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


# --------------------------------------------------------------------------- motion compensation


def wheel_forward_speed(wheel_joint_vel_mean: float, gyro_x: float, wheel_radius: float) -> float:
    """Axle (chassis origin) forward speed from the wheels, including the body's pitch rate.

    The wheel joint velocity is relative to the chassis, so the wheels' rolling rate is
    ``joint_vel + omega_x`` (both about the +X axle); a positive rolling rate moves the axle
    backward. Port of the training repo's `wheel_forward_speed`.
    """
    return -(wheel_joint_vel_mean + gyro_x) * wheel_radius


def imu_motion_acceleration(
    q_wb: np.ndarray,
    gyro_b: np.ndarray,
    gyro_dot_b: np.ndarray,
    v_fwd: float,
    v_fwd_dot: float,
    imu_offset_b: np.ndarray,
    forward: bool = True,
    turn: bool = True,
    lever_arm: bool = True,
) -> np.ndarray:
    """Kinematic (non-gravity) acceleration at the IMU predicted from wheel odometry + gyro, body
    frame. Port of the training repo's `imu_motion_acceleration` (see there for the derivation):
    forward = v_fwd_dot along the heading, turn = centripetal v_fwd * yaw_rate, lever_arm =
    gyro_dot x r + gyro x (gyro x r) for the IMU at `imu_offset_b` from the axle."""
    acc_b = np.zeros(3)
    if forward or turn:
        R = quat_to_matrix(q_wb)
        h_w = R @ np.array([0.0, 1.0, 0.0])
        h_w[2] = 0.0
        h_w = h_w / max(np.linalg.norm(h_w), 1e-6)
        acc_w = np.zeros(3)
        if forward:
            acc_w = acc_w + v_fwd_dot * h_w
        if turn:
            yaw_rate = (R @ gyro_b)[2]
            acc_w = acc_w + v_fwd * yaw_rate * np.array([-h_w[1], h_w[0], 0.0])
        acc_b = acc_b + R.T @ acc_w
    if lever_arm:
        r = np.asarray(imu_offset_b, dtype=float)
        acc_b = acc_b + np.cross(gyro_dot_b, r) + np.cross(gyro_b, np.cross(gyro_b, r))
    return acc_b


# --------------------------------------------------------------------------- orientation


class OrientationEstimator:
    """On-line tilt estimator: initialised from the accelerometer at reset (robot assumed
    briefly stationary), then propagated by integrating the gyroscope. Yaw is unobservable
    from gravity and is whatever the gyro integration accumulates from zero.

    Optional accelerometer tilt correction (Mahony complementary filter). The class defaults keep
    it off, so the estimator stays identical to the one the policy was trained on (what
    verify_kf_parity.py checks); state_estimator_node enables it by default. Each step the gyro rate is
    nudged by ``tilt_kp * e`` with e = up_measured x up_estimated (both body-frame unit vectors,
    up_measured = normalised proper acceleration), which pulls the estimated "up" toward the
    accelerometer's with time constant ~1 / tilt_kp seconds. ``bias_ki`` additionally learns a
    constant gyro bias from the same error. Steps whose accelerometer magnitude is more than
    ``accel_gate`` m/s^2 away from g (accel dominated by motion, not gravity) skip the correction.

    ``motion_acc`` (see `imu_motion_acceleration`), when given, is the robot's own acceleration at
    the IMU predicted from the wheels and gyro; it is removed from the accelerometer before the
    tilt error and the gate, so accelerating no longer looks like tilting.
    """

    def __init__(self, tilt_kp: float = 0.0, bias_ki: float = 0.0, accel_gate: float = 2.0):
        self.q_wb = np.array([0.0, 0.0, 0.0, 1.0])
        self.orientation_initialized = False
        self.tilt_kp = float(tilt_kp)
        self.bias_ki = float(bias_ki)
        self.accel_gate = float(accel_gate)
        self.gyro_bias = np.zeros(3)  # persists across reset(): a bias is a sensor property

    def reset(self) -> None:
        self.q_wb = np.array([0.0, 0.0, 0.0, 1.0])
        self.orientation_initialized = False

    @staticmethod
    def _quat_from_two_vectors(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Shortest-arc quaternion (XYZW) rotating unit vector a onto unit vector b."""
        cross = np.cross(a, b)
        dot = float(np.dot(a, b))
        q = np.concatenate([cross, [1.0 + dot]])
        q_norm = np.linalg.norm(q)

        # a and b (nearly) antiparallel: 180-degree turn about any axis orthogonal to a.
        if q_norm < 1e-6:
            reference = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
            axis = np.cross(a, reference)
            axis = axis / max(np.linalg.norm(axis), 1e-8)
            q = np.concatenate([axis, [0.0]])
            q_norm = np.linalg.norm(q)

        return q / max(q_norm, 1e-8)

    def initialize_orientation_from_accel(self, accel_b: np.ndarray) -> None:
        """Assumes proper acceleration f ~ -g_b (points along body "up") and solves for the
        shortest rotation mapping body-up onto world-up: fixes roll and pitch, yaw = 0."""
        up_b = accel_b / max(np.linalg.norm(accel_b), 1e-6)
        up_w = -GRAVITY_DIR_W
        self.q_wb = self._quat_from_two_vectors(up_b, up_w)
        self.orientation_initialized = True

    def up_b(self) -> np.ndarray:
        """Estimated world-up direction, expressed in the body frame."""
        return quat_apply_inverse(self.q_wb, -GRAVITY_DIR_W)

    def projected_gravity(self) -> np.ndarray:
        """Estimated gravity direction (unit vector) in the body frame; (0, 0, -1) upright."""
        return quat_apply_inverse(self.q_wb, GRAVITY_DIR_W)

    def _corrected_rate(
        self, gyro_b: np.ndarray, accel_b: np.ndarray, dt: float, motion_acc: np.ndarray | None = None
    ) -> np.ndarray:
        """Mahony correction of the gyro rate toward the accelerometer's tilt (see class doc)."""
        if motion_acc is not None:
            accel_b = accel_b - motion_acc
        accel_norm = float(np.linalg.norm(accel_b))
        if abs(accel_norm - np.linalg.norm(GRAVITY_W)) > self.accel_gate or accel_norm < 1e-6:
            return gyro_b - self.gyro_bias
        error = np.cross(accel_b / accel_norm, self.up_b())
        self.gyro_bias = self.gyro_bias - self.bias_ki * error * dt
        return gyro_b - self.gyro_bias + self.tilt_kp * error

    def integrate_gyro(
        self, gyro_b: np.ndarray, dt: float, accel_b: np.ndarray | None = None, motion_acc: np.ndarray | None = None
    ) -> None:
        if accel_b is not None and (self.tilt_kp > 0.0 or self.bias_ki > 0.0):
            gyro_b = self._corrected_rate(gyro_b, accel_b, dt, motion_acc)
        omega_norm = np.linalg.norm(gyro_b)
        half_theta = 0.5 * omega_norm * dt
        axis = gyro_b / max(omega_norm, 1e-8)
        dq = np.concatenate([axis * np.sin(half_theta), [np.cos(half_theta)]])
        q_new = quat_mul(self.q_wb, dq)
        self.q_wb = q_new / max(np.linalg.norm(q_new), 1e-8)

    def compensate_gravity(self, accel_b: np.ndarray) -> np.ndarray:
        """Proper acceleration f = a - g  ->  kinematic acceleration a = f + g_b."""
        return accel_b + quat_apply_inverse(self.q_wb, GRAVITY_W)

    def tilt_angle(self) -> float:
        """Angle (rad) between body "up" and world-up; matches the sim's
        `bad_orientation` formula, sourced from this estimator's own orientation."""
        projected_gravity_b = quat_apply_inverse(self.q_wb, GRAVITY_DIR_W)
        return float(abs(np.arccos(np.clip(-projected_gravity_b[2], -1.0, 1.0))))

    def step_orientation(self, accel_b: np.ndarray, gyro_b: np.ndarray, dt: float) -> np.ndarray:
        """Advance by one control step; returns gravity-compensated body-frame acceleration."""
        if not self.orientation_initialized:
            self.initialize_orientation_from_accel(accel_b)
        self.integrate_gyro(gyro_b, dt, accel_b)
        return self.compensate_gravity(accel_b)


# --------------------------------------------------------------------------- policy filter


class WheelImuVelocityKalmanFilter:
    """Wheel + IMU body-frame velocity filter, identical to the one the policy was trained on.

    State x = [v_y, v_z, b_ay, b_az]: forward velocity (corrected by the wheel measurement),
    vertical velocity (open-loop, IMU only), and per-axis accelerometer biases. The wheel
    measures only v_y, i.e. H = [1, 0, 0, 0].
    """

    NUM_STATES = 4

    def __init__(
        self,
        orientation: OrientationEstimator | None = None,
        process_noise_velocity: float = 0.05,
        process_noise_bias: float = 0.001,
        measurement_noise: float = 0.05,
    ):
        self.orientation = orientation if orientation is not None else OrientationEstimator()
        self.measurement_noise = measurement_noise
        self.x = np.zeros(self.NUM_STATES)
        self._P_init = np.eye(self.NUM_STATES)
        self.P = self._P_init.copy()
        self._I = np.eye(self.NUM_STATES)
        self.Q = np.diag([process_noise_velocity, process_noise_velocity, process_noise_bias, process_noise_bias])

    @property
    def q_wb(self) -> np.ndarray:
        return self.orientation.q_wb

    def tilt_angle(self) -> float:
        return self.orientation.tilt_angle()

    def reset(self, reset_orientation: bool = True) -> None:
        if reset_orientation:
            self.orientation.reset()
        self.x[:] = 0.0
        self.P = self._P_init.copy()

    def kalman_update(self, acceleration_yz: np.ndarray, wheel_velocity: float, dt: float) -> np.ndarray:
        """One predict + correct step given gravity-compensated body-frame [a_y, a_z]."""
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

    def update(self, accel_b: np.ndarray, gyro_b: np.ndarray, wheel_velocity: float, dt: float) -> np.ndarray:
        """Full step (orientation + Kalman filter). Returns [v_y, v_z]."""
        linear_acc_b = self.orientation.step_orientation(accel_b, gyro_b, dt)
        return self.kalman_update(linear_acc_b[1:3], wheel_velocity, dt)


# --------------------------------------------------------------------------- odometry filter


class BodyVelocityKalmanFilter:
    """Full body-frame velocity filter for /odom (6 axes: x/y/z position + orientation).

    State x = [v_x, v_y, v_z, b_ax, b_ay, b_az] in the body frame (lateral, forward, up).

    Predict: v += (a_lin_b - b - w x v) dt. The `w x v` term (body-frame Coriolis) is what
    the policy's filter omits; it matters once yaw rate and speed are both non-zero.

    Three scalar corrections:
      1. wheel speed -> v_y                       (same measurement as the policy's filter)
      2. no lateral slip -> v_x = 0               (differential drive)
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
        """linear_acc_b: gravity-compensated body-frame acceleration (from the shared
        OrientationEstimator.step_orientation). q_wb: that same estimator's orientation."""
        v = self.x[0:3]
        bias = self.x[3:6]
        self.x[0:3] = v + (linear_acc_b - bias - np.cross(gyro_b, v)) * dt

        F = self._I.copy()
        F[0:3, 0:3] = np.eye(3) - dt * skew(gyro_b)
        F[0:3, 3:6] = -dt * np.eye(3)
        self.P = F @ self.P @ F.T + self.Q

        H_wheel = np.zeros(self.NUM_STATES)
        H_wheel[1] = 1.0
        self._scalar_update(H_wheel, wheel_velocity, self.wheel_noise)

        H_lat = np.zeros(self.NUM_STATES)
        H_lat[0] = 1.0
        self._scalar_update(H_lat, 0.0, self.lateral_noise)

        R = quat_to_matrix(q_wb)
        H_vert = np.zeros(self.NUM_STATES)
        H_vert[0:3] = R[2, :]
        self._scalar_update(H_vert, 0.0, self.vertical_noise)

        self.position = self.position + R @ self.x[0:3] * dt
