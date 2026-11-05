"""Behavioural tests of twip_state_estimator.estimation on synthetic trajectories (numpy only).

The policy's filter is checked against the original torch implementation separately, in
verify_kf_parity.py (needs the Isaac Lab python).
"""
import numpy as np

from twip_state_estimator.estimation import (
    BodyVelocityKalmanFilter,
    WheelImuVelocityKalmanFilter,
    compensate_gravity,
    quat_from_matrix,
    quat_to_matrix,
    tilt_angle,
    yaw_angle,
)

G = 9.81


def _rx(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _ry(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _rz(psi):
    c, s = np.cos(psi), np.sin(psi)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def _run(steps, dt, sample):
    """sample(t) -> (proper_accel_b, gyro_b, wheel_speed, R_wb), R_wb the true orientation (as the
    IMU reports it), body frame X forward, Y left, Z up. Returns both filters."""
    policy_kf = WheelImuVelocityKalmanFilter()
    odom_kf = BodyVelocityKalmanFilter()
    for k in range(steps):
        acc, gyro, wheel, R = sample(k * dt)
        q = quat_from_matrix(R)
        lin_acc = compensate_gravity(q, acc)
        policy_kf.kalman_update(lin_acc[[0, 2]], wheel, dt)
        odom_kf.update(lin_acc, gyro, wheel, q, dt)
    return policy_kf, odom_kf


def test_quat_from_matrix_round_trips_including_near_180_deg():
    rng = np.random.default_rng(0)
    rotations = [_rx(np.pi), _rz(np.pi), _rx(np.pi) @ _rz(0.3), np.eye(3)]
    for _ in range(50):
        q = rng.normal(size=4)
        rotations.append(quat_to_matrix(q / np.linalg.norm(q)))
    for R in rotations:
        assert np.allclose(quat_to_matrix(quat_from_matrix(R)), R, atol=1e-12)


def test_tilt_yaw_and_gravity_compensation():
    R = _rz(0.7) @ _ry(np.radians(20))  # heading 0.7 rad, leaning 20 deg about the axle (Y)
    q = quat_from_matrix(R)
    assert abs(tilt_angle(q) - np.radians(20)) < 1e-9
    assert abs(yaw_angle(q) - 0.7) < 1e-9
    # At rest the accelerometer reads R^T (0, 0, g); compensated, nothing is left.
    assert np.allclose(compensate_gravity(q, R.T @ np.array([0.0, 0.0, G])), 0.0, atol=1e-12)


def test_straight_line_with_pitching_tracks_position_and_keeps_z_bounded():
    v, dt, T = 0.5, 0.01, 10.0
    amp, freq = 0.1, 0.5  # rad, Hz

    def sample(t):
        theta = amp * np.sin(2 * np.pi * freq * t)
        theta_dot = amp * 2 * np.pi * freq * np.cos(2 * np.pi * freq * t)
        R = _ry(theta)  # body -> world; heading is world +X
        acc = R.T @ np.array([0.0, 0.0, G])  # kinematic accel is zero at constant speed
        return acc, np.array([0.0, theta_dot, 0.0]), v, R

    _, odom = _run(int(T / dt), dt, sample)
    assert abs(odom.position[0] - v * T) < 0.25   # ~5% of the 5 m travelled
    assert abs(odom.position[1]) < 0.1
    assert abs(odom.position[2]) < 0.1


def test_constant_turn_traces_a_circle():
    v, w, dt, T = 0.4, 0.5, 0.01, np.pi / 0.5  # half circle, radius 0.8 m

    def sample(t):
        # Centripetal acceleration in the body frame is w x v = (0, w v, 0), toward the left.
        return np.array([0.0, w * v, G]), np.array([0.0, 0.0, w]), v, _rz(w * t)

    _, odom = _run(int(T / dt), dt, sample)
    r = v / w
    psi = w * T
    expected = np.array([r * np.sin(psi), r * (1.0 - np.cos(psi)), 0.0])
    assert np.linalg.norm(odom.position - expected) < 0.1
    assert abs(odom.position[2]) < 0.05


def test_pseudo_measurements_suppress_lateral_and_vertical_drift_that_policy_filter_has():
    bias = 0.3  # m/s^2 accelerometer bias on lateral (Y) and vertical (Z), robot at rest

    def sample(t):
        return np.array([0.0, bias, G + bias]), np.zeros(3), 0.0, np.eye(3)

    policy_kf, odom = _run(int(20.0 / 0.01), 0.01, sample)
    assert abs(odom.velocity_b[1]) < 0.05 and abs(odom.velocity_b[2]) < 0.05
    assert abs(odom.position[2]) < 0.1
    # The policy's filter has no measurement for v_z, so it integrates the bias open loop
    # (this is the sim behaviour the policy was trained with, kept on purpose).
    assert abs(policy_kf.x[1]) > 1.0


def test_reset_velocity_keeps_position():
    odom = BodyVelocityKalmanFilter()
    odom.position[:] = [1.0, 2.0, 0.0]
    odom.x[:] = 1.0
    odom.reset_velocity()
    assert np.all(odom.x == 0.0) and np.allclose(odom.position, [1.0, 2.0, 0.0])


def test_odom_full_reset_returns_position_to_origin():
    odom = BodyVelocityKalmanFilter()
    for _ in range(100):
        odom.update(np.zeros(3), np.zeros(3), 0.5, np.array([0.0, 0.0, 0.0, 1.0]), 0.01)
    assert np.linalg.norm(odom.position) > 0.1
    odom.reset_velocity()
    assert np.linalg.norm(odom.position) > 0.1  # velocity reset keeps the dead-reckoned position
    odom.reset()
    assert np.array_equal(odom.position, np.zeros(3)) and np.array_equal(odom.x, np.zeros(odom.NUM_STATES))
