"""Behavioural tests of twip_state_estimator.estimation on synthetic trajectories (numpy only).

The policy's filter is checked against the original torch implementation separately, in
verify_kf_parity.py (needs the Isaac Lab python).
"""
import numpy as np

from twip_state_estimator.estimation import (
    BodyVelocityKalmanFilter,
    OrientationEstimator,
    WheelImuVelocityKalmanFilter,
    quat_to_matrix,
)

G = 9.81


def _rx(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _run(steps, dt, sample):
    """sample(t) -> (proper_accel_b, gyro_b, wheel_speed). Returns both filters."""
    orient = OrientationEstimator()
    policy_kf = WheelImuVelocityKalmanFilter(orientation=orient)
    odom_kf = BodyVelocityKalmanFilter()
    for k in range(steps):
        acc, gyro, wheel = sample(k * dt)
        lin_acc = orient.step_orientation(acc, gyro, dt)
        policy_kf.kalman_update(lin_acc[1:3], wheel, dt)
        odom_kf.update(lin_acc, gyro, wheel, orient.q_wb, dt)
    return orient, policy_kf, odom_kf


def test_upright_orientation_init_and_tilt():
    orient = OrientationEstimator()
    orient.step_orientation(np.array([0.0, 0.0, G]), np.zeros(3), 0.01)
    assert orient.tilt_angle() < 1e-6
    # Tilted 20 deg about the lateral axis: proper accel = R^T (0, 0, g).
    orient.reset()
    acc = _rx(np.radians(20)).T @ np.array([0.0, 0.0, G])
    orient.step_orientation(acc, np.zeros(3), 0.01)
    assert abs(orient.tilt_angle() - np.radians(20)) < 1e-6


def test_upside_down_init_does_not_produce_nan():
    orient = OrientationEstimator()
    orient.step_orientation(np.array([0.0, 0.0, -G]), np.zeros(3), 0.01)  # antiparallel case
    assert np.all(np.isfinite(orient.q_wb))
    assert abs(orient.tilt_angle() - np.pi) < 1e-3


def test_straight_line_with_pitching_tracks_position_and_keeps_z_bounded():
    v, dt, T = 0.5, 0.01, 10.0
    amp, freq = 0.1, 0.5  # rad, Hz

    def sample(t):
        theta = amp * np.sin(2 * np.pi * freq * t)
        theta_dot = amp * 2 * np.pi * freq * np.cos(2 * np.pi * freq * t)
        R = _rx(theta)  # body -> world; heading is world +Y
        acc = R.T @ np.array([0.0, 0.0, G])  # kinematic accel is zero at constant speed
        return acc, np.array([theta_dot, 0.0, 0.0]), v

    _, _, odom = _run(int(T / dt), dt, sample)
    assert abs(odom.position[1] - v * T) < 0.25   # ~5% of the 5 m travelled
    assert abs(odom.position[0]) < 0.1
    assert abs(odom.position[2]) < 0.1


def test_constant_turn_traces_a_circle():
    v, w, dt, T = 0.4, 0.5, 0.01, np.pi / 0.5  # half circle, radius 0.8 m

    def sample(t):
        # Centripetal acceleration in the body frame is w x v = (-w v, 0, 0).
        return np.array([-w * v, 0.0, G]), np.array([0.0, 0.0, w]), v

    orient, _, odom = _run(int(T / dt), dt, sample)
    r = v / w
    psi = w * T
    expected = np.array([r * (np.cos(psi) - 1.0), r * np.sin(psi), 0.0])
    assert np.linalg.norm(odom.position - expected) < 0.1
    assert abs(odom.position[2]) < 0.05


def test_pseudo_measurements_suppress_lateral_and_vertical_drift_that_policy_filter_has():
    bias = 0.3  # m/s^2 accelerometer bias on lateral (X) and vertical (Z), robot at rest

    def sample(t):
        return np.array([bias, 0.0, G + bias]), np.zeros(3), 0.0

    _, policy_kf, odom = _run(int(20.0 / 0.01), 0.01, sample)
    assert abs(odom.velocity_b[0]) < 0.05 and abs(odom.velocity_b[2]) < 0.05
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


# --------------------------------------------------------------------------- orientation options


def _old_integrate_gyro(q, gyro_b, dt):
    """The trained estimator's gyro step, copied verbatim, to pin the default behaviour."""
    from twip_state_estimator.estimation import quat_mul

    omega_norm = np.linalg.norm(gyro_b)
    half_theta = 0.5 * omega_norm * dt
    axis = gyro_b / max(omega_norm, 1e-8)
    dq = np.concatenate([axis * np.sin(half_theta), [np.cos(half_theta)]])
    q_new = quat_mul(q, dq)
    return q_new / max(np.linalg.norm(q_new), 1e-8)


def test_default_options_are_bit_identical_to_trained_estimator():
    rng = np.random.default_rng(0)
    orient = OrientationEstimator()
    orient.step_orientation(np.array([0.3, -0.2, G]), np.zeros(3), 1 / 30)
    q_ref = orient.q_wb.copy()
    for _ in range(500):
        acc, gyro = rng.normal(0, 3, 3) + [0, 0, G], rng.normal(0, 2, 3)
        orient.step_orientation(acc, gyro, 1 / 30)
        q_ref = _old_integrate_gyro(q_ref, gyro, 1 / 30)
        assert np.array_equal(orient.q_wb, q_ref)


def _stationary_with_gyro_bias(orient, bias, seconds, dt=0.01):
    acc = np.array([0.0, 0.0, G])  # upright and still
    for _ in range(int(seconds / dt)):
        orient.step_orientation(acc, bias, dt)
    return orient


def test_tilt_correction_bounds_drift_from_gyro_bias():
    bias = np.array([0.02, 0.0, 0.0])  # 1.1 deg/s about the lateral axis
    drifting = _stationary_with_gyro_bias(OrientationEstimator(), bias, 60.0)
    corrected = _stationary_with_gyro_bias(OrientationEstimator(tilt_kp=1.0), bias, 60.0)
    assert drifting.tilt_angle() > 1.0  # ~69 deg of pure integration drift
    assert corrected.tilt_angle() < 0.05  # bounded near bias / tilt_kp = 0.02 rad


def test_bias_ki_learns_constant_gyro_bias():
    bias = np.array([0.02, -0.01, 0.0])
    orient = _stationary_with_gyro_bias(OrientationEstimator(tilt_kp=1.0, bias_ki=0.2), bias, 120.0)
    # Roll/pitch bias is observable from gravity; yaw (about up) is not.
    assert np.allclose(orient.gyro_bias[:2], bias[:2], atol=0.002)
    assert orient.tilt_angle() < 0.005


def test_correction_skipped_when_accel_is_dominated_by_motion():
    orient = OrientationEstimator(tilt_kp=1.0, accel_gate=2.0)
    orient.step_orientation(np.array([0.0, 0.0, G]), np.zeros(3), 0.01)
    q0 = orient.q_wb.copy()
    # 8 m/s^2 of forward acceleration on top of gravity: |f| - g = 2.85 > accel_gate.
    orient.step_orientation(np.array([0.0, 8.0, G]), np.zeros(3), 0.01)
    assert np.allclose(orient.q_wb, q0)


def test_every_sample_integration_avoids_aliasing_of_fast_rate_content():
    """A pitch rate with content at the 30 Hz tick rate aliases to a constant when sampled once
    per tick (every sample lands on the same phase), so the integrated angle drifts; integrating
    every 60 Hz sample does not."""
    fs, f, amp, seconds = 60.0, 30.0, 2.0, 10.0
    n = int(seconds * fs)
    t = np.arange(n) / fs
    rate = amp * np.cos(2 * np.pi * f * t + 0.3)
    true_angle = amp / (2 * np.pi * f) * (np.sin(2 * np.pi * f * t[-1] + 0.3) - np.sin(0.3))

    def run(step):
        orient = OrientationEstimator()
        orient.step_orientation(np.array([0.0, 0.0, G]), np.zeros(3), 1 / fs)
        for k in range(0, n, step):
            orient.integrate_gyro(np.array([rate[k], 0.0, 0.0]), step / fs)
        q = orient.q_wb
        return 2 * np.arctan2(q[0], q[3])  # rotation about body X

    err_tick = abs(run(2) - true_angle)
    err_sample = abs(run(1) - true_angle)
    assert err_tick > 1.0  # drifts by > 57 deg over 10 s
    assert err_sample < 0.2 * err_tick


def test_odom_full_reset_returns_position_to_origin():
    odom = BodyVelocityKalmanFilter()
    for _ in range(100):
        odom.update(np.zeros(3), np.zeros(3), 0.5, np.array([0.0, 0.0, 0.0, 1.0]), 0.01)
    assert np.linalg.norm(odom.position) > 0.1
    odom.reset_velocity()
    assert np.linalg.norm(odom.position) > 0.1  # velocity reset keeps the dead-reckoned position
    odom.reset()
    assert np.array_equal(odom.position, np.zeros(3)) and np.array_equal(odom.x, np.zeros(odom.NUM_STATES))
