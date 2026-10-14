"""Checks twip_state_estimator.estimation.WheelImuVelocityKalmanFilter against the training repo's original
torch implementation on identical random sensor sequences.

Two modes:
  * exact:   reference promoted to float64, and the port fed the float32-rounded constants the
             reference holds (gravity 9.81 and the Q diagonal are stored as float32 tensors).
             Any algorithmic difference shows up as a large error here (expect ~1e-12).
  * float32: reference exactly as trained/deployed. Differences are float32 rounding only;
             P[1,1] (v_z variance, never corrected) grows to ~7500, and v_z itself random-walks, so
             x/P are compared relative to their magnitude.

Cases run in two estimator configurations:
  * tick:         one gyro integration per control step, no tilt correction (what the 2026-09-04
                  checkpoint was trained on; the class defaults on both sides).
  * every_sample: what the state_estimator node deploys and current training uses: the orientation
                  integrates every IMU sample (several per control tick) with accelerometer tilt
                  correction (tilt_kp, bias_ki, accel_gate), then each tick gravity-compensates the
                  latest sample and runs the Kalman filter.

Run with the Isaac Lab python (has torch + isaaclab; no SimulationApp needed):
    ~/IsaacLab/env_isaaclab/bin/python test/verify_kf_parity.py
"""
import importlib.util
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import twip_state_estimator.estimation as est  # noqa: E402

OBS_PY = os.path.expanduser("~/Projects/Twip/source/Twip/Twip/tasks/manager_based/twip/mdp/observations.py")
spec = importlib.util.spec_from_file_location("twip_training_observations", OBS_PY)
training = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = training  # its configclasses (dataclasses) look their module up here
spec.loader.exec_module(training)

_ORIG_GRAVITY = est.GRAVITY_W.copy()
_REF_TENSORS = ["x", "P", "_P_init", "_I", "Q", "q_wb", "gravity_w", "gravity_dir_w", "gyro_bias"]


def run_sequence(
    exact, seed, steps, dt, first_accel=None, reset_at=None, substeps=None, tilt_kp=0.0, bias_ki=0.0, accel_gate=2.0,
    motion=False,
):
    """`substeps=None`: tick mode (update() once per step). Otherwise every_sample mode with
    `substeps` IMU samples per control step of length `dt`."""
    dtype = torch.float64 if exact else torch.float32
    est.GRAVITY_W = np.array([0.0, 0.0, -float(np.float32(9.81))]) if exact else _ORIG_GRAVITY

    rng = np.random.default_rng(seed)
    gains = dict(tilt_kp=tilt_kp, bias_ki=bias_ki, accel_gate=accel_gate)
    ref = training.WheelImuVelocityKalmanFilter(num_envs=1, device="cpu", **gains)
    if exact:
        for name in _REF_TENSORS:
            setattr(ref, name, getattr(ref, name).to(dtype))
    mine = est.WheelImuVelocityKalmanFilter(orientation=est.OrientationEstimator(**gains))
    if exact:
        mine.Q = ref.Q.numpy().astype(np.float64)
    env_ids = torch.tensor([0])

    def imu_sample(first):
        if first and first_accel is not None:
            acc = np.array(first_accel, dtype=np.float64)
        else:
            acc = np.array([0.0, 0.0, 9.81]) + rng.normal(0, 2.0, 3)
        gyro = rng.normal(0, 0.8, 3)
        if not exact:
            acc, gyro = acc.astype(np.float32), gyro.astype(np.float32)
        return acc, gyro

    worst = {"out": 0.0, "x": 0.0, "q": 0.0, "tilt": 0.0, "P_rel": 0.0, "bias": 0.0, "grav": 0.0, "motion": 0.0}
    imu_offset = np.array([0.0, 0.0626, 0.087])
    for k in range(steps):
        if reset_at is not None and k == reset_at:
            ref.reset()
            mine.reset()

        if substeps is None:
            acc, gyro = imu_sample(k == 0)
            wheel = float(rng.normal(0, 0.4))
            out_ref = ref.update(
                torch.tensor(acc, dtype=dtype)[None], torch.tensor(gyro, dtype=dtype)[None], torch.tensor([wheel], dtype=dtype), dt
            )[0].numpy()
            out_mine = mine.update(acc.astype(np.float64), gyro.astype(np.float64), wheel, dt)
        else:
            # every_sample: integrate each IMU sample (initialize from the first one after a reset,
            # without integrating it), then one Kalman tick on the latest sample.
            for j in range(substeps):
                acc, gyro = imu_sample(k == 0 and j == 0)
                acc_t, gyro_t = torch.tensor(acc, dtype=dtype)[None], torch.tensor(gyro, dtype=dtype)[None]
                m_ref = m_mine = None
                if motion:
                    # each side computes the motion compensation with its own implementation
                    gyro_dot = rng.normal(0, 5.0, 3)
                    wheel_qd, wheel_acc = float(rng.normal(0, 10.0)), float(rng.normal(0, 2.0))
                    v_fwd_dot = wheel_acc - gyro_dot[0] * 0.05
                    m_ref = training.imu_motion_acceleration(
                        ref.q_wb, gyro_t, torch.tensor(gyro_dot, dtype=dtype)[None],
                        training.wheel_forward_speed(torch.tensor([wheel_qd], dtype=dtype), gyro_t[:, 0], 0.05),
                        torch.tensor([v_fwd_dot], dtype=dtype), torch.tensor(imu_offset, dtype=dtype),
                    )
                    m_mine = est.imu_motion_acceleration(
                        mine.orientation.q_wb, gyro.astype(np.float64), gyro_dot,
                        est.wheel_forward_speed(wheel_qd, float(gyro[0]), 0.05), v_fwd_dot, imu_offset,
                    )
                    worst["motion"] = max(worst["motion"], float(np.abs(m_ref[0].numpy() - m_mine).max()))
                if not bool(ref.orientation_initialized[0]):
                    ref.initialize_orientation_from_accel(acc_t, env_ids)
                else:
                    ref.integrate_gyro(gyro_t, dt / substeps, env_ids, acc_t, m_ref)
                if not mine.orientation.orientation_initialized:
                    mine.orientation.initialize_orientation_from_accel(acc.astype(np.float64))
                else:
                    mine.orientation.integrate_gyro(gyro.astype(np.float64), dt / substeps, acc.astype(np.float64), m_mine)
            wheel = float(rng.normal(0, 0.4))
            lin_acc_ref = ref.compensate_gravity(torch.tensor(acc, dtype=dtype)[None])
            out_ref = ref.kalman_update(lin_acc_ref[:, 1:3], torch.tensor([wheel], dtype=dtype), dt)[0].numpy()
            lin_acc_mine = mine.orientation.compensate_gravity(acc.astype(np.float64))
            out_mine = mine.kalman_update(lin_acc_mine[1:3], wheel, dt)
        worst["bias"] = max(worst["bias"], float(np.abs(ref.gyro_bias[0].numpy() - mine.orientation.gyro_bias).max()))
        worst["grav"] = max(worst["grav"], float(np.abs(ref.projected_gravity()[0].numpy() - mine.orientation.projected_gravity()).max()))

        # Relative to (1 + |value|): v_z is uncorrected and random-walks to large magnitudes.
        worst["out"] = max(worst["out"], float((np.abs(out_ref - out_mine) / (1.0 + np.abs(out_ref))).max()))
        x_ref = ref.x[0].numpy()
        worst["x"] = max(worst["x"], float((np.abs(x_ref - mine.x) / (1.0 + np.abs(x_ref))).max()))
        P_ref = ref.P[0].numpy()
        worst["P_rel"] = max(worst["P_rel"], float((np.abs(P_ref - mine.P) / np.maximum(np.abs(mine.P), 1e-9)).max()))
        qa, qb = ref.q_wb[0].numpy(), mine.q_wb
        worst["q"] = max(worst["q"], float(min(np.abs(qa - qb).max(), np.abs(qa + qb).max())))
        worst["tilt"] = max(worst["tilt"], abs(float(ref.tilt_angle()[0]) - mine.tilt_angle()))
    return worst


def main():
    cases = {
        "random tilt init": dict(seed=0, steps=2000, dt=1 / 30),
        "different seed": dict(seed=1, steps=2000, dt=1 / 30),
        # float32 only: the reference's antiparallel branch hard-codes float32 tensors, so it
        # cannot run in the float64 "exact" mode.
        "antiparallel init (upside down)": dict(seed=2, steps=300, dt=1 / 30, first_accel=[0.0, 0.0, -9.81]),
        "mid-run reset": dict(seed=3, steps=1000, dt=1 / 30, reset_at=400),
        # every_sample mode, as deployed and trained now (60 Hz control, 2 IMU samples per tick)
        "every_sample tilt_kp=0.5": dict(seed=4, steps=2000, dt=1 / 60, substeps=2, tilt_kp=0.5),
        "every_sample tilt_kp=0.5 bias_ki=0.05": dict(seed=5, steps=2000, dt=1 / 60, substeps=2, tilt_kp=0.5, bias_ki=0.05),
        "every_sample mid-run reset": dict(seed=6, steps=1000, dt=1 / 60, substeps=2, tilt_kp=0.5, bias_ki=0.05, reset_at=400),
        # current training/deployed estimator: kp 2.0 + motion compensation
        "every_sample kp=2 + motion comp": dict(seed=7, steps=2000, dt=1 / 60, substeps=2, tilt_kp=2.0, motion=True),
        "every_sample kp=2 + motion comp, reset": dict(seed=8, steps=1000, dt=1 / 60, substeps=2, tilt_kp=2.0,
                                                        bias_ki=0.05, motion=True, reset_at=400),
    }
    tol = {True: 1e-9, False: 1e-3}  # every metric is absolute except P_rel, also compared to this tol
    ok = True
    for exact in (True, False):
        print(f"--- {'exact (float64 reference)' if exact else 'float32 reference (as deployed)'}, tol {tol[exact]:.0e}")
        for name, kw in cases.items():
            if exact and "antiparallel" in name:
                continue
            w = run_sequence(exact, **kw)
            passed = all(v < tol[exact] for v in w.values())
            ok &= passed
            print(f"{'PASS' if passed else 'FAIL'}  {name}: " + "  ".join(f"{k}={v:.1e}" for k, v in w.items()))
    sys.exit(0 if ok else 1)


main()
