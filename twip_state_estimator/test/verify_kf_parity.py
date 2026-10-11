"""Checks twip_state_estimator.estimation.WheelImuVelocityKalmanFilter against the training repo's original
torch implementation on identical random sensor sequences.

Two modes:
  * exact:   reference promoted to float64, and the port fed the float32-rounded constants the
             reference holds (gravity 9.81 and the Q diagonal are stored as float32 tensors).
             Any algorithmic difference shows up as a large error here (expect ~1e-12).
  * float32: reference exactly as trained/deployed. Differences are float32 rounding only;
             P[1,1] (v_z variance, never corrected) grows to ~7500, and v_z itself random-walks, so
             x/P are compared relative to their magnitude.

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
spec.loader.exec_module(training)

_ORIG_GRAVITY = est.GRAVITY_W.copy()
_REF_TENSORS = ["x", "P", "_P_init", "_I", "Q", "q_wb", "gravity_w", "gravity_dir_w"]


def run_sequence(exact, seed, steps, dt, first_accel=None, reset_at=None):
    dtype = torch.float64 if exact else torch.float32
    est.GRAVITY_W = np.array([0.0, 0.0, -float(np.float32(9.81))]) if exact else _ORIG_GRAVITY

    rng = np.random.default_rng(seed)
    ref = training.WheelImuVelocityKalmanFilter(num_envs=1, device="cpu")
    if exact:
        for name in _REF_TENSORS:
            setattr(ref, name, getattr(ref, name).to(dtype))
    mine = est.WheelImuVelocityKalmanFilter()
    if exact:
        mine.Q = ref.Q.numpy().astype(np.float64)

    worst = {"out": 0.0, "x": 0.0, "q": 0.0, "tilt": 0.0, "P_rel": 0.0}
    for k in range(steps):
        if k == 0 and first_accel is not None:
            acc = np.array(first_accel, dtype=np.float64)
        else:
            acc = np.array([0.0, 0.0, 9.81]) + rng.normal(0, 2.0, 3)
        gyro = rng.normal(0, 0.8, 3)
        wheel = float(rng.normal(0, 0.4))
        if not exact:
            acc, gyro = acc.astype(np.float32), gyro.astype(np.float32)

        if reset_at is not None and k == reset_at:
            ref.reset()
            mine.reset()

        out_ref = ref.update(
            torch.tensor(acc, dtype=dtype)[None], torch.tensor(gyro, dtype=dtype)[None], torch.tensor([wheel], dtype=dtype), dt
        )[0].numpy()
        out_mine = mine.update(acc.astype(np.float64), gyro.astype(np.float64), wheel, dt)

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
