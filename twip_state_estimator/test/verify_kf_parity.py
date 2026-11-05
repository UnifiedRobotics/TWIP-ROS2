"""Checks twip_state_estimator.estimation.WheelImuVelocityKalmanFilter against the training repo's original
torch implementation (its kalman_update) on identical random sequences of gravity-compensated
acceleration and wheel speed. Orientation is not part of the check: the deployed stack takes it
from the IMU instead of the training repo's estimator.

Two modes:
  * exact:   reference promoted to float64, and the port fed the float32-rounded Q diagonal the
             reference holds. Any algorithmic difference shows up as a large error here (expect
             ~1e-12).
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
sys.modules[spec.name] = training  # its configclasses (dataclasses) look their module up here
spec.loader.exec_module(training)

_REF_TENSORS = ["x", "P", "_P_init", "_I", "Q"]


def run_sequence(exact, seed, steps, dt, reset_at=None):
    dtype = torch.float64 if exact else torch.float32
    rng = np.random.default_rng(seed)
    ref = training.WheelImuVelocityKalmanFilter(num_envs=1, device="cpu")
    if exact:
        for name in _REF_TENSORS:
            setattr(ref, name, getattr(ref, name).to(dtype))
    mine = est.WheelImuVelocityKalmanFilter()
    if exact:
        mine.Q = ref.Q.numpy().astype(np.float64)

    worst = {"out": 0.0, "x": 0.0, "P_rel": 0.0}
    for k in range(steps):
        if reset_at is not None and k == reset_at:
            ref.reset()
            mine.reset()
        lin_acc_yz = rng.normal(0, 2.0, 2)
        wheel = float(rng.normal(0, 0.4))
        if not exact:
            lin_acc_yz = lin_acc_yz.astype(np.float32)
        out_ref = ref.kalman_update(
            torch.tensor(lin_acc_yz, dtype=dtype)[None], torch.tensor([wheel], dtype=dtype), dt
        )[0].numpy()
        out_mine = mine.kalman_update(lin_acc_yz.astype(np.float64), wheel, dt)

        # Relative to (1 + |value|): v_z is uncorrected and random-walks to large magnitudes.
        worst["out"] = max(worst["out"], float((np.abs(out_ref - out_mine) / (1.0 + np.abs(out_ref))).max()))
        x_ref = ref.x[0].numpy()
        worst["x"] = max(worst["x"], float((np.abs(x_ref - mine.x) / (1.0 + np.abs(x_ref))).max()))
        P_ref = ref.P[0].numpy()
        worst["P_rel"] = max(worst["P_rel"], float((np.abs(P_ref - mine.P) / np.maximum(np.abs(mine.P), 1e-9)).max()))
    return worst


def main():
    cases = {
        "30 Hz": dict(seed=0, steps=2000, dt=1 / 30),
        "30 Hz, different seed": dict(seed=1, steps=2000, dt=1 / 30),
        "30 Hz, mid-run reset": dict(seed=3, steps=1000, dt=1 / 30, reset_at=400),
        "60 Hz": dict(seed=4, steps=2000, dt=1 / 60),
        "60 Hz, mid-run reset": dict(seed=6, steps=1000, dt=1 / 60, reset_at=400),
    }
    tol = {True: 1e-9, False: 1e-3}  # every metric is relative, compared to this tol
    ok = True
    for exact in (True, False):
        print(f"--- {'exact (float64 reference)' if exact else 'float32 reference (as deployed)'}, tol {tol[exact]:.0e}")
        for name, kw in cases.items():
            w = run_sequence(exact, **kw)
            passed = all(v < tol[exact] for v in w.values())
            ok &= passed
            print(f"{'PASS' if passed else 'FAIL'}  {name}: " + "  ".join(f"{k}={v:.1e}" for k, v in w.items()))
    sys.exit(0 if ok else 1)


main()
