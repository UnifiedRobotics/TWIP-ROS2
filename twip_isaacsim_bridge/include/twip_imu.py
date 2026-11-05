# SPDX-License-Identifier: BSD-3-Clause

"""Computes IMU orientation, angular velocity and linear acceleration for imu_link directly from Isaac
Sim's Articulation API, matching IsaacLab's Imu sensor kernel
(isaaclab_physx/sensors/imu/kernels.py).

imu_link shares the root link's orientation and angular velocity (connected by fixed joints),
so only imu_link's linear velocity needs a lever-arm correction relative to the root's COM:

    lin_vel_w(imu) = lin_vel_w(root) + cross(ang_vel_w(root), com_imu_w - com_root_w)
    lin_acc_w      = (lin_vel_w(imu) - prev_lin_vel_w) / dt + gravity_bias_w
    ang_vel_b      = quat_apply_inverse(sensor_quat, ang_vel_w)
    lin_acc_b      = quat_apply_inverse(sensor_quat, lin_acc_w)

Converts the orientation quaternion from Isaac Sim's WXYZ convention to IsaacLab's XYZW via
convert_quat(). The readings are in the root link's frame; imu_mount_quat() gives the fixed rotation
from it to imu_link's axes (base_link's in urdf/v2), which ImuPublisher applies. update() must be called once per physics substep (not once per control step)
to match the finite-difference window the training-time Imu sensor used.
"""

import numpy as np
import torch
from isaaclab.utils.math import convert_quat, quat_apply_inverse
from isaacsim.core.experimental.prims import Articulation


def imu_mount_quat(stage, robot_prim_path: str, root_link_name: str, imu_link_name: str) -> np.ndarray:
    """Fixed rotation of imu_link relative to the root link, from the USD (XYZW): q_root_imu, so
    that q_world_imu = q_world_root * q_root_imu and v_imu = R(q_root_imu)^T v_root."""
    from pxr import Usd, UsdGeom

    def find(name):
        for prim in Usd.PrimRange(stage.GetPrimAtPath(robot_prim_path)):
            if prim.GetName() == name:
                return prim
        raise RuntimeError(f"No prim named {name!r} under {robot_prim_path}")

    cache = UsdGeom.XformCache()
    m_root = cache.GetLocalToWorldTransform(find(root_link_name)).RemoveScaleShear()
    m_imu = cache.GetLocalToWorldTransform(find(imu_link_name)).RemoveScaleShear()
    m_rel = m_imu * m_root.GetInverse()  # Gf row-vector convention: rows = imu axes in root coordinates
    R = np.array([[m_rel[i][j] for j in range(3)] for i in range(3)]).T  # columns = imu axes in root
    R = np.round(R, 9)
    t = np.trace(R)
    if t > -0.99:
        w = 0.5 * np.sqrt(1.0 + t)
        q = np.array([(R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w), w])
    else:  # 180 deg: axis from the largest diagonal entry
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2.0 * np.sqrt(max(1.0 + R[i, i] - R[j, j] - R[k, k], 1e-12))
        q = np.zeros(4)
        q[i], q[j], q[k], q[3] = 0.25 * s, (R[j, i] + R[i, j]) / s, (R[k, i] + R[i, k]) / s, (R[k, j] - R[j, k]) / s
    return q / np.linalg.norm(q)


class TwipImu:
    def __init__(self, articulation: Articulation, root_link_name: str, imu_link_name: str, device: str = "cpu"):
        self._robot = articulation
        self._device = device
        self._root_idx = int(np.asarray(articulation.get_link_indices([root_link_name]))[0])
        self._imu_idx = int(np.asarray(articulation.get_link_indices([imu_link_name]))[0])

        gravity = (0.0, 0.0, -9.81)
        self._gravity_bias_w = torch.tensor([-gravity[0], -gravity[1], -gravity[2]], device=device)
        self._prev_lin_vel_w = None  # set from the first real velocity sample in update()

        self.quat_w = torch.tensor([[0.0, 0.0, 0.0, 1.0]], device=device)  # body -> world, XYZW
        self.ang_vel_b = torch.zeros(1, 3, device=device)
        self.lin_acc_b = torch.zeros(1, 3, device=device)

    def update(self, dt: float) -> None:
        """Advance the reading by one physics substep, refreshing quat_w/ang_vel_b/lin_acc_b."""
        com_pos_w, _ = self._robot.get_link_coms(link_indices=[self._root_idx, self._imu_idx])
        com_pos_w = torch.as_tensor(np.asarray(com_pos_w), device=self._device, dtype=torch.float32)
        lever_arm_w = com_pos_w[0, 1] - com_pos_w[0, 0]

        lin_vel_w, ang_vel_w = self._robot.get_velocities()
        lin_vel_w = torch.as_tensor(np.asarray(lin_vel_w), device=self._device, dtype=torch.float32)[0]
        ang_vel_w = torch.as_tensor(np.asarray(ang_vel_w), device=self._device, dtype=torch.float32)[0]

        imu_lin_vel_w = lin_vel_w + torch.linalg.cross(ang_vel_w, lever_arm_w)

        if self._prev_lin_vel_w is None:
            self._prev_lin_vel_w = imu_lin_vel_w.clone()

        lin_acc_w = (imu_lin_vel_w - self._prev_lin_vel_w) / dt + self._gravity_bias_w
        self._prev_lin_vel_w = imu_lin_vel_w

        # the root link and imu_link share the same orientation up to a fixed rotation (fixed joints).
        _, root_quat_wxyz = self._robot.get_world_poses()
        root_quat_wxyz = torch.as_tensor(np.asarray(root_quat_wxyz), device=self._device, dtype=torch.float32)[0]
        sensor_quat_xyzw = convert_quat(root_quat_wxyz, to="xyzw").unsqueeze(0)

        self.quat_w = sensor_quat_xyzw
        self.ang_vel_b = quat_apply_inverse(sensor_quat_xyzw, ang_vel_w.unsqueeze(0))
        self.lin_acc_b = quat_apply_inverse(sensor_quat_xyzw, lin_acc_w.unsqueeze(0))

    def reset(self) -> None:
        """Clear the finite-difference baseline, so the next update() re-anchors instead of
        computing a spurious acceleration spike against a stale previous velocity."""
        self._prev_lin_vel_w = None
