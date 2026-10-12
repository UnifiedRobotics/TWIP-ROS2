# SPDX-License-Identifier: BSD-3-Clause

"""Respawns the Twip upright at its spawn pose, like a training episode reset.

A respawn teleports the articulation root back to the pose captured at startup, zeroes its
root and wheel-joint velocities, puts the wheel joints back to their spawn positions, and then
*holds* the robot there (re-applying that state every physics step) until it is released.
Holding gives the ROS side time to re-arm: the IMU reads clean gravity, so the state estimator
re-initialises its tilt correctly, and the policy is re-enabled before the robot can fall
again. reset_bridge.ResetBridge drives that sequence.

Falls are detected from the simulator's ground truth (root orientation), not from the state
estimate: true tilt above ``fall_tilt_deg`` for ``fall_hold_s`` seconds.

Must only be constructed after the simulation is playing and the Articulation is initialised.
"""

import math

import numpy as np


class RobotRespawner:
    def __init__(self, wheel_drive, twip_imu, physics_dt: float, *, fall_tilt_deg: float = 40.0,
                 fall_hold_s: float = 1.0):
        self._robot = wheel_drive.robot
        self._dof_indices = wheel_drive.dof_indices
        self._imu = twip_imu
        self._dt = physics_dt
        self._fall_tilt = fall_tilt_deg
        self._fall_hold_s = fall_hold_s
        self._fallen_s = 0.0
        self.holding = False

        positions, orientations = self._robot.get_world_poses()
        self._spawn_position = np.asarray(positions).copy()
        self._spawn_orientation = np.asarray(orientations).copy()  # WXYZ
        self._spawn_dofs = np.asarray(self._robot.get_dof_positions(dof_indices=self._dof_indices)).copy()

    def true_tilt_deg(self) -> float:
        """Angle between the robot's body up axis and world up, from ground truth."""
        _, orientations = self._robot.get_world_poses()
        w, x, y, z = (float(v) for v in np.asarray(orientations).reshape(-1)[:4])
        return math.degrees(math.acos(max(-1.0, min(1.0, 1.0 - 2.0 * (x * x + y * y)))))

    def fallen(self) -> bool:
        """Call once per physics step while not holding; True once the robot has been down for
        fall_hold_s."""
        if self.true_tilt_deg() > self._fall_tilt:
            self._fallen_s += self._dt
        else:
            self._fallen_s = 0.0
        return self._fallen_s >= self._fall_hold_s

    def hold(self) -> None:
        """Teleport to (or keep the robot at) the upright spawn state. Call every physics step,
        before stepping, for as long as the robot should be held."""
        if not self.holding:
            self._imu.reset()  # no finite-difference spike from the teleport
        self.holding = True
        self._fallen_s = 0.0
        zeros3 = np.zeros((1, 3))
        zeros_dof = np.zeros_like(self._spawn_dofs)
        self._robot.set_world_poses(positions=self._spawn_position, orientations=self._spawn_orientation)
        self._robot.set_velocities(linear_velocities=zeros3, angular_velocities=zeros3)
        self._robot.set_dof_positions(self._spawn_dofs, dof_indices=self._dof_indices)
        self._robot.set_dof_velocities(zeros_dof, dof_indices=self._dof_indices)
        self._robot.set_dof_velocity_targets(zeros_dof, dof_indices=self._dof_indices)

    def release(self) -> None:
        self.holding = False
