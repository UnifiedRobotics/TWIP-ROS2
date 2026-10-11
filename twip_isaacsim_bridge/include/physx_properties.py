# SPDX-License-Identifier: BSD-3-Clause

"""Applies TWIP_CFG's rigid-body / articulation-root PhysX properties (twip_articu_cfg.py), which
twip.usd does not carry on its own, directly through the USD PhysX schemas.

Writes exactly the attributes isaaclab.sim.schemas.modify_rigid_body_properties /
modify_articulation_root_properties write for that config (verified by diffing the stage), to
every prim under the robot that has the matching schema applied (as their apply_nested does).
Isaac Lab's helpers are not used because importing isaaclab.sim swaps SimulationManager for
isaaclab_physx's PhysxManager, after which Isaac Sim's simulation time (/clock) advances twice
per physics step.
"""

from pxr import PhysxSchema, Usd, UsdPhysics


def apply_twip_physx_properties(
    stage: Usd.Stage,
    robot_prim_path: str,
    *,
    max_linear_velocity: float = 100.0,
    max_angular_velocity: float = 100.0,
    max_depenetration_velocity: float = 5.0,
    enabled_self_collisions: bool = True,
    solver_position_iteration_count: int = 8,
    solver_velocity_iteration_count: int = 0,
) -> None:
    root = stage.GetPrimAtPath(robot_prim_path)
    if not root.IsValid():
        raise ValueError(f"No prim at {robot_prim_path}")

    for prim in Usd.PrimRange(root):
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(True)
            physx_body = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
            physx_body.CreateMaxLinearVelocityAttr(max_linear_velocity)
            physx_body.CreateMaxAngularVelocityAttr(max_angular_velocity)
            physx_body.CreateMaxDepenetrationVelocityAttr(max_depenetration_velocity)
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            physx_art = PhysxSchema.PhysxArticulationAPI.Apply(prim)
            physx_art.CreateEnabledSelfCollisionsAttr(enabled_self_collisions)
            physx_art.CreateSolverPositionIterationCountAttr(solver_position_iteration_count)
            physx_art.CreateSolverVelocityIterationCountAttr(solver_velocity_iteration_count)
