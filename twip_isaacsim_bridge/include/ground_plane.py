# SPDX-License-Identifier: BSD-3-Clause

"""Flat collision ground plane with an explicit physics material, matching the Isaac Lab
training scene's ground (GroundPlaneCfg: static/dynamic friction 0.5, restitution 0).

Built directly with USD (a UsdGeom.Plane collider plus a UsdPhysics material bound with the
"physics" purpose), so contact properties are known instead of inherited from an environment
asset's floor mesh.
"""

from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade


def add_ground_plane(
    stage,
    path: str = "/World/GroundPlane",
    *,
    static_friction: float = 0.5,
    dynamic_friction: float = 0.5,
    restitution: float = 0.0,
    size: float = 200.0,
    z: float = 0.0,
) -> None:
    plane = UsdGeom.Plane.Define(stage, Sdf.Path(path))
    plane.CreateAxisAttr(UsdGeom.Tokens.z)
    plane.CreateWidthAttr(size)
    plane.CreateLengthAttr(size)
    plane.CreateDisplayColorAttr([Gf.Vec3f(0.35, 0.35, 0.38)])
    UsdGeom.XformCommonAPI(plane).SetTranslate(Gf.Vec3d(0.0, 0.0, z))
    UsdPhysics.CollisionAPI.Apply(plane.GetPrim())

    material = UsdShade.Material.Define(stage, Sdf.Path(f"{path}/PhysicsMaterial"))
    physics_material = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    physics_material.CreateStaticFrictionAttr(static_friction)
    physics_material.CreateDynamicFrictionAttr(dynamic_friction)
    physics_material.CreateRestitutionAttr(restitution)
    UsdShade.MaterialBindingAPI.Apply(plane.GetPrim()).Bind(
        material, UsdShade.Tokens.weakerThanDescendants, "physics"
    )
