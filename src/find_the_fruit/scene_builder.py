# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""USD scene construction for the deformable plant and the task background."""

from __future__ import annotations

from collections.abc import Sequence

import isaaclab.sim as sim_utils
from isaaclab.assets import DeformableObject, DeformableObjectCfg, RigidObject, RigidObjectCfg
from omni.physx.scripts import deformableUtils, physicsUtils
from pxr import Gf, PhysxSchema, Sdf, Usd, UsdLux

from .assets import BACKGROUND_USD, PLANT_USD, TEXTURES_DIR
from .domain_randomization import DomainConditions

GROUND_PATH = "/World/ground"
ENV_PATH = "/World/envs/env_.*"
PLANT_NAME = "Plant1"
FRUIT_COLORS = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
BACKGROUND_SHADER = "BackgroundPlane/_materials/Material_001/Image_Texture"
LEAF_SHADER = f"{PLANT_NAME}/Looks/fidle_fig_leaf_003/fidle_fig_leaf_003"


def spawn_scene_geometry() -> None:
    ground = sim_utils.GroundPlaneCfg()
    ground.func(GROUND_PATH, ground)
    plant = sim_utils.UsdFileCfg(usd_path=PLANT_USD, scale=(0.05, 0.05, 0.05))
    plant.func(f"{ENV_PATH}/{PLANT_NAME}", plant, translation=(0.06, -0.25, 0.0), orientation=(1.0, 0.0, 0.0, 0.0))

    light = sim_utils.SphereLightCfg(intensity=3000.0, color=(1.0, 1.0, 1.0), radius=1.0)
    light.func(f"{ENV_PATH}/Light", light, translation=(0.0, -0.4, 2.0))
    background = sim_utils.UsdFileCfg(usd_path=BACKGROUND_USD, scale=(1.0, 1.0, 1.0))
    background.func(f"{ENV_PATH}/BackgroundPlane", background, translation=(0.0, 0.25, 0.0), orientation=(1.0, 0.0, 0.0, 0.0))
    surface = sim_utils.CuboidCfg(
        size=(1.25, 0.25, 0.01), visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.6, 0.6, 0.6))
    )
    surface.func(f"{ENV_PATH}/GroundPlane2", surface, translation=(0.0, -0.35, 0.0))


def apply_scene_conditions(stage: Usd.Stage, env_path: str, condition: DomainConditions) -> None:
    """Apply local overrides to an already cloned environment before PhysX starts."""
    light = UsdLux.SphereLight.Get(stage, f"{env_path}/Light")
    light.GetIntensityAttr().Set(condition.light_intensity)
    plant = stage.GetPrimAtPath(f"{env_path}/{PLANT_NAME}")
    orientation = plant.GetAttribute("xformOp:orient")
    quat = Gf.Rotation(Gf.Vec3d(0, 0, 1), condition.plant_yaw_deg).GetQuat()
    orientation.Set(Gf.Quatf(quat) if orientation.GetTypeName() == Sdf.ValueTypeNames.Quatf else quat)

    texture = TEXTURES_DIR / condition.background_texture
    if not texture.is_file():
        raise FileNotFoundError(texture)
    background = stage.GetPrimAtPath(f"{env_path}/{BACKGROUND_SHADER}")
    background.GetAttribute("inputs:file").Set(Sdf.AssetPath(str(texture)))
    leaves = stage.GetPrimAtPath(f"{env_path}/{LEAF_SHADER}")
    leaves.CreateAttribute("inputs:diffuse_tint", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*condition.leaf_color))


def spawn_goal(index: int) -> RigidObject:
    color = FRUIT_COLORS[index % len(FRUIT_COLORS)]
    return RigidObject(RigidObjectCfg(
        prim_path=f"{ENV_PATH}/GoalCube_{index}",
        spawn=sim_utils.SphereCfg(
            radius=0.03,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True),
            mass_props=sim_utils.MassPropertiesCfg(mass=1.0),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, -0.4, 0.28)),
    ))


def attach(
    stage: Usd.Stage, mesh: Usd.Prim, target: Sdf.Path, name: str, *, overlap: float
) -> Usd.Prim:
    mesh_path = mesh.GetPath()
    path = mesh_path.AppendElementString(f"attachment_{name}")
    attachment = PhysxSchema.PhysxPhysicsAttachment.Define(stage, path)
    attachment.GetActor0Rel().SetTargets([mesh_path])
    attachment.GetActor1Rel().SetTargets([target])
    prim = attachment.GetPrim()
    PhysxSchema.PhysxAutoAttachmentAPI.Apply(prim)
    prim.GetAttribute("physxAutoAttachment:deformableVertexOverlapOffset").Set(overlap)
    return prim


def _add_plant_material(stage: Usd.Stage, path: str, youngs_modulus: float) -> None:
    deformableUtils.add_deformable_body_material(
        stage, path, youngs_modulus=youngs_modulus, poissons_ratio=0.49, damping_scale=1.0,
        dynamic_friction=0.5, density=2.0,
    )


def add_plant(
    stage: Usd.Stage,
    env_paths: Sequence[str],
    material_path: str,
    domain_conditions: Sequence[DomainConditions] | None = None,
) -> list[DeformableObject]:
    """Add deformable physics and register a resettable view for every stalk mesh."""
    ground = Sdf.Path(f"{GROUND_PATH}/GroundPlane/CollisionPlane")
    if domain_conditions is None:
        _add_plant_material(stage, material_path, 7.5e8)
    # Read named children so adding a non-physics prim cannot shift the attachments.
    template = stage.GetPrimAtPath(f"{env_paths[0]}/{PLANT_NAME}")
    stalks = sorted(prim.GetName() for prim in template.GetChildren() if prim.GetName().startswith("stalk"))
    if not stalks or stalks[0] != "stalk":
        raise ValueError(f"Expected a main stalk at {template.GetPath()}/stalk")

    for env_id, env_path in enumerate(env_paths):
        plant_path = f"{env_path}/{PLANT_NAME}"
        meshes = []
        for name in stalks:
            stalk = stage.GetPrimAtPath(f"{plant_path}/{name}")
            (mesh,) = (prim for prim in stalk.GetChildren() if prim.GetTypeName() == "Mesh")
            deformableUtils.add_physx_deformable_body(
                stage, mesh.GetPath(), collision_simplification=True, simulation_hexahedral_resolution=10,
                solver_position_iteration_count=128, self_collision=False,
            )
            bound_material = material_path
            if domain_conditions is not None:
                # Isaac Lab can resolve per-instance material views for materials under each stalk.
                bound_material = f"{stalk.GetPath()}/DomainMaterial"
                _add_plant_material(stage, bound_material, domain_conditions[env_id].youngs_modulus_pa)
            physicsUtils.add_physics_material_to_prim(stage, mesh, bound_material)
            meshes.append(mesh)

        root, *branches = meshes
        attachment = attach(stage, root, ground, stalks[0], overlap=0.05)
        for name, value in (
            ("enableDeformableVertexAttachments", True),
            ("enableRigidSurfaceAttachments", True),
            ("enableCollisionFiltering", True),
            ("collisionFilteringOffset", 0.01),
            ("enableDeformableFilteringPairs", True),
        ):
            attachment.GetAttribute(f"physxAutoAttachment:{name}").Set(value)
        for name, mesh in zip(stalks[1:], branches, strict=True):
            attach(stage, mesh, root.GetPath(), name, overlap=0.005)

    return [DeformableObject(DeformableObjectCfg(prim_path=f"{ENV_PATH}/{PLANT_NAME}/{name}")) for name in stalks]
