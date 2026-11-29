"""Measure opt-in scene changes on the live GPU task without training."""

import argparse
from pathlib import Path
import traceback
from typing import cast


def collect(seed: int, output: Path) -> None:
    from dataclasses import asdict, replace
    import json

    import numpy as np
    from pxr import PhysxSchema, UsdLux, UsdShade
    import torch

    from find_the_fruit.domain_randomization import BACKGROUND_TEXTURES, DEPTH_STD_M, LEAF_COLORS, sample_fruit
    from find_the_fruit.env_cfg import MASK_SIZE, FindTheFruitEnvCfg
    from find_the_fruit.find_the_fruit_env import FindTheFruitEnv, TaskObservation
    from find_the_fruit.physics_camera import PhysicsCamera
    from find_the_fruit.rewards import compute_reward
    from find_the_fruit.scene_builder import BACKGROUND_SHADER, LEAF_SHADER, PLANT_NAME

    cfg = FindTheFruitEnvCfg()
    cfg.scene.num_envs = 2
    cfg.seed = seed
    cfg.physics_camera = True
    cfg.domain_randomization = True
    env = FindTheFruitEnv(cfg)
    try:
        conditions = env.domain_conditions
        camera = env._camera
        assert conditions is not None and isinstance(camera, PhysicsCamera)
        env.reset()
        stage = env.sim.get_initial_stage()
        arm_ids = env._arm_joint_ids
        efforts = env._robot.root_physx_view.get_dof_max_forces()[:, arm_ids].cpu().numpy()
        authored_materials: list[dict[str, dict[str, str | float]]] = [{}, {}]
        measured_moduli: list[dict[str, float]] = [{}, {}]
        rows = []
        for index, (path, condition) in enumerate(zip(env.scene.env_prim_paths, conditions, strict=True)):
            light = UsdLux.SphereLight.Get(stage, f"{path}/Light").GetIntensityAttr().Get()
            texture = stage.GetPrimAtPath(f"{path}/{BACKGROUND_SHADER}").GetAttribute("inputs:file").Get()
            leaf_shader = stage.GetPrimAtPath(f"{path}/{LEAF_SHADER}")
            color = list(leaf_shader.GetAttribute("inputs:diffuse_tint").Get())
            orientation = stage.GetPrimAtPath(f"{path}/{PLANT_NAME}").GetAttribute("xformOp:orient").Get()
            yaw_deg = float(np.degrees(2 * np.arctan2(orientation.GetImaginary()[2], orientation.GetReal())))
            assert texture.resolvedPath
            assert Path(texture.resolvedPath).name == condition.background_texture
            np.testing.assert_allclose(light, condition.light_intensity)
            np.testing.assert_allclose(color, condition.leaf_color)
            np.testing.assert_allclose(yaw_deg, condition.plant_yaw_deg)
            np.testing.assert_allclose(efforts[index], condition.effort_limit_nm)
            rows.append({
                "env_id": index,
                "sample": asdict(condition),
                "usd": {
                    "light_intensity": light,
                    "background_texture": Path(texture.resolvedPath).name,
                    "leaf_tint": color,
                    "plant_yaw_deg": yaw_deg,
                    "plant_materials": authored_materials[index],
                },
                "physx": {"effort_limits_nm": efforts[index].tolist(), "youngs_modulus_pa": measured_moduli[index]},
            })

        raw = camera.output
        observation = cast(TaskObservation, env._get_observations())["policy"]
        rgb = raw["rgb"].cpu().numpy()
        depth = raw["depth"][..., 0].cpu().numpy()
        policy_depth = observation["rgb"][..., 4].cpu().numpy()
        assert rgb.shape == (2, 256, 256, 3) and rgb.dtype == np.uint8
        assert depth.shape == policy_depth.shape == (2, 256, 256)
        assert np.isfinite(observation["joints"].cpu().numpy()).all()
        depth_for_score = torch.where(torch.isfinite(raw["depth"]), raw["depth"], 0.0)
        assert torch.equal(env._depth, depth_for_score)
        repeated = cast(TaskObservation, env._get_observations())["policy"]
        assert torch.equal(observation["rgb"], repeated["rgb"])
        raw_valid = np.isfinite(depth) & (depth > 0)
        assert raw_valid.any(axis=(1, 2)).all() and np.isfinite(policy_depth).all()
        assert np.array_equal(policy_depth[~raw_valid], depth_for_score[..., 0].cpu().numpy()[~raw_valid])
        for index in range(2):
            assert np.any(policy_depth[index][raw_valid[index]] != depth[index][raw_valid[index]])

        env._pre_physics_step(torch.zeros((2, len(arm_ids)), device=env.device))
        env._get_dones()
        oracle_reward, oracle_streak = compute_reward(
            env._selected_mask(), depth_for_score, env._bounded_actions, env._in_contact,
            env._visibility_streak, mask_size=MASK_SIZE, sustained_steps=cfg.maxlen,
        )
        actual_reward = env._get_rewards()
        torch.testing.assert_close(actual_reward, oracle_reward, atol=0, rtol=0)
        torch.testing.assert_close(env._visibility_streak, oracle_streak, atol=0, rtol=0)

        arrays = {
            "rgb": rgb,
            "raw_depth_m": depth,
            "policy_depth_m": policy_depth,
            "scoring_depth_m": env._depth[..., 0].cpu().numpy(),
            "joints_rad": observation["joints"].cpu().numpy(),
            "intrinsics": camera.intrinsic_matrices.cpu().numpy(),
            "camera_pos_w": camera.pos_w.cpu().numpy(),
            "camera_optical_quat_wxyz": camera.quat_w_ros.cpu().numpy(),
        }
        assert len(env.deformable_objects_list) == 7
        for stalk in env.deformable_objects_list:
            name = stalk.cfg.prim_path.rsplit("/", 1)[-1]
            material_view = stalk.material_physx_view
            assert material_view is not None and material_view.count == 2
            modulus = material_view.get_youngs_modulus().cpu().numpy().ravel()
            nodes = stalk.data.nodal_pos_w.cpu().numpy()
            assert nodes.shape[0] == 2 and np.isfinite(nodes).all()
            arrays[f"{name}_nodes_w"] = nodes
            for index, path in enumerate(env.scene.env_prim_paths):
                root = stage.GetPrimAtPath(f"{path}/{PLANT_NAME}/{name}")
                (mesh,) = (prim for prim in root.GetChildren() if prim.GetTypeName() == "Mesh")
                (bound,) = UsdShade.MaterialBindingAPI(mesh).GetDirectBindingRel("physics").GetTargets()
                material = PhysxSchema.PhysxDeformableBodyMaterialAPI(stage.GetPrimAtPath(bound))
                authored = material.GetYoungsModulusAttr().Get()
                np.testing.assert_allclose(authored, conditions[index].youngs_modulus_pa)
                np.testing.assert_allclose(modulus[index], authored)
                authored_materials[index][name] = {"path": str(bound), "youngs_modulus_pa": authored}
                measured_moduli[index][name] = float(modulus[index])

        appearance_pairs = {}
        # Re-render frozen physics state. Only that factor changes, in both environments.
        for field, alternatives in (
            ("light_intensity", (2200.0, 3800.0)),
            ("background_texture", BACKGROUND_TEXTURES),
            ("leaf_color", LEAF_COLORS),
        ):
            changed = []
            for condition in conditions:
                a, b = alternatives
                before = getattr(condition, field)
                after = a if before == b or (field == "light_intensity" and before >= 3000) else b
                changed.append(replace(condition, **{field: after}))
            compared = camera.render(tuple(changed))
            compared_rgb = compared["rgb"].cpu().numpy()
            compared_depth = compared["depth"][..., 0].cpu().numpy()
            pixel_counts = np.count_nonzero(np.any(rgb != compared_rgb, axis=-1), axis=(1, 2))
            assert np.all(pixel_counts > 0)
            assert np.array_equal(depth, compared_depth)
            arrays[f"{field}_rgb"] = compared_rgb
            arrays[f"{field}_depth_m"] = compared_depth
            appearance_pairs[field] = {
                "reference_values": [getattr(c, field) for c in conditions],
                "counterfactual_values": [getattr(c, field) for c in changed],
                "changed_pixels": pixel_counts.tolist(),
            }

        def fruit_state() -> np.ndarray:
            positions = torch.stack([f.root_physx_view.get_transforms()[:, :3] for f in env.goal_cubes], dim=1)
            return (positions.to(env.device) - env.scene.env_origins[:, None, :]).cpu().numpy()

        before = fruit_state()
        target_before = env._goal_index.cpu().tolist()
        env._reset_idx(torch.tensor([1], device=env.device))
        after = fruit_state()
        target_after = env._goal_index.cpu().tolist()
        np.testing.assert_array_equal(before[0], after[0])
        assert target_before[0] == target_after[0]
        for positions, target_ids, episodes in ((before, target_before, (0, 0)), (after, target_after, (0, 1))):
            for index, episode in enumerate(episodes):
                target, x = sample_fruit(seed, index, episode, len(env.goal_cubes))
                np.testing.assert_allclose(positions[index, :, 0], x, atol=1e-6, rtol=0)
                assert target_ids[index] == target

        arrays["fruit_local_before_m"] = before
        arrays["fruit_local_after_env1_reset_m"] = after
        np.savez_compressed(output / "frames.npz", **arrays)
        result = {
            "status": "passed",
            "seed": seed,
            "renderer": "physx_surface",
            "configured_policy_depth_std_m": DEPTH_STD_M,
            "score_from_cache": actual_reward.cpu().tolist(),
            "score_recomputed_from_raw": oracle_reward.cpu().tolist(),
            "environments": rows,
            "appearance_pairs": appearance_pairs,
            "fruit_target_before": target_before,
            "fruit_target_after_env1_reset": target_after,
        }
        (output / "probe.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    finally:
        env.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physics-camera", action="store_true", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 0 <= args.seed < 2**32:
        parser.error("seed must be in [0, 2**32)")
    args.output.mkdir(parents=True)
    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=True, enable_cameras=False, device="cuda:0", fast_shutdown=True).app
    from omni.kit.app import get_app

    result = 1
    try:
        collect(args.seed, args.output)
        print(f"Domain probe passed: {args.output}", flush=True)
        result = 0
    except Exception:
        traceback.print_exc()
    finally:
        get_app().post_uncancellable_quit(result)
        app.update()
        app.close(wait_for_replicator=False)
    return result


if __name__ == "__main__":
    raise SystemExit(main())
