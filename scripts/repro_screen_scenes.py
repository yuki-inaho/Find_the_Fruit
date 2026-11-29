"""Record reproducible held-out candidate scenes and their initial occlusion."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import traceback


def screen(seed: int, episodes: int, output: Path, yaw_range_deg: float) -> None:
    import numpy as np
    import torch

    from find_the_fruit.env_cfg import FindTheFruitEnvCfg
    from find_the_fruit.find_the_fruit_env import FindTheFruitEnv, TaskObservation
    from find_the_fruit.physics_camera import PhysicsCamera, rasterize
    from find_the_fruit.robot_bench.scoring import silhouette_counts

    from typing import cast

    cfg = FindTheFruitEnvCfg()
    cfg.scene.num_envs = 2
    cfg.seed = seed
    cfg.physics_camera = True
    cfg.domain_randomization = True
    cfg.domain_yaw_range_deg = yaw_range_deg
    cfg.score_version = "square_depth_band_v2"
    cfg.policy_mask_mode = "none"
    cfg.augmentation.mode = "none"
    env = FindTheFruitEnv(cfg)
    try:
        camera = cast(PhysicsCamera, env._camera)
        assert env.domain_conditions is not None
        lines = []
        for episode in range(episodes):
            obs, _ = env.reset(seed=seed if episode == 0 else None)
            all_depth = camera.output["depth"][..., 0].cpu().numpy()
            plants = camera.plants
            try:
                camera.plants = []
                without_plants = camera.output["depth"][..., 0].cpu().numpy()
            finally:
                camera.plants = plants
            isolated = np.full_like(all_depth, np.inf)
            vertices, faces = camera.sphere
            for i, target in enumerate(env._goal_index.tolist()):
                center = env.goal_cubes[target].data.root_pos_w[i].cpu().numpy()
                origin = camera.pos_w[i].cpu().numpy()
                rasterize((vertices + center - origin) @ camera.optical, faces, np.zeros(3, np.uint8),
                          camera.k, camera.clip, np.zeros((256, 256, 3), np.uint8), isolated[i])
            key = f"{seed}-{episode:04d}"
            np.savez_compressed(output / f"{key}.npz", scene_depth_m=all_depth,
                                without_plants_depth_m=without_plants, isolated_target_depth_m=isolated)
            positions = torch.stack([fruit.data.root_pos_w - env.scene.env_origins for fruit in env.goal_cubes], dim=1)
            joints = cast(TaskObservation, obs)["policy"]["joints"]
            for i in range(2):
                visible, area, valid = silhouette_counts(all_depth[i], isolated[i])
                unobscured, reference_area, reference_valid = silhouette_counts(without_plants[i], isolated[i])
                assert area == reference_area
                ratio = visible / area if valid else None
                lines.append({
                    "id": f"{seed}/{episode}/{i}", "seed": seed, "episode": episode, "env": i,
                    "source": f"{key}.npz", "scene": asdict(env.domain_conditions[i]),
                    "target": int(env._goal_index[i]), "joints_rad": joints[i].tolist(),
                    "fruit_local_m": positions[i].tolist(), "visible": visible, "area": area,
                    "valid": valid, "fraction": ratio, "visible_without_plant": unobscured,
                    "reference_valid": reference_valid,
                    "plant_occlusion": valid and reference_valid and unobscured > visible,
                })
        (output / "candidates.jsonl").write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in lines))
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--episodes", type=int, required=True)
    parser.add_argument("--yaw-range", type=float, default=12.0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=True, enable_cameras=False, device="cuda:0", fast_shutdown=True).app
    from omni.kit.app import get_app

    code = 1
    try:
        screen(args.seed, args.episodes, args.output, args.yaw_range)
        code = 0
    except Exception:
        traceback.print_exc()
    finally:
        print(f"Scene screening exit {code}", flush=True)
        get_app().post_uncancellable_quit(code)
        app.update()
        app.close(wait_for_replicator=False)
    raise SystemExit(code)
