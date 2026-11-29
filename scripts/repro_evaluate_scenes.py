"""Evaluate a policy on fixed held-out physical scenes from the frozen manifest."""

import argparse
from collections.abc import Sequence
from dataclasses import asdict
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import traceback
from typing import Any, cast

import numpy as np


def scene_pairs(candidates: list[tuple[str, dict]]) -> list[list[tuple[str, dict] | None]]:
    if any(row["env"] not in (0, 1) for _, row in candidates):
        raise ValueError("scene environment must be 0 or 1")
    by_env = {index: [pair for pair in candidates if pair[1]["env"] == index] for index in (0, 1)}
    return [[by_env[i][n] if n < len(by_env[i]) else None for i in (0, 1)]
            for n in range(max(len(by_env[0]), len(by_env[1])))]


def evaluate(manifest_path: Path, seed: int, trained: Path | None, output: Path, limit: int | None, initial_only: bool, pair_index: int | None, baseline: Path | None, export_baseline: Path | None, repeat_index: int | None) -> None:
    import torch
    import yaml
    from isaaclab_rl.skrl import SkrlVecEnvWrapper
    from skrl.agents.torch.ppo import PPO
    from skrl.utils.runner.torch import Runner
    from skrl.utils.spaces.torch import flatten_tensorized_space, tensorize_space

    from find_the_fruit.env_cfg import FindTheFruitEnvCfg
    from find_the_fruit.find_the_fruit_env import TaskObservation
    from find_the_fruit.physics_camera import PhysicsCamera, rasterize
    from find_the_fruit.robot_bench.scoring import silhouette_counts
    from find_the_fruit.robot_bench.simulation import BenchEnv

    with manifest_path.open("rb") as stream:
        manifest_hash = file_digest(stream, "sha256").hexdigest()
    expected_hash = manifest_path.with_suffix(".sha256").read_text().split()[0]
    if manifest_hash != expected_hash:
        raise ValueError("the scene manifest changed after selection")
    manifest = json.loads(manifest_path.read_text())
    candidates = [(group, row) for group, rows in manifest["groups"].items() for row in rows if row["seed"] == seed]
    if limit is not None:
        candidates = candidates[:limit]
    if not candidates:
        raise ValueError(f"no selected cases for seed {seed}")
    for _, row in candidates:
        source = Path(manifest["screen_root"]) / str(seed) / row["source"]
        with source.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != row["source_sha256"]:
                raise ValueError(f"the screening frames changed for {row['id']}")
    pairs = scene_pairs(candidates)
    pair_count = len(pairs)
    if pair_index is not None and not 0 <= pair_index < pair_count:
        raise ValueError(f"pair index {pair_index} outside 0..{pair_count - 1}")
    cfg = FindTheFruitEnvCfg()
    cfg.seed, cfg.scene.num_envs = seed, 2
    cfg.physics_camera, cfg.domain_randomization = True, True
    cfg.domain_yaw_range_deg = candidates[0][1]["yaw_range_deg"]
    cfg.augmentation.mode = "none"
    cfg.score_version = "square_depth_band_v2"
    cfg.policy_mask_mode = "none"
    cfg.terminate_on_audit_success = False
    env = BenchEnv(cfg)
    try:
        camera = cast(PhysicsCamera, env._camera)
        baseline_hash = None
        if export_baseline is not None:
            if export_baseline.exists() or export_baseline.with_suffix(".sha256").exists():
                raise FileExistsError(export_baseline)
            data = {}
            for index, (stalk, (view, _)) in enumerate(zip(env.deformable_objects_list, camera.plants, strict=True)):
                data[f"part{index}_state"] = stalk.data.default_nodal_state_w.cpu().numpy().copy()
                data[f"part{index}_surface"] = camera._initial_nodes[id(view)].copy()
            np.savez_compressed(export_baseline, **data)
            with export_baseline.open("rb") as stream:
                baseline_hash = file_digest(stream, "sha256").hexdigest()
            export_baseline.with_suffix(".sha256").write_text(f"{baseline_hash}  {export_baseline}\n")
            print(f"exported baseline {export_baseline}: {baseline_hash}", flush=True)
            return
        if baseline is not None:
            with baseline.open("rb") as stream:
                baseline_hash = file_digest(stream, "sha256").hexdigest()
            if baseline_hash != baseline.with_suffix(".sha256").read_text().split()[0]:
                raise ValueError("plant baseline SHA256 mismatch")
            with np.load(baseline, allow_pickle=False) as data:
                for index, (stalk, (view, _)) in enumerate(zip(env.deformable_objects_list, camera.plants, strict=True)):
                    state = data[f"part{index}_state"]
                    surface = data[f"part{index}_surface"]
                    if state.shape != tuple(stalk.data.default_nodal_state_w.shape) or surface.shape != camera._initial_nodes[id(view)].shape:
                        raise ValueError(f"plant baseline shape mismatch in part {index}")
                    if not np.isfinite(state).all() or not np.isfinite(surface).all():
                        raise ValueError(f"invalid plant baseline in part {index}")
                    stalk.data.default_nodal_state_w.copy_(torch.as_tensor(state, device=env.device))
                    camera._initial_nodes[id(view)] = surface.copy()
        wrapped = SkrlVecEnvWrapper(env)
        agent = None
        checkpoint_hash = None
        if trained is not None:
            ckpt = trained / "policy.pt"
            with ckpt.open("rb") as stream:
                checkpoint_hash = file_digest(stream, "sha256").hexdigest()
            settings = yaml.safe_load((trained / "agent.yaml").read_text())
            settings["agent"]["experiment"].update(directory=str(output), write_interval=0, checkpoint_interval=0)
            agent = cast(PPO, Runner(wrapped, settings).agent)
            checkpoint = torch.load(ckpt, weights_only=True, mmap=True, map_location="cpu")
            for key in ("policy", "state_preprocessor"):
                agent.checkpoint_modules[key].load_state_dict(checkpoint[key])
            agent.set_mode("eval")
        assert env.domain_conditions is not None
        for _, row in candidates:
            applied = json.loads(json.dumps(asdict(env.domain_conditions[row["env"]])))
            assert applied == row["scene"], (row["id"], applied, row["scene"])

        def capture() -> tuple[np.ndarray, np.ndarray]:
            full = env._audit_camera_output()["depth"][..., 0].cpu().numpy()
            isolated = np.full_like(full, np.inf)
            vertices, faces = camera.sphere
            for i, target in enumerate(env._goal_index.tolist()):
                center = env.goal_cubes[target].data.root_pos_w[i].cpu().numpy()
                origin = camera.pos_w[i].cpu().numpy()
                rasterize((vertices + center - origin) @ camera.optical, faces, np.zeros(3, np.uint8),
                          camera.k, camera.clip, np.zeros((256, 256, 3), np.uint8), isolated[i])
            return full, isolated

        terminal_frame = None
        terminal_contact = None

        def capture_terminal():
            nonlocal terminal_frame, terminal_contact
            terminal_frame = capture()
            terminal_contact = env._in_contact.clone()

        summaries = []
        pair_indices = range(pair_count) if pair_index is None else (pair_index,)
        for current_pair in pair_indices:
            pair = pairs[current_pair]
            env.before_reset = None
            obs, _ = env.reset(seed=seed)
            env.before_reset = capture_terminal
            indices = torch.tensor([i for i in (0, 1) if pair[i] is not None], dtype=torch.long, device=env.device)
            env_ids = cast(Sequence[int], indices)
            rows = [pair[i][1] for i in indices.tolist()]
            joints = torch.tensor([row["joints_rad"] for row in rows], device=env.device)
            default_joints = env._robot.data.default_joint_pos[indices].clone()
            default_velocities = env._robot.data.default_joint_vel[indices].clone()
            env._robot.set_joint_position_target(default_joints, env_ids=env_ids)
            env._robot.write_joint_state_to_sim(default_joints, default_velocities, env_ids=env_ids)
            env._robot.set_joint_position_target(joints, env._arm_joint_ids, env_ids=env_ids)
            env._robot.write_joint_state_to_sim(joints, torch.zeros_like(joints), env._arm_joint_ids, env_ids)
            for goal, fruit in enumerate(env.goal_cubes):
                pose = fruit.data.root_pose_w[indices].clone()
                relative = torch.tensor([row["fruit_local_m"][goal] for row in rows], device=env.device)
                pose[:, :3] = relative + env.scene.env_origins[indices]
                fruit.write_root_pose_to_sim(pose, env_ids)
                fruit.write_root_velocity_to_sim(torch.zeros((len(rows), 6), device=env.device), env_ids)
            env._goal_index[indices] = torch.tensor([row["target"] for row in rows], device=env.device)
            env.scene.write_data_to_sim()
            env.sim.forward()
            env._audit_frame = None
            obs = env._get_observations()
            current = cast(TaskObservation, obs)["policy"]
            np.testing.assert_allclose(current["joints"][indices].cpu().numpy(), joints.cpu().numpy(), atol=1e-5, rtol=0)
            actual_positions = torch.stack([fruit.data.root_pos_w - env.scene.env_origins for fruit in env.goal_cubes], dim=1)
            np.testing.assert_allclose(actual_positions[indices].cpu().numpy(),
                                       np.asarray([row["fruit_local_m"] for row in rows]), atol=1e-5, rtol=0)
            frame = capture()
            saved_plants = camera.plants
            try:
                camera.plants = []
                without_plant = camera.render(env.domain_conditions)["depth"][..., 0].cpu().numpy()
            finally:
                camera.plants = saved_plants
            initial_nodes = [
                {f"part{index}_position": stalk.data.nodal_pos_w[i].cpu().numpy().copy()
                 for index, stalk in enumerate(env.deformable_objects_list)}
                for i in range(2)
            ]
            for i in range(2):
                initial_nodes[i].update({
                    f"part{index}_velocity": stalk.data.nodal_vel_w[i].cpu().numpy().copy()
                    for index, stalk in enumerate(env.deformable_objects_list)
                })
            initial = []
            for i, item in enumerate(pair):
                if item is None:
                    initial.append(None)
                    continue
                group, row = item
                visible, area, valid = silhouette_counts(frame[0][i], frame[1][i])
                assert valid and area > 0
                fraction = visible / area
                clear_visible, clear_area, clear_valid = silhouette_counts(without_plant[i], frame[1][i])
                if group in ("low", "middle") and not (clear_valid and clear_area == area and 10 * clear_visible >= 9 * area):
                    raise ValueError(f"{row['id']} is not sufficiently exposed without the plant")
                observed_group = "low" if fraction < .5 else "middle" if fraction < .9 else "high"
                assert observed_group == group, (row["id"], group, fraction)
                initial.append({
                    "visible": visible, "area": area, "fraction": fraction,
                    "screen_visible": row["visible"], "screen_area": row["area"],
                    "without_plant_visible": clear_visible, "without_plant_area": clear_area,
                    "without_plant_valid": clear_valid,
                    "joints_rad": current["joints"][i].tolist(),
                    "all_joints_rad": env._robot.data.joint_pos[i].tolist(),
                    "fruit_local_m": actual_positions[i].tolist(),
                    "surface_sha256": [sha256(np.ascontiguousarray(camera.plant_nodes(view)[i]).tobytes()).hexdigest()
                                       for view, _ in camera.plants],
                })

            if initial_only:
                for i, item in enumerate(pair):
                    if item is None:
                        continue
                    group, row = item
                    name = f'case-{row["episode"]:04d}-{i}-initial.npz'
                    np.savez_compressed(output / name, scene_depth_m=frame[0][i],
                                        isolated_target_depth_m=frame[1][i], without_plant_depth_m=without_plant[i])
                    summaries.append({"case_id": row["id"], "group": group, "initial": initial[i], "depth_file": name})
                print(f"verified seed {seed}: {len(summaries)}/{len(candidates)}", flush=True)
                continue

            done = [item is None for item in pair]
            streak = [0, 0]
            actions = torch.zeros((2, 6), device=env.device)
            terminal = truncated = torch.zeros(2, dtype=torch.bool, device=env.device)
            contact = torch.zeros(2, dtype=torch.bool, device=env.device)
            audit: dict[str, Any] | None = None
            logs: list[list[dict]] = [[], []]
            scene_frames: list[list[np.ndarray]] = [[], []]
            target_frames: list[list[np.ndarray]] = [[], []]
            for tick in range(151):
                for i in range(2):
                    if done[i]:
                        continue
                    full, isolated = frame[0][i], frame[1][i]
                    visible, area, usable = silhouette_counts(full, isolated)
                    touching = bool(contact[i]) if tick else False
                    exposed = usable and visible >= .9 * area
                    streak[i] = streak[i] + 1 if tick and exposed and not touching else 0
                    reason = None
                    if touching:
                        reason = "contact"
                    elif streak[i] >= 10:
                        reason = "held"
                    elif terminal[i]:
                        reason = "native_termination"
                    elif truncated[i]:
                        reason = "native_timeout"
                    elif tick == 150:
                        reason = "horizon"
                    done[i] = reason is not None
                    scene_frames[i].append(full.copy())
                    target_frames[i].append(isolated.copy())
                    logs[i].append({
                        "env": i, "tick": tick, "action": actions[i].tolist() if tick else None,
                        "visible": visible, "area": area, "usable": usable, "streak": streak[i],
                        "contact": touching, "terminated": bool(terminal[i]), "truncated": bool(truncated[i]),
                        "audit": {key: value[i].item() for key, value in audit.items()} if audit is not None else None,
                        "outcome": reason,
                    })
                if all(done):
                    break
                if agent is not None:
                    assert agent.policy is not None
                    observation = cast(TaskObservation, obs)["policy"]
                    states = flatten_tensorized_space(tensorize_space(wrapped.observation_space, observation))
                    with torch.inference_mode():
                        states = agent.checkpoint_modules["state_preprocessor"](states, train=False)
                        mean = agent.policy.compute({"states": states}, role="policy")[0]
                    assert isinstance(mean, torch.Tensor) and torch.isfinite(mean).all()
                    actions = mean.clamp(-1, 1)
                actions[torch.tensor(done, device=env.device)] = 0
                terminal_frame = None
                terminal_contact = None
                obs, _, terminal, truncated, info = env.step(actions)
                frame = terminal_frame if terminal_frame is not None else capture()
                contact = terminal_contact if terminal_contact is not None else env._in_contact.clone()
                audit = info["audit"]

            for i, item in enumerate(pair):
                if item is None:
                    continue
                group, row = item
                prefix = f'case-{row["episode"]:04d}-{i}'
                np.savez_compressed(output / f"{prefix}.npz", scene_depth_m=np.stack(scene_frames[i]),
                                    isolated_target_depth_m=np.stack(target_frames[i]),
                                    without_plant_depth_m=without_plant[i], **initial_nodes[i])
                record = {
                    "case_id": row["id"], "group": group, "seed": seed, "initial": initial[i],
                    "checkpoint_sha256": checkpoint_hash, "manifest_sha256": manifest_hash, "renderer": "physx_surface",
                    "score_version": cfg.score_version, "policy_mask": "zero_before_scaler",
                    "process_isolation": "fresh_kit_single_pair" if pair_index is not None else "multiple_pairs",
                    "process_pid": os.getpid(),
                    "baseline_sha256": baseline_hash,
                    "repeat_index": repeat_index,
                    "evaluation_augmentation": "none", "horizon": 150, "rows": logs[i],
                }
                (output / f"{prefix}.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
                summaries.append({"case_id": row["id"], "outcome": logs[i][-1]["outcome"], "ticks": len(logs[i]) - 1})
            print(f"evaluated seed {seed}: {len(summaries)}/{len(candidates)}", flush=True)
        (output / "summary.json").write_text(json.dumps(summaries, indent=2, allow_nan=False) + "\n")
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--trained", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--pair-index", type=int, help="evaluate one zero-based pair in a fresh Kit process")
    parser.add_argument("--repeat-index", type=int, choices=range(3))
    baselines = parser.add_mutually_exclusive_group()
    baselines.add_argument("--baseline", type=Path)
    baselines.add_argument("--export-baseline", type=Path)
    parser.add_argument("--initial-only", action="store_true")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=True, enable_cameras=False, device="cuda:0", fast_shutdown=True).app
    from omni.kit.app import get_app

    code = 1
    try:
        evaluate(args.manifest, args.seed, args.trained, args.output, args.limit, args.initial_only, args.pair_index, args.baseline, args.export_baseline, args.repeat_index)
        code = 0
    except Exception:
        traceback.print_exc()
    finally:
        print(f"Fixed-scene evaluation exit {code}", flush=True)
        get_app().post_uncancellable_quit(code)
        app.update()
        app.close(wait_for_replicator=False)
    raise SystemExit(code)
