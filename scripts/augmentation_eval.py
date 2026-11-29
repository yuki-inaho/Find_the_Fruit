"""Evaluate one pilot policy on two held-out scenes with raw silhouette depth evidence."""

import argparse
from dataclasses import asdict
from hashlib import file_digest
import json
from pathlib import Path
import traceback
from typing import cast

import numpy as np


def evaluate(seed: int, trained: Path | None, destination: Path, provide_mask: bool, audit_scoring: bool) -> None:
    import torch
    import yaml
    from isaaclab_rl.skrl import SkrlVecEnvWrapper
    from skrl.agents.torch.ppo import PPO
    from skrl.utils.runner.torch import Runner
    from skrl.utils.spaces.torch import flatten_tensorized_space, tensorize_space

    from find_the_fruit.env_cfg import FindTheFruitEnvCfg
    from find_the_fruit.find_the_fruit_env import PolicyObservation, TaskObservation
    from find_the_fruit.robot_bench.scoring import silhouette_counts
    from find_the_fruit.physics_camera import PhysicsCamera, rasterize
    from find_the_fruit.robot_bench.simulation import BenchEnv

    cfg = FindTheFruitEnvCfg()
    cfg.seed, cfg.scene.num_envs = seed, 2
    cfg.physics_camera, cfg.domain_randomization = True, True
    cfg.augmentation.mode = "none"
    if audit_scoring:
        cfg.score_version = "square_depth_band_v2"
        cfg.terminate_on_audit_success = False
    env = BenchEnv(cfg)
    try:
        camera = cast(PhysicsCamera, env._camera)
        wrapped = SkrlVecEnvWrapper(env)
        ppo = None
        checkpoint_hash = None
        if trained:
            ckpt = trained / "policy.pt"
            with ckpt.open("rb") as stream:
                checkpoint_hash = file_digest(stream, "sha256").hexdigest()
            agent_cfg = yaml.safe_load((trained / "agent.yaml").read_text())
            agent_cfg["agent"]["experiment"].update(directory=str(destination), write_interval=0, checkpoint_interval=0)
            ppo = cast(PPO, Runner(wrapped, agent_cfg).agent)
            checkpoint = torch.load(ckpt, weights_only=True, mmap=True, map_location="cpu")
            for key in ("policy", "state_preprocessor"):
                ppo.checkpoint_modules[key].load_state_dict(checkpoint[key])
            ppo.set_mode("eval")
        obs, _ = env.reset(seed=seed)
        origins = env.scene.env_origins
        assert env.domain_conditions is not None and env._augmentation.mode == "none"
        initial = {
            "scene": [asdict(c) for c in env.domain_conditions],
            "target": env._goal_index.tolist(),
            "gt_mask_pixels": (cast(TaskObservation, obs)["policy"]["rgb"][..., 3] > 0).sum(dim=(1, 2)).tolist(),
            "joints_rad": cast(TaskObservation, obs)["policy"]["joints"].tolist(),
            "fruit_local_m": torch.stack([f.data.root_pos_w - origins for f in env.goal_cubes], dim=1).tolist(),
        }

        def capture():
            full = camera.output["depth"][..., 0].cpu().numpy()
            isolated = np.full_like(full, np.inf)
            vertices, faces = camera.sphere
            for i, target in enumerate(env._goal_index.tolist()):
                center = env.goal_cubes[target].data.root_pos_w[i].cpu().numpy()
                origin = camera.pos_w[i].cpu().numpy()
                # Use the same mesh, clipping and pinhole rasterizer; remove all occluding geometry.
                rasterize((vertices + center - origin) @ camera.optical, faces, np.zeros(3, np.uint8),
                          camera.k, camera.clip, np.zeros((*full[i].shape, 3), np.uint8), isolated[i])
            return full, isolated

        # Any automatic reset may replace the returned observation. Capture all rows before the first reset.
        terminal_frame = None
        terminal_contact = None
        terminal_square_streak = None

        def capture_terminal():
            nonlocal terminal_frame, terminal_contact, terminal_square_streak
            terminal_frame = capture()
            terminal_contact = env._in_contact.clone()
            if audit_scoring:
                terminal_square_streak = env._audit_cache.streak.clone()

        def mean_actions(observation: PolicyObservation, use_mask: bool):
            assert ppo is not None and ppo.policy is not None
            policy_obs = observation.copy()
            if not use_mask:
                image = policy_obs["rgb"].clone()
                image[..., 3] = 0
                policy_obs["rgb"] = image
            states = flatten_tensorized_space(tensorize_space(wrapped.observation_space, policy_obs))
            with torch.inference_mode():
                states = ppo.checkpoint_modules["state_preprocessor"](states, train=False)
                mean = ppo.policy.compute({"states": states}, role="policy")[0]
                assert isinstance(mean, torch.Tensor) and torch.isfinite(mean).all()
                return mean.clamp(-1, 1)

        same_frame = None
        env.before_reset = capture_terminal
        rows: list[dict] = []
        scene_frames, target_frames = [], []
        done = [False, False]
        streak = [0, 0]
        frame = capture()
        contact_snapshot = torch.zeros(2, dtype=torch.bool, device=env.device)
        square_streak = torch.zeros(2, dtype=torch.long, device=env.device)
        audit_snapshot = None
        actions = torch.zeros((2, 6), device=env.device)
        terminal = truncated = torch.zeros(2, dtype=torch.bool, device=env.device)
        for tick in range(33):
            for i in range(2):
                if done[i]:
                    continue
                full, isolated = frame[0][i], frame[1][i]
                visible, area, usable = silhouette_counts(full, isolated)
                contact = bool(contact_snapshot[i]) if tick else False
                exposed = usable and visible >= .9 * area
                streak[i] = streak[i] + 1 if tick and exposed and not contact else 0
                outcome = None
                if contact:
                    outcome = "contact"
                elif streak[i] >= 10:
                    outcome = "held"
                elif terminal[i]:
                    outcome = "native_termination"
                elif truncated[i]:
                    outcome = "native_timeout"
                elif tick == 32:
                    outcome = "horizon"
                done[i] = outcome is not None
                scene_frames.append(full)
                target_frames.append(isolated)
                rows.append(dict(env=i, tick=tick, action=actions[i].tolist() if tick else None,
                                 visible=visible, area=area, usable=usable, streak=streak[i], contact=contact,
                                 terminated=bool(terminal[i]), truncated=bool(truncated[i]),
                                 square_streak=int(square_streak[i]) if audit_scoring else None,
                                 audit={key: value[i].item() for key, value in audit_snapshot.items()}
                                 if audit_snapshot is not None else None, outcome=outcome))
            if all(done):
                break
            if ppo is not None:
                policy_obs = cast(TaskObservation, obs)["policy"]
                if provide_mask and tick == 0:
                    same_frame = {key: mean_actions(policy_obs, flag).tolist()
                                  for key, flag in (("zero", False), ("provided", True))}
                actions = mean_actions(policy_obs, provide_mask)
            terminal_frame = None
            terminal_contact = None
            terminal_square_streak = None
            obs, _, terminal, truncated, info = env.step(actions)
            frame = terminal_frame if terminal_frame is not None else capture()
            contact_snapshot = terminal_contact if terminal_contact is not None else env._in_contact.clone()
            if audit_scoring:
                square_streak = terminal_square_streak if terminal_square_streak is not None else env._audit_cache.streak.clone()
                audit_snapshot = info["audit"]
        np.savez_compressed(destination / "depth.npz", scene_depth_m=np.stack(scene_frames),
                            isolated_target_depth_m=np.stack(target_frames))
        result = dict(seed=seed, renderer="physx_surface", initial=initial, checkpoint_sha256=checkpoint_hash,
                      checkpoint_dir=str(trained) if trained else None, policy_mask="provided" if provide_mask else "zero_before_scaler",
                      evaluation_augmentation="none", initial_same_frame_actions=same_frame,
                      score_version=cfg.score_version, square_success_terminates=cfg.terminate_on_audit_success, rows=rows)
        (destination / "trials.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--audit-scoring", action="store_true")
    parser.add_argument("--provide-mask", action="store_true", help="supply the privileged mask for a paired diagnostic")
    parser.add_argument("--trained", type=Path, help="training output; default issues zero joint increments")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=True, enable_cameras=False, device="cuda:0", fast_shutdown=True).app
    from omni.kit.app import get_app

    code = 1
    try:
        evaluate(args.seed, args.trained, args.output, args.provide_mask, args.audit_scoring)
        code = 0
    except Exception:
        traceback.print_exc()
    finally:
        print(f"Evaluation exit {code}", flush=True)
        get_app().post_uncancellable_quit(code)
        app.update()
        app.close(wait_for_replicator=False)
    raise SystemExit(code)
