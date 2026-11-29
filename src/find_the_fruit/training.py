"""Run the registered task and save reproducibility data and skrl artifacts.

Import this module after launching Kit.
"""

from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from typing import Any, TypedDict, cast

import gymnasium as gym
from isaaclab.utils.io import dump_yaml
from isaaclab_rl.skrl import SkrlVecEnvWrapper
from isaaclab_tasks.utils import load_cfg_from_registry
from skrl.agents.torch.ppo import PPO
from skrl.utils.runner.torch import Runner
import torch
from torch import Tensor

from . import TASK_ID
from ._vendor import AMUSE_COMMIT
from .env_cfg import FindTheFruitEnvCfg
from .experiment import ExperimentConfig
from .find_the_fruit_env import FindTheFruitEnv, TaskObservation
from .optimizer import make_amuse


class SmokeResult(TypedDict):
    task: str
    environments: int
    steps: int
    observation_shape: list[int]
    max_parameter_delta: float
    deformable_stalks: int


def verify_smoke(
    env: FindTheFruitEnv, before: Tensor, weight: Tensor, expected_shape: tuple[int, ...]
) -> SmokeResult:
    image = cast(TaskObservation, env.obs_buf)["policy"]["rgb"]
    if image.shape != expected_shape or not torch.isfinite(image).all():
        raise RuntimeError(f"Invalid RGB-D observation with shape {tuple(image.shape)}.")
    rgb_signal = image[..., :3].abs().amax(dim=(1, 2, 3)) > 0
    depth_signal = image[..., 4].amax(dim=(1, 2)) > 0
    if not (rgb_signal & depth_signal).all():
        raise RuntimeError("The camera did not produce RGB and depth data for every environment.")
    delta = (weight.detach() - before).abs().max().item()
    if not 0 < delta < float("inf"):
        raise RuntimeError(f"PPO did not make a finite parameter update (max delta {delta}).")
    stalks = env.deformable_objects_list
    if not stalks or any(
        stalk.num_instances != env.num_envs or not torch.isfinite(stalk.data.nodal_pos_w).all()
        for stalk in stalks
    ):
        raise RuntimeError("Plant nodal state is invalid for one or more environments.")
    return {
        "task": TASK_ID,
        "environments": env.num_envs,
        "steps": env.common_step_counter,
        "observation_shape": list(image.shape),
        "max_parameter_delta": float(delta),
        "deformable_stalks": len(stalks),
    }


def train(
    settings: ExperimentConfig,
    output: Path,
    *,
    device: str,
    smoke: bool,
    profile: str,
    overrides: list[str],
    fitted_reward: Path | None = None,
    physics_camera: bool = False,
) -> None:
    env_cfg = cast(FindTheFruitEnvCfg, load_cfg_from_registry(TASK_ID, "env_cfg_entry_point"))
    env_cfg.physics_camera = physics_camera
    env_cfg.domain_randomization = settings.domain_randomization
    env_cfg.domain_yaw_range_deg = settings.domain_yaw_range_deg
    env_cfg.score_version = settings.score_version
    env_cfg.policy_mask_mode = settings.policy_mask_mode
    env_cfg.augmentation = settings.augmentation.resolve(settings.domain_randomization)
    # skrl's agent YAML is a nested, framework-defined mapping.
    agent_cfg = cast(dict[str, Any], load_cfg_from_registry(TASK_ID, "skrl_cfg_entry_point"))
    agent = agent_cfg["agent"]
    agent.update({key: value for key, value in asdict(settings.ppo).items() if value is not None})
    if fitted_reward is not None:
        if settings.score_version != "legacy":
            raise ValueError("legacy fitted rewards are incompatible with audit scoring")
        from .feasible_reward import load_weights

        weights, artifact = load_weights(fitted_reward)
        if "renderer" in artifact and artifact["renderer"] != ("physx_surface" if physics_camera else "rtx"):
            raise ValueError("fitted reward renderer must match the training setup")
        if artifact["hold_steps"] != env_cfg.maxlen or artifact["discount"] != agent["discount_factor"]:
            raise ValueError("fitted reward hold_steps and discount must match the training setup")
        env_cfg.fitted_reward_weights = weights
        (output / "fitted_reward.json").write_text(json.dumps(artifact, indent=2) + "\n")
    experiment = agent["experiment"]
    experiment.update({key: value for key, value in asdict(settings.logging).items() if value is not None})

    if settings.seed is not None:
        agent_cfg["seed"] = settings.seed
    env_cfg.seed = agent_cfg["seed"]
    env_cfg.sim.device = device
    env_cfg.log_dir = str(output)
    if settings.num_envs is not None:
        env_cfg.scene.num_envs = settings.num_envs
    if agent["mini_batches"] > env_cfg.scene.num_envs * agent["rollouts"]:
        raise ValueError("ppo.mini_batches exceeds the number of samples in a rollout")
    trainer = agent_cfg["trainer"]
    if settings.iterations is not None:
        trainer["timesteps"] = settings.iterations * agent["rollouts"]
    timesteps: int = trainer["timesteps"]
    if timesteps < agent["rollouts"]:
        raise ValueError("the requested training run is shorter than one PPO rollout")
    experiment.update(directory=str(output), experiment_name="skrl")
    if smoke:
        experiment["write_interval"] = timesteps
    if settings.optimizer == "amuse":
        agent["learning_rate_scheduler"] = None
        agent["learning_rate_scheduler_kwargs"] = {}

    metadata: dict[str, Any] = {
        "task": TASK_ID,
        "profile": profile,
        "hydra_overrides": overrides,
        "device": device,
        "seed": env_cfg.seed,
        "num_envs": env_cfg.scene.num_envs,
        "timesteps": timesteps,
        "smoke": smoke,
        "optimizer": settings.optimizer,
        "renderer": "physx_surface" if physics_camera else "rtx",
        "domain_randomization": settings.domain_randomization,
        "domain_yaw_range_deg": settings.domain_yaw_range_deg,
        "score_version": settings.score_version,
        "policy_mask_mode": settings.policy_mask_mode,
        "augmentation": asdict(env_cfg.augmentation),
    }
    if settings.optimizer == "amuse":
        metadata["amuse"] = {
            "source_commit": AMUSE_COMMIT,
            **asdict(settings.amuse),
            "auxiliary_lr": agent["learning_rate"],
            "auxiliary_update": "adamw",
        }
    dump_yaml(str(output / "experiment.yaml"), metadata)
    dump_yaml(str(output / "env.yaml"), env_cfg)
    dump_yaml(str(output / "agent.yaml"), agent_cfg)

    env = gym.make(TASK_ID, cfg=env_cfg)
    task_env = cast(FindTheFruitEnv, env.unwrapped)
    initial_digest = sha256()
    result = None
    try:
        if task_env.domain_conditions is not None:
            condition_record = {
                "seed": env_cfg.seed,
                "augmentation": asdict(env_cfg.augmentation),
                "policy_depth_gaussian_std_m": env_cfg.augmentation.depth_std_m if env_cfg.augmentation.mode == "depth_iid" else 0.0,
                "environments": [
                    {"env_id": env_id, **asdict(sample)}
                    for env_id, sample in enumerate(task_env.domain_conditions)
                ],
            }
            (output / "domain_conditions.json").write_text(json.dumps(condition_record, indent=2) + "\n")
        runner = Runner(SkrlVecEnvWrapper(task_env), agent_cfg)
        ppo = cast(PPO, runner.agent)
        optimizer = None
        if settings.optimizer == "amuse":
            if ppo.policy is None or ppo.value is None:
                raise RuntimeError("The PPO runner did not create policy and value models")
            optimizer = make_amuse(
                ppo.policy, ppo.value, muon_lr=settings.amuse.muon_lr,
                auxiliary_lr=agent["learning_rate"], warmup_steps=settings.amuse.warmup_steps,
            )
            # skrl infers Adam from its constructor. PPO uses the Optimizer API.
            ppo.optimizer = optimizer  # ty: ignore[invalid-assignment]
            ppo.checkpoint_modules["optimizer"] = optimizer

            def track_learning_rates(optim: torch.optim.Optimizer, _args: Any, _kwargs: Any) -> None:
                ppo.track_data("Learning / AMUSE Muon LR", optim.param_groups[0]["lr"])
                ppo.track_data("Learning / AMUSE auxiliary LR", optim.param_groups[1]["lr"])

            optimizer.register_step_post_hook(track_learning_rates)
            print(f"Optimizer: AMUSE ({AMUSE_COMMIT})")
        policy = ppo.policy
        if policy is None:
            raise RuntimeError("The PPO runner did not create a policy.")
        for parameter in policy.parameters():
            initial_digest.update(parameter.detach().contiguous().cpu().numpy().data)
        (output / "initial_policy.sha256").write_text(initial_digest.hexdigest() + "\n")
        if smoke:
            weight = next(parameter for parameter in policy.parameters() if parameter.ndim >= 2)
            before = weight.detach().clone()
        runner.run()
        if task_env.common_step_counter != timesteps or task_env.num_envs != env_cfg.scene.num_envs:
            raise RuntimeError(
                f"Incomplete rollout: {task_env.common_step_counter} steps with {task_env.num_envs} environments."
            )
        if smoke:
            camera = env_cfg.tiled_camera
            result = verify_smoke(task_env, before, weight, (env_cfg.scene.num_envs, camera.height, camera.width, 5))
        runner.agent.save(str(output / "policy.pt"))
        if optimizer is not None:
            optimizer.eval()
            try:
                torch.save(
                    {name: module.state_dict() for name, module in ppo.checkpoint_modules.items()
                     if name != "optimizer"},
                    output / "policy_eval.pt",
                )
            finally:
                optimizer.train()
        if experiment["write_interval"] > 0:
            runner.agent.writer.flush()
    finally:
        env.close()

    if result is not None:
        (output / "smoke.json").write_text(json.dumps({**result, "initial_policy_sha256": initial_digest.hexdigest()}, indent=2) + "\n", encoding="utf-8")
        print(f"Training smoke passed: {result}")
