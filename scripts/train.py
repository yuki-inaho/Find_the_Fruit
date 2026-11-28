"""Train PPO on the registered Find the Fruit environment."""

import argparse
import json
from pathlib import Path
import sys
import tempfile
import traceback

from isaaclab.app import AppLauncher


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def train(args, output):
    # USD, Isaac Lab environments, and sensors require a running Kit app.
    import gymnasium as gym
    import torch
    from isaaclab.utils.io import dump_yaml
    from isaaclab_rl.skrl import SkrlVecEnvWrapper
    from isaaclab_tasks.utils import load_cfg_from_registry
    from skrl.utils.runner.torch import Runner

    import find_the_fruit

    task = find_the_fruit.TASK_ID
    env_cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
    agent_cfg = load_cfg_from_registry(task, "skrl_cfg_entry_point")
    env_cfg.sim.device = args.device
    env_cfg.log_dir = str(output)
    env_cfg.seed = agent_cfg["seed"] = args.seed if args.seed is not None else agent_cfg["seed"]
    if args.num_envs is not None:
        env_cfg.scene.num_envs = args.num_envs
    if args.iterations is not None:
        agent_cfg["trainer"]["timesteps"] = args.iterations * agent_cfg["agent"]["rollouts"]
    experiment = agent_cfg["agent"]["experiment"]
    experiment.update(directory=str(output), experiment_name="skrl")
    if args.smoke:
        experiment["write_interval"] = agent_cfg["trainer"]["timesteps"]
    dump_yaml(str(output / "env.yaml"), env_cfg)
    dump_yaml(str(output / "agent.yaml"), agent_cfg)

    env = gym.make(task, cfg=env_cfg)
    result = None
    try:
        runner = Runner(SkrlVecEnvWrapper(env), agent_cfg)
        if args.smoke:
            parameter = next(weight for weight in runner.agent.policy.parameters() if weight.ndim >= 2)
            before = parameter.detach().clone()

        runner.run()

        if args.smoke:
            task_env = env.unwrapped
            steps = task_env.common_step_counter
            if task_env.num_envs != args.num_envs or steps != agent_cfg["trainer"]["timesteps"]:
                raise RuntimeError(f"Unexpected rollout length: {steps} steps with {task_env.num_envs} environments.")

            image = task_env.obs_buf["policy"]["rgb"]
            rgb = image[..., :3]
            depth = image[..., 4]
            expected_shape = (args.num_envs, 256, 256, 5)
            if image.shape != expected_shape or not torch.isfinite(image).all():
                raise RuntimeError(f"Invalid RGB-D observation with shape {tuple(image.shape)}.")
            if not ((rgb.abs().amax(dim=(1, 2, 3)) > 0) & (depth.amax(dim=(1, 2)) > 0)).all():
                raise RuntimeError("The camera did not produce RGB and depth data for every environment.")
            delta = (parameter.detach() - before).abs().max().item()
            if not 0 < delta < float("inf"):
                raise RuntimeError(f"PPO did not make a finite parameter update (max delta {delta}).")
            result = {
                "task": task,
                "environments": task_env.num_envs,
                "steps": steps,
                "observation_shape": list(image.shape),
                "max_parameter_delta": delta,
            }

        runner.agent.save(str(output / "policy.pt"))
        if experiment["write_interval"] > 0:
            runner.agent.writer.flush()
    finally:
        env.close()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-envs", type=positive_int, help="Number of parallel environments")
    parser.add_argument("--iterations", type=positive_int, help="PPO iterations (32 steps each)")
    parser.add_argument("--seed", type=int, help="Override the seed in the agent configuration")
    parser.add_argument("--output", type=Path, help="Existing empty directory for logs and the checkpoint")
    parser.add_argument("--smoke", action="store_true", help="Verify one PPO iteration on two environments")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if not args.device.startswith("cuda"):
        parser.error("The PhysX deformable plants require a CUDA device.")
    if args.smoke:
        args.num_envs = 2
        args.iterations = 1
    args.enable_cameras = True

    if args.output is None:
        Path(".run-results").mkdir(exist_ok=True)
        output = Path(tempfile.mkdtemp(prefix="train.", dir=".run-results")).resolve()
    else:
        output = args.output.resolve()
        if not output.is_dir() or any(path.name != "train.log" for path in output.iterdir()):
            parser.error("--output must be an existing empty directory")
    print(f"Training output: {output}")

    app = AppLauncher(args, fast_shutdown=True).app
    from omni.kit.app import get_app

    exit_code = 1
    try:
        result = train(args, output)
        if result is not None:
            (output / "smoke.json").write_text(json.dumps(result, indent=2) + "\n")
            print(f"Training smoke passed: {result}")
        exit_code = 0
    except Exception:
        traceback.print_exc()
    finally:
        # Kit can terminate the process while closing. Set its return code
        # before using fast shutdown to bypass the extension unload crash.
        get_app().post_uncancellable_quit(exit_code)
        app.update()
        app.close(wait_for_replicator=False)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
