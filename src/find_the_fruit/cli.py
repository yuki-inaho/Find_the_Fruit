"""Train PPO on the registered Find the Fruit environment."""

import argparse
from pathlib import Path
import tempfile
import traceback

from hydra.errors import HydraException
from omegaconf.errors import OmegaConfBaseException

from .experiment import load_experiment


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def output_directory(output: Path | None, *, smoke: bool) -> Path:
    if output is None:
        root = Path(".run-results")
        root.mkdir(exist_ok=True)
        return Path(tempfile.mkdtemp(prefix="train.", dir=root)).resolve()
    output = output.resolve()
    # The smoke recipe opens its log before launching the child process.
    if not output.is_dir() or any(not smoke or path.name != "train.log" for path in output.iterdir()):
        raise ValueError("--output must be an existing empty directory")
    return output


def main() -> int:
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", default="train", help="Hydra profile from the packaged configs directory")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                        help="Hydra override (repeat to set multiple values)")
    parser.add_argument("--num-envs", type=positive_int, help="Number of parallel environments")
    parser.add_argument("--iterations", type=positive_int, help="Number of PPO rollout/update iterations")
    parser.add_argument("--seed", type=int, help="Override the experiment seed")
    parser.add_argument("--output", type=Path, help="Existing empty directory for logs and the checkpoint")
    parser.add_argument("--smoke", action="store_true", help="Verify one PPO iteration on two environments")
    parser.add_argument("--fitted-reward", type=Path, help="Feasible reward JSON from the offline fit")
    parser.add_argument("--physics-camera", action="store_true", help="Render RGB-D from PhysX geometry")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    device: str = args.device
    if not device.startswith("cuda"):
        parser.error("The PhysX deformable plants require a CUDA device.")

    try:
        settings = load_experiment(args.profile, args.overrides)
        if args.num_envs is not None:
            settings.num_envs = args.num_envs
        if args.iterations is not None:
            settings.iterations = args.iterations
        if args.seed is not None:
            settings.seed = args.seed
        if args.smoke:
            settings.num_envs = 2
            settings.iterations = 1
        settings.validate()
        if settings.score_version == "square_depth_band_v2" and not args.physics_camera:
            raise ValueError("audit scoring currently requires --physics-camera")
        output = output_directory(args.output, smoke=args.smoke)
    except (HydraException, OmegaConfBaseException, ValueError) as exc:
        parser.error(str(exc))

    print(f"Training output: {output}")
    args.enable_cameras = not args.physics_camera
    app = AppLauncher(args, fast_shutdown=True).app
    from omni.kit.app import get_app

    exit_code = 1
    try:
        from .training import train

        train(settings, output, device=device, smoke=args.smoke, profile=args.profile,
              overrides=args.overrides, fitted_reward=args.fitted_reward, physics_camera=args.physics_camera)
        exit_code = 0
    except Exception:
        traceback.print_exc()
    finally:
        # Kit can terminate the process while closing. Propagate the Python
        # result before fast shutdown bypasses the extension unload crash.
        get_app().post_uncancellable_quit(exit_code)
        app.update()
        app.close(wait_for_replicator=False)
    return exit_code
