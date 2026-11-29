"""Check paired training settings, initial weights and completed PPO updates."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path

import torch
import yaml


def check(root: Path, seed: int, iterations: int = 32) -> dict:
    if iterations < 1:
        raise ValueError("iterations must be positive")
    timesteps = iterations * 32
    reference = None
    result = {}
    for mode in ("none", "rgb_contrast"):
        directory = root / f"train-{seed}-{mode}"
        assert int((root / f"train-{seed}-{mode}.exit").read_text()) == 0
        experiment = yaml.safe_load((directory / "experiment.yaml").read_text())
        agent = yaml.safe_load((directory / "agent.yaml").read_text())
        domain = json.loads((directory / "domain_conditions.json").read_text())
        initial = (directory / "initial_policy.sha256").read_text().strip()
        assert len(initial) == 64
        assert (experiment["seed"], experiment["num_envs"], experiment["timesteps"]) == (seed, 4, timesteps)
        assert (experiment["score_version"], experiment["renderer"], experiment["optimizer"]) == (
            "square_depth_band_v2", "physx_surface", "adam",
        )
        assert experiment["domain_randomization"] and experiment["domain_yaw_range_deg"] == 12
        assert experiment["augmentation"]["mode"] == mode
        assert agent["agent"]["rollouts"] == 32 and agent["agent"]["learning_epochs"] == 5
        assert agent["agent"]["mini_batches"] == 8 and agent["trainer"]["timesteps"] == timesteps
        del agent["agent"]["experiment"]["directory"]
        comparable = (initial, domain["environments"], agent)
        if reference is None:
            reference = comparable
        assert comparable == reference, "paired initial policy, scene or agent settings differ"
        checkpoint = directory / "policy.pt"
        with checkpoint.open("rb") as stream:
            digest = file_digest(stream, "sha256").hexdigest()
        state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
        assert all(torch.isfinite(value).all() for value in state["policy"].values())
        optimizer_steps = {int(item["step"]) for item in state["optimizer"]["state"].values()}
        assert optimizer_steps == {iterations * 5 * 8}
        result[mode] = {"initial_policy_sha256": initial, "checkpoint_sha256": digest,
                        "optimizer_steps": sorted(optimizer_steps)}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--iterations", type=int, default=32)
    args = parser.parse_args()
    output = args.root / f"pair-{args.seed}.json"
    output.write_text(json.dumps(check(args.root, args.seed, args.iterations), indent=2, allow_nan=False) + "\n")
    print(output)
