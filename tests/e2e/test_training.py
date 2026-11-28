"""Exercise the public training commands with real CUDA physics and cameras."""

import json
import math
from pathlib import Path
import subprocess

import torch
import yaml
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

ROOT = Path(__file__).resolve().parents[2]


def run_just(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["timeout", "--kill-after=15s", "630s", "just", *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def verify_checkpoint(path: Path, updates: int) -> None:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    policy = checkpoint["policy"]
    assert policy and all(torch.isfinite(weight).all() for weight in policy.values())
    optimizer_state = checkpoint["optimizer"]["state"]
    assert optimizer_state
    assert {int(state["step"]) for state in optimizer_state.values()} == {updates}


def test_training_smoke() -> None:
    run = run_just("smoke")
    assert run.returncode == 0, (run.stdout + run.stderr)[-8000:]
    result_path = next(line.removeprefix("Smoke results: ") for line in run.stdout.splitlines()
                       if line.startswith("Smoke results: "))
    output = ROOT / result_path
    summary = json.loads((output / "smoke.json").read_text())

    assert summary["task"] == "Isaac-FindTheFruit-Direct-v0"
    assert summary["environments"] == 2
    assert summary["steps"] == 32
    assert summary["observation_shape"] == [2, 256, 256, 5]
    assert 0 < summary["max_parameter_delta"] < math.inf
    assert "Training smoke passed" in (output / "train.log").read_text()
    verify_checkpoint(output / "policy.pt", updates=40)

    events = EventAccumulator(str(output / "skrl")).Reload()
    for tag in ("Loss / Policy loss", "Loss / Value loss"):
        (measurement,) = events.Scalars(tag)
        assert measurement.step == 32
        assert math.isfinite(measurement.value)


def test_train_with_overrides(tmp_path: Path) -> None:
    output = tmp_path / "run with spaces"
    output.mkdir()
    run = run_just("train", "--num-envs", "1", "--iterations", "1", "--seed", "17", "--output", str(output))
    assert run.returncode == 0, (run.stdout + run.stderr)[-8000:]
    assert "Number of environments: 1" in run.stdout
    assert "Environment seed      : 17" in run.stdout
    config = yaml.safe_load((output / "agent.yaml").read_text())
    assert config["seed"] == 17
    assert config["trainer"]["timesteps"] == 32
    verify_checkpoint(output / "policy.pt", updates=40)


def test_train_rejects_non_empty_output(tmp_path: Path) -> None:
    existing = tmp_path / "policy.pt"
    existing.write_text("existing checkpoint")
    run = run_just("train", "--output", str(tmp_path))
    assert run.returncode == 2
    assert "--output must be an existing empty directory" in run.stderr
    assert existing.read_text() == "existing checkpoint"
