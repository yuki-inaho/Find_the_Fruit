"""Verify that the paired-training audit catches mismatched initial weights."""

import json
from pathlib import Path
import runpy

import pytest
import torch
import yaml


@pytest.mark.parametrize("iterations", [32, 128])
def test_paired_training_rejects_a_different_initial_policy(tmp_path: Path, iterations: int) -> None:
    source = Path(__file__).resolve().parents[2] / "scripts" / "repro_check_training.py"
    check = runpy.run_path(str(source))["check"]
    for mode in ("none", "rgb_contrast"):
        name = f"train-42-{mode}"
        directory = tmp_path / name
        directory.mkdir()
        (tmp_path / f"{name}.exit").write_text("0\n")
        (directory / "initial_policy.sha256").write_text("a" * 64 + "\n")
        (directory / "experiment.yaml").write_text(yaml.safe_dump({
            "seed": 42, "num_envs": 4, "timesteps": iterations * 32, "score_version": "square_depth_band_v2",
            "renderer": "physx_surface", "optimizer": "adam", "domain_randomization": True,
            "domain_yaw_range_deg": 12., "augmentation": {"mode": mode},
        }))
        (directory / "agent.yaml").write_text(yaml.safe_dump({
            "agent": {"rollouts": 32, "learning_epochs": 5, "mini_batches": 8,
                      "experiment": {"directory": str(directory)}},
            "trainer": {"timesteps": iterations * 32},
        }))
        (directory / "domain_conditions.json").write_text(json.dumps({"environments": [{"seed": 42}]}))
        torch.save({"policy": {"weight": torch.ones(2)}, "optimizer": {"state": {0: {"step": iterations * 40}}}},
                   directory / "policy.pt")
    assert set(check(tmp_path, 42, iterations)) == {"none", "rgb_contrast"}
    (tmp_path / "train-42-rgb_contrast" / "initial_policy.sha256").write_text("b" * 64 + "\n")
    with pytest.raises(AssertionError, match="initial policy"):
        check(tmp_path, 42, iterations)


def test_training_runner_preserves_incomplete_run(tmp_path: Path) -> None:
    import hashlib
    import subprocess

    source = tmp_path / 'source.txt'
    source.write_text('source')
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    (tmp_path / 'source.sha256').write_text(f'{digest}  {source}\n')
    directory = tmp_path / 'train-42-none'
    directory.mkdir()
    marker = directory / 'partial-checkpoint'
    marker.write_text('preserve')
    script = Path(__file__).resolve().parents[2] / 'scripts' / 'repro_train_study.sh'
    run = subprocess.run(['bash', str(script), str(tmp_path)], capture_output=True, text=True, check=False)
    assert run.returncode != 0
    assert 'is incomplete' in run.stderr
    assert marker.read_text() == 'preserve'
    source.write_text('changed')
    run = subprocess.run(['bash', str(script), str(tmp_path)], capture_output=True, text=True, check=False)
    assert run.returncode != 0
    assert 'FAILED' in (tmp_path / 'source-verify.log').read_text()
    assert marker.read_text() == 'preserve'
