"""Check that the locked Python environment can run the fruit task on CUDA."""

from importlib.metadata import version
from pathlib import Path
import platform

import gymnasium as gym
import torch
from torch.version import cuda

from . import TASK_ID
from .assets import BACKGROUND_USD, PLANT_USD, ROBOT_USD


def main() -> None:
    print(f"Python {platform.python_version()}; libc {' '.join(platform.libc_ver())}")
    for package in ("isaacsim", "isaaclab", "skrl", "torch"):
        print(f"{package} {version(package)}")
    spec = gym.spec(TASK_ID)
    for path in (BACKGROUND_USD, PLANT_USD, ROBOT_USD, Path(__file__).parent / "agents/skrl_ppo_cfg.yaml"):
        if not Path(path).is_file():
            raise FileNotFoundError(path)
    if not torch.cuda.is_available() or torch.ones(4, device="cuda").sum().item() != 4:
        raise RuntimeError("The PyTorch CUDA check failed.")
    print(f"CUDA {cuda} on {torch.cuda.get_device_name()}; {spec.id} registered")


if __name__ == "__main__":
    main()
