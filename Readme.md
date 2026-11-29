# 🍎 Find the Fruit

### Zero-Shot Sim2Real RL for Occlusion-Aware Plant Manipulation

> **Paper**: [Find the Fruit: Zero-Shot Sim2Real RL for Occlusion-Aware Plant Manipulation](https://arxiv.org/abs/2505.16547)  
> **Authors**: Nitesh Subedi, Hsin-Jung Yang, Devesh K. Jha, Soumik Sarkar  
> **arXiv**: [2505.16547](https://arxiv.org/abs/2505.16547)

---

## Overview

This package implements the **Find the Fruit** simulation environment — a GPU-accelerated Direct RL environment built on [NVIDIA Isaac Lab](https://github.com/isaac-sim/IsaacLab). A robotic arm learns to reposition plant stems and leaves to reveal occluded target fruit(s), trained entirely in simulation and transferred zero-shot to the real world.

Autonomous harvesting in open-field settings presents a complex manipulation problem. Plants exhibit significant structural variation (every plant is different), and target fruits are often heavily occluded by stems and leaves. This environment enables learning occlusion-aware manipulation policies that decouple **high-level kinematic planning** from **low-level compliant control**, simplifying sim-to-real transfer and allowing the learned policy to generalize across plants with different stiffness and morphology.

In real-world experiments with multiple plant setups, the system achieves up to **86.7% success** in exposing target fruits.

---

## Environment Details

| Property | Value |
|---|---|
| **Gym ID** | `Isaac-FindTheFruit-Direct-v0` |
| **Robot** | MyBuddy (left arm, 6 DoF) |
| **Simulator** | NVIDIA Isaac Sim (PhysX) |
| **RL Framework** | [SKRL](https://github.com/Toni-SM/skrl) (PPO) |
| **Episode Length** | 5.0 s |
| **Sim dt** | 1/60 s (decimation = 2) |
| **Num Envs (default)** | 50 |

### Robot Configuration

The environment uses the **MyBuddy** dual-arm robot (left arm only). Six joints are controlled via position targets:

| Joint | Name |
|---|---|
| Base rotation | `bc2bl` |
| Shoulder | `left_arm_j1` |
| Elbow | `left_arm_j2` |
| Wrist 1 | `left_arm_j3` |
| Wrist 2 | `left_arm_j4` |
| Wrist 3 | `left_arm_j5` |

### Action Space

- **Type**: `Box(-1, 1)` with shape `(6,)`
- Actions represent normalized joint velocity offsets scaled by `action_scale × dt`, applied as delta position targets on top of the current joint positions.

### Observation Space

| Key | Shape | Description |
|---|---|---|
| `joints` | `(6,)` | Current joint positions |
| `rgb` | `(256, 256, 5)` | Mean-subtracted RGB (3ch) + target fruit mask (1ch) + depth (1ch) |
| `ee_position` | `(3,)` | End-effector position relative to robot base |

### Scene

- **Plant**: Deformable-body USD model (`plant_v21.usd`) with PhysX soft-body simulation — stalks and sub-stalks are attached to the ground plane and respond to contact forces.
- **Goal Cubes**: Colored spheres representing target fruit positions, randomly repositioned each episode.
- **Camera**: 256×256 tiled RGB-D camera mounted overhead with pinhole projection.
- **Background**: USD backdrop with neutral coloring for clean segmentation.

---

## Reward Structure

The reward function encourages the robot to expose occluded fruits while minimizing unnecessary contact:

| Component | Description |
|---|---|
| **Occlusion reward** | `(1 − occluded_pixels / mask_area) × 10` — proportional to how much of the target fruit is visible |
| **Visibility bonus** | `+3.0` when occlusion pixels drop below threshold (160 px) |
| **Sustained detection** | `+20.0` for maintaining visibility for 10 consecutive steps |
| **Action penalty** | `-0.06 × ‖action‖` — encourages efficiency once fruit is visible |
| **Contact penalty** | `-5.0` on any link contact with the plant — discourages damaging collisions |

The episode terminates early upon sustained detection (success) or on contact (failure).

---

## Project Structure

```
src/find_the_fruit/
├── __init__.py              # Gym registration
├── env_cfg.py               # Environment, robot, and camera configuration
├── find_the_fruit_env.py    # Isaac Lab step and reset hooks
├── scene_builder.py         # USD scene and deformable plant attachments
├── vision_utils.py          # Camera projection, masks, and observations
├── rewards.py               # Visibility, contact, and action rewards
├── cli.py                   # Training arguments and Kit lifecycle
├── training.py              # PPO runner and experiment artifacts
├── experiment.py            # Hydra configuration schema
├── configs/                 # Training profiles
├── assets/                  # USD models and textures
└── agents/skrl_ppo_cfg.yaml  # PPO and model defaults
scripts/                     # Headless launcher and type-check setup
tests/unit/                  # CPU regressions for settings and tensor operations
tests/e2e/                   # Real GPU training and CLI regressions
docs/                        # Onboarding and experiment guide
```

---

## Getting Started

### Prerequisites

- Linux x86-64 with glibc 2.35 or newer, an NVIDIA RTX GPU, a CUDA 12.8-capable NVIDIA driver, and the NVIDIA Vulkan ICD.
- Git, [uv](https://docs.astral.sh/uv/), [Just](https://just.systems/), Bash, and GNU Coreutils.
- Network access to PyPI, NVIDIA, and PyTorch package indexes and the Isaac Sim asset server for the ground plane. The simulator wheels and package cache require tens of gigabytes of free space.

`uv.lock` pins Isaac Sim 5.1.0, Isaac Lab 2.3.2, PyTorch 2.7.0 with CUDA 12.8, and skrl 1.4.3 on Python 3.11. Isaac Sim 5.1 retains the PhysX deformable-body and attachment APIs used by the plant. See the [Isaac Lab installation guide](https://docs.nvidia.com/isaaclab/2.3/isaac-lab/local-installation) and the [Isaac Sim 6.0 migration guide](https://docs.isaacsim.omniverse.nvidia.com/latest/migration_guides/isaac_sim_6_0/core_api_to_core_experimental.html).

### Setup and smoke test

Run these commands from the repository root. The headless launcher accepts the NVIDIA Omniverse EULA through `OMNI_KIT_ACCEPT_EULA`.

```bash
just install
just doctor
just smoke
```

`just install` creates `.venv` from the lockfile. `just doctor` checks the installed versions, task registration, local asset files, and a CUDA computation. `just smoke` runs 32 vectorized steps with two instances of the fruit task, checks both RGB-D observations and a PPO parameter update, and saves `train.log`, `smoke.json`, and `policy.pt` in a new `.run-results/smoke.*` directory. The first launch can take several minutes while RTX shaders compile.

`background.usd` references `src/find_the_fruit/assets/textures/bushes.jpg`, which is absent from the repository. The smoke test runs with the included backdrop geometry and HDR lighting.

### Training

```bash
just train
just train --profile short --set seed=42
just train --profile short --set optimizer=amuse
```

`just train` runs the registered task headlessly with cameras enabled. It uses the scene settings and PPO hyperparameters below by default and saves the run configuration, TensorBoard logs, and final checkpoint under `.run-results/train.*`. Run `just train --help` for options.

Set `optimizer=amuse` through Hydra to use [AMUSE](https://github.com/kjeiun/amuse/tree/48922743b32f33f919ab54edde3dbad0d0ce2dc7) with the same PPO task. Use `--set amuse.muon_lr=0.0003` and `--set amuse.warmup_steps=128` to change the Muon rate or warmup. The auxiliary rate comes from `ppo.learning_rate`. Adam is the default. `just train-amuse` is shorthand for selecting AMUSE.

AMUSE saves training weights and optimizer state in `policy.pt`. A completed run also exports the averaged weights and preprocessors in `policy_eval.pt`.

Use `--profile domain_demo` to enable the experimental domain randomization. The settings, GPU probe, and report commands are documented in [DOMAIN_RANDOMIZATION.md](docs/DOMAIN_RANDOMIZATION.md).

### Development and experiment monitoring

```bash
just typecheck
just test
just test-e2e
just tensorboard
```

Use the [onboarding guide](docs/ONBOARDING.md) for setup and verification. The [experiment guide](docs/EXPERIMENTS.md) covers Hydra overrides, recorded settings, TensorBoard metrics, and a comparison across seeds.

### Key Training Hyperparameters (PPO)

| Parameter | Value |
|---|---|
| Rollout steps | 32 |
| Learning epochs | 5 |
| Mini-batches | 8 |
| Learning rate | 3e-4 (KL-adaptive) |
| Discount (γ) | 0.99 |
| GAE (λ) | 0.95 |
| Total timesteps | 400,000 |
| Gradient clip | 1.0 |

---

## Citation

If you find this code useful in your research, please cite:

```bibtex
@article{subedi2025findthefruit,
  title   = {Find the Fruit: Zero-Shot Sim2Real RL for Occlusion-Aware Plant Manipulation},
  author  = {Subedi, Nitesh and Yang, Hsin-Jung and Jha, Devesh K. and Sarkar, Soumik},
  journal = {arXiv preprint arXiv:2505.16547},
  year    = {2025},
  url     = {https://arxiv.org/abs/2505.16547}
}
```
