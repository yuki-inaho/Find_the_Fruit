"""Seeded parameters for the opt-in domain-randomization experiment."""

from dataclasses import dataclass
from math import ceil

import numpy as np
import torch
from torch import Tensor
from torch.nn.functional import interpolate

from .experiment import AugmentationConfig

BACKGROUND_TEXTURES = ("Mossy Ground_basecolor.jpg", "sakura_bark_diff_4k.jpg")
LEAF_COLORS = ((0.21, 0.42, 0.12), (0.32, 0.37, 0.11))
DEPTH_STD_M = AugmentationConfig().depth_std_m


@dataclass(frozen=True)
class DomainConditions:
    light_intensity: float
    background_texture: str
    leaf_color: tuple[float, float, float]
    plant_yaw_deg: float
    youngs_modulus_pa: float
    effort_limit_nm: float


def sample_conditions(seed: int, env_id: int, *, yaw_range_deg: float = 12.0) -> DomainConditions:
    """Draw scene parameters once, with a stream dedicated to this environment."""
    if not np.isfinite(yaw_range_deg) or not 0 <= yaw_range_deg <= 180:
        raise ValueError("yaw_range_deg must be between 0 and 180")
    rng = np.random.default_rng(np.random.SeedSequence([seed, env_id, 0]))
    return DomainConditions(
        light_intensity=float(rng.uniform(2200.0, 3800.0)),
        background_texture=BACKGROUND_TEXTURES[int(rng.integers(len(BACKGROUND_TEXTURES)))],
        leaf_color=LEAF_COLORS[int(rng.integers(len(LEAF_COLORS)))],
        plant_yaw_deg=float(rng.uniform(-yaw_range_deg, yaw_range_deg)),
        youngs_modulus_pa=float(rng.uniform(5e8, 8e8)),
        effort_limit_nm=float(rng.uniform(700.0, 1000.0)),
    )


def sample_fruit(seed: int, env_id: int, episode: int, count: int) -> tuple[int, tuple[float, ...]]:
    """Choose the target and placement from an independent stream on each reset."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, env_id, 1, episode]))
    return int(rng.integers(count)), tuple(float(x) for x in rng.uniform(0.0, 0.15, count))


def camera_noise_seed(seed: int, env_id: int, episode: int, tick: int) -> int:
    sequence = np.random.SeedSequence([seed, env_id, 2, episode, tick])
    return int(sequence.generate_state(1, dtype=np.uint64)[0])


def add_policy_depth_noise(depth_m: Tensor, seed: int, std_m: float = DEPTH_STD_M) -> Tensor:
    """Perturb only measured depths, preserving missing data and the input tensor."""
    rng = torch.Generator(device=depth_m.device).manual_seed(seed)
    noise = torch.randn(depth_m.shape, dtype=depth_m.dtype, device=depth_m.device, generator=rng)
    valid = torch.isfinite(depth_m) & (depth_m > 0)
    noisy = (depth_m + noise * std_m).clamp_min(torch.finfo(depth_m.dtype).tiny)
    return torch.where(valid, noisy, depth_m)


def augment_policy_image(image: Tensor, config: AugmentationConfig, seed: int) -> Tensor:
    """Transform one centered RGB / privileged mask / optical depth policy frame (H,W,5)."""
    if config.mode == "none":
        return image
    result = image.clone()
    depth = image[..., 4:5]
    if config.mode == "depth_iid":
        result[..., 4:5] = add_policy_depth_noise(depth, seed, config.depth_std_m)
        return result

    rng = torch.Generator(device=image.device).manual_seed(seed)
    if config.mode == "rgb_contrast":
        gain = 1 + (2 * torch.rand((), generator=rng, device=image.device) - 1) * config.contrast_radius
        result[..., :3] = (image[..., :3] * gain).clamp(-1, 1)
    elif config.mode == "depth_field":
        h, w = image.shape[:2]
        grid_shape = (1, 1, ceil(h / config.grid_spacing_px), ceil(w / config.grid_spacing_px))
        grid = torch.randn(grid_shape, generator=rng, dtype=image.dtype, device=image.device)
        field = interpolate(grid, size=(h, w), mode="bilinear", align_corners=False)[0, 0, :, :, None]
        tiny = torch.finfo(image.dtype).tiny
        field = field / field.square().mean().sqrt().clamp_min(tiny)
        valid = torch.isfinite(depth) & (depth > 0)
        result[..., 4:5] = torch.where(valid, (depth + config.depth_std_m * field).clamp_min(tiny), depth)
    else:
        raise ValueError(f"expected resolved augmentation mode, got {config.mode!r}")
    return result
