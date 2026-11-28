"""Compute one task reward and update each environment's visibility streak."""

import torch
from beartype import beartype
from jaxtyping import Bool, Float32, Int64, jaxtyped
from torch import Tensor

from .vision_utils import calculate_plant_mask


@jaxtyped(typechecker=beartype)
def compute_reward(
    target_mask: Float32[Tensor, "batch height width 1"],
    depth: Float32[Tensor, "batch height width 1"],
    actions: Float32[Tensor, "batch joints"],
    contact: Bool[Tensor, "batch"],
    visibility_streak: Int64[Tensor, "batch"],
    *,
    mask_size: int,
    sustained_steps: int,
) -> tuple[Float32[Tensor, "batch"], Int64[Tensor, "batch"]]:
    occluded = (target_mask * calculate_plant_mask(depth)).sum(dim=(1, 2, 3))
    visible = occluded <= 160
    streak = torch.where(visible, visibility_streak + 1, 0)
    occlusion_reward = (1 - occluded / (mask_size * mask_size)) * 10
    visibility_bonus = visible.float() * 3
    sustained_bonus = (streak >= sustained_steps).float() * 20
    action_penalty = actions.norm(dim=1) * -0.06 * visible
    contact_penalty = contact.float() * -5
    return contact_penalty + visibility_bonus + sustained_bonus + action_penalty + occlusion_reward, streak
