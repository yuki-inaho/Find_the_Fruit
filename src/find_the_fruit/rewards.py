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


def audit_visibility(target_mask: Tensor, depth: Tensor, *, near: float, far: float) -> tuple[Tensor, Tensor, Tensor]:
    """Return visible, in-frame, and invalid depth pixel counts for each square region."""
    region = target_mask > 0.5
    valid_depth = torch.isfinite(depth) & (depth > 0) & (depth >= near) & (depth <= far)
    dims = (1, 2, 3)
    area = region.sum(dim=dims)
    invalid = (region & ~valid_depth).sum(dim=dims)
    occluded = (region & valid_depth & (depth >= 0.1) & (depth <= 0.4)).sum(dim=dims)
    return area - invalid - occluded, area, invalid


def compute_audit_reward(
    target_mask: Tensor,
    depth: Tensor,
    actions: Tensor,
    contact: Tensor,
    visibility_streak: Tensor,
    *,
    mask_size: int,
    sustained_steps: int,
    near: float = 0.076,
    far: float = 10.0,
) -> tuple[Tensor, Tensor]:
    """Score valid depth against the nominal square area without treating missing pixels as visible."""
    visible_pixels, area, invalid_pixels = audit_visibility(target_mask, depth, near=near, far=far)
    valid = (area > 0) & (invalid_pixels == 0)
    fraction = visible_pixels / (mask_size * mask_size)
    visible = valid & (fraction >= 0.9) & ~contact
    streak = torch.where(visible, visibility_streak + 1, 0)
    visibility_reward = torch.where(valid, fraction * 10, 0.0)
    visibility_bonus = visible.float() * 3
    sustained_bonus = (streak >= sustained_steps).float() * 20
    action_penalty = actions.norm(dim=1) * -0.06 * visible
    contact_penalty = contact.float() * -5
    return visibility_reward + visibility_bonus + sustained_bonus + action_penalty + contact_penalty, streak


class AuditScoreCache:
    """Keep one score per environment and control tick until that environment resets."""

    def __init__(self, num_envs: int, device: torch.device | str) -> None:
        self.tick = torch.full((num_envs,), -1, dtype=torch.long, device=device)
        self.streak = torch.zeros((num_envs,), dtype=torch.long, device=device)
        self.reward = torch.zeros((num_envs,), dtype=torch.float32, device=device)
        self.visible_pixels = torch.zeros((num_envs,), dtype=torch.long, device=device)
        self.area = torch.zeros_like(self.visible_pixels)
        self.invalid_pixels = torch.zeros_like(self.visible_pixels)

    def reset(self, indices: Tensor) -> None:
        self.tick[indices] = -1
        self.streak[indices] = 0
        self.reward[indices] = 0
        self.visible_pixels[indices] = 0
        self.area[indices] = 0
        self.invalid_pixels[indices] = 0

    def update(
        self,
        tick: Tensor,
        mask: Tensor,
        depth: Tensor,
        actions: Tensor,
        contact: Tensor,
        *,
        near: float,
        far: float,
        mask_size: int = 40,
        sustained_steps: int = 10,
    ) -> None:
        new_tick = (tick > 0) & (tick != self.tick)
        reward, streak = compute_audit_reward(
            mask, depth, actions, contact, self.streak, mask_size=mask_size,
            sustained_steps=sustained_steps, near=near, far=far,
        )
        visible_pixels, area, invalid = audit_visibility(mask, depth, near=near, far=far)
        self.visible_pixels = torch.where(new_tick, visible_pixels, self.visible_pixels)
        self.area = torch.where(new_tick, area, self.area)
        self.invalid_pixels = torch.where(new_tick, invalid, self.invalid_pixels)
        self.reward = torch.where(new_tick, reward, self.reward)
        self.streak = torch.where(new_tick, streak, self.streak)
        self.tick = tick.clone()
