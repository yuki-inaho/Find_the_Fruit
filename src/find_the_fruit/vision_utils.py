# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tensor operations for camera projection and policy observations."""

import torch
import torch.nn.functional as F  # noqa: F401 (retained for downstream callers)
from beartype import beartype
from jaxtyping import Float, Float32, UInt8, jaxtyped
from torch import Tensor


def quaternion_to_rotation_matrix(quat: Float[Tensor, "4"] | Float[Tensor, "batch 4"]) -> Float[Tensor, "batch 3 3"]:
    """Convert wxyz quaternions to rotation matrices, with one row per camera."""
    quat = quat.reshape(-1, 4)
    quat = quat / quat.norm(dim=1, keepdim=True)
    w, x, y, z = quat.unbind(dim=1)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return torch.stack(
        (
            1 - 2 * (yy + zz), 2 * (xy - wz), 2 * (xz + wy),
            2 * (xy + wz), 1 - 2 * (xx + zz), 2 * (yz - wx),
            2 * (xz - wy), 2 * (yz + wx), 1 - 2 * (xx + yy),
        ),
        dim=1,
    ).reshape(-1, 3, 3)


def camera_projection(
    intrinsics: Float[Tensor, "batch 3 3"],
    orientation: Float[Tensor, "batch 4"],
    position: Float[Tensor, "batch 3"],
) -> Float[Tensor, "batch 3 4"]:
    rotation = quaternion_to_rotation_matrix(orientation)
    translation = -rotation @ position.unsqueeze(-1)
    return intrinsics @ torch.cat((rotation, translation), dim=2)


def create_batched_masks(
    image_size: tuple[int, int],
    cube_pixel_locations: Float[Tensor, "batch 2"],
    n: int,
) -> Float32[Tensor, "batch height width"]:
    """Build clipped masks from (x, y) centers using the original inclusive endpoints."""
    height, width = image_size
    x, y = cube_pixel_locations.unbind(dim=1)
    half = n // 2
    x0, x1 = (x - half).clamp(0, width - 1).long(), (x + half + 1).clamp(0, width).long()
    y0, y1 = (y - half).clamp(0, height - 1).long(), (y + half + 1).clamp(0, height).long()
    columns = torch.arange(width, device=x.device)
    rows = torch.arange(height, device=y.device)
    in_x = (columns >= x0[:, None]) & (columns < x1[:, None])
    in_y = (rows >= y0[:, None]) & (rows < y1[:, None])
    valid = torch.isfinite(cube_pixel_locations).all(dim=1)
    return (in_y.unsqueeze(2) & in_x.unsqueeze(1) & valid[:, None, None]).float()


@jaxtyped(typechecker=beartype)
def project_goal_masks(
    projection: Float32[Tensor, "batch 3 4"],
    positions: Float32[Tensor, "batch goals 3"],
    image_size: tuple[int, int],
    mask_size: int,
) -> Float32[Tensor, "batch {image_size[0]} {image_size[1]} goals"]:
    homogeneous = torch.cat((positions, torch.ones_like(positions[..., :1])), dim=-1)
    projected = homogeneous @ projection.transpose(1, 2)
    pixels = projected[..., :2] / projected[..., 2:]
    masks = create_batched_masks(image_size, pixels.flatten(0, 1), mask_size)
    return masks.unflatten(0, positions.shape[:2]).flip(-1).permute(0, 2, 3, 1)


@jaxtyped(typechecker=beartype)
def policy_image(
    rgb: UInt8[Tensor, "batch height width 3"],
    target_mask: Float32[Tensor, "batch height width 1"],
    depth: Float32[Tensor, "batch height width 1"],
) -> Float32[Tensor, "batch height width 5"]:
    rgb_float = rgb.float() / 255.0
    centered_rgb = rgb_float - rgb_float.mean(dim=(1, 2), keepdim=True)
    return torch.cat((centered_rgb, target_mask, depth), dim=-1)


@torch.jit.script
def calculate_plant_mask(depth_obs: Tensor) -> Tensor:
    """Select pixels whose depth is in the plant's 0.1–0.4 m band."""
    return ((depth_obs >= 0.1) & (depth_obs <= 0.4)).float()


def create_audit_masks(image_size: tuple[int, int], centers: Tensor, size: int) -> Tensor:
    """Construct square regions using half-open bounds and clip them to the image."""
    if size <= 0:
        raise ValueError("size must be positive")
    height, width = image_size
    finite = torch.isfinite(centers).all(dim=1)
    safe_centers = torch.where(finite[:, None], centers, torch.zeros_like(centers))
    x, y = torch.floor(safe_centers).unbind(dim=1)
    x0, y0 = x - size // 2, y - size // 2
    columns = torch.arange(width, device=centers.device)
    rows = torch.arange(height, device=centers.device)
    in_x = (columns >= x0[:, None]) & (columns < x0[:, None] + size)
    in_y = (rows >= y0[:, None]) & (rows < y0[:, None] + size)
    return (in_y[:, :, None] & in_x[:, None, :] & finite[:, None, None]).float()


def project_audit_masks(
    projection: Tensor,
    positions: Tensor,
    image_size: tuple[int, int],
    size: int,
    *,
    near: float,
    far: float,
) -> Tensor:
    """Project world points with a world-to-optical matrix; reject out-of-range depths."""
    homogeneous = torch.cat((positions, torch.ones_like(positions[..., :1])), dim=-1)
    projected = homogeneous @ projection.transpose(1, 2)
    depth = projected[..., 2]
    valid = torch.isfinite(projected).all(dim=-1) & (depth > 0) & (depth >= near) & (depth <= far)
    safe_depth = torch.where(valid, depth, torch.ones_like(depth))
    pixels = projected[..., :2] / safe_depth[..., None]
    pixels = torch.where(valid[..., None], pixels, torch.full_like(pixels, float("nan")))
    masks = create_audit_masks(image_size, pixels.flatten(0, 1), size)
    return masks.unflatten(0, positions.shape[:2]).permute(0, 2, 3, 1)



def audit_camera_projection(intrinsics: Tensor, orientation: Tensor, position: Tensor) -> Tensor:
    """Return the world-to-optical projection for a camera-to-world quaternion."""
    rotation = quaternion_to_rotation_matrix(orientation).transpose(1, 2)
    translation = -rotation @ position.unsqueeze(-1)
    return intrinsics @ torch.cat((rotation, translation), dim=2)
