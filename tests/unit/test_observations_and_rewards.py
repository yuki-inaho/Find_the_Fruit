import pytest
import torch
from jaxtyping import TypeCheckError

from find_the_fruit.rewards import compute_reward
from find_the_fruit.vision_utils import camera_projection, policy_image, project_goal_masks


def test_projection_keeps_height_width_and_goal_axes() -> None:
    projection = camera_projection(torch.eye(3)[None], torch.tensor([[1.0, 0, 0, 0]]), torch.zeros(1, 3))
    positions = torch.tensor([[[0.0, 2.0, 1.0], [5.0, 1.0, 1.0], [0.0, 0.0, 0.0]]])
    masks = project_goal_masks(projection, positions, (4, 8), 1)
    assert masks.shape == (1, 4, 8, 3)
    assert masks[0, 2, 7, 0].item() == 1
    assert masks[0, 1, 2, 1].item() == 1
    assert masks.sum().item() == 2


def test_policy_image_enforces_rgb_dtype_and_matching_dimensions() -> None:
    rgb = torch.zeros((2, 4, 8, 3), dtype=torch.uint8)
    rgb[:, 0, 0, :] = 255
    mask = torch.zeros(2, 4, 8, 1)
    depth = torch.ones_like(mask)
    result = policy_image(rgb, mask, depth)
    assert result.shape == (2, 4, 8, 5)
    torch.testing.assert_close(result[..., :3].mean(dim=(1, 2)), torch.zeros(2, 3))
    torch.testing.assert_close(result[..., 4:], depth)
    with pytest.raises(TypeCheckError):
        policy_image(rgb.float(), mask, depth)
    with pytest.raises(TypeCheckError):
        policy_image(rgb, mask[:, :, :4], depth)


def test_visibility_streak_and_rewards_are_per_environment() -> None:
    mask = torch.ones(2, 20, 20, 1)
    depth = torch.stack((torch.zeros_like(mask[0]), torch.full_like(mask[0], 0.2)))
    actions = torch.zeros(2, 6)
    contact = torch.tensor([False, True])
    reward, streak = compute_reward(
        mask, depth, actions, contact, torch.tensor([9, 6]), mask_size=20, sustained_steps=10,
    )
    torch.testing.assert_close(streak, torch.tensor([10, 0]))
    torch.testing.assert_close(reward, torch.tensor([33.0, -5.0]))
