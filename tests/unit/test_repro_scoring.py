"""Regression tests for the audited square-depth scoring contract."""

import pytest
import torch

from find_the_fruit.rewards import compute_audit_reward
from find_the_fruit.vision_utils import create_audit_masks


@pytest.mark.parametrize("missing", ["depth", "region"])
def test_invalid_observation_does_not_count_as_visible(missing: str) -> None:
    mask = torch.ones((1, 40, 40, 1))
    depth = torch.full_like(mask, 0.5)
    if missing == "depth":
        depth.zero_()
    else:
        mask.zero_()
    reward, streak = compute_audit_reward(
        mask, depth, torch.zeros((1, 6)), torch.tensor([False]), torch.tensor([9]),
        mask_size=40, sustained_steps=10,
    )
    assert streak.item() == 0
    assert reward.item() == 0


def test_audit_region_exact_size_edges_and_outside() -> None:
    centers = torch.tensor([[128., 128.], [0., 128.], [255., 128.], [-100., 128.], [float("nan"), 1.]])
    masks = create_audit_masks((256, 256), centers, 40)
    assert masks.sum(dim=(1, 2)).tolist() == [1600, 800, 840, 0, 0]
    assert masks[0, 108:148, 108:148].all()


@pytest.mark.parametrize(("occluded", "expected"), [(160, 10), (161, 0)])
def test_audit_visibility_threshold(occluded: int, expected: int) -> None:
    mask = torch.ones((1, 40, 40, 1))
    depth = torch.full_like(mask, 0.5)
    depth.flatten()[:occluded] = 0.2
    _, streak = compute_audit_reward(
        mask, depth, torch.zeros((1, 6)), torch.tensor([False]), torch.tensor([9]),
        mask_size=40, sustained_steps=10,
    )
    assert streak.item() == expected


def test_audit_partial_depth_missing_resets_streak() -> None:
    mask = torch.ones((1, 40, 40, 1))
    depth = torch.full_like(mask, 0.5)
    depth[0, 0, 0, 0] = float("nan")
    reward, streak = compute_audit_reward(
        mask, depth, torch.zeros((1, 6)), torch.tensor([False]), torch.tensor([9]),
        mask_size=40, sustained_steps=10,
    )
    assert reward.item() == 0 and streak.item() == 0


def test_audit_clipped_region_uses_nominal_area() -> None:
    mask = torch.zeros((1, 40, 40, 1))
    mask[:, :, :20, :] = 1
    depth = torch.full_like(mask, 0.5)
    reward, streak = compute_audit_reward(
        mask, depth, torch.zeros((1, 6)), torch.tensor([False]), torch.tensor([9]),
        mask_size=40, sustained_steps=10,
    )
    assert streak.item() == 0
    assert reward.item() == 5


def test_audit_contact_resets_streak() -> None:
    mask = torch.ones((1, 40, 40, 1))
    depth = torch.full_like(mask, 0.5)
    _, streak = compute_audit_reward(
        mask, depth, torch.zeros((1, 6)), torch.tensor([True]), torch.tensor([9]),
        mask_size=40, sustained_steps=10,
    )
    assert streak.item() == 0


def test_audit_projection_rejects_behind_and_clipped_points() -> None:
    from find_the_fruit.vision_utils import project_audit_masks

    projection = torch.tensor([[[100., 0., 128., 0.], [0., 100., 128., 0.], [0., 0., 1., 0.]]])
    points = torch.tensor([[[0., 0., 1.], [0., 0., -1.], [0., 0., 0.], [0., 0., 11.]]])
    masks = project_audit_masks(projection, points, (256, 256), 40, near=0.076, far=10.)
    assert masks.shape == (1, 256, 256, 4)
    assert masks.sum((1, 2)).tolist() == [[1600, 0, 0, 0]]


def test_audit_profile_is_explicit_and_legacy_is_preserved() -> None:
    from find_the_fruit.experiment import load_experiment

    audit = load_experiment("audit_sim", [])
    assert audit.score_version == "square_depth_band_v2"
    assert audit.domain_randomization
    assert audit.augmentation.mode == "none"
    assert load_experiment("domain_demo", []).score_version == "legacy"


def test_repeated_tick_is_scored_once_and_reset_is_per_environment() -> None:
    from find_the_fruit.rewards import AuditScoreCache

    cache = AuditScoreCache(2, torch.device("cpu"))
    mask = torch.ones((2, 40, 40, 1))
    depth = torch.full_like(mask, 0.5)
    actions = torch.zeros((2, 6))
    contact = torch.zeros(2, dtype=torch.bool)
    tick = torch.ones(2, dtype=torch.long)
    cache.update(tick, mask, depth, actions, contact, near=.076, far=10.)
    first = cache.reward.clone()
    assert cache.streak.tolist() == [1, 1]
    depth[0] = 0.2
    cache.update(tick, mask, depth, actions, contact, near=.076, far=10.)
    assert cache.streak.tolist() == [1, 1]
    torch.testing.assert_close(cache.reward, first)
    cache.reset(torch.tensor([0]))
    assert cache.streak.tolist() == [0, 1]
    cache.update(torch.tensor([1, 2]), mask, depth, actions, contact, near=.076, far=10.)
    assert cache.streak.tolist() == [0, 2]


def test_audit_policy_mask_setting_is_explicit() -> None:
    from find_the_fruit.experiment import load_experiment

    assert load_experiment("audit_sim", []).policy_mask_mode == "oracle"
    assert load_experiment("audit_sim", ["policy_mask_mode=none"]).policy_mask_mode == "none"
    with pytest.raises(ValueError):
        load_experiment("audit_sim", ["policy_mask_mode=invalid"])


def test_audit_score_uses_raw_depth_despite_policy_augmentation() -> None:
    from find_the_fruit.domain_randomization import augment_policy_image
    from find_the_fruit.experiment import load_experiment

    raw = torch.full((40, 40, 1), 0.5)
    image = torch.cat((torch.zeros((40, 40, 3)), torch.ones((40, 40, 1)), raw), dim=-1)
    original = raw.clone()
    config = load_experiment("audit_sim", ["augmentation=depth_iid"]).augmentation
    noisy = augment_policy_image(image, config, 42)
    assert not torch.equal(noisy[..., 4:], raw)
    assert torch.equal(raw, original)
    args = (torch.ones((1, 40, 40, 1)), raw[None], torch.zeros((1, 6)),
            torch.tensor([False]), torch.tensor([9]))
    first = compute_audit_reward(*args, mask_size=40, sustained_steps=10)
    second = compute_audit_reward(*args, mask_size=40, sustained_steps=10)
    torch.testing.assert_close(first[0], second[0], atol=0, rtol=0)
    torch.testing.assert_close(first[1], second[1], atol=0, rtol=0)


def test_audit_projection_respects_camera_pose_and_rectangular_images() -> None:
    from find_the_fruit.vision_utils import audit_camera_projection, project_audit_masks

    angle = torch.tensor(0.5).sqrt()
    orientation = torch.tensor([[angle, 0.0, 0.0, angle]])
    intrinsics = torch.tensor([[[100., 0., 128.], [0., 100., 64.], [0., 0., 1.]]])
    projection = audit_camera_projection(intrinsics, orientation, torch.tensor([[2., 3., 4.]]))
    positions = torch.tensor([[[2., 4., 6.]]])
    mask = project_audit_masks(projection, positions, (128, 256), 40, near=.076, far=10.)
    assert mask.shape == (1, 128, 256, 1)
    assert mask.sum().item() == 1600
    y, x = torch.where(mask[0, :, :, 0] > 0)
    assert abs((x.min() + x.max()).item() / 2 - 177.5) <= 1
    assert abs((y.min() + y.max()).item() / 2 - 63.5) <= 1


def test_initial_tick_is_never_counted_as_a_successful_update() -> None:
    from find_the_fruit.rewards import AuditScoreCache

    cache = AuditScoreCache(1, "cpu")
    mask = torch.ones((1, 40, 40, 1))
    depth = torch.full_like(mask, .5)
    cache.update(torch.tensor([0]), mask, depth, torch.zeros((1, 6)), torch.tensor([False]), near=.076, far=10.)
    assert cache.streak.item() == 0
    assert cache.reward.item() == 0
    cache.update(torch.tensor([1]), mask, depth, torch.zeros((1, 6)), torch.tensor([False]), near=.076, far=10.)
    assert cache.streak.item() == 1
    assert cache.reward.item() == 13


def test_audit_pixel_counts_preserve_invalid_information() -> None:
    from find_the_fruit.rewards import audit_visibility

    mask = torch.ones((1, 2, 3, 1))
    depth = torch.tensor([0.1, 0.4, 0.5, 0.0, float("inf"), 11.0]).reshape_as(mask)
    visible, area, invalid = audit_visibility(mask, depth, near=.076, far=10.)
    assert visible.tolist() == [1]
    assert area.tolist() == [6]
    assert invalid.tolist() == [3]


def test_zero_depth_is_invalid_even_with_zero_near_clip() -> None:
    from find_the_fruit.rewards import audit_visibility

    mask = torch.ones((1, 1, 1, 1))
    depth = torch.zeros_like(mask)
    visible, area, invalid = audit_visibility(mask, depth, near=0.0, far=10.)
    assert visible.item() == 0 and area.item() == 1 and invalid.item() == 1


def test_zero_optical_depth_is_not_projected_with_zero_near_clip() -> None:
    from find_the_fruit.vision_utils import project_audit_masks

    projection = torch.tensor([[[100., 0., 128., 0.], [0., 100., 128., 0.], [0., 0., 1., 0.]]])
    points = torch.tensor([[[1., 0., 0.]]])
    mask = project_audit_masks(projection, points, (256, 256), 40, near=0., far=10.)
    assert mask.sum().item() == 0


def test_plant_yaw_range_is_explicit_and_seeded() -> None:
    from find_the_fruit.domain_randomization import sample_conditions
    from find_the_fruit.experiment import load_experiment

    assert load_experiment("audit_sim", []).domain_yaw_range_deg == 12.
    assert load_experiment("audit_sim", ["domain_yaw_range_deg=180"]).domain_yaw_range_deg == 180.
    with pytest.raises(ValueError):
        load_experiment("audit_sim", ["domain_yaw_range_deg=181"])
    values = [sample_conditions(seed, 0, yaw_range_deg=180).plant_yaw_deg for seed in range(10)]
    assert all(-180 <= value <= 180 for value in values)
    assert any(abs(value) > 12 for value in values)
    assert values == [sample_conditions(seed, 0, yaw_range_deg=180).plant_yaw_deg for seed in range(10)]
