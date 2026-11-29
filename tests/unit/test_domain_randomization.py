from find_the_fruit.domain_randomization import BACKGROUND_TEXTURES, sample_conditions
from find_the_fruit.experiment import load_experiment


def test_domain_demo_is_opt_in() -> None:
    assert not load_experiment("train", []).domain_randomization
    assert not load_experiment("short", []).domain_randomization
    assert load_experiment("domain_demo", []).domain_randomization


def test_scene_samples_are_seeded_per_environment() -> None:
    first = {index: sample_conditions(42, index) for index in range(8)}
    second = {index: sample_conditions(42, index) for index in reversed(range(8))}
    other = {index: sample_conditions(43, index) for index in range(8)}
    assert first == second
    assert first != other
    assert len(set(first.values())) == 8
    assert {row.background_texture for row in first.values()} == set(BACKGROUND_TEXTURES)
    assert len({row.leaf_color for row in first.values()}) == 2
    for row in first.values():
        assert 2200.0 <= row.light_intensity <= 3800.0
        assert -12.0 <= row.plant_yaw_deg <= 12.0
        assert 5e8 <= row.youngs_modulus_pa <= 8e8
        assert 700.0 <= row.effort_limit_nm <= 1000.0


def test_reset_and_camera_streams_are_independent() -> None:
    from find_the_fruit.domain_randomization import camera_noise_seed, sample_fruit

    first = sample_fruit(42, 0, 0, 2)
    assert first == sample_fruit(42, 0, 0, 2)
    assert first != sample_fruit(42, 0, 1, 2)
    assert first != sample_fruit(42, 1, 0, 2)
    goal_index, offsets_m = first
    assert goal_index in (0, 1) and len(offsets_m) == 2
    assert all(0 <= x <= 0.15 for x in offsets_m)
    seeds = [camera_noise_seed(42, env, trial, tick) for env in range(2)
             for trial in range(2) for tick in range(2)]
    assert len(set(seeds)) == 8


def test_policy_depth_noise_keeps_the_raw_depth_and_invalid_pixels() -> None:
    import torch

    from find_the_fruit.domain_randomization import add_policy_depth_noise
    from find_the_fruit.rewards import compute_reward

    raw = torch.tensor([0., -1., float("nan"), float("inf"), 0.1, 0.39, 0.5]).reshape(1, 1, -1, 1)
    before = raw.clone()
    policy_depth = add_policy_depth_noise(raw, 41)
    torch.testing.assert_close(raw, before, equal_nan=True, atol=0, rtol=0)
    torch.testing.assert_close(policy_depth[:, :, :4], raw[:, :, :4], equal_nan=True)
    torch.testing.assert_close(policy_depth, add_policy_depth_noise(raw, 41), equal_nan=True, atol=0, rtol=0)
    assert not torch.equal(policy_depth[:, :, 4:], raw[:, :, 4:])
    assert not torch.equal(policy_depth[:, :, 4:], add_policy_depth_noise(raw, 42)[:, :, 4:])

    args = (torch.zeros(1, 6), torch.zeros(1, dtype=torch.bool), torch.zeros(1, dtype=torch.long))
    mask = torch.ones_like(raw)
    score_before = compute_reward(mask, before, *args, mask_size=3, sustained_steps=10)
    score_after = compute_reward(mask, raw, *args, mask_size=3, sustained_steps=10)
    torch.testing.assert_close(score_before, score_after, atol=0, rtol=0)
