import pytest
import torch
from hydra.errors import MissingConfigException

from find_the_fruit.domain_randomization import add_policy_depth_noise, augment_policy_image
from find_the_fruit.experiment import load_experiment


def test_legacy_and_explicit_profiles() -> None:
    for profile, legacy in (("short", "none"), ("domain_demo", "depth_iid")):
        config = load_experiment(profile, [])
        assert config.augmentation.resolve(config.domain_randomization).mode == legacy
        for mode in ("none", "depth_iid", "depth_field", "rgb_contrast"):
            settings = load_experiment(profile, [f"augmentation={mode}"])
            assert settings.augmentation.resolve(settings.domain_randomization).mode == mode
    with pytest.raises(MissingConfigException):
        load_experiment("short", ["augmentation=missing"])


@pytest.mark.parametrize("bad", ["depth_std_m=-1", "depth_std_m=nan", "grid_spacing_px=0", "contrast_radius=1.5"])
def test_invalid_augmentation_rejected(bad: str) -> None:
    with pytest.raises(ValueError):
        load_experiment("short", [f"augmentation.{bad}"])


@pytest.mark.parametrize("mode", ["none", "depth_iid", "depth_field", "rgb_contrast"])
def test_seeded_policy_channels(mode: str) -> None:
    config = load_experiment("short", [f"augmentation={mode}"]).augmentation
    frame = torch.linspace(-0.5, 0.5, 64 * 64 * 5).reshape(64, 64, 5)
    frame[..., 4] = 0.45
    frame[0, :, 4] = 0
    frame[1, :, 4] = float("inf")
    original = frame.clone()
    result = augment_policy_image(frame, config, 123)
    assert torch.equal(frame, original)
    assert torch.equal(augment_policy_image(frame, config, 123), result)
    assert torch.equal(result[..., 3], original[..., 3])
    assert torch.equal(result[:2, :, 4], original[:2, :, 4])
    assert torch.equal(result[..., :3], frame[..., :3]) == (mode != "rgb_contrast")
    assert torch.equal(result[..., 4], frame[..., 4]) == (mode in ("none", "rgb_contrast"))
    assert torch.equal(augment_policy_image(frame, config, 234), result) == (mode == "none")
    if mode == "depth_iid":
        assert torch.equal(result[..., 4:5], add_policy_depth_noise(frame[..., 4:5], 123))
    if mode.startswith("depth_"):
        err = result[2:, :, 4] - original[2:, :, 4]
        rho = torch.corrcoef(torch.stack([err[:, 1:].flatten(), err[:, :-1].flatten()]))[0, 1]
        if mode == "depth_field":
            assert rho > 0.80
        else:
            assert abs(rho) < 0.05


def test_visibility_uses_same_ray_depth_and_rejects_incomplete_silhouette() -> None:
    import numpy as np
    from find_the_fruit.robot_bench.scoring import silhouette_counts

    target = np.full((5, 5), np.inf, np.float32)
    target[1:4, 1:4] = 0.5
    scene = target.copy()
    scene[1, 1:4] = 0.3
    assert silhouette_counts(scene, target) == (6, 9, True)
    scene[3, 2] = np.inf
    assert silhouette_counts(scene, target) == (5, 9, False)
    target[0, 2] = 0.5
    assert not silhouette_counts(target, target)[2]
    target[:] = np.inf
    assert silhouette_counts(scene, target) == (0, 0, False)


@pytest.mark.parametrize(("mode", "amplitude"), [
    ("depth_iid", "depth_std_m"),
    ("depth_field", "depth_std_m"),
    ("rgb_contrast", "contrast_radius"),
])
def test_hydra_zero_amplitude_is_an_identity(mode: str, amplitude: str) -> None:
    config = load_experiment("short", [f"augmentation={mode}", f"augmentation.{amplitude}=0"]).augmentation
    image = torch.full((16, 16, 5), 0.3)
    assert torch.equal(augment_policy_image(image, config, 123), image)
