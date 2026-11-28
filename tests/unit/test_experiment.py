import pytest
from hydra.errors import ConfigCompositionException

from find_the_fruit.experiment import load_experiment


def test_profiles_and_overrides_are_isolated() -> None:
    short = load_experiment("short", ["seed=17", "ppo.learning_rate=0.0001"])
    assert short.seed == 17
    assert short.num_envs == 4
    assert short.iterations == 4
    assert short.ppo.learning_rate == 0.0001
    assert short.logging.write_interval == 32
    default = load_experiment("train", [])
    assert default.seed is None
    assert default.num_envs is None
    assert default.ppo.learning_rate is None


@pytest.mark.parametrize("override", ["ppo.learn_rate=0.001", "seed=invalid"])
def test_schema_rejects_invalid_keys_or_types(override: str) -> None:
    with pytest.raises(ConfigCompositionException):
        load_experiment("train", [override])


@pytest.mark.parametrize("override", ["seed=-1", "iterations=0", "ppo.learning_rate=inf", "logging.write_interval=-1"])
def test_validation_rejects_invalid_ranges(override: str) -> None:
    with pytest.raises(ValueError):
        load_experiment("train", [override])
