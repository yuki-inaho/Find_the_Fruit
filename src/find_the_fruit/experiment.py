"""Compose and validate training settings without starting Isaac Sim."""

from dataclasses import dataclass, field
from typing import cast

from hydra import compose, initialize_config_module
from hydra.core.config_store import ConfigStore
from omegaconf import OmegaConf


@dataclass
class PpoOverrides:
    rollouts: int | None = None
    learning_epochs: int | None = None
    mini_batches: int | None = None
    learning_rate: float | None = None
    discount_factor: float | None = None


@dataclass
class AmuseSettings:
    muon_lr: float = 3e-4
    warmup_steps: int = 128


@dataclass
class LoggingOverrides:
    write_interval: int | None = None
    checkpoint_interval: int | None = None


@dataclass
class ExperimentConfig:
    num_envs: int | None = None
    iterations: int | None = None
    seed: int | None = None
    optimizer: str = "adam"
    ppo: PpoOverrides = field(default_factory=PpoOverrides)
    amuse: AmuseSettings = field(default_factory=AmuseSettings)
    logging: LoggingOverrides = field(default_factory=LoggingOverrides)

    def validate(self) -> None:
        if self.optimizer not in ("adam", "amuse"):
            raise ValueError("optimizer must be 'adam' or 'amuse'")
        if not 0 < self.amuse.muon_lr < float("inf"):
            raise ValueError("amuse.muon_lr must be finite and positive")
        if self.amuse.warmup_steps < 1:
            raise ValueError("amuse.warmup_steps must be a positive integer")
        for name, value in (
            ("num_envs", self.num_envs),
            ("iterations", self.iterations),
            ("ppo.rollouts", self.ppo.rollouts),
            ("ppo.learning_epochs", self.ppo.learning_epochs),
            ("ppo.mini_batches", self.ppo.mini_batches),
        ):
            if value is not None and value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.seed is not None and not 0 <= self.seed < 2**32:
            raise ValueError("seed must be in [0, 2**32)")
        if self.ppo.learning_rate is not None and not 0 < self.ppo.learning_rate < float("inf"):
            raise ValueError("ppo.learning_rate must be finite and positive")
        if self.ppo.discount_factor is not None and not 0 <= self.ppo.discount_factor <= 1:
            raise ValueError("ppo.discount_factor must be in [0, 1]")
        for name, value in (
            ("logging.write_interval", self.logging.write_interval),
            ("logging.checkpoint_interval", self.logging.checkpoint_interval),
        ):
            if value is not None and value < 0:
                raise ValueError(f"{name} must be non-negative")


ConfigStore.instance().store(name="training_schema", node=ExperimentConfig)


def load_experiment(profile: str, overrides: list[str]) -> ExperimentConfig:
    """Load a packaged YAML profile and apply Hydra's key=value overrides."""
    with initialize_config_module(config_module="find_the_fruit.configs", version_base="1.3"):
        config = compose(config_name=profile, overrides=overrides)
    result = cast(ExperimentConfig, OmegaConf.to_object(config))
    result.validate()
    return result
