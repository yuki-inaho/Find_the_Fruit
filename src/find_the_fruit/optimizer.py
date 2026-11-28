"""Connect AMUSE's parameter groups and checkpoint state to the PPO models."""

import itertools
from typing import Any

from torch import nn

from ._vendor.amuse import AMUSE


class PpoAmuse(AMUSE):
    """Record whether the saved model parameters are the training or averaged iterate."""

    def state_dict(self) -> dict[str, Any]:
        state = super().state_dict()
        state["train_mode"] = self.train_mode
        return state

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        train_mode = state_dict.get("train_mode")
        if not isinstance(train_mode, bool):
            raise ValueError("AMUSE checkpoint does not identify the saved iterate")
        super().load_state_dict(state_dict)
        self.train_mode = train_mode


def make_amuse(
    policy: nn.Module,
    value: nn.Module,
    *,
    muon_lr: float,
    auxiliary_lr: float,
    warmup_steps: int,
) -> PpoAmuse:
    policy_head = policy.get_submodule("policy_layer")
    value_head = value.get_submodule("value_layer")
    if not isinstance(policy_head, nn.Linear) or not isinstance(value_head, nn.Linear):
        raise ValueError("Expected linear skrl policy and value heads")

    head_weights = {id(policy_head.weight), id(value_head.weight)}
    # The shared skrl model can appear in both roles. Update each tensor only once.
    params = {
        id(param): param
        for param in itertools.chain(policy.parameters(), value.parameters())
        if param.requires_grad
    }
    hidden: list[nn.Parameter] = []
    auxiliary: list[nn.Parameter] = []
    for param_id, param in params.items():
        group = hidden if param.ndim >= 2 and param_id not in head_weights else auxiliary
        group.append(param)

    optimizer = PpoAmuse(
        [
            {"params": hidden, "lr": muon_lr, "use_muon": True, "aux_update_type": "adamw"},
            {"params": auxiliary, "lr": auxiliary_lr, "use_muon": False, "update_type": "adamw"},
        ],
        warmup_steps=warmup_steps,
    )
    optimizer.train()
    return optimizer
