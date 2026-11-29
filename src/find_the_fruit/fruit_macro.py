"""Two-decision fruit task derived from four measured PhysX trajectories."""

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import product

import numpy as np

from .bellman_reward import discounted_occupancy

CHOICES = ("hold", "sweep")
COMMANDS = ([0.0] * 6, [1.0, 0.5, 0.5, 0.5, 0.5, 0.0])
BLOCK_TICKS = 6
DISCOUNT = 0.9
ROUTES = tuple(product(range(len(CHOICES)), repeat=2))
TERMINAL = 3


@dataclass(frozen=True)
class FruitMacroMDP:
    transition: np.ndarray
    features: np.ndarray

    @classmethod
    def from_routes(cls, trials: dict[str, dict]) -> "FruitMacroMDP":
        transition = np.array(
            [[1, 2], [TERMINAL, TERMINAL], [TERMINAL, TERMINAL], [TERMINAL, TERMINAL]]
        )
        features = np.zeros((*transition.shape, 2))
        for first, second in ROUTES:
            route = trials[f"{first}{second}"]
            streak = min(route["max_streak"], route["hold_steps"]) / route["hold_steps"]
            features[1 + first, second] = [streak, float(route["goal_reached"])]
        for first in range(len(CHOICES)):
            siblings = [trials[f"{first}{second}"] for second in range(len(CHOICES))]
            if any(len(trial["choices"]) != 2 for trial in siblings):
                # Both routes share an outcome if the first block ended the episode.
                if any(len(trial["choices"]) != 1 for trial in siblings):
                    raise ValueError(
                        "first-block termination was inconsistent across shared prefixes"
                    )
                if not np.array_equal(*features[1 + first]):
                    raise ValueError(
                        "first-block reward was inconsistent across shared prefixes"
                    )
                transition[0, first] = TERMINAL
                features[0, first] = features[1 + first, 0]
                features[1 + first] = 0
        return cls(transition, features.reshape(-1, 2))

    @property
    def initial(self) -> np.ndarray:
        return np.eye(len(self.transition))[0]

    def occupancy(self, route: Sequence[int]) -> np.ndarray:
        policy = np.zeros(len(self.transition), dtype=int)
        state = 0
        for action in route:
            if state == TERMINAL:
                break
            policy[state] = action
            state = int(self.transition[state, action])
        if state != TERMINAL:
            raise ValueError("the demonstration did not complete both decisions")
        return discounted_occupancy(
            self.transition, self.initial, DISCOUNT, np.eye(len(CHOICES))[policy]
        )

    def route(self, policy: np.ndarray) -> tuple[int, int]:
        first = int(policy[0])
        return first, int(policy[1 + first])


def q_learning(
    transition: np.ndarray, reward: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Learn with sampled transitions and immediate inferred rewards."""
    rng = np.random.default_rng(42)
    q = np.zeros_like(reward)
    visits = np.zeros_like(transition)
    for _ in range(1000):
        state = 0
        while state != TERMINAL:
            action = (
                int(rng.integers(len(CHOICES)))
                if rng.random() < 0.25
                else int(q[state].argmax())
            )
            successor = int(transition[state, action])
            target = reward[state, action] + DISCOUNT * q[successor].max()
            q[state, action] += 0.2 * (target - q[state, action])
            visits[state, action] += 1
            state = successor
    return q, visits
