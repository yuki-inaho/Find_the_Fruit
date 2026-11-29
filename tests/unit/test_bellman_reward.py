from itertools import product

import numpy as np
import pytest
from scipy.optimize import linprog

from find_the_fruit.bellman_reward import discounted_occupancy, fit_reward

TRANSITION = np.array([[0, 0, 1], [0, 1, 2], [1, 2, 2]])
INITIAL = np.array([0.0, 1.0, 0.0])
GAMMA = 0.9


def occupancy(actions):
    return discounted_occupancy(TRANSITION, INITIAL, GAMMA, np.eye(3)[list(actions)])


def test_bellman_matches_all_stationary_policy_constraints():
    demos = np.stack([occupancy((2, 0, 1)), occupancy((2, 2, 1))])
    baseline = occupancy((1, 0, 1))
    epsilons = np.array([0.51, 0.01])
    objective = demos.mean(axis=0) - baseline
    candidates = np.stack(
        [occupancy(actions) for actions in product(range(3), repeat=3)]
    )
    differences = candidates[None, :, :] - demos[:, None, :]
    enumerated = linprog(
        -objective,
        A_ub=differences.reshape(-1, 9),
        b_ub=np.repeat(epsilons, len(candidates)),
        A_eq=np.ones((1, 9)),
        b_eq=[1],
        bounds=(0, 1),
    )
    assert enumerated.success
    fitted = fit_reward(
        TRANSITION, INITIAL, GAMMA, np.eye(9), demos, epsilons, baseline
    )
    assert objective @ fitted.weights == pytest.approx(-enumerated.fun, abs=1e-9)
    q = fitted.reward + GAMMA * fitted.values[TRANSITION]
    assert (q <= fitted.values[:, None] + 1e-9).all()

    hidden_reward = np.eye(9)[0]  # Left at the left boundary.
    measured = np.vstack([demos, baseline]) @ hidden_reward
    true = candidates @ hidden_reward
    assert measured.max() - measured[:2] == pytest.approx([0, 0])
    assert true.max() - measured[:2] == pytest.approx([0.9, 0.9])


def test_impossible_occupancy_rejected():
    baseline = occupancy((1, 0, 1))
    with pytest.raises(ValueError, match="occupancy"):
        fit_reward(
            TRANSITION,
            INITIAL,
            GAMMA,
            np.eye(9),
            np.zeros((1, 9)),
            np.array([0.01]),
            baseline,
        )
