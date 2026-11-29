"""Check the empirical constraint intersection and baseline selection objective."""

import numpy as np
import pytest

from find_the_fruit.feasible_reward import solve


def test_imperfect_demonstrator_bound_changes_the_selected_reward() -> None:
    demos = np.array([[0.9, 0, 0, 0], [0.1, 0.8, 0, 0]])
    baseline = np.zeros(4)
    bounds = np.array([0.0, 0.1])
    weights = solve(demos, bounds, baseline, None)
    np.testing.assert_allclose(weights, [0.5625, 0.4375, 0, 0])
    returns = demos @ weights
    np.testing.assert_allclose(returns.max() - returns, bounds)
    with pytest.raises(ValueError, match="no feasible reward"):
        solve(demos, bounds, baseline, 0.6)


def test_observed_gap_does_not_bound_an_unobserved_policy() -> None:
    demos = np.array([[0.6, 0, 0, 0]])
    baseline = np.array([0.1, 0, 0, 0])
    weights = solve(demos, np.zeros(1), baseline, None)
    unobserved = np.array([1.0, 0, 0, 0])
    assert (unobserved - demos[0]) @ weights == pytest.approx(0.4)
