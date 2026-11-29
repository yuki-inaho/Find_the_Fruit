"""Feasible reward sets for a finite MDP with known deterministic transitions."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog


def _basis(transition: np.ndarray, initial: np.ndarray, discount: float) -> np.ndarray:
    if transition.ndim != 2 or not transition.size:
        raise ValueError("transition must have nonempty state and action axes")
    states = len(transition)
    if (
        transition.dtype.kind not in "iu"
        or (transition < 0).any()
        or (transition >= states).any()
    ):
        raise ValueError("transition contains an invalid state index")
    if (
        initial.shape != (states,)
        or not np.isfinite(initial).all()
        or (initial < 0).any()
    ):
        raise ValueError("initial distribution is invalid")
    if not 0 < discount < 1 or not np.isclose(initial.sum(), 1, rtol=0, atol=1e-9):
        raise ValueError(
            "expected normalized initial distribution and discount in (0, 1)"
        )
    return np.eye(states)[transition]


def discounted_occupancy(
    transition: np.ndarray,
    initial: np.ndarray,
    discount: float,
    policy: np.ndarray,
) -> np.ndarray:
    """Compute the normalized infinite-horizon state-action distribution."""
    destinations = _basis(transition, initial, discount)
    if (
        policy.shape != transition.shape
        or not np.isfinite(policy).all()
        or (policy < 0).any()
    ):
        raise ValueError("invalid policy probabilities")
    if not np.allclose(policy.sum(axis=1), 1, rtol=0, atol=1e-9):
        raise ValueError("policy probabilities must sum to one in each state")
    dynamics = np.einsum("sa,san->sn", policy, destinations)
    visitation = np.linalg.solve(
        np.eye(len(initial)) - discount * dynamics.T, (1 - discount) * initial
    )
    return (visitation[:, None] * policy).ravel()


@dataclass(frozen=True)
class BellmanFit:
    weights: np.ndarray
    reward: np.ndarray
    values: np.ndarray


def fit_reward(
    transition: np.ndarray,
    initial: np.ndarray,
    discount: float,
    features: np.ndarray,
    demonstrations: np.ndarray,
    epsilons: np.ndarray,
    baseline: np.ndarray,
) -> BellmanFit:
    """Maximize demo-minus-baseline return subject to Bellman and demo gap bounds.

    Identity features recover the paper's tabular reward simplex. Other
    nonnegative features restrict the search to their convex hull.
    """
    destinations = _basis(transition, initial, discount)
    states = len(initial)
    flow = (np.eye(states)[:, None, :] - discount * destinations).reshape(-1, states).T
    source = (1 - discount) * initial
    if features.ndim != 2 or features.shape[0] != transition.size or not features.size:
        raise ValueError("need at least one reward feature per state-action pair")
    if not np.isfinite(features).all() or (features < 0).any():
        raise ValueError("reward features must be finite and nonnegative")
    if (
        demonstrations.ndim != 2
        or not len(demonstrations)
        or demonstrations.shape[1] != transition.size
    ):
        raise ValueError("invalid demonstration occupancy dimensions")
    if baseline.shape != (transition.size,):
        raise ValueError("invalid baseline occupancy dimensions")
    occupancy = np.vstack([demonstrations, baseline])
    if (
        not np.isfinite(occupancy).all()
        or (occupancy < -1e-9).any()
        or not np.allclose(
            occupancy @ flow.T,
            source,
            rtol=0,
            atol=1e-9,
        )
    ):
        raise ValueError("occupancy does not satisfy discounted flow conservation")
    if (
        epsilons.shape != (len(demonstrations),)
        or not np.isfinite(epsilons).all()
        or (epsilons < 0).any()
    ):
        raise ValueError("each demonstration needs a finite nonnegative gap bound")

    objective = (demonstrations.mean(axis=0) - baseline) @ features
    width = len(objective)
    inequalities = np.vstack(
        [
            np.c_[features, -flow.T],
            np.c_[
                -demonstrations @ features,
                np.broadcast_to(source, (len(demonstrations), states)),
            ],
        ]
    )
    result = linprog(
        np.r_[-objective, np.zeros(states)],
        A_ub=inequalities,
        b_ub=np.r_[np.zeros(transition.size), epsilons],
        A_eq=np.array([np.r_[np.ones(width), np.zeros(states)]]),
        b_eq=[1.0],
        bounds=[(0, 1)] * width + [(None, None)] * states,
        method="highs",
    )
    if not result.success:
        raise ValueError(f"no feasible Bellman reward: {result.message}")
    weights = result.x[:width]
    return BellmanFit(
        weights, (features @ weights).reshape(transition.shape), result.x[width:]
    )
