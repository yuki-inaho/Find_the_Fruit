"""Fit a linear reward from finite, matched robot benchmark rollouts."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np

FEATURES = ("visibility", "held", "negative_action_rms", "negative_contact")


def load_weights(path: Path) -> tuple[tuple[float, ...], dict[str, Any]]:
    artifact = json.loads(path.read_text())
    if artifact["version"] != 1 or artifact["features"] != list(FEATURES):
        raise ValueError("unsupported reward artifact")
    weights = np.asarray(artifact["weights"], dtype=float)
    if weights.shape != (len(FEATURES),) or not np.isfinite(weights).all():
        raise ValueError("reward weights must be a finite vector")
    if (weights < 0).any() or not np.isclose(weights.sum(), 1):
        raise ValueError("reward weights must be nonnegative and sum to one")
    return tuple(weights.tolist()), artifact


def occupancy(directory: Path, discount: float, hold_steps: int) -> tuple[np.ndarray, dict[str, Any]]:
    manifest = json.loads((directory / "episode.json").read_text())
    if (manifest["status"], manifest["format_version"], manifest["score_version"]) != (
        "complete", 1, "guarded_depth_band_v1"
    ):
        raise ValueError(f"{directory}: expected a completed v1 scored episode")
    ticks = manifest["ticks"]
    if not isinstance(ticks, int) or ticks < 1:
        raise ValueError(f"{directory}: empty episode")
    total = np.zeros(len(FEATURES))
    with h5py.File(directory / "trajectory.h5", "r") as trajectory:
        transitions = trajectory["transitions"]
        if len(transitions) != ticks:
            raise ValueError(f"{directory}: transition count differs from manifest")
        for tick in range(ticks):
            transition = transitions[f"{tick:06d}"]
            action = transition["action_normalized"][:]
            visibility = float(transition.attrs.get("visibility", 0.0))
            if action.shape != (6,) or not np.isfinite(action).all() or (np.abs(action) > 1).any():
                raise ValueError(f"{directory}: invalid action at tick {tick}")
            if not 0 <= visibility <= 1:
                raise ValueError(f"{directory}: invalid visibility at tick {tick}")
            features = [
                visibility,
                float(transition.attrs["visibility_streak"] >= hold_steps),
                -float(np.sqrt(np.mean(action**2))),
                -float(transition.attrs["contact"]),
            ]
            total += (1 - discount) * discount**tick * np.asarray(features)
    return total, manifest


def solve(
    demonstrators: np.ndarray, bounds: np.ndarray, baseline: np.ndarray, minimum_gap: float | None,
) -> np.ndarray:
    from scipy.optimize import linprog

    # In the finite comparison pool every candidate must be within epsilon of
    # each demonstration, in the direction candidate return minus demo return.
    candidates = np.vstack((demonstrators, baseline))
    differences = (candidates[None, :, :] - demonstrators[:, None, :]).reshape(-1, len(FEATURES))
    contrast = demonstrators.mean(axis=0) - baseline
    limits = np.repeat(bounds, len(candidates))
    if minimum_gap is not None:
        differences = np.vstack((differences, -contrast))
        limits = np.r_[limits, -minimum_gap]
    solution = linprog(
        -contrast,
        A_ub=differences,
        b_ub=limits,
        A_eq=np.ones((1, len(FEATURES))),
        b_eq=[1.0],
        bounds=(0, 1),
        method="highs",
    )
    if not solution.success:
        raise ValueError(f"no feasible reward: {solution.message}")
    return solution.x


def fit(specification: Path) -> dict[str, Any]:
    spec = json.loads(specification.read_text())
    discount = float(spec["discount"])
    hold_steps = spec["hold_steps"]
    minimum_gap = float(spec["minimum_baseline_gap"]) if "minimum_baseline_gap" in spec else None
    demos = spec["demonstrators"]
    if not (0 < discount < 1 and type(hold_steps) is int and hold_steps > 0):
        raise ValueError("expected discount in (0, 1) and positive integer hold_steps")
    if not demos or (minimum_gap is not None and not 0 <= minimum_gap <= 2):
        raise ValueError("expected a demonstration and an optional baseline gap in [0, 2]")
    bounds = np.asarray([item["epsilon"] for item in demos], dtype=float)
    if bounds.shape != (len(demos),) or not np.isfinite(bounds).all() or (bounds < 0).any():
        raise ValueError("each demonstrator needs a finite, nonnegative epsilon")

    paths = [(specification.parent / item["episode"]).resolve() for item in [*demos, spec["baseline"]]]
    if len(set(paths)) != len(paths):
        raise ValueError("each rollout must use a distinct episode directory")
    data = [occupancy(path, discount, hold_steps) for path in paths]
    # Restrict comparisons to a matched reset seed and task configuration.
    keys = ("seed", "scene_sha256", "control_dt_s", "score_version", "task", "instruction")
    renderer = data[0][1].get("renderer", "rtx")
    for _, manifest in data[1:]:
        if manifest.get("renderer", "rtx") != renderer:
            raise ValueError("comparison episodes must use the same renderer")
        if any(manifest[key] != data[0][1][key] for key in keys):
            raise ValueError("comparison episodes must share the reset seed, scene and scoring setup")

    estimates = np.stack([estimate for estimate, _ in data])
    weights = solve(estimates[:-1], bounds, estimates[-1], minimum_gap)
    returns = estimates @ weights
    return {
        "version": 1,
        "features": list(FEATURES),
        "renderer": renderer,
        "weights": weights.tolist(),
        "hold_steps": hold_steps,
        "discount": discount,
        "minimum_baseline_gap": minimum_gap,
        "baseline_gap": float(returns[:-1].mean() - returns[-1]),
        "demonstrator_epsilons": bounds.tolist(),
        "comparison_pool_gaps": (returns.max() - returns[:-1]).tolist(),
        "episodes": [
            {
                "episode": str(path),
                "source": item["source"],
                "goal_reached": manifest["goal_reached"],
                "trajectory_sha256": trajectory_digest(path),
                "discounted_features": estimate.tolist(),
            }
            for path, item, (estimate, manifest) in zip(paths, [*demos, spec["baseline"]], data, strict=True)
        ],
    }


def trajectory_digest(path: Path) -> str:
    with (path / "trajectory.h5").open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("specification", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        artifact = fit(args.specification)
        with args.output.open("x") as stream:
            json.dump(artifact, stream, indent=2, allow_nan=False)
            stream.write("\n")
    except (KeyError, TypeError, ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
