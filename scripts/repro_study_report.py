"""Recompute all held-out trials and apply the predeclared augmentation rule."""

import argparse
from collections import Counter
from hashlib import file_digest, sha256
import json
from pathlib import Path
from typing import TypedDict

import numpy as np

from find_the_fruit.robot_bench.scoring import silhouette_counts

class ArmStats(TypedDict):
    total: int
    outcomes: dict[str, int]
    success_by_group: dict[str, int]
    unknown: int
    unknown_by_group: dict[str, int]
    contact_certain: int
    contact_possible: int
    contact_repetitions: int


TRAIN_SEEDS = (42, 43, 44, 45, 46)
MODES = ("none", "rgb_contrast")


def validate_initial_group(initial: dict, group: str) -> None:
    area, visible = initial["area"], initial["visible"]
    assert area > 0 and 0 <= visible <= area and initial["fraction"] == visible / area
    observed = "low" if 2 * visible < area else "middle" if 10 * visible < 9 * area else "high"
    assert observed == group
    if group in ("low", "middle"):
        assert initial["without_plant_valid"] and initial["without_plant_area"] == area
        assert 10 * initial["without_plant_visible"] >= 9 * area


def verify_case(path: Path, expected: dict, group: str, checkpoint_hash: str | None, manifest_hash: str, baseline_hash: str, baseline_path: Path, repeat_index: int) -> dict:
    record = json.loads(path.with_suffix(".json").read_text())
    rows = record["rows"]
    assert record["case_id"] == expected["id"] and record["group"] == group
    assert record["renderer"] == "physx_surface" and record["score_version"] == "square_depth_band_v2"
    assert record["process_isolation"] == "fresh_kit_single_pair"
    assert isinstance(record["process_pid"], int) and record["process_pid"] > 0
    assert record["policy_mask"] == "zero_before_scaler" and record["evaluation_augmentation"] == "none"
    assert record["checkpoint_sha256"] == checkpoint_hash and record["horizon"] == 150
    assert record["manifest_sha256"] == manifest_hash
    assert record["baseline_sha256"] == baseline_hash
    assert record["repeat_index"] == repeat_index
    assert [row["tick"] for row in rows] == list(range(len(rows)))
    assert 2 <= len(rows) <= 151
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as arrays, np.load(baseline_path, allow_pickle=False) as baseline:
        scene = arrays["scene_depth_m"]
        target = arrays["isolated_target_depth_m"]
        assert scene.shape == target.shape == (len(rows), 256, 256)
        clear = arrays["without_plant_depth_m"]
        assert clear.shape == (256, 256)
        clear_visible, clear_area, clear_valid = silhouette_counts(clear, target[0])
        initial = record["initial"]
        assert (clear_visible, clear_area, clear_valid) == (
            initial["without_plant_visible"], initial["without_plant_area"], initial["without_plant_valid"]
        )
        for part in range(7):
            for kind in ("position", "velocity"):
                state = arrays[f"part{part}_{kind}"]
                assert np.isfinite(state).all()
                offset = 0 if kind == "position" else 3
                np.testing.assert_allclose(state, baseline[f"part{part}_state"][expected["env"], :, offset:offset + 3], atol=1e-6, rtol=0)
            surface = np.ascontiguousarray(baseline[f"part{part}_surface"][expected["env"]])
            assert record["initial"]["surface_sha256"][part] == sha256(surface.tobytes()).hexdigest()
        streak = 0
        invalid_frames = 0
        for tick, (row, depth, isolated) in enumerate(zip(rows, scene, target, strict=True)):
            visible, area, valid = silhouette_counts(depth, isolated)
            assert (row["visible"], row["area"], row["usable"]) == (visible, area, valid)
            if not valid:
                invalid_frames += 1
            if tick:
                action = np.asarray(row["action"])
                assert action.shape == (6,) and np.isfinite(action).all() and (np.abs(action) <= 1).all()
                if checkpoint_hash is None:
                    assert not action.any()
                audit = row["audit"]
                assert audit["tick"] == tick and audit["env_id"] == expected["env"]
                assert audit["target_id"] == expected["target"]
            else:
                assert row["action"] is None and row["audit"] is None
            streak = streak + 1 if tick and valid and visible >= .9 * area and not row["contact"] else 0
            reason = None
            if row["contact"]:
                reason = "contact"
            elif streak >= 10:
                reason = "held"
            elif row["terminated"]:
                reason = "native_termination"
            elif row["truncated"]:
                reason = "native_timeout"
            elif tick == 150:
                reason = "horizon"
            assert row["streak"] == streak and row["outcome"] == reason
            assert (reason is not None) == (tick == len(rows) - 1)
    initial = record["initial"]
    validate_initial_group(initial, group)
    assert initial["screen_visible"] == expected["visible"] and initial["screen_area"] == expected["area"]
    np.testing.assert_allclose(initial["joints_rad"], expected["joints_rad"], atol=1e-5, rtol=0)
    np.testing.assert_allclose(initial["fruit_local_m"], expected["fruit_local_m"], atol=1e-5, rtol=0)
    assert rows[0]["visible"] == initial["visible"] and rows[0]["area"] == initial["area"]
    assert record["initial"]["fraction"] == rows[0]["visible"] / rows[0]["area"]
    reason = rows[-1]["outcome"]
    assert reason != "native_termination"
    unknown = reason in ("horizon", "native_timeout") and invalid_frames > 0
    return {
        "id": expected["id"], "group": group, "outcome": reason, "ticks": len(rows) - 1,
        "invalid_frames": invalid_frames, "unknown": unknown, "initial": initial, "process_pid": record["process_pid"],
    }


def classify_repetitions(rows: list[dict]) -> tuple[str, bool, bool]:
    if len(rows) != 3:
        raise ValueError("exactly three independent repetitions are required")
    contacts = [row["outcome"] == "contact" for row in rows]
    held = [row["outcome"] == "held" for row in rows]
    if any(row["unknown"] for row in rows) or (any(held) and not all(held)):
        outcome = "unknown"
    else:
        outcome = "held" if all(held) else "failed"
    return outcome, all(contacts), any(contacts)


def summarize(manifest_path: Path, results: Path, training: Path) -> dict:
    with manifest_path.open("rb") as stream:
        manifest_hash = file_digest(stream, "sha256").hexdigest()
    manifest = json.loads(manifest_path.read_text())
    selected = [(group, row) for group, rows in manifest["groups"].items() for row in rows]
    assert len(selected) == 48 and len({row["id"] for _, row in selected}) == 48
    baseline_hashes = {}
    for seed in sorted({row["seed"] for _, row in selected}):
        with (results / "baselines" / f"{seed}.npz").open("rb") as stream:
            baseline_hashes[seed] = file_digest(stream, "sha256").hexdigest()
    cases: dict[str, list[dict]] = {}
    hashes: dict[str, str | None] = {"hold": None}
    for seed in TRAIN_SEEDS:
        for mode in MODES:
            arm = f"train-{seed}-{mode}"
            with (training / arm / "policy.pt").open("rb") as stream:
                hashes[arm] = file_digest(stream, "sha256").hexdigest()
    for arm, checkpoint in hashes.items():
        records: list[dict] = []
        for seed in sorted({row["seed"] for _, row in selected}):
            assert (results / arm / f"{seed}.exit").read_text().strip() == "0"
        for group, row in selected:
            repetitions = []
            for repeat in range(3):
                path = results / arm / str(row["seed"]) / f"repeat-{repeat}" / f'case-{row["episode"]:04d}-{row["env"]}'
                repetitions.append(verify_case(path, row, group, checkpoint, manifest_hash,
                                              baseline_hashes[row["seed"]], results / "baselines" / f'{row["seed"]}.npz', repeat))
            assert len({r["process_pid"] for r in repetitions}) == 3
            for current in repetitions[1:]:
                np.testing.assert_allclose(current["initial"]["all_joints_rad"],
                                           repetitions[0]["initial"]["all_joints_rad"], atol=1e-5, rtol=0)
                for field in ("visible", "area"):
                    assert current["initial"][field] == repetitions[0]["initial"][field]
            outcome, contact_certain, contact_possible = classify_repetitions(repetitions)
            records.append({"id": row["id"], "group": group, "outcome": outcome, "unknown": outcome == "unknown",
                            "contact_certain": contact_certain, "contact_possible": contact_possible,
                            "contact_repetitions": sum(r["outcome"] == "contact" for r in repetitions),
                            "repetitions": repetitions})
        assert len(records) == 48
        if arm != "hold":
            for (_, expected), current, reference in zip(selected, records, cases["hold"], strict=True):
                for current_repeat, reference_repeat in zip(current["repetitions"], reference["repetitions"], strict=True):
                    np.testing.assert_allclose(current_repeat["initial"]["all_joints_rad"],
                                               reference_repeat["initial"]["all_joints_rad"], atol=1e-5, rtol=0)
                    for field in ("visible", "area"):
                        assert current_repeat["initial"][field] == reference_repeat["initial"][field]
        cases[arm] = records

    stats: dict[str, ArmStats] = {}
    for arm, rows in cases.items():
        stats[arm] = {
            "total": len(rows), "outcomes": dict(Counter(row["outcome"] for row in rows)),
            "success_by_group": {group: sum(row["outcome"] == "held" and row["group"] == group for row in rows)
                                 for group in ("low", "middle", "high")},
            "unknown": sum(row["unknown"] for row in rows),
            "unknown_by_group": {group: sum(row["unknown"] and row["group"] == group for row in rows)
                                 for group in ("low", "middle", "high")},
            "contact_certain": sum(row["contact_certain"] for row in rows),
            "contact_possible": sum(row["contact_possible"] for row in rows),
            "contact_repetitions": sum(row["contact_repetitions"] for row in rows),
        }
    decision = decide(stats)
    return {
        "manifest_sha256": manifest_hash, "baseline_sha256": baseline_hashes, "checkpoint_sha256": hashes, "stats": stats, "cases": cases,
        "comparison": decision,
    }


def decide(stats: dict[str, ArmStats]) -> dict:
    """Evaluate the frozen rule and bound the effect of unknown outcomes."""
    deltas, lower_deltas, upper_deltas = [], [], []
    rgb_success = rgb_unknown = base_high = base_high_unknown = 0
    rgb_high = rgb_high_unknown = 0
    rgb_contacts = base_contacts = rgb_contact_certain = base_contact_certain = 0
    rgb_contact_possible = base_contact_possible = 0
    for seed in TRAIN_SEEDS:
        base, rgb = stats[f"train-{seed}-none"], stats[f"train-{seed}-rgb_contrast"]
        b = base["success_by_group"]["low"] + base["success_by_group"]["middle"]
        r = rgb["success_by_group"]["low"] + rgb["success_by_group"]["middle"]
        bu = base["unknown_by_group"]["low"] + base["unknown_by_group"]["middle"]
        ru = rgb["unknown_by_group"]["low"] + rgb["unknown_by_group"]["middle"]
        deltas.append(r - b)
        lower_deltas.append(r - b - bu)
        upper_deltas.append(r + ru - b)
        rgb_success += r
        rgb_unknown += ru
        rgb_high += rgb["success_by_group"]["high"]
        rgb_high_unknown += rgb["unknown_by_group"]["high"]
        base_high += base["success_by_group"]["high"]
        base_high_unknown += base["unknown_by_group"]["high"]
        rgb_contacts += rgb["contact_repetitions"]
        base_contacts += base["contact_repetitions"]
        rgb_contact_certain += rgb["contact_certain"]
        base_contact_certain += base["contact_certain"]
        rgb_contact_possible += rgb["contact_possible"]
        base_contact_possible += base["contact_possible"]
    hold = stats["hold"]
    hold_success = hold["success_by_group"]["low"] + hold["success_by_group"]["middle"]
    hold_unknown = hold["unknown_by_group"]["low"] + hold["unknown_by_group"]["middle"]

    def checks(delta: list[int], rgb_count: int, hold_count: int, rgb_high_count: int,
               base_high_count: int, rgb_contact_count: int, base_contact_count: int) -> dict[str, bool]:
        return {
            "mean_delta_at_least_10pp": sum(delta) >= 16,
            "positive_at_least_four_seeds": sum(value > 0 for value in delta) >= 4,
            "rgb_beats_hold": rgb_count > hold_count * len(TRAIN_SEEDS),
            "high_visibility_not_lower": rgb_high_count >= base_high_count,
            "contact_not_higher": rgb_contact_count <= base_contact_count,
        }

    point = checks(deltas, rgb_success, hold_success, rgb_high, base_high, rgb_contacts, base_contacts)
    lower = checks(lower_deltas, rgb_success, hold_success + hold_unknown, rgb_high, base_high + base_high_unknown,
                   rgb_contact_possible, base_contact_certain)
    upper = checks(upper_deltas, rgb_success + rgb_unknown, hold_success, rgb_high + rgb_high_unknown, base_high,
                   rgb_contact_certain, base_contact_possible)
    conclusion = "adopt_rgb" if all(lower.values()) else "keep_none"
    certainty = "determinate" if all(lower.values()) or not all(upper.values()) else "indeterminate"
    return {
        "occluded_seed_differences": [value / 32 for value in deltas],
        "mean_difference": sum(deltas) / 160,
        "mean_difference_lower": sum(lower_deltas) / 160,
        "mean_difference_upper": sum(upper_deltas) / 160,
        "hold_occluded_successes": hold_success,
        "point_checks": point, "conservative_checks": lower, "optimistic_checks": upper,
        "decision": conclusion, "certainty": certainty,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.write_text(json.dumps(summarize(args.manifest, args.results, args.training),
                                      indent=2, allow_nan=False) + "\n")
    print(args.output)
