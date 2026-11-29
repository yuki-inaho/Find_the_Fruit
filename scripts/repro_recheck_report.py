"""Recompute the 36 fixed-scene evaluation cases from their saved depth images."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from augmentation_report import trial_outcomes

ARMS = (
    "hold", "train-42-none", "train-42-depth_iid", "train-42-depth_field", "train-42-rgb_contrast",
    "train-43-none", "train-43-depth_iid", "train-43-depth_field", "train-43-rgb_contrast",
)


def report(root: Path, previous: Path) -> dict:
    cases = {arm: [] for arm in ARMS}
    maximum_initial_error = {"fruit_local_m": 0.0, "joints_rad": 0.0}
    pixel_differences = []
    for seed in (101, 102):
        reference = None
        for arm in ARMS:
            name = f"eval-{seed}-{arm}"
            assert int((root / f"{name}.exit").read_text()) == 0
            observed, outcomes = trial_outcomes(root / name)
            baseline, old_outcomes = trial_outcomes(previous / name)
            assert observed["score_version"] == "square_depth_band_v2"
            assert observed["square_success_terminates"] is False
            assert observed["seed"] == seed
            assert observed["checkpoint_sha256"] == baseline["checkpoint_sha256"]
            assert observed["initial"]["scene"] == baseline["initial"]["scene"]
            assert observed["initial"]["target"] == baseline["initial"]["target"]
            if reference is None:
                reference = observed["initial"]
            for key in ("fruit_local_m", "joints_rad"):
                delta = np.max(np.abs(np.asarray(observed["initial"][key]) - baseline["initial"][key]))
                paired_delta = np.max(np.abs(np.asarray(observed["initial"][key]) - reference[key]))
                maximum_initial_error[key] = max(maximum_initial_error[key], float(delta), float(paired_delta))
                assert delta <= 1e-5 and paired_delta <= 1e-5
            for old, current in zip(old_outcomes, outcomes, strict=True):
                pixel_differences.append({
                    "seed": seed, "arm": arm, "env": current["env"],
                    "visible": current["initial_visible"] - old["initial_visible"],
                    "area": current["initial_area"] - old["initial_area"],
                })
                assert current["outcome"] != "native_termination"
                cases[arm].append({"seed": seed, **current})
            for row in observed["rows"]:
                if row["tick"] == 0:
                    assert row["audit"] is None
                    continue
                audit = row["audit"]
                assert audit["env_id"] == row["env"] and audit["tick"] == row["tick"]
                assert audit["episode_id"] == 0 and audit["target_generation"] == 0
                assert row["square_streak"] == audit["streak"]
                assert row["contact"] == audit["contact"]
                assert 0 <= audit["visible_pixels"] <= audit["in_frame_pixels"] <= 1600
    summary = {}
    for arm, rows in cases.items():
        assert len(rows) == 4
        occluded = [row for row in rows if row["initial_fraction"] is not None and row["initial_fraction"] < .9]
        summary[arm] = {
            "outcomes": dict(Counter(row["outcome"] for row in rows)),
            "held": sum(row["outcome"] == "held" for row in rows),
            "planned": 4,
            "initially_occluded": len(occluded),
            "held_from_occluded": sum(row["outcome"] == "held" for row in occluded),
            "invalid_frames": sum(row["invalid_frames"] for row in rows),
        }
    return {"summary": summary, "cases": cases, "maximum_initial_error": maximum_initial_error,
            "initial_pixel_differences_from_previous": pixel_differences}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("previous", type=Path)
    args = parser.parse_args()
    output = args.root / "recheck.json"
    output.write_text(json.dumps(report(args.root, args.previous), indent=2, allow_nan=False) + "\n")
    print(output)
