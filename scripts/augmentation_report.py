"""Check paired PPO pilot runs and recompute held-out outcomes from per-tick depth."""

import argparse
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
import yaml

MODES = ("none", "depth_iid", "depth_field", "rgb_contrast")
TRAIN_SEEDS = (42, 43)
TEST_SEEDS = (101, 102)


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read(path: Path):
    return json.loads(path.read_text())


def check_training(root: Path):
    checks = {}
    for seed in TRAIN_SEEDS:
        initial, scenes, agent = None, None, None
        for mode in MODES:
            name = f"train-{seed}-{mode}"
            path = root / name
            assert int((root / f"{name}.exit").read_text()) == 0
            smoke = read(path / "smoke.json")
            cfg = yaml.safe_load((path / "experiment.yaml").read_text())
            assert (cfg["augmentation"]["mode"], cfg["seed"], cfg["domain_randomization"]) == (mode, seed, True)
            assert (cfg["renderer"], cfg["optimizer"], cfg["num_envs"], cfg["timesteps"]) == ("physx_surface", "adam", 2, 32)
            assert (smoke["steps"], smoke["observation_shape"], smoke["deformable_stalks"]) == (32, [2, 256, 256, 5], 7)
            assert 0 < smoke["max_parameter_delta"] < float("inf")
            loaded = read(path / "domain_conditions.json")
            assert loaded["augmentation"] == cfg["augmentation"]
            effective_agent = yaml.safe_load((path / "agent.yaml").read_text())
            del effective_agent["agent"]["experiment"]["directory"]
            digest = smoke["initial_policy_sha256"]
            assert len(digest) == 64
            if initial is None:
                initial, scenes, agent = digest, loaded["environments"], effective_agent
            assert (initial, scenes, agent) == (digest, loaded["environments"], effective_agent)
            checks[name] = dict(initial_sha256=digest, checkpoint_sha256=sha256(path / "policy.pt"),
                                max_parameter_delta=smoke["max_parameter_delta"])
    assert checks["train-42-none"]["initial_sha256"] != checks["train-43-none"]["initial_sha256"]
    return checks


def trial_outcomes(path: Path, *, mask: str = "zero_before_scaler"):
    recorded = read(path / "trials.json")
    rows = recorded["rows"]
    assert recorded["policy_mask"] == mask and recorded["evaluation_augmentation"] == "none"
    assert recorded["renderer"] == "physx_surface"
    with np.load(path / "depth.npz", allow_pickle=False) as data:
        scene, target = data["scene_depth_m"], data["isolated_target_depth_m"]
        assert scene.shape == target.shape == (len(rows), 256, 256)
        # Recompute from saved renderings, independent of the online counter.
        mask = np.isfinite(target)
        measured = np.isfinite(scene) & (scene > 0)
        with np.errstate(invalid="ignore"):
            visible = (mask & measured & (np.abs(scene - target) <= 1e-5)).sum((1, 2))
        area = mask.sum((1, 2))
        edge = mask[:, [0, -1], :].any((1, 2)) | mask[:, :, [0, -1]].any((1, 2))
        usable = (area > 0) & ~edge & ~(mask & ~measured).any((1, 2))
    results = []
    assert {row["env"] for row in rows} == {0, 1}
    for env in (0, 1):
        indices = [i for i, row in enumerate(rows) if row["env"] == env]
        assert [rows[i]["tick"] for i in indices] == list(range(len(indices)))
        assert 2 <= len(indices) <= 33
        streak, fractions = 0, []
        for tick, i in enumerate(indices):
            row = rows[i]
            assert (row["visible"], row["area"], row["usable"]) == (visible[i], area[i], usable[i])
            fractions.append(float(visible[i] / area[i]) if usable[i] else None)
            if tick:
                action = np.asarray(row["action"])
                assert action.shape == (6,) and np.all(np.abs(action) <= 1)
                if recorded["checkpoint_sha256"] is None:
                    assert not action.any()
            else:
                assert row["action"] is None
            streak = streak + 1 if tick and usable[i] and 10 * visible[i] >= 9 * area[i] and not row["contact"] else 0
            reason = None
            if row["contact"]:
                reason = "contact"
            elif streak >= 10:
                reason = "held"
            elif row["terminated"]:
                reason = "native_termination"
            elif row["truncated"]:
                reason = "native_timeout"
            elif tick == 32:
                reason = "horizon"
            assert streak == row["streak"] and reason == row["outcome"]
            assert (reason is not None) == (tick == len(indices) - 1)
        results.append(dict(env=env, target=recorded["initial"]["target"][env], initial_fraction=fractions[0],
                            final_fraction=fractions[-1], ticks=len(indices) - 1, invalid_frames=fractions.count(None),
                            outcome=rows[indices[-1]]["outcome"],
                            initial_visible=rows[indices[0]]["visible"], initial_area=rows[indices[0]]["area"]))
    return recorded, results


def mask_controls(root: Path, training: dict):
    paired = []
    arm = "train-42-none"
    for seed in TEST_SEEDS:
        base, reference = trial_outcomes(root / f"eval-{seed}-{arm}")
        for label, mask in (("repeat", "zero_before_scaler"), ("mask", "provided")):
            name = f"control-{seed}-{label}"
            assert int((root / f"{name}.exit").read_text()) == 0
            observed, cases = trial_outcomes(root / name, mask=mask)
            assert observed["checkpoint_sha256"] == base["checkpoint_sha256"] == training[arm]["checkpoint_sha256"]
            assert observed["seed"] == base["seed"] == seed
            assert observed["initial"]["scene"] == base["initial"]["scene"]
            assert observed["initial"]["target"] == base["initial"]["target"]
            for key in ("fruit_local_m", "joints_rad"):
                np.testing.assert_allclose(observed["initial"][key], base["initial"][key], atol=1e-5, rtol=0)
            for env, (a, b) in enumerate(zip(reference, cases, strict=True)):
                first = [next(row["action"] for row in record["rows"] if row["tick"] == 1 and row["env"] == env)
                         for record in (base, observed)]
                delta = np.asarray(first[1]) - first[0]
                identical_frame_rmse = None
                if label == "mask":
                    actions = observed["initial_same_frame_actions"]
                    np.testing.assert_array_equal(actions["provided"][env], first[1])
                    same_frame_delta = np.array(actions["provided"][env]) - actions["zero"][env]
                    identical_frame_rmse = float(np.sqrt(np.mean(same_frame_delta**2)))
                paired.append(dict(eval_seed=seed, env=env, condition=label,
                                   same_frame_mask_action_rmse=identical_frame_rmse,
                                   first_action_rmse=float(np.sqrt(np.mean(delta**2))),
                                   supplied_mask_pixels=observed["initial"]["gt_mask_pixels"][env] if label == "mask" else 0,
                                   initial_visible_delta=b["initial_visible"] - a["initial_visible"],
                                   initial_area_delta=b["initial_area"] - a["initial_area"],
                                   reference_outcome=a["outcome"], outcome=b["outcome"],
                                   reference_ticks=a["ticks"], ticks=b["ticks"]))
    return paired


def summarize(root: Path, training: dict):
    arms = ["hold", *training]
    results = {arm: [] for arm in arms}
    comparisons = []
    for seed in TEST_SEEDS:
        reference = None
        baseline_pixels = None
        for arm in arms:
            name = f"eval-{seed}-{arm}"
            assert int((root / f"{name}.exit").read_text()) == 0
            recorded, cases = trial_outcomes(root / name)
            assert recorded["seed"] == seed
            assert recorded["checkpoint_sha256"] == training.get(arm, {}).get("checkpoint_sha256")
            initial = recorded["initial"]
            if reference is None:
                reference = initial
                baseline_pixels = np.array([[c["initial_visible"], c["initial_area"]] for c in cases])
            assert baseline_pixels is not None
            assert initial["scene"] == reference["scene"] and initial["target"] == reference["target"]
            errors = {}
            for key in ("fruit_local_m", "joints_rad"):
                errors[key] = float(np.max(np.abs(np.array(reference[key]) - initial[key])))
                assert errors[key] <= 1e-5, (name, key, errors)
            pixels = np.array([[c["initial_visible"], c["initial_area"]] for c in cases])
            counts_delta = (pixels - baseline_pixels).tolist()
            comparisons.append(dict(arm=arm, eval_seed=seed, initial_pixel_deltas_visible_area=counts_delta, **errors))
            results[arm].extend(dict(eval_seed=seed, **case) for case in cases)
    summaries = {}
    for arm, cases in results.items():
        assert len(cases) == 4
        occluded = [c for c in cases if c["initial_fraction"] is not None and c["initial_fraction"] < .9]
        summaries[arm] = dict(initially_occluded=len(occluded), held_from_occluded=sum(c["outcome"] == "held" for c in occluded),
                              outcomes=dict(Counter(c["outcome"] for c in cases)),
                              held=sum(c["outcome"] == "held" for c in cases), planned=4,
                              initially_exposed=sum(c["initial_fraction"] is not None and c["initial_fraction"] >= .9 for c in cases))
    return dict(training=training, initial_pairing=comparisons, summaries=summaries, cases=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--training-only", action="store_true")
    args = parser.parse_args()
    training = check_training(args.root)
    if args.training_only:
        result = training
    else:
        result = summarize(args.root, training)
        result["fixed_weight_controls"] = mask_controls(args.root, training)
    out = args.root / ("training.json" if args.training_only else "ablation.json")
    out.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
    print(out)
