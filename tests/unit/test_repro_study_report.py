"""Recheck the outcome from a known set of raw depth frames."""

import json
from hashlib import sha256
from pathlib import Path
import runpy

import numpy as np
import pytest


def test_case_recount_detects_tampered_depth(tmp_path: Path) -> None:
    script = Path(__file__).resolve().parents[2] / "scripts" / "repro_study_report.py"
    verify_case = runpy.run_path(str(script))["verify_case"]
    target = np.full((11, 256, 256), np.inf, dtype=np.float32)
    target[:, 100:120, 100:120] = .5
    scene = target.copy()
    rows = []
    for tick in range(11):
        rows.append({
            "tick": tick, "action": None if tick == 0 else [0.] * 6,
            "visible": 400, "area": 400, "usable": True, "streak": tick,
            "contact": False, "terminated": False, "truncated": False,
            "audit": None if tick == 0 else {"tick": tick, "env_id": 0, "target_id": 1},
            "outcome": "held" if tick == 10 else None,
        })
    case = {
        "case_id": "205/1/0", "group": "high", "renderer": "physx_surface",
        "score_version": "square_depth_band_v2", "policy_mask": "zero_before_scaler",
        "process_isolation": "fresh_kit_single_pair",
        "process_pid": 1234,
        "baseline_sha256": "baseline",
        "repeat_index": 0,
        "evaluation_augmentation": "none", "checkpoint_sha256": None, "manifest_sha256": "fixed", "horizon": 150,
        "initial": {"visible": 400, "area": 400, "fraction": 1.,
                    "screen_visible": 400, "screen_area": 400,
                    "without_plant_visible": 400, "without_plant_area": 400, "without_plant_valid": True,
                    "surface_sha256": [sha256(np.zeros((2, 3)).tobytes()).hexdigest()] * 7,
                    "joints_rad": [0.] * 6, "fruit_local_m": [[0., 0., 0.]]},
        "rows": rows,
    }
    expected = {"id": "205/1/0", "env": 0, "target": 1, "visible": 400, "area": 400,
                "joints_rad": [0.] * 6, "fruit_local_m": [[0., 0., 0.]]}
    path = tmp_path / "case"
    path.with_suffix(".json").write_text(json.dumps(case))
    nodes = {f"part{part}_{kind}": np.zeros((2, 3)) for part in range(7)
             for kind in ("position", "velocity")}
    np.savez_compressed(path.with_suffix(".npz"), scene_depth_m=scene, isolated_target_depth_m=target,
                        without_plant_depth_m=target[0], **nodes)
    baseline_path = tmp_path / "baseline.npz"
    baseline = {f"part{part}_state": np.zeros((1, 2, 6)) for part in range(7)}
    baseline.update({f"part{part}_surface": np.zeros((1, 2, 3)) for part in range(7)})
    np.savez_compressed(baseline_path, **baseline)
    assert verify_case(path, expected, "high", None, "fixed", "baseline", baseline_path, 0)["outcome"] == "held"
    with pytest.raises(AssertionError):
        verify_case(path, expected, "high", None, "fixed", "different-baseline", baseline_path, 0)
    with pytest.raises(AssertionError):
        verify_case(path, expected, "high", None, "fixed", "baseline", baseline_path, 1)
    case["initial"]["surface_sha256"][0] = "tampered"
    path.with_suffix(".json").write_text(json.dumps(case))
    with pytest.raises(AssertionError):
        verify_case(path, expected, "high", None, "fixed", "baseline", baseline_path, 0)
    case["initial"]["surface_sha256"][0] = sha256(np.zeros((2, 3)).tobytes()).hexdigest()
    case["process_isolation"] = "multiple_pairs"
    path.with_suffix(".json").write_text(json.dumps(case))
    with pytest.raises(AssertionError):
        verify_case(path, expected, "high", None, "fixed", "baseline", baseline_path, 0)
    case["process_isolation"] = "fresh_kit_single_pair"
    path.with_suffix(".json").write_text(json.dumps(case))
    tampered_clear = target[0].copy()
    tampered_clear[100, 100] = .2
    np.savez_compressed(path.with_suffix(".npz"), scene_depth_m=scene, isolated_target_depth_m=target,
                        without_plant_depth_m=tampered_clear, **nodes)
    with pytest.raises(AssertionError):
        verify_case(path, expected, "high", None, "fixed", "baseline", baseline_path, 0)
    scene[-1, 100, 100] = .2
    nodes = {f"part{part}_{kind}": np.zeros((2, 3)) for part in range(7)
             for kind in ("position", "velocity")}
    np.savez_compressed(path.with_suffix(".npz"), scene_depth_m=scene, isolated_target_depth_m=target,
                        without_plant_depth_m=target[0], **nodes)
    with pytest.raises(AssertionError):
        verify_case(path, expected, "high", None, "fixed", "baseline", baseline_path, 0)


def test_augmentation_decision_respects_unresolved_trials() -> None:
    script = Path(__file__).resolve().parents[2] / "scripts" / "repro_study_report.py"
    decide = runpy.run_path(str(script))["decide"]

    def arm(low: int, middle: int, *, unknown_low: int = 0) -> dict:
        return {
            "total": 48, "outcomes": {}, "success_by_group": {"low": low, "middle": middle, "high": 10},
            "unknown": unknown_low, "unknown_by_group": {"low": unknown_low, "middle": 0, "high": 0},
            "contact_certain": 0, "contact_possible": 0, "contact_repetitions": 0,
        }

    stats = {"hold": arm(1, 1)}
    for seed in (42, 43, 44, 45, 46):
        stats[f"train-{seed}-none"] = arm(8, 8)
        stats[f"train-{seed}-rgb_contrast"] = arm(10, 10)
    result = decide(stats)
    assert result["decision"] == "adopt_rgb"
    assert result["certainty"] == "determinate"

    stats["train-42-rgb_contrast"]["contact_possible"] = 1
    result = decide(stats)
    assert result["decision"] == "keep_none"
    assert result["certainty"] == "indeterminate"
    stats["train-42-rgb_contrast"]["contact_possible"] = 0

    for seed in (42, 43, 44, 45, 46):
        stats[f"train-{seed}-none"] = arm(8, 8, unknown_low=1)
    result = decide(stats)
    assert result["decision"] == "keep_none"
    assert result["certainty"] == "indeterminate"
    assert result["mean_difference_lower"] == pytest.approx(3 / 32)
    assert result["mean_difference_upper"] == pytest.approx(4 / 32)

    for seed in (42, 43, 44, 45, 46):
        stats[f"train-{seed}-none"] = arm(8, 8)
        stats[f"train-{seed}-rgb_contrast"] = arm(7, 7)
    result = decide(stats)
    assert result["decision"] == "keep_none"
    assert result["certainty"] == "determinate"


def test_repeated_scene_classification_preserves_uncertainty() -> None:
    script = Path(__file__).resolve().parents[2] / 'scripts' / 'repro_study_report.py'
    classify = runpy.run_path(str(script))['classify_repetitions']

    def row(reason: str, unknown: bool = False) -> dict:
        return {'outcome': reason, 'unknown': unknown}

    assert classify([row('held')] * 3) == ('held', False, False)
    assert classify([row('held'), row('held'), row('horizon')]) == ('unknown', False, False)
    assert classify([row('contact'), row('contact'), row('horizon')]) == ('failed', False, True)
    assert classify([row('contact')] * 3) == ('failed', True, True)
    assert classify([row('horizon', True), row('horizon'), row('horizon')])[0] == 'unknown'
    with pytest.raises(ValueError):
        classify([row('held')])


def test_study_summary_requires_all_three_repetitions(tmp_path: Path) -> None:
    script = Path(__file__).resolve().parents[2] / 'scripts' / 'repro_study_report.py'
    summarize = runpy.run_path(str(script))['summarize']
    groups = {group: [{'id': f'{group}-{i}', 'seed': 201, 'env': i % 2, 'episode': i}
                      for i in range(16)] for group in ('low', 'middle', 'high')}
    manifest = tmp_path / 'scenes.json'
    manifest.write_text(json.dumps({'groups': groups}))
    results, training = tmp_path / 'results', tmp_path / 'training'
    (results / 'baselines').mkdir(parents=True)
    (results / 'baselines' / '201.npz').write_bytes(b'baseline')
    arms = ['hold']
    for seed in (42, 43, 44, 45, 46):
        for mode in ('none', 'rgb_contrast'):
            arm = f'train-{seed}-{mode}'
            arms.append(arm)
            (training / arm).mkdir(parents=True)
            (training / arm / 'policy.pt').write_bytes(arm.encode())
    for arm in arms:
        (results / arm).mkdir()
        (results / arm / '201.exit').write_text('0\n')
    seen = []

    def fake_verify(path, row, group, checkpoint, manifest_hash, baseline_hash, baseline_path, repeat):
        seen.append((str(path), repeat))
        different = 'train-42-rgb_contrast' in str(path) and row['id'] == 'low-0' and repeat == 2
        return {'id': row['id'], 'group': group, 'outcome': 'contact' if different else 'held',
                'unknown': False, 'process_pid': repeat + 1,
                'initial': {'all_joints_rad': [0.], 'visible': 10, 'area': 10}}

    summarize.__globals__['verify_case'] = fake_verify
    summary = summarize(manifest, results, training)
    assert len(seen) == 11 * 48 * 3
    target = summary['stats']['train-42-rgb_contrast']
    assert target['unknown'] == 1 and target['contact_possible'] == 1 and target['contact_certain'] == 0
    assert target['success_by_group']['low'] == 15


def test_html_summary_escapes_labels_and_explains_uncertainty() -> None:
    script = Path(__file__).resolve().parents[2] / 'scripts' / 'repro_study_html.py'
    render = runpy.run_path(str(script))['render']
    stats = {'success_by_group': {'low': 1, 'middle': 2, 'high': 3},
             'unknown_by_group': {'low': 0, 'middle': 1, 'high': 0},
             'contact_certain': 0, 'contact_possible': 1, 'contact_repetitions': 1}
    html = render({'manifest_sha256': 'abc', 'stats': {'<arm>': stats},
                   'comparison': {'decision': 'keep_none', 'certainty': 'indeterminate',
                                  'mean_difference': .125, 'mean_difference_lower': .1,
                                  'mean_difference_upper': .2, 'conservative_checks': {'threshold': False}}})
    assert '&lt;arm&gt;' in html and '<arm>' not in html
    assert '不明' in html and '+12.5' in html and 'physx_surface' in html


def test_fixed_scene_requires_plant_to_be_the_occluder() -> None:
    script = Path(__file__).resolve().parents[2] / 'scripts' / 'repro_study_report.py'
    validate = runpy.run_path(str(script))['validate_initial_group']
    initial = {'visible': 49, 'area': 100, 'fraction': .49,
               'without_plant_valid': True, 'without_plant_area': 100, 'without_plant_visible': 90}
    validate(initial, 'low')
    with pytest.raises(AssertionError):
        validate({**initial, 'without_plant_visible': 89}, 'low')
    with pytest.raises(AssertionError):
        validate(initial, 'middle')
