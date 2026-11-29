"""Check the held-out scene stratification without running the simulator."""

from pathlib import Path

import pytest

from find_the_fruit.robot_bench.scoring import candidate_stratum


@pytest.mark.parametrize(
    ("fraction", "clear_visible", "expected"),
    [
        (0.49, 90, "low"),
        (0.50, 90, "middle"),
        (0.89, 90, "middle"),
        (0.90, 10, "high"),
        (0.49, 89, "other_occlusion"),
    ],
)
def test_screening_requires_valid_plant_occlusion(fraction: float, clear_visible: int, expected: str) -> None:
    candidate = {
        "valid": True,
        "reference_valid": True,
        "fraction": fraction,
        "visible_without_plant": clear_visible,
        "area": 100,
    }
    assert candidate_stratum(candidate) == expected
    candidate["reference_valid"] = False
    assert candidate_stratum(candidate) == "invalid"


def test_isolated_scene_pairs_cover_each_candidate_once() -> None:
    import runpy
    from pathlib import Path

    pairs_for = runpy.run_path(str(Path(__file__).resolve().parents[2] / 'scripts' / 'repro_evaluate_scenes.py'))['scene_pairs']
    candidates = [('low', {'id': 'a', 'env': 1}), ('high', {'id': 'b', 'env': 0}),
                  ('middle', {'id': 'c', 'env': 1})]
    pairs = pairs_for(candidates)
    assert [[entry[1]['id'] if entry else None for entry in pair] for pair in pairs] == [['b', 'a'], [None, 'c']]
    assert sorted(entry[1]['id'] for pair in pairs for entry in pair if entry) == ['a', 'b', 'c']


def test_study_runner_preserves_incomplete_scene(tmp_path: Path) -> None:
    import hashlib
    import json
    import subprocess
    from pathlib import Path

    repo = Path(__file__).resolve().parents[2]
    training = tmp_path / 'training'
    training.mkdir()
    marker = tmp_path / 'source.txt'
    marker.write_text('source')
    digest = hashlib.sha256(marker.read_bytes()).hexdigest()
    (training / 'source.sha256').write_text(f'{digest}  {marker}\n')
    for seed in (42, 43, 44, 45, 46):
        (training / f'pair-{seed}.json').write_text('{}')
    manifest = tmp_path / 'scenes.json'
    manifest.write_text(json.dumps({'groups': {'low': [{'seed': 201, 'env': 0}]}}))
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    manifest.with_suffix('.sha256').write_text(f'{digest}  {manifest}\n')
    baselines = tmp_path / 'baseline'
    baselines.mkdir()
    baseline = baselines / '201.npz'
    baseline.write_bytes(b'unchanged')
    digest = hashlib.sha256(baseline.read_bytes()).hexdigest()
    baseline.with_suffix('.sha256').write_text(f'{digest}  {baseline}\n')
    results = tmp_path / 'results'
    partial = results / 'hold' / '201'
    partial.mkdir(parents=True)
    (partial / 'keep').write_text('preserve')
    run = subprocess.run(['bash', str(repo / 'scripts' / 'repro_evaluate_study.sh'),
                          str(manifest), str(training), str(results), str(baselines)],
                         cwd=repo, capture_output=True, text=True, check=False)
    assert run.returncode != 0
    assert 'is incomplete' in run.stderr
    assert (partial / 'keep').read_text() == 'preserve'
