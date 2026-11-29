"""Select fixed held-out scenes in predeclared seed, episode, environment order."""

import argparse
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np

from find_the_fruit.robot_bench.scoring import candidate_stratum, silhouette_counts


def gather(root: Path) -> list[dict]:
    rows = []
    for path in sorted(root.glob("*/candidates.jsonl"), key=lambda p: int(p.parent.name)):
        seed = int(path.parent.name)
        assert (root / f"{seed}.exit").read_text().strip() == "0"
        batch = [json.loads(line) for line in path.read_text().splitlines()]
        assert len(batch) == 256
        assert [(row["episode"], row["env"]) for row in batch] == [
            (episode, env) for episode in range(128) for env in (0, 1)
        ]
        for row in batch:
            assert row["seed"] == seed and row["id"] == f'{seed}/{row["episode"]}/{row["env"]}'
            row["yaw_range_deg"] = 12.0 if seed <= 204 else 180.0
        rows.extend(batch)
    assert len({row["id"] for row in rows}) == len(rows)
    return rows


def verify(root: Path, row: dict) -> None:
    frame = root / str(row["seed"]) / row["source"]
    with np.load(frame, allow_pickle=False) as data:
        index = row["env"]
        reference = data["isolated_target_depth_m"][index]
        visible, area, valid = silhouette_counts(data["scene_depth_m"][index], reference)
        clear_visible, clear_area, clear_valid = silhouette_counts(data["without_plants_depth_m"][index], reference)
    assert (visible, area, valid) == (row["visible"], row["area"], row["valid"])
    assert (clear_visible, clear_area, clear_valid) == (row["visible_without_plant"], area, row["reference_valid"])
    assert row["fraction"] == (visible / area if valid else None)
    with frame.open("rb") as stream:
        row["source_sha256"] = file_digest(stream, "sha256").hexdigest()


def select(root: Path) -> dict:
    rows = gather(root)
    counts = Counter(candidate_stratum(row) for row in rows)
    groups: dict[str, list[dict]] = {name: [] for name in ("low", "middle", "high")}
    for row in rows:
        group = candidate_stratum(row)
        if group in groups and len(groups[group]) < 16:
            verify(root, row)
            groups[group].append(row)
    if any(len(group) != 16 for group in groups.values()):
        raise ValueError(f"insufficient eligible candidates: {dict(counts)}")
    return {"selection": "first 16 per stratum, ordered seed/episode/env",
            "screen_root": str(root), "candidate_counts": dict(counts), "groups": groups}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--counts-only", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.counts_only:
        print(json.dumps(dict(Counter(candidate_stratum(row) for row in gather(args.root)))))
    else:
        if args.output is None:
            parser.error("--output is required")
        if args.output.exists():
            raise FileExistsError(args.output)
        args.output.write_text(json.dumps(select(args.root), indent=2, allow_nan=False) + "\n")
        print(args.output)
