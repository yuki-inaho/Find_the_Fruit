"""Export recorded observation/action pairs in a robomimic-style HDF5 layout."""

import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from .protocol import goal_reached
from .recording import FORMAT_VERSION

OBSERVATIONS = ("rgb", "depth_m", "q_rad", "dq_rad_s", "world_from_ee")


def export_episodes(output: Path, directories: list[Path], *, success_only: bool) -> int:
    records: list[tuple[Path, dict[str, Any]]] = []
    for directory in directories:
        manifest = json.loads((directory / "episode.json").read_text(encoding="utf-8"))
        if manifest["format_version"] != FORMAT_VERSION or manifest["status"] != "complete":
            raise ValueError(f"expected a completed v1 episode: {directory}")
        if success_only and not goal_reached(manifest["outcome"]):
            continue
        if not manifest["record_observations"] or manifest["ticks"] < 1:
            raise ValueError(f"expected nonempty per-tick RGB-D observations: {directory}")
        records.append((directory, manifest))
    if not records:
        raise ValueError("no episodes match the export filters")
    if len({tuple(metadata["action_joint_names"]) for _, metadata in records}) != 1:
        raise ValueError("all exported episodes must share the same action joint order")

    # Reserve the destination without overwriting and remove incomplete exports on error.
    with h5py.File(output, "x") as target:
        try:
            data = target.create_group("data")
            total = 0
            for index, (directory, metadata) in enumerate(records):
                with h5py.File(directory / "trajectory.h5", "r") as source:
                    count = int(metadata["ticks"])
                    states = [source[f"states/{tick:06d}"] for tick in range(count + 1)]
                    transitions = [source[f"transitions/{tick:06d}"] for tick in range(count)]
                    demo = data.create_group(f"demo_{index}")
                    for name in OBSERVATIONS:
                        values = np.stack([state[name][...] for state in states])
                        if name == "depth_m":
                            # Invalid depth becomes zero in model input, matching the task.
                            values = np.where(np.isfinite(values), values, 0.0)[..., None]
                        demo.create_dataset(f"obs/{name}", data=values[:-1], compression="lzf")
                        demo.create_dataset(f"next_obs/{name}", data=values[1:], compression="lzf")
                    demo.create_dataset("actions", data=np.stack([row["action_normalized"][...] for row in transitions]))
                    demo.create_dataset("rewards", data=[row.attrs["reward_native"] for row in transitions])
                    demo.create_dataset("native_terminated", data=[row.attrs["native_terminated"] for row in transitions])
                    demo.create_dataset("native_truncated", data=[row.attrs["native_truncated"] for row in transitions])
                    dones = np.zeros(count, dtype=np.uint8)
                    dones[-1] = 1
                    demo.create_dataset("dones", data=dones)
                    demo.attrs["num_samples"] = count
                    demo.attrs["instruction"] = metadata["instruction"]
                    demo.attrs["outcome"] = metadata["outcome"]
                    demo.attrs["goal_reached"] = goal_reached(metadata["outcome"])
                    demo.attrs["source_episode"] = str(directory)
                    total += count
            data.attrs["total"] = total
            data.attrs["action_joint_names"] = records[0][1]["action_joint_names"]
        except Exception:
            target.close()
            output.unlink()
            raise
    return len(records)
