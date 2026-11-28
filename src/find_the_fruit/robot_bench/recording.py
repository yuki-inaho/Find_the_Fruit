"""Record aligned states, executed actions, and observation files."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from time import monotonic
from typing import Any

import h5py
import numpy as np
from PIL import Image

from .protocol import goal_reached

FORMAT_VERSION = 1


@dataclass
class Snapshot:
    scene: dict[str, dict[str, dict[str, np.ndarray]]]
    rgb: np.ndarray
    depth_m: np.ndarray
    q_rad: np.ndarray
    dq_rad_s: np.ndarray
    world_from_base: np.ndarray
    world_from_ee: np.ndarray
    world_from_camera: np.ndarray
    intrinsics: np.ndarray
    contact_n: np.ndarray
    target_mask: np.ndarray


def write_json(path: Path, data: dict[str, Any]) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def scene_fingerprints() -> dict[str, str]:
    package = Path(__file__).resolve().parents[1]
    paths = [
        package / name
        for name in ("assets.py", "env_cfg.py", "find_the_fruit_env.py", "scene_builder.py", "robot_bench/simulation.py")
    ]
    paths.extend(path for path in (package / "assets").rglob("*") if path.is_file())
    return {path.relative_to(package).as_posix(): sha256(path) for path in sorted(paths)}


def capture_files(directory: Path, tick: int, snapshot: Snapshot) -> dict[str, Any]:
    directory.mkdir(exist_ok=True)
    files = {
        "rgb": directory / f"{tick:06d}-rgb.png",
        "depth": directory / f"{tick:06d}-depth.npy",
        "depth_preview": directory / f"{tick:06d}-depth-preview.png",
    }
    if not files["depth_preview"].exists():
        Image.fromarray(snapshot.rgb).save(files["rgb"])
        np.save(files["depth"], snapshot.depth_m, allow_pickle=False)
        # A fixed 0–1 m grayscale preview, with invalid values at 0.
        preview = np.where(np.isfinite(snapshot.depth_m), snapshot.depth_m, 0.0)
        Image.fromarray(np.rint(np.clip(preview, 0.0, 1.0) * 255).astype(np.uint8)).save(
            files["depth_preview"]
        )
    return {
        name: {"path": str(path), "relative_path": f"inputs/{path.name}", "sha256": sha256(path)}
        for name, path in files.items()
    }


class Recording:
    def __init__(self, directory: Path, metadata: dict[str, Any], *, record_observations: bool) -> None:
        self.directory = directory
        self.record_observations = record_observations
        self.started = monotonic()
        self.manifest = {"format_version": FORMAT_VERSION, **metadata, "status": "recording", "goal_reached": False}
        write_json(self.directory / "episode.json", self.manifest)
        self.file = h5py.File(directory / "trajectory.h5", "x")
        self.file.attrs["format_version"] = FORMAT_VERSION
        self.file.create_group("states")
        self.file.create_group("transitions")

    def log(self, event: dict[str, Any]) -> None:
        with (self.directory / "commands.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"wall_elapsed_s": monotonic() - self.started, **event}, allow_nan=False) + "\n")

    def state(self, tick: int, snapshot: Snapshot) -> None:
        group = self.file.create_group(f"states/{tick:06d}")
        group.attrs["contact_valid"] = tick > 0
        for kind, entities in snapshot.scene.items():
            for name, values in entities.items():
                entity = group.require_group(f"scene/{kind}/{name}")
                for key, array in values.items():
                    entity.create_dataset(key, data=array, compression="lzf")
        for name in ("q_rad", "dq_rad_s", "world_from_base", "world_from_ee", "world_from_camera", "intrinsics", "contact_n"):
            group.create_dataset(name, data=getattr(snapshot, name))
        if self.record_observations:
            group.create_dataset("rgb", data=snapshot.rgb, compression="lzf")
            group.create_dataset("depth_m", data=snapshot.depth_m, compression="lzf")
        self.file.flush()

    def transition(self, tick: int, action: np.ndarray, target_rad: np.ndarray, **outcome: Any) -> None:
        group = self.file.create_group(f"transitions/{tick:06d}")
        group.create_dataset("action_normalized", data=action)
        group.create_dataset("target_rad", data=target_rad)
        group.attrs["goal_reached"] = goal_reached(outcome.get("outcome"))
        for name, value in outcome.items():
            if value is not None:
                group.attrs[name] = value
        self.file.flush()

    def close(self, *, status: str, outcome: str, ticks: int) -> None:
        self.file.close()
        self.manifest.update(
            status=status, outcome=outcome, goal_reached=goal_reached(outcome),
            ticks=ticks, wall_elapsed_s=monotonic() - self.started,
        )
        write_json(self.directory / "episode.json", self.manifest)
