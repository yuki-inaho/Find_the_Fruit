"""Check the first flat-colour RGB-D frame against the target sphere's analytic depth."""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial.transform import Rotation


def check(episode: Path) -> dict:
    manifest = json.loads((episode / "episode.json").read_text())
    if (
        manifest.get("renderer") != "physx_surface"
        or manifest["instruction"] != "Expose the green fruit and keep it visible."
    ):
        raise ValueError(
            "expected a green-fruit episode captured with --physics-camera"
        )
    # The operator runs this before sending any motion. state(0) has been flushed.
    with h5py.File(episode / "trajectory.h5", "r", locking=False) as trajectory:
        state = trajectory["states/000000"]
        rgb, depth = state["rgb"][:], state["depth_m"][:]
        position, quaternion = np.split(state["world_from_camera"][:], [3])
        intrinsics = state["intrinsics"][:]
        target = state["scene/rigid_object/goal_cube_1/root_pose"][...].reshape(7)[:3]
    if rgb.shape != (256, 256, 3) or depth.shape != (256, 256):
        raise ValueError("expected aligned 256 by 256 RGB and depth frames")

    center = (target - position) @ Rotation.from_quat(
        quaternion, scalar_first=True
    ).as_matrix()
    y, x = np.indices(depth.shape)
    direction = np.stack(
        (
            (x + 0.5 - intrinsics[0, 2]) / intrinsics[0, 0],
            (y + 0.5 - intrinsics[1, 2]) / intrinsics[1, 1],
            np.ones_like(x),
        ),
        axis=-1,
    )
    # Intersect each optical ray z*direction with the benchmark's 3 cm sphere.
    a = (direction**2).sum(axis=-1)
    b = direction @ center
    discriminant = b**2 - a * (center @ center - 0.03**2)
    front = (b - np.sqrt(np.maximum(discriminant, 0))) / a
    silhouette = (discriminant > 0) & (front > 0)
    leaf = silhouette & np.all(rgb == [54, 108, 30], axis=-1)
    fruit = silhouette & np.all(rgb == [35, 232, 52], axis=-1)
    if not leaf.any() or not fruit.any():
        raise ValueError(
            "the initial view must show both a plant-covered and an exposed part of the fruit"
        )
    margin = front[leaf] - depth[leaf]
    error = np.abs(front[fruit] - depth[fruit])
    if not (
        np.isfinite(margin).all() and np.min(margin) > 0 and np.median(error) < 0.002
    ):
        raise ValueError(
            "RGB classes and metric depth disagree with the target projection"
        )
    return dict(
        target_pixels=int(silhouette.sum()),
        plant_pixels=int(leaf.sum()),
        visible_fruit_pixels=int(fruit.sum()),
        minimum_plant_front_margin_m=float(margin.min()),
        median_fruit_surface_error_m=float(np.median(error)),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    print(json.dumps(check(parser.parse_args().episode), indent=2))
