"""Restore recorded scene state and render PNG frames from a selected view."""

import json
from importlib.metadata import version
from pathlib import Path

import h5py
import numpy as np
import torch
from PIL import Image
from isaaclab.sensors import TiledCamera
from isaaclab.utils.math import convert_camera_frame_orientation_convention
from pxr import Gf, UsdGeom
from torch import Tensor

from .simulation import start
from .recording import FORMAT_VERSION, scene_fingerprints


def render_episode(
    directory: Path, output: Path, device: str, stride: int, camera_pose: list[float] | None
) -> None:
    manifest = json.loads((directory / "episode.json").read_text(encoding="utf-8"))
    if manifest["format_version"] != FORMAT_VERSION or manifest["status"] != "complete":
        raise ValueError("replay requires a completed v1 recording")
    if scene_fingerprints() != manifest["scene_sha256"]:
        raise ValueError("scene assets or source differ from the recorded version")
    if any(version(name) != expected for name, expected in manifest["versions"].items()):
        raise ValueError("simulator or Python package versions differ from the recorded version")
    output.mkdir(parents=True, exist_ok=False)
    env = start(manifest["seed"], device)
    try:
        if not isinstance(env._camera, TiledCamera):
            raise ValueError("alternate-pose replay requires the RTX camera")
        prim = env.sim.get_initial_stage().GetPrimAtPath(f"{env.scene.env_prim_paths[0]}/Camera")
        camera_transform = UsdGeom.Xformable(prim)
        camera_matrix = camera_transform.MakeMatrixXform()
        camera_transform.SetResetXformStack(True)
        with h5py.File(directory / "trajectory.h5", "r") as file:
            states = file["states"]
            frames = list(range(0, int(manifest["ticks"]) + 1, stride))
            for index, tick in enumerate(frames):
                group = states[f"{tick:06d}"]
                scene: dict[str, dict[str, dict[str, Tensor]]] = {
                    kind: {
                        name: {key: torch.as_tensor(array[...], device=device) for key, array in arrays.items()}
                        for name, arrays in entities.items()
                    }
                    for kind, entities in group["scene"].items()
                }
                env.scene.reset_to(scene)
                pose = torch.as_tensor(
                    camera_pose if camera_pose is not None else group["world_from_camera"][...],
                    dtype=torch.float32, device=device,
                ).unsqueeze(0)
                # Write the replay pose to USD. Writing only a Fabric world pose
                # gets overwritten when the simulation flushes before rendering.
                quaternion = convert_camera_frame_orientation_convention(
                    pose[:, 3:], origin="ros", target="opengl"
                )[0].tolist()
                rotation = Gf.Rotation(Gf.Quatd(quaternion[0], Gf.Vec3d(*quaternion[1:])))
                translation = Gf.Vec3d(*pose[0, :3].tolist())
                camera_matrix.Set(Gf.Matrix4d(1.0).SetTransform(rotation, translation))
                env.sim.render()
                env.sim.render()
                env._camera.update(env.step_dt, force_recompute=True)
                current_k = env._camera.data.intrinsic_matrices[0].cpu().numpy()
                if not np.allclose(current_k, group["intrinsics"][...], rtol=1e-5, atol=1e-5):
                    raise RuntimeError(f"camera intrinsics differ at state {tick}")
                image = env._camera.data.output["rgb"][0].cpu().numpy()
                if image.dtype != np.uint8 or not image.any():
                    raise RuntimeError(f"invalid replay image at state {tick}")
                Image.fromarray(image).save(output / f"{index:06d}.png")
        (output / "frames.json").write_text(json.dumps({
            "source": str(directory),
            "ticks": frames,
            "fps": 1.0 / (env.step_dt * stride),
            "camera_pose": camera_pose,
        }, indent=2) + "\n", encoding="utf-8")
    finally:
        env.close()
