"""Measure one factor at a time on the same recorded PhysX frames, after policy preprocessing."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
import torch

from find_the_fruit.domain_randomization import augment_policy_image, camera_noise_seed
from find_the_fruit.experiment import load_experiment
from find_the_fruit.vision_utils import policy_image

MODES = ("none", "depth_iid", "depth_field", "rgb_contrast")


def measure(root: Path) -> dict:
    conditions = {mode: load_experiment("domain_demo", [f"augmentation={mode}"]).augmentation for mode in MODES}
    legacy = json.loads((root / "comparison.json").read_text())
    rows, appearance, hashes = [], [], {}
    for run, seed in (("probe-a", 42), ("probe-b", 42), ("probe-c", 43)):
        path = root / run / "frames.npz"
        with path.open("rb") as stream:
            hashes[run] = file_digest(stream, "sha256").hexdigest()
        with np.load(path, allow_pickle=False) as data:
            def tensor(key: str) -> torch.Tensor:
                return torch.from_numpy(data[key]).to("cuda")

            depth = tensor("scoring_depth_m")[..., None]
            raw_depth = tensor("raw_depth_m")[..., None]
            assert torch.equal(depth, torch.where(raw_depth.isfinite(), raw_depth, 0))
            # Historical probes did not save the privileged mask. A nonuniform sentinel tests channel isolation.
            mask = torch.zeros_like(depth)
            mask[:, ::2, :, :] = 1
            rgb = tensor("rgb")
            image = policy_image(rgb, mask, depth)
            for factor, counts in legacy["probes"][run]["appearance_changed_pixels"].items():
                other = tensor(f"{factor}_rgb")
                changes = (rgb != other).any(-1).sum((1, 2)).tolist()
                assert changes == counts and torch.equal(raw_depth[..., 0], tensor(f"{factor}_depth_m"))
                delta = policy_image(other, mask, depth)[..., :3] - image[..., :3]
                appearance.append(dict(run=run, seed=seed, factor=factor, changed_pixels=changes,
                                       centered_rgb_rmse=delta.square().mean((1, 2, 3)).sqrt().tolist()))
            for env_id, clean in enumerate(image):
                valid = clean[..., 4].isfinite() & (clean[..., 4] > 0)
                adjacent = valid[:, :-1] & valid[:, 1:]
                for mode, config in conditions.items():
                    result = augment_policy_image(clean, config, camera_noise_seed(seed, env_id, 0, 0))
                    err = result[..., 4] - clean[..., 4]
                    rgb_rmse = (result[..., :3] - clean[..., :3]).square().mean().sqrt().item()
                    depth_rmse = 1000 * err[valid].square().mean().sqrt().item()
                    assert torch.equal(result[..., 3], clean[..., 3]) and not err[~valid].any()
                    assert (rgb_rmse > 0) == (mode == "rgb_contrast")
                    rho = None
                    if mode.startswith("depth_"):
                        rho = torch.corrcoef(torch.stack([err[:, :-1][adjacent], err[:, 1:][adjacent]]))[0, 1].item()
                        assert 7 <= depth_rmse <= 9
                        assert abs(rho) < .05 if mode == "depth_iid" else rho > .8
                    else:
                        assert depth_rmse == 0
                    if mode == "depth_iid":
                        assert torch.equal(result[..., 4], tensor("policy_depth_m")[env_id])
                    rows.append(dict(run=run, seed=seed, env=env_id, mode=mode, rgb_rmse=rgb_rmse,
                                     depth_rmse_mm=depth_rmse, adjacent_r=rho, valid_pixels=int(valid.sum()),
                                     adjacent_pairs=int(adjacent.sum())))
    return dict(renderer="physx_surface", source=str(root), source_sha256=hashes, appearance=appearance, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(measure(args.source), indent=2, allow_nan=False) + "\n")
