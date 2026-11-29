"""Visibility scoring that rejects a missing or mostly clipped target region."""

import numpy as np


def estimated_visibility(depth_m: np.ndarray, target_mask: np.ndarray, *, nominal_area: int) -> float | None:
    mask = target_mask > 0.5
    area = int(mask.sum())
    if area < nominal_area / 2:
        return None
    depth = depth_m[mask]
    valid = np.isfinite(depth) & (depth > 0)
    occluded_or_invalid = ~valid | ((depth >= 0.1) & (depth <= 0.4))
    return float(1.0 - occluded_or_invalid.sum() / area)


def silhouette_counts(scene: np.ndarray, target: np.ndarray) -> tuple[int, int, bool]:
    """Return visible and projected fruit pixels, plus validity of the complete observation."""
    silhouette = np.isfinite(target)
    valid = np.isfinite(scene) & (scene > 0)
    area = int(silhouette.sum())
    border = silhouette[0].any() or silhouette[-1].any() or silhouette[:, 0].any() or silhouette[:, -1].any()
    usable = area > 0 and not border and valid[silhouette].all()
    visible = int((np.abs(scene[silhouette] - target[silhouette]) <= 1e-5).sum())
    return visible, area, bool(usable)


def candidate_stratum(row: dict) -> str:
    if not row["valid"] or not row["reference_valid"]:
        return "invalid"
    fraction = row["fraction"]
    if fraction < 0.9 and row["visible_without_plant"] < .9 * row["area"]:
        return "other_occlusion"
    if fraction < .5:
        return "low"
    if fraction < .9:
        return "middle"
    return "high"
