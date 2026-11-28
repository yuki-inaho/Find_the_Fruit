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
