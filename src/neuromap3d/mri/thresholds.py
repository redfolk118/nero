"""Threshold estimation helpers.

The Otsu threshold is computed directly on the voxel data, which avoids the
differences between the SimpleITK versions and works for any input image.
"""

from __future__ import annotations

import numpy as np
import SimpleITK as sitk

__all__ = ["otsu_threshold_array", "otsu_threshold_image", "minimum_intensity_mask"]


def otsu_threshold_array(
    array: np.ndarray, bins: int = 256, mask: np.ndarray | None = None
) -> float:
    """Otsu threshold of a numpy array.

    Parameters
    ----------
    array:
        The voxel values.
    bins:
        Number of histogram bins.
    mask:
        Optional boolean mask; only the masked voxels take part in the
        histogram.  This is used to compute the threshold of a region of
        interest (for example the interior of the head) instead of the whole
        volume.
    """
    data = np.asarray(array, dtype=float)
    if mask is not None:
        data = data[np.asarray(mask, dtype=bool)]
    finite = data[np.isfinite(data)]
    if finite.size == 0:
        return 0.0
    if finite.max() == finite.min():
        return float(finite.min())

    hist, edges = np.histogram(finite, bins=bins)
    hist = hist.astype(float)
    total = hist.sum()
    if total == 0:
        return 0.0
    centers = (edges[:-1] + edges[1:]) / 2.0
    omega = np.cumsum(hist) / total
    mu = np.cumsum(hist * centers) / total
    mu_t = mu[-1]
    denom = omega * (1.0 - omega)
    with np.errstate(divide="ignore", invalid="ignore"):
        sigma_b = np.where(denom > 0, (mu_t * omega - mu) ** 2 / denom, 0.0)
    return float(centers[int(np.argmax(sigma_b))])


def otsu_threshold_image(
    image: sitk.Image, mask: np.ndarray | None = None
) -> float:
    """Otsu threshold of a SimpleITK image (optionally within a mask)."""
    return otsu_threshold_array(sitk.GetArrayViewFromImage(image), mask=mask)


def minimum_intensity_mask(image: sitk.Image, threshold: float) -> sitk.Image:
    """Make a binary mask without converting infinity to an integer threshold."""
    data = sitk.GetArrayViewFromImage(image)
    if not np.issubdtype(data.dtype, np.integer):
        return sitk.BinaryThreshold(image, threshold, float("inf"), 1, 0)
    mask = sitk.GetImageFromArray((data >= threshold).astype(np.uint8))
    mask.CopyInformation(image)
    return mask
