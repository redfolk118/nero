"""Morphological helpers implemented on top of numpy/scipy.

The implementations are independent of the SimpleITK version, which makes the
behaviour of the pipeline reproducible on every supported platform.
"""

from __future__ import annotations

import numpy as np
import SimpleITK as sitk

__all__ = ["largest_component", "label_components", "keep_two_largest"]


def label_components(mask: sitk.Image, fully_connected: bool = True) -> tuple[np.ndarray, int]:
    """Label the connected components of a binary mask.

    Returns the label array (SimpleITK order ``[z, y, x]``) and the number of
    components.
    """
    from scipy import ndimage

    array = sitk.GetArrayViewFromImage(mask).astype(bool)
    structure = (
        ndimage.generate_binary_structure(3, 2) if fully_connected
        else ndimage.generate_binary_structure(3, 1)
    )
    labels, count = ndimage.label(array, structure=structure)
    return labels, int(count)


def largest_component(mask: sitk.Image, minimum_size: int = 1000) -> sitk.Image:
    """Keep only the largest connected component of a binary mask."""
    labels, count = label_components(mask)
    if count == 0:
        result = sitk.GetImageFromArray(
            np.zeros(sitk.GetArrayViewFromImage(mask).shape, dtype=np.uint8)
        )
        result.CopyInformation(mask)
        return result

    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    best = int(np.argmax(sizes))
    if sizes[best] < minimum_size:
        best = 0
    keep = (labels == best).astype(np.uint8)

    result = sitk.GetImageFromArray(keep)
    result.CopyInformation(mask)
    return result


def keep_two_largest(mask: sitk.Image, minimum_size: int = 500) -> sitk.Image:
    """Keep the two largest connected components (e.g. the hemispheres)."""
    labels, count = label_components(mask)
    if count == 0:
        return mask
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    order = np.argsort(sizes)[::-1]
    keep_labels = [int(label) for label in order[:2] if sizes[label] >= minimum_size]
    keep = np.isin(labels, keep_labels).astype(np.uint8)
    result = sitk.GetImageFromArray(keep)
    result.CopyInformation(mask)
    return result
