"""Morphological helpers implemented on top of numpy/scipy.

The implementations are independent of the SimpleITK version, which makes the
behaviour of the pipeline reproducible on every supported platform.
"""

from __future__ import annotations

import numpy as np
import SimpleITK as sitk

__all__ = [
    "largest_component",
    "label_components",
    "keep_two_largest",
    "erode_mm",
    "dilate_mm",
    "close_mm",
    "open_mm",
    "remove_small_components",
    "component_sizes",
]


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
        # No component is large enough: the result is an empty mask.  Keeping
        # the background instead would silently invert the meaning of the
        # mask.
        keep = np.zeros_like(labels, dtype=np.uint8)
    else:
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


# ---------------------------------------------------------------------------
# Morphology with a physical radius
# ---------------------------------------------------------------------------
def _ball_footprint(radius_mm: float, spacing_zyx: np.ndarray) -> np.ndarray:
    """A structuring element that is a ball of ``radius_mm`` in physical space.

    The footprint is built in the voxel grid but evaluated in millimetres, so
    the result is a true metric ball on an anisotropic acquisition - in
    contrast to a filter with a radius in voxels, which would produce an
    ellipsoid.
    """
    radii = np.maximum(np.ceil(radius_mm / np.asarray(spacing_zyx, dtype=float)), 1).astype(int)
    grid = np.ogrid[
        -radii[0] : radii[0] + 1,
        -radii[1] : radii[1] + 1,
        -radii[2] : radii[2] + 1,
    ]
    distance = np.zeros(grid[0].shape, dtype=float)
    for axis in range(3):
        distance = distance + (grid[axis] * float(spacing_zyx[axis])) ** 2
    return distance <= float(radius_mm) ** 2


def _array_spacing_zyx(image: sitk.Image) -> np.ndarray:
    """Spacing of the axes of the array (``[z, y, x]``)."""
    return np.asarray(image.GetSpacing(), dtype=float)[::-1]


def erode_mm(mask: sitk.Image, radius_mm: float) -> sitk.Image:
    """Erode a binary mask by a physical radius (millimetres)."""
    if radius_mm <= 0:
        return mask
    from scipy import ndimage

    footprint = _ball_footprint(radius_mm, _array_spacing_zyx(mask))
    array = sitk.GetArrayViewFromImage(mask).astype(bool)
    eroded = ndimage.binary_erosion(array, structure=footprint, border_value=0)
    result = sitk.GetImageFromArray(eroded.astype(np.uint8))
    result.CopyInformation(mask)
    return result


def dilate_mm(mask: sitk.Image, radius_mm: float) -> sitk.Image:
    """Dilate a binary mask by a physical radius (millimetres)."""
    if radius_mm <= 0:
        return mask
    from scipy import ndimage

    footprint = _ball_footprint(radius_mm, _array_spacing_zyx(mask))
    array = sitk.GetArrayViewFromImage(mask).astype(bool)
    dilated = ndimage.binary_dilation(array, structure=footprint, border_value=0)
    result = sitk.GetImageFromArray(dilated.astype(np.uint8))
    result.CopyInformation(mask)
    return result


def close_mm(mask: sitk.Image, radius_mm: float) -> sitk.Image:
    """Morphological closing with a physical radius (millimetres)."""
    if radius_mm <= 0:
        return mask
    return erode_mm(dilate_mm(mask, radius_mm), radius_mm)


def open_mm(mask: sitk.Image, radius_mm: float) -> sitk.Image:
    """Morphological opening with a physical radius (millimetres)."""
    if radius_mm <= 0:
        return mask
    return dilate_mm(erode_mm(mask, radius_mm), radius_mm)


def component_sizes(mask: sitk.Image) -> np.ndarray:
    """Size (in voxels) of every connected component, largest first."""
    labels, count = label_components(mask)
    if count == 0:
        return np.zeros(0, dtype=int)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    return np.sort(sizes[sizes > 0])[::-1]


def remove_small_components(
    mask: sitk.Image,
    minimum_size: int = 200,
    keep_largest: bool = False,
) -> tuple[sitk.Image, int]:
    """Remove the connected components that are too small to be anatomy.

    In contrast to the "largest component" filter, every component that could
    be a real structure is kept: the cerebellum and the brain stem stay
    independent, only the noise islands disappear.

    Returns the filtered mask and the number of removed components.
    """
    labels, count = label_components(mask)
    if count <= 1:
        return mask, 0

    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    keep = np.nonzero(sizes >= minimum_size)[0]
    if keep_largest and keep.size:
        keep = np.array([int(keep[np.argmax(sizes[keep])])])
    removed = int(count - keep.size)

    result = sitk.GetImageFromArray(np.isin(labels, keep).astype(np.uint8))
    result.CopyInformation(mask)
    return result, removed
