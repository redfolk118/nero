"""Synthetic head phantoms for the tests.

The generators live in their own module so that every test package can import
them, independently of the ``conftest`` of the package it runs in.
"""

from __future__ import annotations

import numpy as np
import SimpleITK as sitk


#: Semi axes of the phantom head (mm): right-left, anterior-posterior, up-down.
HEAD_AXES = (75.0, 95.0, 90.0)
BRAIN_AXES = (58.0, 72.0, 60.0)


def _ellipsoid_value(coordinates: np.ndarray, axes: tuple[float, float, float]) -> np.ndarray:
    x, y, z = coordinates
    return (x / axes[0]) ** 2 + (y / axes[1]) ** 2 + (z / axes[2]) ** 2


def make_phantom_image(spacing: float = 2.0, scale: float = 1.0) -> sitk.Image:
    """Create a synthetic head volume in the RAS convention.

    The volume contains a bright scalp, a dark skull shell and a bright
    brain, which is enough to exercise the whole pipeline.

    ``scale`` shrinks the whole head, so that a small volume (for example
    for the DICOM tests) still contains a complete head.
    """
    head_axes = tuple(axis * scale for axis in HEAD_AXES)
    brain_axes = tuple(axis * scale for axis in BRAIN_AXES)
    bounds = (110.0 * scale, 120.0 * scale, 115.0 * scale)
    axes = [
        np.arange(-bounds[0], bounds[0] + spacing / 2, spacing),
        np.arange(-bounds[1], bounds[1] + spacing / 2, spacing),
        np.arange(-bounds[2], bounds[2] + spacing / 2, spacing),
    ]
    grid = np.meshgrid(*axes, indexing="ij")
    x, y, z = grid

    head = _ellipsoid_value(grid, head_axes)
    brain = _ellipsoid_value(grid, brain_axes)

    volume = np.full(head.shape, 0.04, dtype=np.float32)

    # scalp and soft tissue
    volume[head <= 1.0] = 0.55
    # skull: dark shell between 88 % and 97 % of the head radius
    volume[(head > 0.88) & (head <= 0.97) & (brain > 1.0)] = 0.12
    # brain tissue
    volume[brain <= 1.0] = 0.78
    # white matter core
    volume[_ellipsoid_value(grid, tuple(a * 0.75 for a in brain_axes)) <= 1.0] = 0.88

    rng = np.random.default_rng(42)
    volume += rng.normal(0.0, 0.012, volume.shape).astype(np.float32)

    # SimpleITK arrays are indexed [z, y, x].
    array = np.transpose(volume, (2, 1, 0)).astype(np.float32)
    image = sitk.GetImageFromArray(array)
    image.SetSpacing((spacing, spacing, spacing))
    image.SetDirection((1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))
    image.SetOrigin((-bounds[0], -bounds[1], -bounds[2]))
    return image


def phantom_landmarks() -> dict[str, np.ndarray]:
    """Analytical landmarks of the phantom (scanner RAS, millimetres)."""
    nasion_z = -15.0
    inion_z = -10.0
    ear_z = -15.0
    nasion_y = HEAD_AXES[1] * np.sqrt(1 - (nasion_z / HEAD_AXES[2]) ** 2)
    inion_y = -HEAD_AXES[1] * np.sqrt(1 - (inion_z / HEAD_AXES[2]) ** 2)
    ear_x = HEAD_AXES[0] * np.sqrt(1 - (ear_z / HEAD_AXES[2]) ** 2)
    return {
        "nasion": np.array([0.0, nasion_y, nasion_z]),
        "inion": np.array([0.0, inion_y, inion_z]),
        "lpa": np.array([-ear_x, 0.0, ear_z]),
        "rpa": np.array([ear_x, 0.0, ear_z]),
    }


#: Radius of the neck of the phantom with a neck (millimetres).
NECK_RADIUS = 52.0
#: The bright tissue of the neck starts at the base of the skull.
NECK_TOP = -62.0
NECK_BOTTOM = -160.0


def make_phantom_image_with_neck(spacing: float = 2.0, scale: float = 1.0) -> sitk.Image:
    """A head phantom that continues into the upper neck.

    The neck is modelled the way a T1 study looks like: the muscle is dark,
    the fat around the spinal canal is bright and therefore connects the brain
    with the neck.  A simple threshold would keep that bright column and the
    brain surface would grow a long tube below the skull base.
    """
    head_axes = tuple(axis * scale for axis in HEAD_AXES)
    brain_axes = tuple(axis * scale for axis in BRAIN_AXES)
    neck_radius = NECK_RADIUS * scale
    neck_top = NECK_TOP * scale
    neck_bottom = NECK_BOTTOM * scale
    canal_radius = 34.0 * scale

    bounds = (110.0 * scale, 120.0 * scale, 175.0 * scale)
    axes = [
        np.arange(-bounds[0], bounds[0] + spacing / 2, spacing),
        np.arange(-bounds[1], bounds[1] + spacing / 2, spacing),
        np.arange(-bounds[2], bounds[2] + spacing / 2, spacing),
    ]
    grid = np.meshgrid(*axes, indexing="ij")
    x, y, z = grid

    head = _ellipsoid_value(grid, head_axes)
    brain = _ellipsoid_value(grid, brain_axes)
    radius2 = x**2 + y**2
    neck = radius2 <= neck_radius**2
    neck_region = (z <= neck_top) & (z >= neck_bottom)

    volume = np.full(head.shape, 0.04, dtype=np.float32)
    volume[head <= 1.0] = 0.55          # scalp
    volume[(head > 0.88) & (head <= 0.97) & (brain > 1.0)] = 0.12   # skull
    volume[brain <= 1.0] = 0.78         # brain
    volume[neck & neck_region] = 0.55   # muscle
    volume[neck & neck_region & (radius2 >= canal_radius**2)] = 0.75  # fat

    rng = np.random.default_rng(42)
    volume += rng.normal(0.0, 0.012, volume.shape).astype(np.float32)

    array = np.transpose(volume, (2, 1, 0)).astype(np.float32)
    image = sitk.GetImageFromArray(array)
    image.SetSpacing((spacing, spacing, spacing))
    image.SetDirection((1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))
    image.SetOrigin((-bounds[0], -bounds[1], -bounds[2]))
    return image


# ---------------------------------------------------------------------------
# Acquisition scenarios
# ---------------------------------------------------------------------------
def _rotation_matrix(axis: int, degrees: float) -> np.ndarray:
    """A rotation of the direction matrix around one of its axes."""
    angle = np.deg2rad(degrees)
    cosine, sine = np.cos(angle), np.sin(angle)
    if axis == 0:  # around the left-right axis
        return np.array([[1, 0, 0], [0, cosine, -sine], [0, sine, cosine]])
    if axis == 1:  # around the anterior-posterior axis
        return np.array([[cosine, 0, sine], [0, 1, 0], [-sine, 0, cosine]])
    return np.array([[cosine, -sine, 0], [sine, cosine, 0], [0, 0, 1]])


def make_tilted_phantom(degrees: float = 25.0, with_neck: bool = False) -> sitk.Image:
    """A phantom whose head is strongly tilted in the scanner frame.

    The voxel data is not resampled: the direction matrix alone describes the
    oblique acquisition, exactly like a real tilted study.  The rotation is
    performed around the centre of the head, so that the head keeps its place
    in the scanner frame.
    """
    image = make_phantom_image_with_neck() if with_neck else make_phantom_image()
    direction = np.asarray(image.GetDirection(), dtype=float).reshape(3, 3)
    origin = np.asarray(image.GetOrigin(), dtype=float)
    spacing = np.asarray(image.GetSpacing(), dtype=float)
    size = np.asarray(image.GetSize(), dtype=float)

    rotation = _rotation_matrix(1, degrees)
    tilted = rotation @ direction

    # The centre of the volume in physical coordinates; the head is rotated
    # around it, so that it does not move.
    centre = origin + direction @ ((size - 1.0) * spacing / 2.0)
    new_origin = centre + rotation @ (origin - centre)

    image.SetDirection(tuple(tilted.ravel()))
    image.SetOrigin(tuple(new_origin))
    return image


def make_inverted_z_phantom(with_neck: bool = False) -> sitk.Image:
    """A volume whose superior axis points downwards.

    The third column of the direction matrix is negated and the origin is
    moved, so that the physical position of every voxel stays the same.
    """
    image = make_phantom_image_with_neck() if with_neck else make_phantom_image()
    array = sitk.GetArrayFromImage(image)
    flipped = np.flip(array, axis=0).copy()
    spacing = np.asarray(image.GetSpacing(), dtype=float)
    origin = np.asarray(image.GetOrigin(), dtype=float)
    direction = np.asarray(image.GetDirection(), dtype=float).reshape(3, 3)
    original_column = direction[:, 2].copy()

    direction[:, 2] *= -1.0
    # The origin has to be computed with the *original* direction, otherwise
    # the volume would be mirrored.
    new_origin = origin + original_column * spacing[2] * (array.shape[0] - 1)

    result = sitk.GetImageFromArray(flipped)
    result.SetSpacing(tuple(spacing))
    result.SetDirection(tuple(direction.ravel()))
    result.SetOrigin(tuple(new_origin))
    return result


def make_inhomogeneous_phantom(with_neck: bool = False) -> sitk.Image:
    """A phantom with a strong, smooth bias field."""
    image = make_phantom_image_with_neck() if with_neck else make_phantom_image()
    array = sitk.GetArrayFromImage(image).astype(np.float32)

    shape = array.shape
    grid = np.meshgrid(
        *[np.linspace(-1.0, 1.0, size) for size in shape], indexing="ij"
    )
    bias = (
        1.0
        + 0.45 * grid[0]
        - 0.30 * grid[1]
        + 0.20 * grid[2]
    )
    array = array * bias.astype(np.float32)

    result = sitk.GetImageFromArray(array)
    result.CopyInformation(image)
    return result


def make_artifact_phantom(with_neck: bool = False) -> sitk.Image:
    """A phantom with motion artefacts and a few bright streaks."""
    image = make_phantom_image_with_neck() if with_neck else make_phantom_image()
    array = sitk.GetArrayFromImage(image).astype(np.float32)

    rng = np.random.default_rng(7)
    shape = array.shape

    # A bright band (a motion artefact) across a few slices.
    for index in range(shape[0] // 3, shape[0] // 3 + 4):
        array[index] += rng.normal(0.0, 0.05, array[index].shape).astype(np.float32)

    # A few very bright voxels (spikes).
    spikes = rng.integers(0, shape[0], 40), rng.integers(0, shape[1], 40), rng.integers(
        0, shape[2], 40
    )
    array[spikes] = 2.5

    result = sitk.GetImageFromArray(array)
    result.CopyInformation(image)
    return result


def make_cropped_phantom(with_neck: bool = False) -> sitk.Image:
    """A phantom whose head is cut off at the top of the field of view."""
    image = make_phantom_image_with_neck() if with_neck else make_phantom_image()
    array = sitk.GetArrayFromImage(image)

    # The superior part of the head is missing.
    cut = int(array.shape[0] * 0.18)
    cropped = array[cut:, :, :].copy()

    spacing = np.asarray(image.GetSpacing(), dtype=float)
    origin = np.asarray(image.GetOrigin(), dtype=float)
    direction = np.asarray(image.GetDirection(), dtype=float).reshape(3, 3)
    new_origin = origin + direction[:, 2] * spacing[2] * cut

    result = sitk.GetImageFromArray(cropped)
    result.SetSpacing(tuple(spacing))
    result.SetDirection(tuple(direction.ravel()))
    result.SetOrigin(tuple(new_origin))
    return result
