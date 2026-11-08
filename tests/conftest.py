"""Shared test fixtures.

The tests use a synthetic head phantom (an analytic T1-like volume) so that
the complete pipeline can be validated without patient data.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import SimpleITK as sitk

#: Semi axes of the phantom head (mm): right-left, anterior-posterior, up-down.
HEAD_AXES = (75.0, 95.0, 90.0)
BRAIN_AXES = (58.0, 72.0, 60.0)


def _ellipsoid_value(coordinates: np.ndarray, axes: tuple[float, float, float]) -> np.ndarray:
    x, y, z = coordinates
    return (x / axes[0]) ** 2 + (y / axes[1]) ** 2 + (z / axes[2]) ** 2


def make_phantom_image(spacing: float = 2.0) -> sitk.Image:
    """Create a synthetic head volume in the RAS convention.

    The volume contains a bright scalp, a dark skull shell and a bright
    brain, which is enough to exercise the whole pipeline.
    """
    bounds = (110.0, 120.0, 115.0)
    axes = [
        np.arange(-bounds[0], bounds[0] + spacing / 2, spacing),
        np.arange(-bounds[1], bounds[1] + spacing / 2, spacing),
        np.arange(-bounds[2], bounds[2] + spacing / 2, spacing),
    ]
    grid = np.meshgrid(*axes, indexing="ij")
    x, y, z = grid

    head = _ellipsoid_value(grid, HEAD_AXES)
    brain = _ellipsoid_value(grid, BRAIN_AXES)

    volume = np.full(head.shape, 0.04, dtype=np.float32)

    # scalp and soft tissue
    volume[head <= 1.0] = 0.55
    # skull: dark shell between 88 % and 97 % of the head radius
    volume[(head > 0.88) & (head <= 0.97) & (brain > 1.0)] = 0.12
    # brain tissue
    volume[brain <= 1.0] = 0.78
    # white matter core
    volume[_ellipsoid_value(grid, tuple(a * 0.75 for a in BRAIN_AXES)) <= 1.0] = 0.88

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


@pytest.fixture(scope="session")
def phantom_image() -> sitk.Image:
    return make_phantom_image()


@pytest.fixture(scope="session")
def phantom_image_path(tmp_path_factory) -> Path:
    """The phantom written as a NIfTI file (session scope)."""
    target = tmp_path_factory.mktemp("phantom") / "phantom.nii.gz"
    sitk.WriteImage(make_phantom_image(), str(target), True)
    return target


@pytest.fixture(scope="session")
def phantom_landmark_positions() -> dict[str, np.ndarray]:
    return phantom_landmarks()


@pytest.fixture()
def phantom_nifti(tmp_path: Path) -> Path:
    target = tmp_path / "phantom.nii.gz"
    sitk.WriteImage(make_phantom_image(), str(target), True)
    return target


@pytest.fixture()
def processing_config():
    from neuromap3d.core.configuration import ProcessingConfig

    config = ProcessingConfig()
    config.bias_field_iterations = 2
    config.bias_field_shrink_factors = (2, 1)
    config.denoise = False
    return config
