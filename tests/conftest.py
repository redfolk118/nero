"""Shared test fixtures.

The tests use a synthetic head phantom (an analytic T1-like volume) so that
the complete pipeline can be validated without patient data.  The generators
live in :mod:`phantoms`, so that they can be imported from every test package.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import SimpleITK as sitk

from phantoms import (
    BRAIN_AXES,
    HEAD_AXES,
    NECK_BOTTOM,
    NECK_RADIUS,
    NECK_TOP,
    make_artifact_phantom,
    make_cropped_phantom,
    make_inhomogeneous_phantom,
    make_inverted_z_phantom,
    make_phantom_image,
    make_phantom_image_with_neck,
    make_tilted_phantom,
    phantom_landmarks,
)

__all__ = [
    "BRAIN_AXES",
    "HEAD_AXES",
    "NECK_BOTTOM",
    "NECK_RADIUS",
    "NECK_TOP",
    "make_artifact_phantom",
    "make_cropped_phantom",
    "make_inhomogeneous_phantom",
    "make_inverted_z_phantom",
    "make_phantom_image",
    "make_phantom_image_with_neck",
    "make_tilted_phantom",
    "phantom_landmarks",
]


@pytest.fixture(autouse=True)
def isolated_synthstrip_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the tests away from a SynthStrip installation of the machine.

    The machine of the developer can have FreeSurfer installed and the
    environment can point to it (``SYNTHSTRIP_BIN``, ``FREESURFER_HOME``).
    A test that means "the backend is not there" stubs ``shutil.which`` only,
    and the environment variables would then lead it to the real backend:
    the test would run the inference of the model for minutes and fail.
    Every test starts without the variables; the tests that need one set it
    themselves.
    """
    for name in (
        "SYNTHSTRIP_BIN",
        "SYNTHSTRIP_MODEL",
        "SYNTHSTRIP_PYTHON",
        "FREESURFER_HOME",
    ):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(scope="session")
def phantom_image() -> sitk.Image:
    return make_phantom_image()


@pytest.fixture(scope="session")
def phantom_image_with_neck() -> sitk.Image:
    """The phantom that continues into the upper neck."""
    return make_phantom_image_with_neck()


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
