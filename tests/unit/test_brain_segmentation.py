"""Segmentation of the brain: the neck must not become part of the brain.

A head study often covers the upper neck as well.  The neck is connected with
the brain through the bright epidural fat of the spinal canal, so a plain
threshold keeps it and the reconstructed brain grows a long column below the
skull base.

The tests use the analytic phantom of ``tests/conftest.py`` and its variant
with a neck.
"""

from __future__ import annotations

import os
import stat
import sys
from pathlib import Path

import numpy as np
import pytest
import SimpleITK as sitk

from neuromap3d.mri.preprocessing import compute_head_mask
from neuromap3d.segmentation.brain import segment_brain
from neuromap3d.segmentation.skull import segment_skull


def _voxel_volume_mm3(image: sitk.Image) -> float:
    spacing = np.asarray(image.GetSpacing(), dtype=float)
    return float(np.prod(spacing))


def _brain_volume_mm3(image: sitk.Image) -> float:
    array = sitk.GetArrayViewFromImage(image) > 0
    return float(array.sum()) * _voxel_volume_mm3(image)


def _inferior_extent_mm(image: sitk.Image) -> float:
    """The lowest filled level of the mask (scanner z, millimetres)."""
    array = sitk.GetArrayViewFromImage(image) > 0
    levels = np.nonzero(array.reshape(array.shape[0], -1).any(axis=1))[0]
    assert levels.size, "the mask is empty"
    origin = image.GetOrigin()[2]
    spacing = image.GetSpacing()[2]
    # the array is indexed [z, y, x], the z index grows upwards
    return float(origin + levels.min() * spacing)


@pytest.fixture(scope="module")
def head_phantom(phantom_image):
    return phantom_image


@pytest.fixture(scope="module")
def neck_phantom(phantom_image_with_neck):
    return phantom_image_with_neck


def test_the_neck_does_not_become_part_of_the_brain(neck_phantom, head_phantom):
    """The brain of the study with a neck must match the brain without a neck."""
    head_mask = compute_head_mask(neck_phantom)
    result = segment_brain(neck_phantom, head_mask)

    reference = segment_brain(head_phantom, compute_head_mask(head_phantom))

    volume = _brain_volume_mm3(result.brain_mask)
    reference_volume = _brain_volume_mm3(reference.brain_mask)
    assert volume == pytest.approx(reference_volume, rel=0.05)

    # the brain must not reach into the neck any more
    inferior = _inferior_extent_mm(result.brain_mask)
    assert inferior > -62.0


def test_the_neck_is_reported_to_the_user(neck_phantom):
    """The removal of the neck has to be visible in the report."""
    result = segment_brain(neck_phantom, compute_head_mask(neck_phantom))

    assert any("шейн" in warning for warning in result.warnings)


def test_a_head_without_a_neck_is_not_cut(neck_phantom, head_phantom):
    """The clean case must not trigger the cut at all."""
    result = segment_brain(head_phantom, compute_head_mask(head_phantom))

    assert not any("шейн" in warning for warning in result.warnings)
    assert _inferior_extent_mm(result.brain_mask) == pytest.approx(-59.0, abs=3.0)


def _permute_image(image: sitk.Image, perm: tuple[int, int, int]) -> sitk.Image:
    """Return the volume with the axes permuted, the geometry stays correct.

    ``perm[o]`` is the axis of the input that becomes the axis ``o`` of the
    output.  The array of SimpleITK is indexed ``[z, y, x]``, therefore the
    array axis ``a`` belongs to the physical axis ``2 - a``.
    """
    array = sitk.GetArrayFromImage(image)
    permuted = np.transpose(array, perm)

    direction = np.asarray(image.GetDirection(), dtype=float).reshape(3, 3)
    spacing = np.asarray(image.GetSpacing(), dtype=float)

    # the physical axis of the output: the output axis o holds the input axis
    # perm[o], and the array axis a belongs to the physical axis 2 - a
    physical = [2 - perm[o] for o in range(3)]
    new_direction = direction[:, [physical[2 - p] for p in range(3)]]

    # the physical position of the first voxel of the output: the input voxel
    # with the array indices perm
    index = np.zeros(3)
    for axis in range(3):
        index[2 - axis] = perm[axis]
    origin = np.asarray(image.GetOrigin(), dtype=float) + direction @ (spacing * index)

    result = sitk.GetImageFromArray(permuted)
    result.SetSpacing(tuple(float(spacing[2 - perm[o]]) for o in range(3)))
    result.SetDirection(tuple(float(value) for value in new_direction.flatten()))
    result.SetOrigin(tuple(float(value) for value in origin))
    return result


def test_the_skull_ends_at_the_base_of_the_skull(neck_phantom):
    """The skull must not grow a tube of the neck downwards."""
    head_mask = compute_head_mask(neck_phantom)
    brain = segment_brain(neck_phantom, head_mask)
    skull = segment_skull(neck_phantom, head_mask, brain.brain_mask)

    assert _inferior_extent_mm(skull.mask) == pytest.approx(
        _inferior_extent_mm(brain.brain_mask), abs=4.0
    )


@pytest.mark.parametrize("permutation", [(1, 0, 2), (2, 1, 0), (0, 2, 1)])
def test_the_cut_does_not_depend_on_the_orientation(neck_phantom, permutation):
    """A study stored in another orientation has to give the same result."""
    reference = segment_brain(neck_phantom, compute_head_mask(neck_phantom))
    reference_volume = _brain_volume_mm3(reference.brain_mask)

    permuted = _permute_image(neck_phantom, permutation)
    result = segment_brain(permuted, compute_head_mask(permuted))

    assert _brain_volume_mm3(result.brain_mask) == pytest.approx(
        reference_volume, rel=0.05
    )


def test_a_mirrored_study_is_cut_as_well(neck_phantom):
    """A volume whose downwards axis points the other way is cut as well."""
    reference = segment_brain(neck_phantom, compute_head_mask(neck_phantom))
    reference_volume = _brain_volume_mm3(reference.brain_mask)

    direction = np.asarray(neck_phantom.GetDirection(), dtype=float).reshape(3, 3)
    direction[2, :] *= -1.0
    flipped = sitk.Image(neck_phantom)
    flipped.SetDirection(tuple(direction.flatten()))

    result = segment_brain(flipped, compute_head_mask(flipped))

    assert _brain_volume_mm3(result.brain_mask) == pytest.approx(
        reference_volume, rel=0.05
    )


def _install_fake_synthstrip(directory: Path) -> Path:
    """A stand-in for ``mri_synthstrip`` that writes a simple mask."""
    script = directory / "mri_synthstrip"
    script.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        "import numpy as np\n"
        "import SimpleITK as sitk\n"
        "args = sys.argv[1:]\n"
        "source = args[args.index('--image') + 1]\n"
        "mask = args[args.index('--mask') + 1]\n"
        "image = sitk.ReadImage(source)\n"
        "array = sitk.GetArrayViewFromImage(image)\n"
        "result = (array > 0.6).astype(np.uint8)\n"
        "out = sitk.GetImageFromArray(result)\n"
        "out.CopyInformation(image)\n"
        "sitk.WriteImage(out, mask, True)\n"
    )
    script.chmod(script.stat().st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)
    return script


def test_the_automatic_mode_finds_the_same_structures_as_the_legacy_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, neck_phantom
) -> None:
    """The mask of the head has to reach the structures in both modes.

    The spinal cord is looked for inside the head; without the mask of the
    head the automatic mode could never find it and the structure would
    silently stay unavailable.
    """
    _install_fake_synthstrip(tmp_path)
    monkeypatch.setenv("SYNTHSTRIP_BIN", str(tmp_path / "mri_synthstrip"))

    image = neck_phantom
    head = compute_head_mask(image)

    automatic = segment_brain(
        image, head_mask=head, mode="automatic", output_path=tmp_path / "auto.nii.gz"
    )
    legacy = segment_brain(image, head_mask=head, mode="legacy")

    assert automatic.structure_status.keys() == legacy.structure_status.keys()
    assert automatic.structure_status["spinal_cord"] == legacy.structure_status[
        "spinal_cord"
    ]
