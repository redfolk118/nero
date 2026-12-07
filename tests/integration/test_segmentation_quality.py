"""Integration tests of the segmentation on the ten acquisition scenarios.

The scenarios are the ones of the specification:

1. a DICOM study with an axial orientation,
2. a DICOM study with a sagittal orientation,
3. a DICOM study with a coronal orientation,
4. a volume with an inverted superior axis,
5. an MRI that covers the upper neck,
6. an MRI without the neck in the field of view,
7. an MRI with a strongly tilted head,
8. an MRI with an inhomogeneous intensity,
9. an MRI with artefacts,
10. an MRI with a partially cropped head.

Every scenario checks that the physical coordinates survive the
transformations, and that the anatomical acceptance criteria are met.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import SimpleITK as sitk
from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, MRImageStorage, generate_uid

from neuromap3d.mri.dicom_loader import load_dicom_series
from neuromap3d.mri.morphology import label_components
from neuromap3d.mri.preprocessing import compute_head_mask
from neuromap3d.segmentation.brain import segment_brain
from neuromap3d.segmentation.masks import MaskStatus, validate_mask
from neuromap3d.segmentation.neck import analyze_neck
from neuromap3d.segmentation.skull import segment_skull

from phantoms import (
    make_artifact_phantom,
    make_cropped_phantom,
    make_inhomogeneous_phantom,
    make_inverted_z_phantom,
    make_phantom_image,
    make_phantom_image_with_neck,
    make_tilted_phantom,
)

#: The array axes of SimpleITK correspond to the grid axes as follows.
_ARRAY_TO_GRID = {0: 2, 1: 1, 2: 0}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _volume_cm3(mask: sitk.Image | None) -> float:
    if mask is None:
        return 0.0
    voxels = float(sitk.GetArrayViewFromImage(mask).sum())
    spacing = np.asarray(mask.GetSpacing(), dtype=float)
    return voxels * float(np.prod(spacing)) / 1000.0


def _head_bounds(image: sitk.Image, fraction: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """Physical bounding box (scanner RAS) of the head.

    The threshold is derived from the data itself, so that the comparison
    also works for a volume whose intensities were scaled (a DICOM study
    stores the values as integers) or normalised (the preprocessing).
    """
    array = sitk.GetArrayViewFromImage(image)
    if array.size == 0:
        return np.zeros(3), np.zeros(3)
    low = float(np.percentile(array, 5))
    high = float(np.percentile(array, 99.5))
    level = low + fraction * max(high - low, 1e-6)
    selection = array > level
    if not selection.any():
        return np.zeros(3), np.zeros(3)
    from neuromap3d.segmentation.anatomy import ras_points_of

    points = ras_points_of(
        sitk.GetImageFromArray(selection.astype(np.uint8)), image
    )
    return points.min(axis=0), points.max(axis=0)


def _head_centroid(image: sitk.Image) -> np.ndarray:
    """Centre of gravity of the head (scanner RAS, millimetres)."""
    array = sitk.GetArrayViewFromImage(image)
    if array.size == 0:
        return np.zeros(3)
    low = float(np.percentile(array, 5))
    high = float(np.percentile(array, 99.5))
    selection = array > low + 0.5 * max(high - low, 1e-6)
    if not selection.any():
        return np.zeros(3)
    from neuromap3d.segmentation.anatomy import ras_points_of

    points = ras_points_of(
        sitk.GetImageFromArray(selection.astype(np.uint8)), image
    )
    return points.mean(axis=0)


def _dicom_layout(slice_axis: int) -> tuple[int, int]:
    """(row axis, column axis) of the DICOM image for a slice axis."""
    if slice_axis == 0:      # axial: the rows run along y, the columns along x
        return 1, 2
    if slice_axis == 1:      # coronal: the rows run along z, the columns along x
        return 0, 2
    return 0, 1              # sagittal: the rows run along z, the columns along y


def _write_dicom_series(
    directory: Path,
    image: sitk.Image,
    slice_axis: int,
) -> Path:
    """Write a volume as a DICOM series with the given slice axis."""
    directory.mkdir(parents=True, exist_ok=True)
    array = sitk.GetArrayViewFromImage(image)
    direction = np.asarray(image.GetDirection(), dtype=float).reshape(3, 3)
    origin = np.asarray(image.GetOrigin(), dtype=float)
    spacing = np.asarray(image.GetSpacing(), dtype=float)

    row_axis, col_axis = _dicom_layout(slice_axis)

    # The direction of the columns (the ITK x axis) and of the rows (the ITK
    # y axis), converted from RAS to LPS.
    flip = np.diag([-1.0, -1.0, 1.0])
    col_dir = flip @ direction[:, _ARRAY_TO_GRID[col_axis]]
    row_dir = flip @ direction[:, _ARRAY_TO_GRID[row_axis]]

    series_uid = generate_uid()
    study_uid = generate_uid()
    slice_count = array.shape[slice_axis]

    for index in range(slice_count):
        # The 2D image of the slice.
        pixels = np.take(array, index, axis=slice_axis)
        scaled = np.clip(pixels * 1000.0, 0, 65535).astype(np.uint16)

        # The position of the first voxel of the slice.
        grid_index = [0.0, 0.0, 0.0]
        grid_index[_ARRAY_TO_GRID[slice_axis]] = float(index)
        ras_position = origin + direction @ (np.asarray(grid_index) * spacing)
        lps_position = flip @ ras_position

        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID = MRImageStorage
        meta.MediaStorageSOPInstanceUID = generate_uid()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian

        ds = FileDataset(
            str(directory / f"slice{index:04d}.dcm"), Dataset(), file_meta=meta
        )
        ds.SOPClassUID = MRImageStorage
        ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
        ds.Modality = "MR"
        ds.PatientName = "Test^Phantom"
        ds.PatientID = "TEST-001"
        ds.StudyInstanceUID = study_uid
        ds.SeriesInstanceUID = series_uid
        ds.SeriesNumber = 1
        ds.SeriesDescription = "synthetic"
        ds.InstanceNumber = index + 1
        ds.PatientPosition = "HFS"
        ds.Rows = int(pixels.shape[0])
        ds.Columns = int(pixels.shape[1])
        ds.PixelSpacing = [float(spacing[_ARRAY_TO_GRID[row_axis]]),
                           float(spacing[_ARRAY_TO_GRID[col_axis]])]
        ds.SliceThickness = float(spacing[_ARRAY_TO_GRID[slice_axis]])
        ds.ImageOrientationPatient = [
            float(col_dir[0]), float(col_dir[1]), float(col_dir[2]),
            float(row_dir[0]), float(row_dir[1]), float(row_dir[2]),
        ]
        ds.ImagePositionPatient = [
            float(lps_position[0]), float(lps_position[1]), float(lps_position[2])
        ]
        ds.BitsAllocated = 16
        ds.BitsStored = 16
        ds.HighBit = 15
        ds.PixelRepresentation = 0
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.RescaleSlope = 1
        ds.RescaleIntercept = 0
        ds.PixelData = scaled.tobytes()

        ds.save_as(str(directory / f"slice{index:04d}.dcm"), enforce_file_format=True)

    return directory


# ---------------------------------------------------------------------------
# 1-3: the DICOM orientations
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "slice_axis,name",
    [(0, "axial"), (2, "sagittal"), (1, "coronal")],
)
def test_dicom_orientation_preserves_the_physical_coordinates(
    tmp_path: Path, slice_axis: int, name: str
) -> None:
    """A DICOM study of any orientation must land in the same physical place."""
    source = make_phantom_image(scale=0.5)
    folder = _write_dicom_series(tmp_path / name, source, slice_axis)

    loaded, info = load_dicom_series(folder)

    assert info.orientation  # the orientation is reported
    # A sagittal or a coronal study stores the same data in a different axis
    # order, therefore the size of the grid differs as well.
    assert int(np.prod(loaded.GetSize())) == int(np.prod(source.GetSize()))
    assert sorted(loaded.GetSpacing()) == sorted(source.GetSpacing())

    source_lower, source_upper = _head_bounds(source)
    loaded_lower, loaded_upper = _head_bounds(loaded)

    assert np.allclose(loaded_lower, source_lower, atol=1.5), name
    assert np.allclose(loaded_upper, source_upper, atol=1.5), name


@pytest.mark.parametrize(
    "slice_axis,name",
    [(0, "axial"), (2, "sagittal"), (1, "coronal")],
)
def test_dicom_orientation_segments_the_brain(
    tmp_path: Path, slice_axis: int, name: str
) -> None:
    """The brain must be found in a DICOM study of any orientation."""
    source = make_phantom_image(scale=0.5)
    folder = _write_dicom_series(tmp_path / name, source, slice_axis)
    loaded, _info = load_dicom_series(folder)

    result = segment_brain(loaded, compute_head_mask(loaded))

    assert _volume_cm3(result.brain_mask) > 0.0
    # The brain of the cropped phantom is a large part of the volume.
    assert _volume_cm3(result.brain_mask) > 100.0


# ---------------------------------------------------------------------------
# 4: the inverted superior axis
# ---------------------------------------------------------------------------
def test_inverted_z_axis_keeps_the_physical_coordinates() -> None:
    source = make_phantom_image()
    inverted = make_inverted_z_phantom()

    source_lower, source_upper = _head_bounds(source)
    inverted_lower, inverted_upper = _head_bounds(inverted)

    assert np.allclose(inverted_lower, source_lower, atol=1e-3)
    assert np.allclose(inverted_upper, source_upper, atol=1e-3)


def test_inverted_z_axis_segments_the_same_brain() -> None:
    source = make_phantom_image()
    inverted = make_inverted_z_phantom()

    straight = segment_brain(source, compute_head_mask(source))
    flipped = segment_brain(inverted, compute_head_mask(inverted))

    assert _volume_cm3(flipped.brain_mask) == pytest.approx(
        _volume_cm3(straight.brain_mask), rel=0.02
    )


# ---------------------------------------------------------------------------
# 5 and 6: the neck
# ---------------------------------------------------------------------------
def test_the_neck_does_not_reach_the_brain_mask() -> None:
    """The neck must not be part of the brain mask."""
    image = make_phantom_image_with_neck()
    result = segment_brain(image, compute_head_mask(image))

    brain = result.brain_mask
    assert brain is not None

    # The brain of the phantom reaches down to -60 mm; the neck starts below
    # that.  The mask must not contain the column of the neck.
    from neuromap3d.segmentation.anatomy import ras_points_of

    points = ras_points_of(brain, image)
    assert float(points[:, 2].min()) > -65.0


def test_the_brain_is_the_same_with_and_without_the_neck() -> None:
    with_neck = make_phantom_image_with_neck()
    without = make_phantom_image()

    first = segment_brain(with_neck, compute_head_mask(with_neck))
    second = segment_brain(without, compute_head_mask(without))

    assert _volume_cm3(first.brain_mask) == pytest.approx(
        _volume_cm3(second.brain_mask), rel=0.03
    )


def test_a_head_without_a_neck_is_not_cut() -> None:
    """A study without a neck must not be cut."""
    image = make_phantom_image()
    head_mask = compute_head_mask(image)

    analysis = analyze_neck(head_mask, image)

    assert analysis.cut_level is None
    assert analysis.status == "not_required"


def test_the_neck_is_detected_with_a_confidence() -> None:
    image = make_phantom_image_with_neck()
    head_mask = compute_head_mask(image)

    analysis = analyze_neck(head_mask, image)

    assert analysis.cut_level is not None
    assert analysis.confidence > 0.5
    assert analysis.narrow_length_mm > 20.0


# ---------------------------------------------------------------------------
# 7-10: the remaining scenarios
# ---------------------------------------------------------------------------
def test_a_tilted_head_is_still_segmented() -> None:
    image = make_tilted_phantom(degrees=25.0, with_neck=True)

    result = segment_brain(image, compute_head_mask(image))

    assert _volume_cm3(result.brain_mask) > 0.0
    from neuromap3d.segmentation.anatomy import ras_points_of

    points = ras_points_of(result.brain_mask, image)
    # The tilt must not move the brain out of the head.
    assert float(points[:, 2].min()) > -90.0


def test_an_inhomogeneous_intensity_is_handled() -> None:
    image = make_inhomogeneous_phantom()

    result = segment_brain(image, compute_head_mask(image))

    assert _volume_cm3(result.brain_mask) > 0.0
    assert result.confidence > 0.0


def test_artifacts_do_not_destroy_the_segmentation() -> None:
    image = make_artifact_phantom()

    result = segment_brain(image, compute_head_mask(image))

    assert _volume_cm3(result.brain_mask) > 0.0
    # The artefacts must not produce stray islands in the mask.
    _labels, components = label_components(result.brain_mask)
    assert components <= 2


def test_a_cropped_head_is_still_segmented() -> None:
    image = make_cropped_phantom()

    result = segment_brain(image, compute_head_mask(image))

    assert _volume_cm3(result.brain_mask) > 0.0


# ---------------------------------------------------------------------------
# The acceptance criteria
# ---------------------------------------------------------------------------
def test_the_deep_structures_survive() -> None:
    """The cerebellum and the brain stem must not be cut away."""
    image = make_phantom_image_with_neck()
    result = segment_brain(image, compute_head_mask(image))

    assert result.cerebellum is not None
    assert result.brainstem is not None
    assert _volume_cm3(result.cerebellum) > 0.0
    assert _volume_cm3(result.brainstem) > 0.0


def test_the_cervical_vertebrae_stay_out_of_the_skull() -> None:
    """The skull must not grow a tube of the neck."""
    image = make_phantom_image_with_neck()
    head_mask = compute_head_mask(image)
    brain = segment_brain(image, head_mask)

    skull = segment_skull(image, head_mask, brain.brain_mask)

    from neuromap3d.segmentation.skull import _inferior_extent_mm

    brain_bottom = _inferior_extent_mm(brain.brain_mask)
    skull_bottom = _inferior_extent_mm(skull.mask)
    assert skull_bottom == pytest.approx(brain_bottom, abs=8.0)


def test_the_masks_pass_the_control() -> None:
    """The control of the masks must not report a failure."""
    image = make_phantom_image_with_neck()
    head_mask = compute_head_mask(image)
    brain = segment_brain(image, head_mask)
    skull = segment_skull(image, head_mask, brain.brain_mask)

    validation = validate_mask(
        brain.brain_mask,
        image,
        "brain",
        other_masks={"skull": skull.mask, "gray_matter": brain.gray_matter},
        confidence=brain.confidence,
    )

    assert validation.status != MaskStatus.FAIL
    assert validation.volume_cm3 > 0.0
    assert validation.bounding_box[1][2] > validation.bounding_box[0][2]


def test_the_physical_coordinates_survive_the_preprocessing() -> None:
    """Every step of the pipeline has to preserve the physical geometry."""
    from neuromap3d.mri.preprocessing import preprocess

    image = sitk.Cast(make_phantom_image() * 1000, sitk.sitkInt16)
    from neuromap3d.core.configuration import ProcessingConfig

    config = ProcessingConfig()
    config.denoise = True
    config.bias_field_iterations = 2
    result = preprocess(image, config)
    processed = result.image
    assert any(record.name.endswith("(N4)") for record in result.records)
    assert not result.warnings

    assert processed.GetSize() == image.GetSize()
    assert np.allclose(processed.GetSpacing(), image.GetSpacing())
    assert np.allclose(
        np.asarray(processed.GetDirection()), np.asarray(image.GetDirection())
    )
    # The origin may only differ by the shift of the N4 filter, but the
    # physical position of the data has to stay the same.
    assert np.allclose(processed.GetOrigin(), image.GetOrigin(), atol=2.0)

    # The intensities are normalised by the preprocessing, so the boundary of
    # the head shifts by a fraction of a millimetre; the centre of gravity
    # must not move at all.
    assert np.allclose(_head_centroid(processed), _head_centroid(image), atol=2.0)
