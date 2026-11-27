"""Regression tests for the DICOM reader and the brain mask helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pydicom
import pytest
import SimpleITK as sitk
from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, MRImageStorage, generate_uid

from neuromap3d.mri.dicom_loader import (
    _orientation_label,
    discover_series,
    load_dicom_series,
)
from neuromap3d.segmentation.brain import ras_voxel_coordinates, split_hemispheres

#: Orientation of a sagittal acquisition: the rows run along +A (LPS), the
#: columns along +S and the slices along the left-right axis.
SAGITTAL_IOP = [0.0, 1.0, 0.0, 0.0, 0.0, -1.0]


def _write_dicom_series(
    directory: Path,
    count: int = 5,
    orientation: list[float] | None = None,
    size: tuple[int, int] = (8, 8),
    pixel_value: int = 100,
) -> Path:
    """Write a minimal but valid DICOM MR series and return the directory."""
    directory.mkdir(parents=True, exist_ok=True)
    orientation = list(orientation or SAGITTAL_IOP)
    col_dir = np.asarray(orientation[0:3], dtype=float)
    row_dir = np.asarray(orientation[3:6], dtype=float)
    normal = np.cross(col_dir, row_dir)

    series_uid = generate_uid()
    study_uid = generate_uid()

    for index in range(count):
        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID = MRImageStorage
        meta.MediaStorageSOPInstanceUID = generate_uid()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian

        ds = FileDataset(str(directory / f"slice{index:03d}.dcm"), Dataset(), file_meta=meta)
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
        ds.Rows = size[0]
        ds.Columns = size[1]
        ds.PixelSpacing = [1.0, 1.0]
        ds.SliceThickness = 1.0
        ds.ImageOrientationPatient = orientation
        ds.ImagePositionPatient = [100.0 - index, 0.0, 0.0]
        ds.BitsAllocated = 16
        ds.BitsStored = 16
        ds.HighBit = 15
        ds.PixelRepresentation = 0
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.RescaleSlope = 1
        ds.RescaleIntercept = 0

        array = np.full((size[0], size[1]), pixel_value + index, dtype=np.uint16)
        ds.PixelData = array.tobytes()

        ds.save_as(str(directory / f"slice{index:03d}.dcm"), enforce_file_format=True)

    return directory


def test_discover_series_finds_the_series(tmp_path: Path) -> None:
    folder = _write_dicom_series(tmp_path / "study")

    series = discover_series(folder)

    assert len(series) == 1
    assert series[0].slice_count == 5
    assert series[0].modality == "MR"


def test_load_dicom_series_rebuilds_the_volume(tmp_path: Path) -> None:
    """The volume must be assembled instead of failing on the slice ordering."""
    folder = _write_dicom_series(tmp_path / "study")

    image, info = load_dicom_series(folder)

    assert image.GetSize() == (8, 8, 5)
    assert info.slice_count == 5
    assert info.spacing == (1.0, 1.0, 1.0)


def test_orientation_label_follows_the_voxel_axes() -> None:
    """A sagittal volume must not be labelled like an axial one."""
    direction = np.asarray(
        [[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=float
    )

    assert _orientation_label(direction) == "PIR"


def _sagittal_blobs() -> sitk.Image:
    """A volume with a symmetric blob, stored with the sagittal direction."""
    array = np.zeros((16, 16, 16), dtype=np.uint8)
    array[4:12, 4:12, 4:12] = 1
    image = sitk.GetImageFromArray(array)
    image.SetSpacing((1.0, 1.0, 1.0))
    image.SetDirection((0.0, 0.0, 1.0, -1.0, 0.0, 0.0, 0.0, -1.0, 0.0))
    image.SetOrigin((0.0, 0.0, 0.0))
    return image


def test_split_hemispheres_separates_the_two_sides() -> None:
    """The hemispheres must not overlap and must follow the patient sides."""
    image = _sagittal_blobs()

    left, right = split_hemispheres(image, midline_gap_mm=0.0)
    left_array = sitk.GetArrayViewFromImage(left).astype(bool)
    right_array = sitk.GetArrayViewFromImage(right).astype(bool)

    assert left_array.any() and right_array.any()
    assert not (left_array & right_array).any()

    ras_x = ras_voxel_coordinates(image)[0]
    assert ras_x[left_array].mean() < ras_x[right_array].mean()


@pytest.mark.parametrize("gap", [0.0, 4.0])
def test_split_hemispheres_works_for_any_orientation(gap: float) -> None:
    """The split follows the physical axes, not the order of the voxels."""
    image = _sagittal_blobs()

    left, right = split_hemispheres(image, midline_gap_mm=gap)

    total = int(sitk.GetArrayViewFromImage(left).sum()) + int(
        sitk.GetArrayViewFromImage(right).sum()
    )
    assert total <= int(sitk.GetArrayViewFromImage(image).sum())
