"""DICOM reader.

The reader supports a single DICOM file, a folder with a whole study and
selection of a specific series.  Spatial geometry (orientation, spacing,
position of every slice) is preserved: the volume is rebuilt from the
per-slice ImagePositionPatient / ImageOrientationPatient attributes instead
of assuming a regular axial grid.

Volumes are returned in the internal RAS convention (see
:mod:`neuromap3d.core.transformations`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import numpy as np
import pydicom
import SimpleITK as sitk

from ..core.project import SeriesInfo

__all__ = [
    "DicomSeries",
    "discover_series",
    "load_dicom_series",
    "read_dicom_metadata",
]

_SKIP_MODALITIES = {"SR", "RTSTRUCT", "RTDOSE", "RTPLAN", "RTRECORD", "REG", "SEG", "PR", "DOC"}


@dataclass
class DicomSeries:
    """A DICOM series together with the files that belong to it."""

    uid: str
    description: str = ""
    modality: str = "MR"
    number: int = 0
    patient_position: str = ""
    files: list[Path] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)

    @property
    def slice_count(self) -> int:
        return len(self.files)


def _is_image_dataset(path: Path) -> bool:
    try:
        head = pydicom.dcmread(str(path), stop_before_pixels=True, force=True)
    except Exception:  # noqa: BLE001 - unreadable file
        return False
    if head.get("Modality", "MR") in _SKIP_MODALITIES:
        return False
    return "Rows" in head and "Columns" in head


def _series_key(path: Path) -> tuple[str, str]:
    ds = pydicom.dcmread(str(path), stop_before_pixels=True, force=True)
    uid = str(getattr(ds, "SeriesInstanceUID", "unknown"))
    modality = str(getattr(ds, "Modality", "MR"))
    return uid, modality


def discover_series(path: str | Path) -> list[DicomSeries]:
    """Find all image series in ``path``.

    ``path`` may be a single DICOM file or a directory tree.  The result is
    ordered by series number, which usually puts the most useful anatomical
    series first.
    """
    path = Path(path)
    if path.is_file():
        candidates = [path]
    else:
        candidates = [
            p
            for p in sorted(path.rglob("*"))
            if p.is_file() and not p.name.startswith(".") and p.suffix.lower() != ".json"
        ]

    groups: dict[str, DicomSeries] = {}
    for candidate in candidates:
        if not _is_image_dataset(candidate):
            continue
        try:
            ds = pydicom.dcmread(str(candidate), stop_before_pixels=True, force=True)
        except Exception:  # noqa: BLE001
            continue
        uid = str(getattr(ds, "SeriesInstanceUID", "unknown"))
        series = groups.get(uid)
        if series is None:
            series = DicomSeries(
                uid=uid,
                description=str(getattr(ds, "SeriesDescription", "") or ""),
                modality=str(getattr(ds, "Modality", "MR") or "MR"),
                number=int(getattr(ds, "SeriesNumber", 0) or 0),
                patient_position=str(getattr(ds, "PatientPosition", "") or ""),
            )
            groups[uid] = series
        series.files.append(candidate)

    series_list = sorted(groups.values(), key=lambda s: (s.number, s.description))
    for series in series_list:
        series.metadata = _series_metadata(series)
    return series_list


def _series_metadata(series: DicomSeries) -> dict:
    if not series.files:
        return {}
    ds = pydicom.dcmread(str(series.files[0]), stop_before_pixels=True, force=True)
    return {
        "manufacturer": str(getattr(ds, "Manufacturer", "") or ""),
        "sequence": str(getattr(ds, "SequenceName", "") or ""),
        "weighting": str(getattr(ds, "SequenceVariant", "") or ""),
        "patient_name": str(getattr(ds, "PatientName", "") or ""),
        "patient_id": str(getattr(ds, "PatientID", "") or ""),
        "study_date": str(getattr(ds, "StudyDate", "") or ""),
        "study_description": str(getattr(ds, "StudyDescription", "") or ""),
        "magnetic_field_strength": str(getattr(ds, "MagneticFieldStrength", "") or ""),
    }


def read_dicom_metadata(path: str | Path) -> dict:
    """Read the metadata of a single DICOM file (without pixel data)."""
    ds = pydicom.dcmread(str(path), stop_before_pixels=True, force=True)
    return {
        "patient_name": str(getattr(ds, "PatientName", "") or ""),
        "patient_id": str(getattr(ds, "PatientID", "") or ""),
        "study_date": str(getattr(ds, "StudyDate", "") or ""),
        "study_description": str(getattr(ds, "StudyDescription", "") or ""),
        "series_description": str(getattr(ds, "SeriesDescription", "") or ""),
        "series_uid": str(getattr(ds, "SeriesInstanceUID", "") or ""),
        "modality": str(getattr(ds, "Modality", "") or ""),
        "rows": int(getattr(ds, "Rows", 0) or 0),
        "columns": int(getattr(ds, "Columns", 0) or 0),
        "pixel_spacing": [float(v) for v in getattr(ds, "PixelSpacing", [0, 0])],
        "slice_thickness": float(getattr(ds, "SliceThickness", 0) or 0),
        "image_orientation": [float(v) for v in getattr(ds, "ImageOrientationPatient", [])],
        "image_position": [float(v) for v in getattr(ds, "ImagePositionPatient", [])],
        "patient_position": str(getattr(ds, "PatientPosition", "") or ""),
    }


def _orientation_and_origin(ds) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (direction_lps, origin_lps, normal_lps) of a slice."""
    iop = np.asarray(getattr(ds, "ImageOrientationPatient", [1, 0, 0, 0, 1, 0]), dtype=float)
    if iop.size != 6:
        iop = np.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0])
    ipp = np.asarray(getattr(ds, "ImagePositionPatient", [0, 0, 0]), dtype=float)
    if ipp.size != 3:
        ipp = np.zeros(3)

    col_dir = iop[0:3]
    row_dir = iop[3:6]
    normal = np.cross(col_dir, row_dir)
    norm = np.linalg.norm(normal)
    if norm < 1e-6:
        normal = np.array([0.0, 0.0, 1.0])
    else:
        normal = normal / norm
    direction = np.column_stack([col_dir, row_dir, normal])
    return direction, ipp, normal


def _slice_sort_key(entry) -> tuple:
    """Sort key of a slice entry.

    ``entry`` is the 5-tuple ``(direction, ipp, normal, path, dataset)`` built
    in :func:`load_dicom_series`; only the geometry part takes part in the
    ordering.
    """
    ipp, normal = entry[1], entry[2]
    return float(np.dot(ipp, normal))


def load_dicom_series(
    path: str | Path,
    series_uid: str | None = None,
    progress=None,
) -> tuple[sitk.Image, SeriesInfo]:
    """Load a DICOM series into a SimpleITK image.

    Parameters
    ----------
    path:
        A DICOM file or a directory containing one or more series.
    series_uid:
        UID of the series to load; when omitted the first series is used.
    progress:
        Optional callable ``(fraction, message)``.
    """
    series_list = discover_series(path)
    if not series_list:
        raise ValueError(f"no DICOM image series found in {path}")

    if series_uid is None:
        series = series_list[0]
    else:
        matches = [s for s in series_list if s.uid == series_uid]
        if not matches:
            raise ValueError(f"DICOM series {series_uid} not found")
        series = matches[0]

    entries = []
    for index, file_path in enumerate(series.files):
        ds = pydicom.dcmread(str(file_path), force=True)
        direction, ipp, normal = _orientation_and_origin(ds)
        entries.append((direction, ipp, normal, file_path, ds))
        if progress is not None:
            progress(0.2 * (index + 1) / len(series.files), f"Чтение DICOM: {file_path.name}")

    entries.sort(key=_slice_sort_key)

    first = entries[0]
    direction_lps, origin_lps, normal_lps = first[0], first[1], first[2]
    rows = int(first[4].Rows)
    cols = int(first[4].Columns)
    pixel_spacing = np.asarray(getattr(first[4], "PixelSpacing", [1.0, 1.0]), dtype=float)
    row_spacing = float(pixel_spacing[0])  # spacing between rows (y index)
    col_spacing = float(pixel_spacing[1])  # spacing between columns (x index)

    slices = []
    positions = []
    for direction, ipp, normal, _path, ds in entries:
        if int(ds.Rows) != rows or int(ds.Columns) != cols:
            continue
        array = ds.pixel_array
        if array.ndim == 3:  # multi frame file
            frames = int(getattr(ds, "NumberOfFrames", array.shape[0]))
            for frame in range(frames):
                slices.append(array[frame])
                positions.append(ipp + frame * normal * float(getattr(ds, "SpacingBetweenSlices", 1.0)))
            continue
        slices.append(array)
        positions.append(ipp)

    if not slices:
        raise ValueError("the selected series does not contain usable image data")

    data = np.stack(slices, axis=-1)  # (row, col, slice)
    data = data.astype(np.float32)

    # Physical spacing of the slice direction: measured from the data when
    # possible, otherwise taken from the DICOM attributes.
    if len(positions) > 1:
        offsets = np.diff([float(np.dot(p, normal_lps)) for p in positions])
        offsets = offsets[np.abs(offsets) > 1e-6]
        slice_spacing = float(np.mean(np.abs(offsets))) if offsets.size else 1.0
    else:
        slice_spacing = float(
            getattr(first[4], "SpacingBetweenSlices", 0.0)
            or getattr(first[4], "SliceThickness", 1.0)
            or 1.0
        )

    # ITK array order is [z, y, x]; the DICOM array is [row, col, slice].
    sitk_array = np.transpose(data, (2, 0, 1))

    image = sitk.GetImageFromArray(sitk_array)
    image.SetSpacing((col_spacing, row_spacing, slice_spacing))

    # LPS -> RAS: flip the x and y components of direction and origin.
    flip = np.diag([-1.0, -1.0, 1.0])
    direction_ras = flip @ direction_lps
    origin_ras = flip @ origin_lps
    image.SetDirection(tuple(direction_ras.flatten()))
    image.SetOrigin(tuple(origin_ras))

    orientation = _orientation_label(direction_ras)
    info = SeriesInfo(
        uid=series.uid,
        description=series.description,
        modality=series.modality,
        number=series.number,
        slice_count=image.GetSize()[2],
        spacing=tuple(float(v) for v in image.GetSpacing()),
        orientation=orientation,
        patient_position=series.patient_position,
        source_path=str(series.files[0].parent),
        manufacturer=series.metadata.get("manufacturer", ""),
        sequence=series.metadata.get("sequence", ""),
        weighting=series.metadata.get("weighting", ""),
    )
    if progress is not None:
        progress(1.0, "DICOM загружен")
    return image, info


def _orientation_label(direction_ras: np.ndarray) -> str:
    """Human readable orientation label of the volume.

    One letter per voxel axis (x, y, z of the image grid) telling where that
    axis points in the patient frame: ``R``/``L``, ``A``/``P``, ``S``/``I``.
    A sagittal volume therefore gets a label such as ``PIR`` instead of the
    ``LPS`` of an axial one.
    """
    pairs = {0: ("R", "L"), 1: ("A", "P"), 2: ("S", "I")}
    labels = []
    for axis in range(3):
        column = direction_ras[:, axis]
        dominant = int(np.argmax(np.abs(column)))
        positive, negative = pairs[dominant]
        labels.append(positive if column[dominant] >= 0 else negative)
    return "".join(labels)
