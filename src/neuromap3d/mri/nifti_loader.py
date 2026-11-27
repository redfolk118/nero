"""NIfTI reader (``.nii`` / ``.nii.gz``).

NIfTI stores its affine in RAS convention, which matches the internal frame
of NeuroMap 3D, so the conversion is limited to extracting direction,
spacing and origin from the affine matrix.
"""

from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np
import SimpleITK as sitk

from ..core.project import SeriesInfo

__all__ = ["load_nifti", "read_nifti_metadata", "is_nifti"]


def is_nifti(path: str | Path) -> bool:
    """True when the file looks like a NIfTI image."""
    path = Path(path)
    return path.suffix.lower() in {".nii", ".gz"} and (
        path.suffix.lower() == ".nii" or path.name.lower().endswith(".nii.gz")
    )


def read_nifti_metadata(path: str | Path) -> dict:
    """Read header information without loading the voxel data."""
    image = nib.load(str(path))
    header = image.header
    zooms = header.get_zooms()
    return {
        "shape": tuple(int(v) for v in image.shape),
        "spacing": tuple(float(v) for v in zooms[:3]),
        "affine": np.asarray(image.affine, dtype=float).tolist(),
        "units": str(header.get_xyzt_units()),
        "descrip": str(getattr(header, "descrip", "") or ""),
        "magnetization": str(getattr(header, "magnetization", "") or ""),
        "datatype": str(header.get_data_dtype()),
    }


def load_nifti(
    path: str | Path,
    progress=None,
) -> tuple[sitk.Image, SeriesInfo]:
    """Load a NIfTI file into a SimpleITK image in RAS coordinates.

    The header and the metadata are read with NiBabel, the voxel data and
    the geometry with SimpleITK.  This combination guarantees that NIfTI and
    DICOM data end up in exactly the same internal frame (RAS): SimpleITK
    applies the LPS/RAS conversion that the NIfTI format requires, while
    NiBabel provides the interpretation of the header fields.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)

    header = nib.load(str(path))
    if header.ndim == 4:
        if header.shape[3] != 1:
            raise ValueError(
                "4D NIfTI files with more than one volume are not supported; "
                "please select a single 3D volume"
            )
    elif header.ndim != 3:
        raise ValueError(f"unsupported NIfTI dimensionality: {header.ndim}D")

    if progress is not None:
        progress(0.2, "Чтение NIfTI")

    image = sitk.ReadImage(str(path))
    if image.GetDimension() == 4:
        extractor = sitk.ExtractImageFilter()
        extractor.SetIndex([0, 0, 0, 0])
        image = extractor.Execute(image)

    if progress is not None:
        progress(1.0, "NIfTI загружен")

    direction = np.asarray(image.GetDirection(), dtype=float).reshape(3, 3)
    info = SeriesInfo(
        uid=path.name,
        description=str(getattr(header.header, "descrip", "") or path.stem),
        modality="MR",
        number=0,
        slice_count=int(image.GetSize()[2]),
        spacing=tuple(float(v) for v in image.GetSpacing()),
        orientation=_orientation_label(direction),
        source_path=str(path),
        weighting=str(getattr(header.header, "magnetization", "") or ""),
    )
    return image, info


def _orientation_label(direction: np.ndarray) -> str:
    """Human readable orientation label of the volume.

    One letter per voxel axis (x, y, z of the image grid) telling where that
    axis points in the patient frame: ``R``/``L``, ``A``/``P``, ``S``/``I``.
    """
    pairs = {0: ("R", "L"), 1: ("A", "P"), 2: ("S", "I")}
    labels = []
    for axis in range(3):
        column = direction[:, axis]
        dominant = int(np.argmax(np.abs(column)))
        positive, negative = pairs[dominant]
        labels.append(positive if column[dominant] >= 0 else negative)
    return "".join(labels)
