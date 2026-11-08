"""Export of volumetric data (NIfTI)."""

from __future__ import annotations

from pathlib import Path

import SimpleITK as sitk

__all__ = ["export_nifti", "export_mask"]


def export_nifti(image: sitk.Image, path: str | Path) -> Path:
    """Write a volume as NIfTI (compressed).

    The geometry of the volume (spacing, orientation and origin) is
    preserved, so the exported data can be used in any external tool.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(image, str(path), True)
    return path


def export_mask(mask: sitk.Image, path: str | Path, label: int = 1) -> Path:
    """Write a binary mask as a NIfTI volume with integer labels."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    array = sitk.GetArrayViewFromImage(mask).astype("uint8")
    image = sitk.GetImageFromArray(array)
    image.CopyInformation(mask)
    sitk.WriteImage(image, str(path), True)
    return path
