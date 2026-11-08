"""Skull reconstruction.

A standard MR image provides weak contrast for bone tissue, therefore the
skull is approximated and the result is always accompanied by a confidence
value and a warning.  Two strategies are available:

``shell``
    Morphological shell between the external head surface and the brain
    (skull + dura + cerebrospinal fluid).  Robust, but not bone specific.
``dark_band``
    Detection of the hypointense band that surrounds the brain on T1
    weighted images, which corresponds to the skull.

The user is informed that a CT dataset is required for an anatomically
faithful bony reconstruction.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import SimpleITK as sitk

__all__ = ["SkullResult", "segment_skull"]


@dataclass
class SkullResult:
    """Result of the skull reconstruction."""

    mask: sitk.Image
    confidence: float = 0.0
    method: str = "shell"
    warnings: list[str] = field(default_factory=list)
    notes: str = ""


def segment_skull(
    image: sitk.Image,
    head_mask: sitk.Image,
    brain_mask: sitk.Image,
    method: str = "shell",
    thickness_mm: float = 8.0,
) -> SkullResult:
    """Approximate the skull.

    Parameters
    ----------
    image:
        Preprocessed volume (used by the ``dark_band`` strategy).
    head_mask:
        Mask of the complete head.
    brain_mask:
        Mask of the brain.
    method:
        ``"shell"`` or ``"dark_band"``.
    thickness_mm:
        Maximum thickness of the reconstructed skull band.
    """
    warnings: list[str] = []
    spacing = image.GetSpacing()
    radius = max(1, int(round(thickness_mm / float(np.mean(spacing)))))

    if method == "dark_band":
        mask, confidence = _dark_band(image, head_mask, brain_mask, radius)
    else:
        mask, confidence = _shell(head_mask, brain_mask, radius)

    voxels = int(sitk.GetArrayViewFromImage(mask).sum())
    if voxels < 500:
        warnings.append("Не удалось выделить череп - реконструкция будет пустой")
        confidence = 0.0

    warnings.append(
        "МРТ не обеспечивает надёжного контраста костной ткани: реконструкция черепа "
        "приблизительная. Для точной модели черепа используйте КТ-данные."
    )

    return SkullResult(
        mask=mask,
        confidence=float(confidence),
        method=method,
        warnings=warnings,
        notes="Череп восстановлен приблизительно из-за ограничений контраста МРТ",
    )


def _shell(
    head_mask: sitk.Image, brain_mask: sitk.Image, radius: int
) -> tuple[sitk.Image, float]:
    """Morphological shell between the head surface and the brain."""
    dilate = sitk.BinaryDilateImageFilter()
    dilate.SetKernelType(sitk.sitkBall)
    dilate.SetKernelRadius(int(radius))
    dilate.SetBackgroundValue(0)
    brain_dilated = dilate.Execute(brain_mask)
    shell = sitk.And(head_mask, sitk.Not(brain_dilated))

    # Close small gaps and keep the connected part that surrounds the brain.
    close = sitk.BinaryMorphologicalClosingImageFilter()
    close.SetKernelType(sitk.sitkBall)
    close.SetKernelRadius(1)
    shell = close.Execute(shell)

    head_voxels = float(sitk.GetArrayViewFromImage(head_mask).sum()) or 1.0
    ratio = float(sitk.GetArrayViewFromImage(shell).sum()) / head_voxels
    confidence = 0.55 if 0.05 <= ratio <= 0.35 else 0.3
    return shell, confidence


def _dark_band(
    image: sitk.Image, head_mask: sitk.Image, brain_mask: sitk.Image, radius: int
) -> tuple[sitk.Image, float]:
    """Detect the hypointense band around the brain (T1 weighted images)."""
    dilate = sitk.BinaryDilateImageFilter()
    dilate.SetKernelType(sitk.sitkBall)
    dilate.SetKernelRadius(int(radius))
    dilate.SetBackgroundValue(0)
    brain_dilated = dilate.Execute(brain_mask)
    band = sitk.And(head_mask, sitk.Not(brain_dilated))

    array = sitk.GetArrayViewFromImage(image)
    band_array = sitk.GetArrayViewFromImage(band).astype(bool)
    brain_array = sitk.GetArrayViewFromImage(brain_mask).astype(bool)
    if not band_array.any() or not brain_array.any():
        return band, 0.2

    brain_mean = float(array[brain_array].mean())
    band_values = array[band_array]
    if band_values.size < 100:
        return band, 0.2
    cutoff = np.percentile(band_values, 30)
    if cutoff >= brain_mean:
        # The band is not darker than the brain - the sequence is most
        # likely not T1 weighted.
        mask = band
        confidence = 0.25
    else:
        dark = band_array & (array <= cutoff)
        mask = sitk.GetImageFromArray(dark.astype(np.uint8))
        mask.CopyInformation(image)
        confidence = 0.6

    ratio = float(sitk.GetArrayViewFromImage(mask).sum()) / float(
        sitk.GetArrayViewFromImage(head_mask).sum()
    )
    if not (0.02 <= ratio <= 0.3):
        confidence = min(confidence, 0.3)
    return mask, confidence
