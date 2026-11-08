"""Meninges (dura, arachnoid, pia mater).

The individual meningeal layers can only be separated reliably on
high-resolution 3D T1 sequences with contrast.  When the data does not allow
a trustworthy separation, the module returns geometrically derived shells
together with an explicit low-confidence flag, so that the user is never
presented with a falsely precise anatomical reconstruction.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import SimpleITK as sitk

__all__ = ["MeningesResult", "segment_meninges"]


@dataclass
class MeningesResult:
    """Result of the meninges reconstruction."""

    dura: sitk.Image | None = None
    arachnoid: sitk.Image | None = None
    pia: sitk.Image | None = None
    confidence: float = 0.0
    separable: bool = False
    warnings: list[str] = field(default_factory=list)


def segment_meninges(
    image: sitk.Image,
    brain_mask: sitk.Image,
    skull_mask: sitk.Image | None = None,
    resolution_mm: float = 1.2,
) -> MeningesResult:
    """Reconstruct the three meningeal layers around the brain.

    The layers are modelled as concentric shells of 1-2 mm thickness between
    the brain surface and the inner skull surface.
    """
    warnings: list[str] = []
    spacing = image.GetSpacing()
    mean_spacing = float(np.mean(spacing))

    if mean_spacing > resolution_mm * 1.8:
        warnings.append(
            f"Пространственное разрешение ({mean_spacing:.2f} мм) недостаточно для "
            "раздельного выделения мозговых оболочек"
        )

    # Cerebral cortex slightly smaller than the brain mask.
    pia = _erode(brain_mask, 1)
    arachnoid = _erode(brain_mask, 2)
    dura = _erode(brain_mask, 3)
    if skull_mask is not None:
        inner_skull = _erode(skull_mask, 2)
        dura = sitk.And(dura, sitk.Not(inner_skull))

    separable = mean_spacing <= resolution_mm * 1.2
    if not separable:
        warnings.append(
            "Отдельные оболочки не могут быть надёжно определены - показаны геометрические "
            "приближения с низкой достоверностью"
        )

    return MeningesResult(
        dura=dura,
        arachnoid=arachnoid,
        pia=pia,
        confidence=0.45 if separable else 0.2,
        separable=separable,
        warnings=warnings,
    )


def _erode(mask: sitk.Image, radius_mm: float) -> sitk.Image:
    spacing = mask.GetSpacing()
    radius = max(1, int(round(radius_mm / float(np.mean(spacing)))))
    erode = sitk.BinaryErodeImageFilter()
    erode.SetKernelType(sitk.sitkBall)
    erode.SetKernelRadius(radius)
    return erode.Execute(mask)
