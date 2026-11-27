"""Reconstruction of the skull.

A standard MR image provides a weak contrast for bone tissue, therefore the
skull is *approximated* and the result is always accompanied by a confidence
value and an explicit label that states where the reconstruction comes from:

``MRI Estimated Skull``
    An approximation derived from an MR image.  It is **not** a model of the
    bony tissue.
``CT-derived Skull``
    A reconstruction derived from a CT dataset, where the bone is visible.

Two strategies are available:

``shell``
    The morphological shell between the external head surface and the brain
    (skull + dura + cerebrospinal fluid).  Robust, but not bone specific.
``dark_band``
    The detection of the hypointense band that surrounds the brain on T1
    weighted images, which corresponds to the skull.

The reconstructed shell is checked: its thickness, its continuity, the
presence of stray fragments, its lower boundary and its overlap with the
other masks.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import SimpleITK as sitk

from .neck import SkullBaseAnalysis, analyze_skull_base, apply_cut

__all__ = [
    "SkullResult",
    "segment_skull",
    "SOURCE_MRI_ESTIMATED",
    "SOURCE_CT_DERIVED",
]

#: Label of an approximation reconstructed from an MR image.
SOURCE_MRI_ESTIMATED = "MRI Estimated Skull"

#: Label of a reconstruction derived from a CT dataset.
SOURCE_CT_DERIVED = "CT-derived Skull"

#: Plausible range of the thickness of the reconstructed shell (millimetres).
MIN_SHELL_THICKNESS_MM = 2.0
MAX_SHELL_THICKNESS_MM = 14.0


@dataclass
class SkullResult:
    """Result of the skull reconstruction."""

    mask: sitk.Image
    confidence: float = 0.0
    method: str = "shell"
    warnings: list[str] = field(default_factory=list)
    notes: str = ""
    #: Where the reconstruction comes from (MRI approximation or CT).
    source: str = SOURCE_MRI_ESTIMATED
    #: Mean thickness of the reconstructed shell (millimetres).
    thickness_mm: float = 0.0
    #: Share of the shell that belongs to the largest connected component.
    continuity: float = 0.0
    #: Position of the lower boundary of the skull (scanner RAS z, mm).
    lower_boundary_mm: float | None = None
    #: The independent analysis of the base of the skull.
    skull_base: SkullBaseAnalysis | None = None
    #: Volume of the shell that overlaps the brain (mm³).
    overlap_mm3: float = 0.0

    def to_dict(self) -> dict:
        return {
            "method": self.method,
            "source": self.source,
            "confidence": float(self.confidence),
            "thickness_mm": float(self.thickness_mm),
            "continuity": float(self.continuity),
            "lower_boundary_mm": self.lower_boundary_mm,
            "overlap_mm3": float(self.overlap_mm3),
            "notes": self.notes,
            "warnings": list(self.warnings),
            "skull_base": self.skull_base.to_dict() if self.skull_base else None,
        }


def segment_skull(
    image: sitk.Image,
    head_mask: sitk.Image,
    brain_mask: sitk.Image,
    method: str = "shell",
    thickness_mm: float = 8.0,
    *,
    ct_derived: bool = False,
    skull_base: SkullBaseAnalysis | None = None,
    remove_fragments: bool = True,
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
    ct_derived:
        ``True`` when the source is a CT dataset; the result is then labelled
        as a CT reconstruction instead of an MRI approximation.
    skull_base:
        Pre-computed analysis of the base of the skull.  When omitted, the
        analysis is performed on the brain mask.  The lower boundary of the
        skull is never inherited from the cut of the neck.
    """
    from ..mri.morphology import component_sizes, remove_small_components

    warnings: list[str] = []
    source = SOURCE_CT_DERIVED if ct_derived else SOURCE_MRI_ESTIMATED

    if method == "dark_band":
        mask, confidence = _dark_band(image, head_mask, brain_mask, thickness_mm)
    else:
        mask, confidence = _shell(head_mask, brain_mask, thickness_mm)

    # -- the lower boundary of the skull ----------------------------------
    base = skull_base if skull_base is not None else analyze_skull_base(brain_mask, image)
    if base.cut_position_mm is not None:
        mask, removed = apply_cut(mask, image, base.direction, base.cut_position_mm)
        if removed > 0.0:
            warnings.append(
                "Нижняя граница реконструкции черепа ограничена уровнем основания черепа "
                f"({base.cut_position_mm:.1f} мм), удалено {removed / 1000:.0f} см³"
            )
        base.removed_mm3 = removed
    else:
        warnings.append(
            "Основание черепа не определено - нижняя граница реконструкции не контролируется"
        )
    warnings.extend(base.warnings)

    # -- the overlap with the brain ---------------------------------------
    overlap = float(
        np.logical_and(
            sitk.GetArrayViewFromImage(mask) > 0,
            sitk.GetArrayViewFromImage(brain_mask) > 0,
        ).sum()
    ) * _voxel_volume_mm3(image)
    if overlap > 0.0:
        mask = sitk.And(mask, sitk.Not(brain_mask))
        warnings.append(
            f"Из реконструкции черепа исключено {overlap / 1000:.1f} см³, "
            "перекрывающихся с головным мозгом"
        )

    # -- stray fragments ---------------------------------------------------
    if remove_fragments:
        mask, removed_fragments = remove_small_components(
            mask, minimum_size=max(50, int(20 * _voxel_volume_mm3(image) ** (1 / 3)))
        )
        if removed_fragments:
            warnings.append(
                f"Удалено {removed_fragments} посторонних фрагментов реконструкции черепа"
            )

    voxels = int(sitk.GetArrayViewFromImage(mask).sum())
    if voxels < 500:
        warnings.append("Не удалось выделить череп - реконструкция будет пустой")
        confidence = 0.0

    # -- the thickness of the shell ---------------------------------------
    thickness = _mean_thickness_mm(mask, brain_mask)
    if thickness > 0.0 and not (
        MIN_SHELL_THICKNESS_MM <= thickness <= MAX_SHELL_THICKNESS_MM
    ):
        warnings.append(
            f"Средняя толщина реконструкции черепа ({thickness:.1f} мм) "
            "выходит за пределы правдоподобных значений"
        )
        confidence = min(confidence, 0.3)

    # -- the continuity of the shell ---------------------------------------
    sizes = component_sizes(mask)
    total = float(sizes.sum()) or 1.0
    continuity = float(sizes[0] / total) if sizes.size else 0.0
    if continuity < 0.9:
        warnings.append(
            f"Реконструкция черепа не является непрерывной ({continuity * 100:.0f} % "
            "объёма в основной компоненте)"
        )
        confidence = min(confidence, 0.35)

    lower_boundary = _inferior_extent_mm(mask)

    if not ct_derived:
        warnings.append(
            "МРТ не обеспечивает надёжного контраста костной ткани: реконструкция черепа "
            "приблизительная (MRI Estimated Skull). Для точной модели черепа используйте "
            "КТ-данные."
        )

    return SkullResult(
        mask=mask,
        confidence=float(confidence),
        method=method,
        warnings=warnings,
        notes=(
            "Реконструкция черепа выполнена по данным КТ"
            if ct_derived
            else "Череп восстановлен приблизительно из-за ограничений контраста МРТ"
        ),
        source=source,
        thickness_mm=thickness,
        continuity=continuity,
        lower_boundary_mm=lower_boundary,
        skull_base=base,
        overlap_mm3=overlap,
    )


def _voxel_volume_mm3(image: sitk.Image) -> float:
    spacing = np.asarray(image.GetSpacing(), dtype=float)
    return float(np.prod(spacing))


def _inferior_extent_mm(mask: sitk.Image) -> float | None:
    """The lowest filled level of a mask (scanner z, millimetres)."""
    array = sitk.GetArrayViewFromImage(mask) > 0
    if not array.any():
        return None
    levels = np.nonzero(array.reshape(array.shape[0], -1).any(axis=1))[0]
    return float(mask.GetOrigin()[2] + levels.min() * mask.GetSpacing()[2])


def _mean_thickness_mm(mask: sitk.Image, brain_mask: sitk.Image) -> float:
    """Mean thickness of the shell between the brain and the skull.

    The thickness is the volume of the shell divided by the area of the
    interface with the brain, which is the area the shell is measured along.
    """
    from scipy import ndimage

    shell = sitk.GetArrayViewFromImage(mask) > 0
    brain = sitk.GetArrayViewFromImage(brain_mask) > 0
    if not shell.any() or not brain.any():
        return 0.0

    # The area of the interface between the brain and the shell.
    interface = ndimage.binary_dilation(brain, iterations=1) & ~brain & shell
    area_voxels = float(interface.sum())
    spacing = np.asarray(mask.GetSpacing(), dtype=float)
    interface_area = area_voxels * float(
        np.sqrt(
            (spacing[1] * spacing[2]) ** 2
            + (spacing[0] * spacing[2]) ** 2
            + (spacing[0] * spacing[1]) ** 2
        )
        / np.sqrt(3.0)
    )
    if interface_area <= 0.0:
        return 0.0

    shell_volume = float(shell.sum()) * _voxel_volume_mm3(mask)
    return shell_volume / interface_area


def _shell(
    head_mask: sitk.Image, brain_mask: sitk.Image, thickness_mm: float
) -> tuple[sitk.Image, float]:
    """Morphological shell between the head surface and the brain."""
    from ..mri.morphology import dilate_mm

    brain_dilated = dilate_mm(brain_mask, thickness_mm)
    shell = sitk.And(head_mask, sitk.Not(brain_dilated))

    # Close small gaps and keep the connected part that surrounds the brain.
    from ..mri.morphology import close_mm

    shell = close_mm(shell, 1.0)

    head_voxels = float(sitk.GetArrayViewFromImage(head_mask).sum()) or 1.0
    ratio = float(sitk.GetArrayViewFromImage(shell).sum()) / head_voxels
    confidence = 0.55 if 0.05 <= ratio <= 0.35 else 0.3
    return shell, confidence


def _dark_band(
    image: sitk.Image, head_mask: sitk.Image, brain_mask: sitk.Image, thickness_mm: float
) -> tuple[sitk.Image, float]:
    """Detect the hypointense band around the brain (T1 weighted images)."""
    from ..mri.morphology import dilate_mm

    brain_dilated = dilate_mm(brain_mask, thickness_mm)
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
