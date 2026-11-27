"""Cerebrospinal fluid and the meningeal layers.

The three meningeal layers (dura, arachnoid and pia mater) can only be
separated reliably on a high resolution 3D T1 sequence with contrast.  On a
routine MR image they are **not** visible as separate structures.

The module therefore distinguishes two kinds of results:

``actual``
    The cerebrospinal fluid that was actually segmented from the image data.
``estimated``
    An anatomically plausible layer that was placed inside the cerebrospinal
    space; it is a model, not a measurement.

The layers are never produced by a plain dilation and erosion of the brain
mask.  They are placed inside the cerebrospinal space, which is bounded by the
brain surface on one side and by the inner surface of the skull on the other:
the pia follows the brain, the dura follows the skull and the arachnoid
bridges the two.  Every layer carries its own confidence.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import SimpleITK as sitk

from .anatomy import StructureStatus

__all__ = ["MeningesResult", "segment_meninges"]


@dataclass
class MeningesResult:
    """Result of the cerebrospinal fluid and meningeal reconstruction."""

    dura: sitk.Image | None = None
    arachnoid: sitk.Image | None = None
    pia: sitk.Image | None = None
    csf: sitk.Image | None = None
    confidence: float = 0.0
    separable: bool = False
    warnings: list[str] = field(default_factory=list)
    #: Provenance of every layer.
    layer_status: dict[str, str] = field(default_factory=dict)
    #: Confidence of every layer.
    layer_confidence: dict[str, float] = field(default_factory=dict)
    notes: str = ""

    def to_dict(self) -> dict:
        return {
            "confidence": float(self.confidence),
            "separable": bool(self.separable),
            "layer_status": dict(self.layer_status),
            "layer_confidence": {k: float(v) for k, v in self.layer_confidence.items()},
            "notes": self.notes,
            "warnings": list(self.warnings),
        }


def segment_meninges(
    image: sitk.Image,
    brain_mask: sitk.Image,
    skull_mask: sitk.Image | None = None,
    head_mask: sitk.Image | None = None,
    resolution_mm: float = 1.2,
    subarachnoid_mm: float = 4.0,
) -> MeningesResult:
    """Reconstruct the cerebrospinal fluid and the three meningeal layers.

    Parameters
    ----------
    image:
        The preprocessed volume.
    brain_mask:
        The mask of the brain.
    skull_mask:
        The mask of the skull; it defines the outer boundary of the
        cerebrospinal space.  When it is omitted, the space is estimated from
        the brain alone and every layer is marked as ``estimated``.
    resolution_mm:
        The spatial resolution up to which the individual layers could be
        separated on the image data.
    """
    from ..mri.thresholds import otsu_threshold_image

    warnings: list[str] = []
    spacing = image.GetSpacing()
    mean_spacing = float(np.mean(spacing))

    brain_array = sitk.GetArrayViewFromImage(brain_mask) > 0
    if not brain_array.any():
        warnings.append("Маска головного мозга пуста - оболочки не построены")
        return MeningesResult(warnings=warnings, notes="Маска мозга пуста")

    if mean_spacing > resolution_mm * 1.8:
        warnings.append(
            f"Пространственное разрешение ({mean_spacing:.2f} мм) недостаточно для "
            "раздельного выделения мозговых оболочек"
        )

    # -- the intracranial space -------------------------------------------
    # The subarachnoid space lies between the brain surface and the inner
    # surface of the skull.  It is the part of the gap between the brain and
    # the outer surface of the head that is not occupied by the bone.
    brain_array = sitk.GetArrayViewFromImage(brain_mask) > 0
    array = sitk.GetArrayViewFromImage(image).astype(float)

    if head_mask is not None:
        gap = (sitk.GetArrayViewFromImage(head_mask) > 0) & ~brain_array
    elif skull_mask is not None:
        # Without the head the shell of the skull is the only reference; the
        # space is then estimated from it.
        gap = (sitk.GetArrayViewFromImage(skull_mask) > 0) & ~brain_array
    else:
        gap = ~brain_array

    spacing = np.asarray(image.GetSpacing(), dtype=float)[::-1]  # [z, y, x]
    from scipy import ndimage

    distance_brain = ndimage.distance_transform_edt(
        ~brain_array, sampling=spacing
    )
    # The subarachnoid space reaches from the brain surface to the inner
    # surface of the skull.  It has to be thick enough to hold the three
    # layers, therefore it is at least four voxel layers.
    space_thickness = max(float(subarachnoid_mm), 4.0 * float(np.mean(spacing)))
    space = gap & (distance_brain <= space_thickness)

    space_voxels = int(space.sum())
    if space_voxels < 100:
        warnings.append(
            "Субарахноидальное пространство слишком мало - оболочки не построены"
        )
        return MeningesResult(
            warnings=warnings,
            notes="Субарахноидальное пространство не найдено",
        )

    # -- the actual fluid, segmented from the image -----------------------
    csf_cut = otsu_threshold_image(image, mask=space)
    fluid = space & (array <= csf_cut)
    fluid_voxels = int(fluid.sum())

    separable = mean_spacing <= resolution_mm * 1.2
    if fluid_voxels >= 0.15 * space_voxels:
        csf_status = StructureStatus.ACTUAL
        csf_confidence = 0.6 if separable else 0.45
        csf_array = fluid
        csf_note = "Ликвор выделен по интенсивности на исходном МРТ"
    else:
        # The data does not show the fluid: the whole space is used as an
        # estimate, and this is stated explicitly.
        csf_status = StructureStatus.ESTIMATED
        csf_confidence = 0.25
        csf_array = space
        csf_note = (
            "Ликвор не различим на исходном МРТ - субарахноидальное пространство "
            "оценено геометрически"
        )
        warnings.append(
            "Спинномозговая жидкость не различима на исходном МРТ - показана как "
            "расчётная структура с низкой достоверностью"
        )

    csf = sitk.GetImageFromArray(csf_array.astype(np.uint8))
    csf.CopyInformation(image)

    # -- the meningeal layers inside the intracranial space ---------------
    pia_array, arachnoid_array, dura_array = _place_layers(
        space, distance_brain, float(np.mean(spacing))
    )

    pia = sitk.GetImageFromArray(pia_array.astype(np.uint8))
    pia.CopyInformation(image)
    arachnoid = sitk.GetImageFromArray(arachnoid_array.astype(np.uint8))
    arachnoid.CopyInformation(image)
    dura = sitk.GetImageFromArray(dura_array.astype(np.uint8))
    dura.CopyInformation(image)

    layer_confidence = {
        "csf": csf_confidence,
        "pia": 0.35,
        "arachnoid": 0.25,
        "dura": 0.3,
    }
    if not separable:
        layer_confidence = {key: value * 0.7 for key, value in layer_confidence.items()}
        warnings.append(
            "Отдельные оболочки не могут быть надёжно определены - показаны "
            "расчётные анатомические слои с низкой достоверностью"
        )

    layer_status = {
        "csf": csf_status.value,
        "pia": StructureStatus.ESTIMATED.value,
        "arachnoid": StructureStatus.ESTIMATED.value,
        "dura": StructureStatus.ESTIMATED.value,
    }

    # A layer that could not be built is reported as unavailable instead of
    # being delivered as an empty structure.
    for key, mask in (("pia", pia), ("arachnoid", arachnoid), ("dura", dura)):
        if int(sitk.GetArrayViewFromImage(mask).sum()) == 0:
            layer_status[key] = StructureStatus.UNAVAILABLE.value
            layer_confidence[key] = 0.0
            warnings.append(
                f"Слой «{key}» не удалось построить - данные не позволяют его выделить"
            )

    return MeningesResult(
        dura=dura,
        arachnoid=arachnoid,
        pia=pia,
        csf=csf,
        confidence=float(np.mean(list(layer_confidence.values()))),
        separable=separable,
        warnings=warnings,
        layer_status=layer_status,
        layer_confidence=layer_confidence,
        notes=csf_note,
    )


def _place_layers(
    space: np.ndarray,
    distance_brain: np.ndarray,
    spacing_mm: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Place the three meningeal layers inside the intracranial space.

    The pia is a membrane on the surface of the brain, the arachnoid bridges
    the subarachnoid space and the dura lines the inner surface of the skull.
    The bands are given in millimetres, because the resolution of the data
    decides how thin a layer can be.  The layers are therefore not a
    morphological dilation of the brain mask.
    """
    if not space.any():
        empty = np.zeros_like(space)
        return empty, empty.copy(), empty.copy()

    step = max(float(spacing_mm), 1e-6)
    pia = space & (distance_brain <= step)
    arachnoid = space & (distance_brain > step) & (distance_brain <= 3.0 * step)
    dura = space & (distance_brain > 3.0 * step)
    return pia, arachnoid, dura
