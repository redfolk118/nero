"""Segmentation of the scalp (skin) and of the external head surface.

The scalp is the surface the EEG electrodes are placed on, therefore its
reconstruction has the highest priority.  The module extracts

* the complete head surface (scalp + face),
* the scalp part above the "electrode plane" (everything above the orbitomeatal
  line estimated from the head geometry),
* anatomical scalp regions (frontal, occipital, temporal, ...) which are
  computed from the patient specific head frame.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import SimpleITK as sitk

__all__ = [
    "SkinResult",
    "segment_skin",
    "split_scalp_and_face",
    "label_head_regions",
    "find_ear_points",
]


@dataclass
class SkinResult:
    """Result of the scalp segmentation."""

    head_mask: sitk.Image
    scalp_mask: sitk.Image | None = None
    confidence: float = 0.0
    warnings: list[str] = field(default_factory=list)
    notes: str = ""


def _largest_component(mask: sitk.Image, minimum_size: int = 1000) -> sitk.Image:
    from ..mri.morphology import largest_component

    return largest_component(mask, minimum_size=minimum_size)


def segment_skin(
    image: sitk.Image,
    head_mask: sitk.Image | None = None,
    closing_radius_mm: float = 6.0,
    confidence: float | None = None,
) -> SkinResult:
    """Extract the external surface of the head.

    Parameters
    ----------
    image:
        Preprocessed volume.
    head_mask:
        Optional pre-computed head mask; computed on the fly when omitted.
    closing_radius_mm:
        Radius of the morphological closing used to join the scalp and neck.
    confidence:
        Optional externally computed confidence (for example from the quality
        control stage).
    """
    warnings: list[str] = []
    if head_mask is None:
        from ..mri.preprocessing import compute_head_mask

        head_mask = compute_head_mask(image, closing_radius_mm=closing_radius_mm)

    radius = max(1, int(round(closing_radius_mm)))
    closing = sitk.BinaryMorphologicalClosingImageFilter()
    closing.SetKernelType(sitk.sitkBall)
    closing.SetKernelRadius(radius)
    closed = closing.Execute(head_mask)

    fill = sitk.BinaryFillholeImageFilter()
    fill.SetForegroundValue(1)
    closed = fill.Execute(closed)

    head = _largest_component(closed, minimum_size=10000)
    voxels = int(sitk.GetArrayViewFromImage(head).sum())
    if voxels < 10000:
        warnings.append(
            "Объём маски головы слишком мал - возможно, выбрана неверная серия"
        )

    # Confidence heuristic: a plausible head fills 5-60 % of the field of view.
    fill_ratio = voxels / float(np.prod(sitk.GetArrayViewFromImage(head).size))
    if confidence is None:
        if 0.05 <= fill_ratio <= 0.6:
            confidence = 0.85
        elif 0.02 <= fill_ratio <= 0.75:
            confidence = 0.6
        else:
            confidence = 0.3
            warnings.append(
                f"Необычная доля объёма в поле зрения ({fill_ratio * 100:.1f} %) - проверьте серию"
            )

    return SkinResult(
        head_mask=head,
        scalp_mask=None,
        confidence=float(confidence),
        warnings=warnings,
        notes="Внешняя поверхность головы выделена пороговым методом с морфологической обработкой",
    )


def split_scalp_and_face(
    head_mask: sitk.Image,
    plane_offset_mm: float = -10.0,
) -> tuple[sitk.Image, sitk.Image]:
    """Separate the scalp (upper part of the head) from the face.

    The separation plane is the axial plane that passes through the head
    centre, shifted downwards, which corresponds to the orbitomeatal plane
    used in the 10-20 system.

    Returns
    -------
    (scalp_mask, face_mask)
    """
    array = sitk.GetArrayViewFromImage(head_mask).astype(bool)
    size = head_mask.GetSize()
    spacing = head_mask.GetSpacing()
    direction = np.asarray(head_mask.GetDirection(), dtype=float).reshape(3, 3)

    # The z axis of the voxel grid corresponds to the third column of the
    # direction matrix.
    axis = direction[:, 2]
    coords = np.stack(
        np.meshgrid(
            *[np.arange(s) * sp for s, sp in zip(size, spacing)], indexing="ij"
        ),
        axis=-1,
    )
    flat = coords.reshape(-1, 3)
    projection = flat @ axis
    center = 0.5 * (projection.min() + projection.max())
    threshold = center + plane_offset_mm

    mask_flat = projection <= threshold
    mask = mask_flat.reshape(array.shape)

    scalp_array = array & mask
    face_array = array & ~mask

    scalp = sitk.GetImageFromArray(scalp_array.astype(np.uint8))
    scalp.CopyInformation(head_mask)
    face = sitk.GetImageFromArray(face_array.astype(np.uint8))
    face.CopyInformation(head_mask)
    return scalp, face


def label_head_regions(
    mesh,
    coordinate_system,
) -> dict[str, np.ndarray]:
    """Assign every scalp vertex to an anatomical region.

    The regions are defined in the patient head frame: frontal, occipital,
    temporal (left/right), parietal, central and the facial area.

    Returns
    -------
    dict
        Mapping ``region name -> boolean array`` over the mesh vertices.
    """
    vertices = np.asarray(getattr(mesh, "vertices", mesh), dtype=float)
    local = coordinate_system.to_head(vertices)

    anterior = local[:, 1]
    posterior = -local[:, 1]
    lateral = np.abs(local[:, 0])
    superior = local[:, 2]

    anterior_cut = float(np.percentile(anterior, 80))
    posterior_cut = float(np.percentile(posterior, 80))
    lateral_cut = float(np.percentile(lateral, 80))
    superior_cut = float(np.percentile(superior, 55))

    regions: dict[str, np.ndarray] = {}
    regions["frontal"] = (anterior > anterior_cut) & (superior > superior_cut * 0.15)
    regions["occipital"] = posterior > posterior_cut
    regions["temporal_left"] = (local[:, 0] < 0) & (lateral > lateral_cut) & (superior < superior_cut)
    regions["temporal_right"] = (local[:, 0] > 0) & (lateral > lateral_cut) & (superior < superior_cut)
    regions["parietal"] = (superior > superior_cut) & ~regions["frontal"] & ~regions["occipital"]
    regions["central"] = (
        (np.abs(anterior) < anterior_cut * 0.35)
        & (np.abs(posterior) < posterior_cut * 0.35)
        & (superior > superior_cut * 0.85)
    )
    regions["facial"] = (anterior > anterior_cut) & (superior <= superior_cut * 0.15)
    return regions


def find_ear_points(mesh, coordinate_system) -> tuple[np.ndarray, np.ndarray]:
    """Locate the left and right preauricular points on a head mesh.

    The points are the most lateral vertices at the level of the
    inter-auricular plane.  They are only a starting point for the user -
    the landmarks can always be corrected manually.
    """
    vertices = np.asarray(getattr(mesh, "vertices", mesh), dtype=float)
    local = coordinate_system.to_head(vertices)
    mid_height = 0.0
    band = np.abs(local[:, 2] - mid_height) < 40.0
    if not band.any():
        band = np.ones(local.shape[0], dtype=bool)
    left_idx = int(np.argmin(np.where(band, local[:, 0], np.inf)))
    right_idx = int(np.argmax(np.where(band, local[:, 0], -np.inf)))
    return vertices[left_idx], vertices[right_idx]
