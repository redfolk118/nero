"""Automatic control of the segmentation masks.

Every mask is checked before a three dimensional model is built from it.
The checks follow the specification:

1. connectivity,
2. number of components,
3. volume,
4. spatial coordinates,
5. that the mask stays inside the source MRI,
6. intersections with the other masks,
7. anatomically suspicious areas,
8. the lower boundary.

Small components are only removed when their anatomical role allows it: the
cerebellum, the brain stem and the spinal cord keep their own components and
are never reduced to the largest one.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import SimpleITK as sitk

__all__ = [
    "MaskStatus",
    "MaskIssue",
    "MaskValidation",
    "StructureSpec",
    "STRUCTURE_SPECS",
    "validate_mask",
    "validate_masks",
    "remove_small_components",
]


class MaskStatus(str):
    """The three states of a control result."""

    PASS = "pass"
    WARNING = "warning"
    FAIL = "fail"

    @property
    def label(self) -> str:
        return {
            MaskStatus.PASS: "PASS — проверка пройдена",
            MaskStatus.WARNING: "WARNING — обнаружены подозрительные особенности",
            MaskStatus.FAIL: "FAIL — структура не прошла обязательные проверки",
        }[self]


@dataclass
class MaskIssue:
    """A single finding of a mask check."""

    code: str
    message: str
    #: ``"warning"`` or ``"error"``.
    severity: str = "warning"

    def to_dict(self) -> dict:
        return {"code": self.code, "message": self.message, "severity": self.severity}


@dataclass
class MaskValidation:
    """Result of the control of one mask."""

    key: str
    label: str
    status: str = MaskStatus.PASS
    volume_mm3: float = 0.0
    volume_cm3: float = 0.0
    n_components: int = 0
    largest_component_share: float = 0.0
    surface_area_mm2: float = 0.0
    #: Bounding box of the mask in scanner RAS (millimetres).
    bounding_box: tuple[tuple[float, float, float], tuple[float, float, float]] = (
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0),
    )
    confidence: float = 0.0
    #: The provenance of the structure (``actual``/``estimated``/``unavailable``).
    structure_status: str = "actual"
    issues: list[MaskIssue] = field(default_factory=list)

    @property
    def warnings(self) -> list[str]:
        return [issue.message for issue in self.issues if issue.severity == "warning"]

    @property
    def errors(self) -> list[str]:
        return [issue.message for issue in self.issues if issue.severity == "error"]

    @property
    def ok(self) -> bool:
        return self.status == MaskStatus.PASS

    def to_dict(self) -> dict:
        return {
            "key": self.key,
            "label": self.label,
            "status": self.status,
            "status_label": MaskStatus(self.status).label,
            "volume_cm3": float(self.volume_cm3),
            "n_components": int(self.n_components),
            "surface_area_mm2": float(self.surface_area_mm2),
            "bounding_box": {
                "min": [float(v) for v in self.bounding_box[0]],
                "max": [float(v) for v in self.bounding_box[1]],
            },
            "confidence": float(self.confidence),
            "structure_status": self.structure_status,
            "issues": [issue.to_dict() for issue in self.issues],
        }


@dataclass
class StructureSpec:
    """The anatomical rules that a structure has to obey."""

    key: str
    label: str
    #: The structure has to be completely inside this mask.
    parent: str | None = None
    #: The structure must not overlap these masks.
    forbidden_overlap: tuple[str, ...] = ()
    #: The structure may consist of more than one component.
    allow_multiple_components: bool = False
    #: Plausible range of the volume (cm³).
    min_volume_cm3: float = 0.0
    max_volume_cm3: float = 1e9
    #: The structure is only an approximation and has to be reviewed.
    requires_manual_review: bool = False
    #: Tolerance of an overlap (fraction of the smaller volume).
    overlap_tolerance: float = 0.02


#: The anatomical rules of the reconstructed structures.
STRUCTURE_SPECS: dict[str, StructureSpec] = {
    "skin": StructureSpec(
        key="skin",
        label="Кожа / наружная поверхность головы",
        # The external head surface encloses the brain, therefore no overlap
        # with the brain may be reported here.
        min_volume_cm3=500.0,
        max_volume_cm3=8000.0,
    ),
    "skull": StructureSpec(
        key="skull",
        label="Череп",
        forbidden_overlap=("brain", "gray_matter", "white_matter", "cerebellum", "brainstem"),
        min_volume_cm3=50.0,
        max_volume_cm3=4000.0,
    ),
    "brain": StructureSpec(
        key="brain",
        label="Головной мозг",
        min_volume_cm3=300.0,
        max_volume_cm3=3000.0,
    ),
    "cerebrum": StructureSpec(
        key="cerebrum",
        label="Большие полушария",
        parent="brain",
        requires_manual_review=True,
        min_volume_cm3=200.0,
    ),
    "gray_matter": StructureSpec(
        key="gray_matter",
        label="Серое вещество",
        parent="brain",
        min_volume_cm3=50.0,
    ),
    "white_matter": StructureSpec(
        key="white_matter",
        label="Белое вещество",
        parent="brain",
        min_volume_cm3=50.0,
    ),
    "cerebellum": StructureSpec(
        key="cerebellum",
        label="Мозжечок",
        parent="brain",
        requires_manual_review=True,
        min_volume_cm3=5.0,
        max_volume_cm3=400.0,
    ),
    "brainstem": StructureSpec(
        key="brainstem",
        label="Ствол мозга",
        parent="brain",
        requires_manual_review=True,
        min_volume_cm3=5.0,
        max_volume_cm3=400.0,
    ),
    "spinal_cord": StructureSpec(
        key="spinal_cord",
        label="Спинной мозг",
        requires_manual_review=True,
        min_volume_cm3=0.5,
        max_volume_cm3=200.0,
    ),
    "csf": StructureSpec(
        key="csf",
        label="Спинномозговая жидкость",
        forbidden_overlap=("gray_matter", "white_matter"),
        requires_manual_review=True,
    ),
    "dura": StructureSpec(
        key="dura",
        label="Твёрдая мозговая оболочка",
        forbidden_overlap=("gray_matter", "white_matter"),
        requires_manual_review=True,
    ),
    "arachnoid": StructureSpec(
        key="arachnoid",
        label="Паутинная оболочка",
        forbidden_overlap=("gray_matter", "white_matter"),
        requires_manual_review=True,
    ),
    "pia": StructureSpec(
        key="pia",
        label="Мягкая мозговая оболочка",
        forbidden_overlap=("gray_matter", "white_matter"),
        requires_manual_review=True,
        overlap_tolerance=0.35,
    ),
}


def remove_small_components(mask: sitk.Image, minimum_size: int = 200) -> sitk.Image:
    """Remove the connected components that are too small to be anatomy.

    In contrast to the "largest component" filter, every component that could
    be a real structure is kept: the cerebellum and the brain stem stay
    independent, only the noise islands disappear.
    """
    from ..mri.morphology import remove_small_components as _remove

    result, _removed = _remove(mask, minimum_size=minimum_size)
    return result


def _voxel_volume_mm3(image: sitk.Image) -> float:
    spacing = np.asarray(image.GetSpacing(), dtype=float)
    return float(np.prod(spacing))


def _ras_bounds(mask: sitk.Image) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Bounding box of a mask in scanner RAS (millimetres)."""
    from .anatomy import ras_points_of

    points = ras_points_of(mask)
    if points.shape[0] == 0:
        zero = (0.0, 0.0, 0.0)
        return zero, zero
    lower = points.min(axis=0)
    upper = points.max(axis=0)
    return (
        (float(lower[0]), float(lower[1]), float(lower[2])),
        (float(upper[0]), float(upper[1]), float(upper[2])),
    )


def _surface_area_mm2(mask: sitk.Image) -> float:
    """Area of the surface of a mask (mm²).

    The area is estimated from the marching cubes of the mask; it is used for
    the report and for the plausibility of the thickness of a shell.
    """
    from ..reconstruction.surface_processing import mask_to_surface

    try:
        surface = mask_to_surface(mask, smooth=False, validate=False)
    except Exception:  # pragma: no cover - defensive
        return 0.0
    return float(surface.area())


def _inferior_extent_mm(mask: sitk.Image) -> float | None:
    """The lowest filled level of a mask (scanner RAS z, millimetres)."""
    from .anatomy import ras_points_of

    points = ras_points_of(mask)
    if points.shape[0] == 0:
        return None
    return float(points[:, 2].min())


def validate_mask(
    mask: sitk.Image | None,
    reference: sitk.Image,
    key: str,
    *,
    other_masks: dict[str, sitk.Image] | None = None,
    confidence: float = 0.0,
    structure_status: str = "actual",
    lower_boundary_mm: float | None = None,
    neck_cut_mm: float | None = None,
) -> MaskValidation:
    """Run all the mandatory checks on one mask.

    Parameters
    ----------
    mask:
        The mask to check; ``None`` means that the structure is unavailable.
    reference:
        The source MRI, used for the geometry and for the bounds.
    key:
        The key of the structure.
    other_masks:
        The other masks of the segmentation, used for the intersection check.
    confidence:
        The confidence of the structure.
    structure_status:
        The provenance of the structure.
    lower_boundary_mm:
        The expected lower boundary of the structure (millimetres).
    neck_cut_mm:
        The level of the proposed cut of the neck (millimetres).  A structure
        that must not reach below it is checked against this level.
    """
    spec = STRUCTURE_SPECS.get(key)
    label = spec.label if spec else key
    result = MaskValidation(
        key=key,
        label=label,
        confidence=float(confidence),
        structure_status=structure_status,
    )

    if mask is None:
        # A structure that does not exist in the data is not a failure of the
        # segmentation, but the user has to know about it.
        if structure_status == "unavailable":
            result.status = MaskStatus.WARNING
            result.issues.append(
                MaskIssue(
                    "unavailable",
                    "Структура недоступна по качеству исходных данных",
                    severity="warning",
                )
            )
        else:
            result.status = MaskStatus.FAIL
            result.issues.append(
                MaskIssue("missing", "Маска структуры отсутствует", severity="error")
            )
        return result

    from ..mri.morphology import component_sizes, label_components

    array = sitk.GetArrayViewFromImage(mask) > 0
    voxel_volume = _voxel_volume_mm3(reference)

    # -- 3. the volume ----------------------------------------------------
    voxels = int(array.sum())
    result.volume_mm3 = voxels * voxel_volume
    result.volume_cm3 = result.volume_mm3 / 1000.0
    result.surface_area_mm2 = _surface_area_mm2(mask)

    if voxels == 0:
        if structure_status == "unavailable":
            result.status = MaskStatus.WARNING
            result.issues.append(
                MaskIssue(
                    "unavailable",
                    "Структура недоступна по качеству исходных данных",
                    severity="warning",
                )
            )
        else:
            result.status = MaskStatus.FAIL
            result.issues.append(
                MaskIssue("empty", "Маска структуры пуста", severity="error")
            )
        return result

    if spec is not None:
        if result.volume_cm3 < spec.min_volume_cm3:
            result.issues.append(
                MaskIssue(
                    "volume_low",
                    f"Объём структуры ({result.volume_cm3:.1f} см³) меньше "
                    f"правдоподобного значения ({spec.min_volume_cm3:.0f} см³)",
                    severity="warning",
                )
            )
        if result.volume_cm3 > spec.max_volume_cm3:
            result.issues.append(
                MaskIssue(
                    "volume_high",
                    f"Объём структуры ({result.volume_cm3:.1f} см³) больше "
                    f"правдоподобного значения ({spec.max_volume_cm3:.0f} см³)",
                    severity="warning",
                )
            )

    # -- 1. and 2. the connectivity and the number of components ----------
    _labels, n_components = label_components(mask)
    result.n_components = int(n_components)
    sizes = component_sizes(mask)
    result.largest_component_share = (
        float(sizes[0] / sizes.sum()) if sizes.size and sizes.sum() else 0.0
    )

    if n_components > 1:
        if spec is not None and spec.allow_multiple_components:
            result.issues.append(
                MaskIssue(
                    "components",
                    f"Структура состоит из {n_components} компонент",
                    severity="warning",
                )
            )
        elif result.largest_component_share < 0.85:
            result.issues.append(
                MaskIssue(
                    "components",
                    f"Структура состоит из {n_components} компонент, основная "
                    f"содержит только {result.largest_component_share * 100:.0f} % объёма",
                    severity="warning",
                )
            )

    # -- 4. and 5. the geometry and the bounds -----------------------------
    if mask.GetSize() != reference.GetSize():
        result.issues.append(
            MaskIssue(
                "geometry",
                "Размер маски не совпадает с размером исходного МРТ",
                severity="error",
            )
        )
    else:
        spacing_difference = float(
            np.max(
                np.abs(
                    np.asarray(mask.GetSpacing(), dtype=float)
                    - np.asarray(reference.GetSpacing(), dtype=float)
                )
            )
        )
        if spacing_difference > 1e-3:
            result.issues.append(
                MaskIssue(
                    "geometry",
                    f"Шаг маски ({mask.GetSpacing()}) отличается от шага МРТ "
                    f"({reference.GetSpacing()})",
                    severity="error",
                )
            )

    lower, upper = _ras_bounds(mask)
    result.bounding_box = (lower, upper)

    reference_lower, reference_upper = _ras_bounds(reference)
    outside = (
        lower[0] < reference_lower[0] - 1e-3
        or lower[1] < reference_lower[1] - 1e-3
        or lower[2] < reference_lower[2] - 1e-3
        or upper[0] > reference_upper[0] + 1e-3
        or upper[1] > reference_upper[1] + 1e-3
        or upper[2] > reference_upper[2] + 1e-3
    )
    if outside:
        result.issues.append(
            MaskIssue(
                "out_of_bounds",
                "Маска выходит за пределы исходного МРТ",
                severity="error",
            )
        )

    # -- 6. the intersections ----------------------------------------------
    if other_masks and spec is not None:
        _check_intersections(result, mask, spec, other_masks, voxel_volume)

    # -- 7. the anatomically suspicious areas ------------------------------
    if spec is not None and spec.requires_manual_review:
        result.issues.append(
            MaskIssue(
                "manual_review",
                "Структура получена расчётным путём - граница требует проверки "
                "пользователем",
                severity="warning",
            )
        )
    if structure_status == "unavailable":
        result.issues.append(
            MaskIssue(
                "unavailable",
                "Структура недоступна по качеству исходных данных",
                severity="warning",
            )
        )

    # -- 8. the lower boundary ----------------------------------------------
    inferior = _inferior_extent_mm(mask)
    if inferior is not None:
        if lower_boundary_mm is not None and inferior < lower_boundary_mm - 4.0:
            result.issues.append(
                MaskIssue(
                    "lower_boundary",
                    f"Нижняя граница структуры ({inferior:.1f} мм) ниже "
                    f"ожидаемой ({lower_boundary_mm:.1f} мм)",
                    severity="error",
                )
            )
        if (
            neck_cut_mm is not None
            and key in {"brain", "gray_matter", "white_matter", "cerebrum"}
            and inferior < neck_cut_mm - 2.0
        ):
            result.issues.append(
                MaskIssue(
                    "neck_contamination",
                    f"Нижняя граница структуры ({inferior:.1f} мм) попадает в шейный "
                    f"отдел (плоскость отсечения {neck_cut_mm:.1f} мм)",
                    severity="error",
                )
            )

    # -- the status ---------------------------------------------------------
    if any(issue.severity == "error" for issue in result.issues):
        result.status = MaskStatus.FAIL
    elif result.issues:
        result.status = MaskStatus.WARNING
    else:
        result.status = MaskStatus.PASS
    return result


def _check_intersections(
    result: MaskValidation,
    mask: sitk.Image,
    spec: StructureSpec,
    other_masks: dict[str, sitk.Image],
    voxel_volume: float,
) -> None:
    """Check the relation of the mask to the other masks."""
    array = sitk.GetArrayViewFromImage(mask) > 0
    voxels = float(array.sum())

    def _overlap(other: sitk.Image) -> float:
        other_array = sitk.GetArrayViewFromImage(other) > 0
        if other_array.shape != array.shape:
            return 0.0
        return float(np.logical_and(array, other_array).sum()) * voxel_volume

    if spec.parent and spec.parent in other_masks:
        parent = other_masks[spec.parent]
        parent_array = sitk.GetArrayViewFromImage(parent) > 0
        if parent_array.shape == array.shape:
            inside = float(np.logical_and(array, parent_array).sum())
            if voxels > 0 and inside < voxels - 0.5:
                result.issues.append(
                    MaskIssue(
                        "parent",
                        f"Структура выходит за пределы маски «{spec.parent}» "
                        f"({(1.0 - inside / voxels) * 100:.1f} % объёма)",
                        severity="error",
                    )
                )

    for other_key in spec.forbidden_overlap:
        if other_key not in other_masks:
            continue
        overlap = _overlap(other_masks[other_key])
        if overlap <= 0.0:
            continue
        other_array = sitk.GetArrayViewFromImage(other_masks[other_key]) > 0
        other_voxels = float(other_array.sum())
        reference = min(voxels, other_voxels) or 1.0
        share = overlap / reference
        if share > spec.overlap_tolerance:
            result.issues.append(
                MaskIssue(
                    "overlap",
                    f"Структура пересекается с «{other_key}» "
                    f"({overlap / 1000:.1f} см³)",
                    severity="error",
                )
            )


def validate_masks(
    masks: dict[str, sitk.Image | None],
    reference: sitk.Image,
    *,
    confidences: dict[str, float] | None = None,
    structure_status: dict[str, str] | None = None,
    lower_boundaries: dict[str, float] | None = None,
    neck_cut_mm: float | None = None,
) -> list[MaskValidation]:
    """Run the checks on every mask of a segmentation."""
    confidences = confidences or {}
    structure_status = structure_status or {}
    lower_boundaries = lower_boundaries or {}

    available = {key: mask for key, mask in masks.items() if mask is not None}

    results: list[MaskValidation] = []
    for key, mask in masks.items():
        results.append(
            validate_mask(
                mask,
                reference,
                key,
                other_masks=available,
                confidence=confidences.get(key, 0.0),
                structure_status=structure_status.get(key, "actual"),
                lower_boundary_mm=lower_boundaries.get(key),
                neck_cut_mm=neck_cut_mm,
            )
        )
    return results
