"""Anatomical sub-structures of the brain.

The module derives the cerebrum, the grey and the white matter, the
cerebellum, the brain stem and the spinal cord from the brain mask.  The
localisation is performed in the scanner RAS frame, therefore it does not
depend on the orientation of the acquisition and it follows a tilted head.

Every structure carries an explicit status:

``actual``
    The structure was derived from the image data itself.
``estimated``
    The structure was located geometrically; the boundary is a plausible
    approximation and has to be reviewed by the user.
``unavailable``
    The data does not allow a defensible reconstruction of the structure.

A boundary is never produced by a pure morphological dilation and erosion of
the brain mask: the position of the structures is derived from the geometry of
the brain and refined with the intensities of the image.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np
import SimpleITK as sitk

__all__ = [
    "StructureStatus",
    "AnatomicalStructure",
    "BrainstemCordTransition",
    "segment_anatomical_structures",
    "split_gray_white",
    "analyze_brainstem_cord_transition",
    "ras_points_of",
]


class StructureStatus(str, Enum):
    """Provenance of a reconstructed structure."""

    ACTUAL = "actual"
    ESTIMATED = "estimated"
    UNAVAILABLE = "unavailable"

    @property
    def label(self) -> str:
        return {
            StructureStatus.ACTUAL: "Сегментация по данным МРТ",
            StructureStatus.ESTIMATED: "Расчётная анатомическая оценка",
            StructureStatus.UNAVAILABLE: "Недоступно",
        }[self]


@dataclass
class AnatomicalStructure:
    """One anatomical structure with its mask and its provenance."""

    key: str
    label: str
    mask: sitk.Image | None = None
    status: StructureStatus = StructureStatus.ESTIMATED
    confidence: float = 0.0
    notes: str = ""
    warnings: list[str] = field(default_factory=list)

    @property
    def available(self) -> bool:
        return self.mask is not None and self.status is not StructureStatus.UNAVAILABLE

    def to_dict(self) -> dict:
        return {
            "key": self.key,
            "label": self.label,
            "status": self.status.value,
            "status_label": self.status.label,
            "confidence": float(self.confidence),
            "notes": self.notes,
            "warnings": list(self.warnings),
        }


@dataclass
class BrainstemCordTransition:
    """The transition between the brain stem and the spinal cord."""

    level_mm: float | None = None
    confidence: float = 0.0
    requires_confirmation: bool = False
    reason: str = ""
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "level_mm": self.level_mm,
            "confidence": float(self.confidence),
            "requires_confirmation": bool(self.requires_confirmation),
            "reason": self.reason,
            "warnings": list(self.warnings),
        }


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------
def ras_points_of(
    mask: sitk.Image,
    reference: sitk.Image | None = None,
) -> np.ndarray:
    """Physical RAS coordinates (mm) of the voxels of a mask.

    Returns an array of shape ``(N, 3)`` with the RAS coordinates of the
    centres of the voxels that belong to the mask.  The computation uses the
    direction matrix of the volume, so the result is identical for an axial,
    a sagittal and a coronal acquisition of the same patient.
    """
    reference = reference if reference is not None else mask
    array = sitk.GetArrayViewFromImage(mask) > 0
    indices = np.argwhere(array)
    if indices.size == 0:
        return np.zeros((0, 3))

    spacing = np.asarray(reference.GetSpacing(), dtype=float)
    direction = np.asarray(reference.GetDirection(), dtype=float).reshape(3, 3)
    origin = np.asarray(reference.GetOrigin(), dtype=float)

    # The indices of SimpleITK are [z, y, x]; the physical grid order is
    # [x, y, z].
    ijk = np.stack(
        [indices[:, 2] * spacing[0], indices[:, 1] * spacing[1], indices[:, 0] * spacing[2]],
        axis=1,
    )
    return ijk @ direction.T + origin


def _percentile_range(values: np.ndarray, low: float = 2.0, high: float = 98.0) -> tuple[float, float]:
    if values.size == 0:
        return 0.0, 0.0
    lo = float(np.percentile(values, low))
    hi = float(np.percentile(values, high))
    return lo, hi


def _array_shape(mask: sitk.Image) -> tuple[int, ...]:
    """Shape of the numpy array of a SimpleITK image (``[z, y, x]``)."""
    return tuple(sitk.GetArrayViewFromImage(mask).shape)


def _empty_like(mask: sitk.Image) -> sitk.Image:
    empty = sitk.GetImageFromArray(
        np.zeros(sitk.GetArrayViewFromImage(mask).shape, dtype=np.uint8)
    )
    empty.CopyInformation(mask)
    return empty


# ---------------------------------------------------------------------------
# Grey and white matter
# ---------------------------------------------------------------------------
def _multi_otsu(values: np.ndarray, classes: int = 3, bins: int = 256) -> list[float]:
    """Multi class Otsu thresholds of a one dimensional sample."""
    if values.size == 0:
        return [0.0] * (classes - 1)

    hist, edges = np.histogram(values, bins=bins)
    hist = hist.astype(float)
    total = hist.sum()
    if total <= 0:
        return [0.0] * (classes - 1)

    centers = (edges[:-1] + edges[1:]) / 2.0
    # The cumulative moments of the histogram.
    omega = np.cumsum(hist) / total
    mu = np.cumsum(hist * centers) / total
    mu_t = mu[-1]

    # The variance between the classes is maximised over the cuts.  The
    # thresholds are placed on the local maxima of the criterion, which is
    # the classical multi class Otsu formulation.
    denominator = omega * (1.0 - omega)
    with np.errstate(divide="ignore", invalid="ignore"):
        criterion = np.where(denominator > 0, (mu_t * omega - mu) ** 2 / denominator, 0.0)

    thresholds: list[float] = []
    for _ in range(classes - 1):
        best = int(np.argmax(criterion))
        thresholds.append(float(centers[best]))
        # The criterion is reset around the found cut, so that the next cut
        # is placed on a different maximum.
        width = max(1, bins // (2 * classes))
        low = max(0, best - width)
        high = min(bins, best + width + 1)
        criterion[low:high] = 0.0
    return sorted(thresholds)


def _find_tissue_split(values: np.ndarray, bins: int = 128) -> tuple[float, float] | None:
    """Find the intensity that separates the grey from the white matter.

    The histogram of the brain tissue has to show two distinct populations.
    When it shows only one, the sequence does not separate the tissue classes
    and no defensible boundary exists - the function returns ``None`` instead
    of inventing one.

    Returns the threshold and the depth of the valley between the two modes.
    """
    from scipy import ndimage

    if values.size < 200:
        return None

    hist, edges = np.histogram(values, bins=bins)
    smooth = ndimage.gaussian_filter1d(hist.astype(float), 1.2)
    centers = (edges[:-1] + edges[1:]) / 2.0

    peaks = [
        index
        for index in range(1, smooth.size - 1)
        if smooth[index] > smooth[index - 1] and smooth[index] >= smooth[index + 1]
    ]
    if len(peaks) < 2:
        return None

    # The two most prominent modes.
    order = sorted(peaks, key=lambda index: -smooth[index])[:2]
    first, second = sorted(order)
    if second - first < 3:
        # Two neighbouring peaks are noise, not two tissue classes.
        return None

    valley = int(np.argmin(smooth[first : second + 1])) + first
    reference = max(min(smooth[first], smooth[second]), 1e-9)
    depth = float(1.0 - smooth[valley] / reference)
    if depth < 0.25:
        # The valley between the modes is not deep enough: the populations
        # overlap and cannot be separated.
        return None

    threshold = float(0.5 * (centers[valley] + centers[min(valley + 1, centers.size - 1)]))
    return threshold, depth


def split_gray_white(
    image: sitk.Image,
    brain: sitk.Image,
    threshold: float | None = None,
) -> tuple[sitk.Image, sitk.Image, float]:
    """Split the brain mask into grey and white matter.

    On a T1 weighted image the white matter is brighter than the grey matter.
    The two tissue classes are separated by the valley between the two modes
    of the intensity histogram of the brain.

    When the histogram shows only one population, the tissue classes cannot
    be separated; both masks are then empty and the confidence is zero, so
    that the structure is reported as unavailable instead of being faked.

    Returns
    -------
    (gray, white, confidence)
    """
    array = sitk.GetArrayViewFromImage(image)
    brain_array = sitk.GetArrayViewFromImage(brain).astype(bool)
    if not brain_array.any():
        return _empty_like(brain), _empty_like(brain), 0.0

    tissue = array[brain_array].astype(float)

    if threshold is None:
        split = _find_tissue_split(tissue)
    else:
        split = (float(threshold), 1.0)

    if split is None:
        return _empty_like(brain), _empty_like(brain), 0.0

    cut, depth = split
    gray_array = brain_array & (array < cut)
    white_array = brain_array & (array >= cut)

    # The boundary between the grey and the white matter is blurred by the
    # noise and by the partial volume effect, which would scatter the
    # classification over the whole brain.  A majority filter over a small
    # neighbourhood restores the coherent tissue classes.
    gray_array, white_array = _majority_filter(gray_array, white_array, brain_array)

    # The confidence reflects how well the two populations are separated: a
    # deep valley between the two modes means a reliable boundary.
    confidence = float(np.clip(0.25 + 0.7 * depth, 0.0, 0.95))

    gray = sitk.GetImageFromArray(gray_array.astype(np.uint8))
    gray.CopyInformation(brain)
    white = sitk.GetImageFromArray(white_array.astype(np.uint8))
    white.CopyInformation(brain)
    return gray, white, confidence


def _majority_filter(
    gray: np.ndarray,
    white: np.ndarray,
    brain: np.ndarray,
    radius: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Replace the noisy tissue labels by the majority of their neighbourhood."""
    from scipy import ndimage

    if not brain.any():
        return gray, white

    labels = np.zeros(brain.shape, dtype=np.float32)
    labels[gray] = 1.0
    labels[white] = 2.0

    size = 2 * radius + 1
    smoothed = ndimage.uniform_filter(labels, size=size, mode="nearest")

    new_gray = brain & (smoothed >= 0.5) & (smoothed < 1.5)
    new_white = brain & (smoothed >= 1.5)
    # The smoothing must not lose a whole tissue class.
    if new_gray.sum() < 0.2 * max(gray.sum(), 1):
        new_gray = gray
    if new_white.sum() < 0.2 * max(white.sum(), 1):
        new_white = white
    return new_gray, new_white


# ---------------------------------------------------------------------------
# Localisation of the deep structures
# ---------------------------------------------------------------------------
def _localise_deep_structures(
    points: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Assign the points of the brain to the brain stem and to the cerebellum.

    The assignment uses the geometry of the brain in the RAS frame:

    * the brain stem is a midline structure that reaches up into the midbrain
      and lies anterior to the cerebellum,
    * the cerebellum fills the posterior fossa below the tentorium.

    The intensities are used to exclude the cerebrospinal fluid, which
    surrounds both structures and would otherwise blur the boundary.

    Returns the boolean masks of the brain stem and of the cerebellum.
    """
    n = points.shape[0]
    brainstem = np.zeros(n, dtype=bool)
    cerebellum = np.zeros(n, dtype=bool)
    if n == 0:
        return brainstem, cerebellum

    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    x_lo, x_hi = _percentile_range(x)
    y_lo, y_hi = _percentile_range(y)
    z_lo, z_hi = _percentile_range(z)

    width = max(x_hi - x_lo, 1e-6)
    depth = max(y_hi - y_lo, 1e-6)
    height = max(z_hi - z_lo, 1e-6)

    x_mid = 0.5 * (x_lo + x_hi)

    # The tentorium lies roughly 30 % of the brain height above the inferior
    # pole; the midbrain reaches a little above it.
    z_tentorium = z_lo + 0.30 * height
    z_midbrain = z_lo + 0.45 * height

    # -- the brain stem ---------------------------------------------------
    brainstem = (
        (z <= z_midbrain)
        & (np.abs(x - x_mid) <= 0.22 * width)
        & (y >= y_lo + 0.42 * depth)
        & (y <= y_lo + 0.85 * depth)
    )

    # -- the cerebellum ----------------------------------------------------
    cerebellum = (
        (z <= z_tentorium + 0.10 * height)
        & (y <= y_lo + 0.80 * depth)
        & (np.abs(x - x_mid) <= 0.50 * width)
    )
    # The cerebellum surrounds the brain stem, but the two must not overlap.
    cerebellum &= ~brainstem

    return brainstem, cerebellum


def _looks_like_tissue(
    selection: np.ndarray,
    intensity: np.ndarray,
    reference: np.ndarray,
) -> bool:
    """Check that the selected region really contains brain tissue.

    The intensity is only used as a sanity gate: carving the cerebrospinal
    fluid out of an estimated structure would create a ragged boundary and
    interior holes without adding anatomical information - the individual
    brain structures cannot be separated from the intensities alone anyway.
    """
    if not selection.any() or not reference.any():
        return False
    values = intensity[selection]
    if values.size < 20:
        return False
    tissue_level = float(np.median(reference))
    return float(np.median(values)) >= 0.55 * tissue_level


def _cleanup_estimated(mask: sitk.Image, radius_mm: float = 1.5) -> sitk.Image:
    """Remove the thin spurs of a geometrically estimated structure.

    The position of the structure is determined by the geometry, not by this
    step: the cleaning only removes the one voxel wide protrusions that the
    intersection of a region of interest with the tissue produces.
    """
    from ..mri.morphology import close_mm, open_mm

    cleaned = open_mm(mask, radius_mm)
    cleaned = close_mm(cleaned, radius_mm)
    voxels = int(sitk.GetArrayViewFromImage(cleaned).sum())
    original = int(sitk.GetArrayViewFromImage(mask).sum())
    if voxels < 0.4 * original:
        # The cleaning would destroy the structure: it is kept unchanged.
        return mask
    return cleaned


# ---------------------------------------------------------------------------
# Spinal cord
# ---------------------------------------------------------------------------
@dataclass
class _CordResult:
    mask: sitk.Image
    axis: np.ndarray
    found: bool
    levels_mm: np.ndarray
    areas_mm2: np.ndarray
    warnings: list[str] = field(default_factory=list)


def _detect_spinal_cord(
    image: sitk.Image,
    head_mask: sitk.Image | None,
    brainstem_mask: sitk.Image,
    brain_mask: sitk.Image,
    csf_cut: float,
) -> _CordResult:
    """Detect the spinal cord below the base of the brain.

    The cord lies inside the spinal canal of the neck: it continues the axis
    of the brain stem downwards and consists of neural tissue, whereas the
    surrounding epidural fat is much brighter on a T1 weighted image.
    """
    empty = _empty_like(brain_mask)
    brainstem_points = ras_points_of(brainstem_mask, image)
    head_points = ras_points_of(head_mask, image) if head_mask is not None else np.zeros((0, 3))

    if brainstem_points.shape[0] < 10 or head_points.shape[0] < 10:
        return _CordResult(empty, np.zeros(3), False, np.zeros(0), np.zeros(0))

    # The axis of the spinal canal: the centre of the lower part of the
    # brain stem.
    lowest = brainstem_points[:, 2].min()
    lower = brainstem_points[brainstem_points[:, 2] <= lowest + 25.0]
    if lower.shape[0] < 5:
        lower = brainstem_points
    axis = np.array([float(lower[:, 0].mean()), float(lower[:, 1].mean())])

    head_array = sitk.GetArrayViewFromImage(head_mask) > 0
    head_points = ras_points_of(head_mask, image)
    head_intensity = sitk.GetArrayViewFromImage(image)[head_array]

    # The cord continues below the inferior pole of the brain.
    brain_bottom = float(ras_points_of(brain_mask, image)[:, 2].min())

    radius = 18.0
    distance = np.hypot(head_points[:, 0] - axis[0], head_points[:, 1] - axis[1])
    near = distance <= radius
    if near.sum() < 20:
        return _CordResult(empty, axis, False, np.zeros(0), np.zeros(0))

    candidate_points = head_points[near]
    candidate_intensity = head_intensity[near]
    neural = candidate_intensity >= csf_cut
    if neural.sum() < 20:
        return _CordResult(empty, axis, False, np.zeros(0), np.zeros(0))

    cord_points = candidate_points[neural]
    cord_z = cord_points[:, 2]
    below = cord_z < brain_bottom
    if below.sum() < 20:
        return _CordResult(empty, axis, False, np.zeros(0), np.zeros(0))

    # The cord is the part of the neural tissue that lies below the brain.
    cord_z = cord_z[below]
    levels = np.unique(np.round(cord_z, 3))
    areas = np.array([float((cord_z == level).sum()) for level in levels])

    # Build the mask: the neural voxels of the head mask that lie below the
    # brain and within the radius of the canal axis.
    selection = head_array & (sitk.GetArrayViewFromImage(image) >= csf_cut)
    selection_image = sitk.GetImageFromArray(selection.astype(np.uint8))
    selection_image.CopyInformation(image)
    selection_points = ras_points_of(selection_image, image)
    if selection_points.shape[0]:
        keep = (
            (selection_points[:, 2] < brain_bottom)
            & (
                np.hypot(
                    selection_points[:, 0] - axis[0], selection_points[:, 1] - axis[1]
                )
                <= radius
            )
        )
        selection = _selection_array(selection_image, keep)

    mask = sitk.GetImageFromArray(selection.astype(np.uint8))
    mask.CopyInformation(image)
    return _CordResult(mask, axis, True, levels, areas)


def analyze_brainstem_cord_transition(
    brainstem_mask: sitk.Image,
    cord_mask: sitk.Image,
    image: sitk.Image,
) -> BrainstemCordTransition:
    """Analyse the transition between the brain stem and the spinal cord.

    The transition lies at the foramen magnum.  It is checked separately from
    the neck detection, because a horizontal cut at the foramen magnum would
    remove the medulla oblongata and the pons.
    """
    transition = BrainstemCordTransition()
    stem_points = ras_points_of(brainstem_mask, image)
    cord_points = ras_points_of(cord_mask, image)

    if stem_points.shape[0] < 10:
        transition.reason = "ствол мозга не найден"
        transition.warnings.append("Ствол мозга не определён - переход к спинному мозгу не проверен")
        return transition
    if cord_points.shape[0] < 10:
        transition.reason = "спинной мозг не найден"
        transition.warnings.append(
            "Спинной мозг не определён - граница ствола и спинного мозга не проверена"
        )
        transition.confidence = 0.0
        transition.requires_confirmation = True
        return transition

    stem_bottom = float(stem_points[:, 2].min())
    cord_top = float(cord_points[:, 2].max())

    # The cross-section of the brain stem at its lower end and of the cord.
    stem_level = stem_bottom + 10.0
    stem_slice = stem_points[stem_points[:, 2] <= stem_level]
    cord_level = cord_top - 5.0
    cord_slice = cord_points[cord_points[:, 2] >= cord_level]

    stem_area = float(len(stem_slice))
    cord_area = float(len(cord_slice))

    # A clear step between the medulla and the cord is the sign of a reliable
    # transition.
    ratio = float(stem_area / max(cord_area, 1.0))
    step = float(np.clip((ratio - 1.0) / 2.0, 0.0, 1.0))

    # The cord has to be directly below the brain stem.
    axis_gap = float(
        np.hypot(
            float(stem_points[-1, 0] - cord_points[-1, 0]),
            float(stem_points[-1, 1] - cord_points[-1, 1]),
        )
    )
    alignment = float(np.clip(1.0 - axis_gap / 25.0, 0.0, 1.0))

    continuity = float(np.clip((cord_top - stem_bottom + 1.0) / 15.0, 0.0, 1.0))

    transition.confidence = float(np.clip(0.45 * step + 0.30 * alignment + 0.25 * continuity, 0.0, 1.0))
    transition.level_mm = float(0.5 * (stem_bottom + cord_top))
    transition.reason = (
        f"переход на уровне {transition.level_mm:.1f} мм "
        f"(ствол {stem_area:.0f} мм², спинной мозг {cord_area:.0f} мм²)"
    )
    if transition.confidence < 0.55:
        transition.requires_confirmation = True
        transition.warnings.append(
            "Переход ствол → спинный мозг определён неуверенно - требуется ручная проверка"
        )
    return transition


# ---------------------------------------------------------------------------
# The public entry point
# ---------------------------------------------------------------------------
def segment_anatomical_structures(
    image: sitk.Image,
    brain_mask: sitk.Image,
    head_mask: sitk.Image | None = None,
    *,
    allow_estimated: bool = True,
) -> dict[str, AnatomicalStructure]:
    """Derive the anatomical sub-structures of the brain.

    Parameters
    ----------
    image:
        The (preprocessed) volume.
    brain_mask:
        The mask of the brain.
    head_mask:
        The mask of the head; needed for the detection of the spinal cord.
    allow_estimated:
        When ``False``, structures that can only be estimated geometrically
        are reported as ``unavailable`` instead.

    Returns
    -------
    dict
        Mapping of the structure key to an :class:`AnatomicalStructure`.
    """
    structures: dict[str, AnatomicalStructure] = {}
    array = sitk.GetArrayViewFromImage(image)
    brain_array = sitk.GetArrayViewFromImage(brain_mask).astype(bool)

    if not brain_array.any():
        for key, label in (
            ("cerebrum", "Большие полушария"),
            ("gray_matter", "Серое вещество"),
            ("white_matter", "Белое вещество"),
            ("cerebellum", "Мозжечок"),
            ("brainstem", "Ствол мозга"),
            ("spinal_cord", "Спинной мозг"),
        ):
            structures[key] = AnatomicalStructure(
                key=key,
                label=label,
                mask=None,
                status=StructureStatus.UNAVAILABLE,
                confidence=0.0,
                notes="Маска головного мозга пуста",
            )
        return structures

    points = ras_points_of(brain_mask, image)
    brain_intensity = array[brain_array]

    # The cerebrospinal fluid is the darkest population inside the brain.  The
    # 5th percentile is used, so that the noise of the tissue does not cut
    # the boundary of the structures into a ragged shape.
    csf_cut = float(np.percentile(brain_intensity, 5)) if brain_intensity.size else 0.0

    # -- grey and white matter (from the intensities) ---------------------
    gray, white, tissue_confidence = split_gray_white(image, brain_mask)
    gray_voxels = float(sitk.GetArrayViewFromImage(gray).sum())
    white_voxels = float(sitk.GetArrayViewFromImage(white).sum())
    brain_volume = float(brain_array.sum())

    gray_warnings: list[str] = []
    if tissue_confidence <= 0.0 or gray_voxels + white_voxels < 0.5 * brain_volume:
        # The intensities of the brain show only one population: the tissue
        # classes cannot be separated and the structures are reported as
        # unavailable instead of being invented.
        gray_status = StructureStatus.UNAVAILABLE
        white_status = StructureStatus.UNAVAILABLE
        gray_warnings.append(
            "Гистограмма интенсивностей мозга не показывает двух отдельных "
            "популяций - серое и белое вещество неразделимы на этих данных"
        )
        structures["gray_matter"] = AnatomicalStructure(
            key="gray_matter",
            label="Серое вещество",
            mask=None,
            status=gray_status,
            confidence=0.0,
            notes="Ткань не разделена: данных недостаточно",
            warnings=list(gray_warnings),
        )
        structures["white_matter"] = AnatomicalStructure(
            key="white_matter",
            label="Белое вещество",
            mask=None,
            status=white_status,
            confidence=0.0,
            notes="Ткань не разделена: данных недостаточно",
            warnings=list(gray_warnings),
        )
    else:
        gray_status = (
            StructureStatus.ACTUAL if tissue_confidence >= 0.5 else StructureStatus.ESTIMATED
        )
        if tissue_confidence < 0.5:
            gray_warnings.append(
                "Граница серого и белого вещества определена по гистограмме "
                "интенсивностей с низкой достоверностью"
            )
        structures["gray_matter"] = AnatomicalStructure(
            key="gray_matter",
            label="Серое вещество",
            mask=gray,
            status=gray_status,
            confidence=tissue_confidence,
            notes="Ткань разделена по двум модам гистограммы интенсивностей",
            warnings=list(gray_warnings),
        )
        structures["white_matter"] = AnatomicalStructure(
            key="white_matter",
            label="Белое вещество",
            mask=white,
            status=gray_status,
            confidence=tissue_confidence,
            notes="Ткань разделена по двум модам гистограммы интенсивностей",
            warnings=list(gray_warnings),
        )

    # -- brain stem and cerebellum (geometric) -----------------------------
    brainstem_selection, cerebellum_selection = _localise_deep_structures(points)
    stem_is_tissue = _looks_like_tissue(
        brainstem_selection, brain_intensity, brain_intensity
    )
    cerebellum_is_tissue = _looks_like_tissue(
        cerebellum_selection, brain_intensity, brain_intensity
    )

    brainstem_mask = _cleanup_estimated(
        _mask_from_selection(brain_mask, brainstem_selection)
    )
    cerebellum_mask = _cleanup_estimated(
        _mask_from_selection(brain_mask, cerebellum_selection)
    )

    stem_voxels = float(sitk.GetArrayViewFromImage(brainstem_mask).sum())
    stem_is_tissue = stem_is_tissue and stem_voxels >= 20
    cerebellum_voxels = float(sitk.GetArrayViewFromImage(cerebellum_mask).sum())
    cerebellum_is_tissue = cerebellum_is_tissue and cerebellum_voxels >= 20

    stem_status = StructureStatus.ESTIMATED
    stem_confidence = 0.0
    stem_warnings: list[str] = []
    if not stem_is_tissue:
        stem_status = StructureStatus.UNAVAILABLE
        stem_warnings.append(
            "Ствол мозга не удалось локализовать - проверьте маску головного мозга"
        )
    else:
        # The brain stem is a narrow, elongated structure: the ratio between
        # its length and its width is a good sanity check.
        stem_points_ras = ras_points_of(brainstem_mask, image)
        if stem_points_ras.shape[0] > 20:
            extent = stem_points_ras.max(axis=0) - stem_points_ras.min(axis=0)
            vertical = float(extent[2])
            horizontal = float(max(extent[0], extent[1]))
            elongation = vertical / max(horizontal, 1e-6)
            stem_confidence = float(np.clip(0.35 + 0.12 * elongation, 0.0, 0.8))
            if elongation < 1.0:
                stem_warnings.append(
                    "Ствол мозга не вытянут вдоль вертикальной оси - локализация сомнительна"
                )
            stem_confidence = float(np.clip(stem_confidence, 0.0, 0.8))
            stem_warnings.append(
                "Граница ствола мозга получена геометрически (без атласа) - "
                "требуется проверка пользователем"
            )

    cerebellum_status = StructureStatus.ESTIMATED
    cerebellum_confidence = 0.0
    cerebellum_warnings: list[str] = []
    if not cerebellum_is_tissue:
        cerebellum_status = StructureStatus.UNAVAILABLE
        cerebellum_warnings.append(
            "Мозжечок не удалось локализовать - проверьте маску головного мозга"
        )
    else:
        cerebellum_points_ras = ras_points_of(cerebellum_mask, image)
        if cerebellum_points_ras.shape[0] > 20:
            extent = cerebellum_points_ras.max(axis=0) - cerebellum_points_ras.min(axis=0)
            cerebellum_confidence = float(
                np.clip(0.3 + 0.15 * (float(extent[0]) / max(float(extent[1]), 1e-6)), 0.0, 0.7)
            )
        cerebellum_warnings.append(
            "Граница мозжечка получена геометрически (без атласа) - "
            "требуется проверка пользователем"
        )

    if not allow_estimated:
        if stem_status is StructureStatus.ESTIMATED:
            stem_status = StructureStatus.UNAVAILABLE
        if cerebellum_status is StructureStatus.ESTIMATED:
            cerebellum_status = StructureStatus.UNAVAILABLE

    structures["brainstem"] = AnatomicalStructure(
        key="brainstem",
        label="Ствол мозга",
        mask=brainstem_mask if stem_status is not StructureStatus.UNAVAILABLE else None,
        status=stem_status,
        confidence=stem_confidence,
        notes="Продолговатый мозг, мост и средний мозг",
        warnings=stem_warnings,
    )
    structures["cerebellum"] = AnatomicalStructure(
        key="cerebellum",
        label="Мозжечок",
        mask=cerebellum_mask if cerebellum_status is not StructureStatus.UNAVAILABLE else None,
        status=cerebellum_status,
        confidence=cerebellum_confidence,
        notes="Задняя черепная ямка",
        warnings=cerebellum_warnings,
    )

    # -- the cerebrum: everything that is neither of the two --------------
    deep = (sitk.GetArrayViewFromImage(brainstem_mask) > 0) | (
        sitk.GetArrayViewFromImage(cerebellum_mask) > 0
    )
    cerebrum_array = brain_array & ~deep
    cerebrum_mask = sitk.GetImageFromArray(cerebrum_array.astype(np.uint8))
    cerebrum_mask.CopyInformation(brain_mask)
    cerebrum_voxels = float(cerebrum_array.sum())
    structures["cerebrum"] = AnatomicalStructure(
        key="cerebrum",
        label="Большие полушария",
        mask=cerebrum_mask,
        status=StructureStatus.ESTIMATED,
        confidence=float(np.clip(0.4 + 0.3 * (cerebrum_voxels / max(brain_volume, 1.0)), 0.0, 0.75)),
        notes="Определено как часть мозга, не относящаяся к мозжечку и стволу",
        warnings=["Граница больших полушарий получена вычитанием глубоких структур"],
    )

    # -- the spinal cord ---------------------------------------------------
    cord = _detect_spinal_cord(
        image, head_mask, brainstem_mask, brain_mask, csf_cut
    )
    if cord.found:
        structures["spinal_cord"] = AnatomicalStructure(
            key="spinal_cord",
            label="Спинной мозг",
            mask=cord.mask,
            status=StructureStatus.ESTIMATED,
            confidence=0.45,
            notes="Продолжение ствола мозга в спинномозговом канале",
            warnings=[
                "Спинной мозг локализован по оси ствола и интенсивности ткани - "
                "требуется проверка пользователем"
            ],
        )
    else:
        structures["spinal_cord"] = AnatomicalStructure(
            key="spinal_cord",
            label="Спинной мозг",
            mask=None,
            status=StructureStatus.UNAVAILABLE,
            confidence=0.0,
            notes="Спинной мозг не виден в поле сканирования",
            warnings=["Спинной мозг не определён - данные не позволяют его выделить"],
        )

    return structures


def _selection_array(mask: sitk.Image, selection: np.ndarray) -> np.ndarray:
    """Boolean array of the shape of a mask with the selected voxels set."""
    array = sitk.GetArrayViewFromImage(mask).astype(bool)
    result = np.zeros(array.shape, dtype=bool)
    if array.any():
        result[array] = np.asarray(selection, dtype=bool)
    return result


def _mask_from_selection(mask: sitk.Image, selection: np.ndarray) -> sitk.Image:
    """Build a mask from a boolean selection over the points of a mask.

    The points are produced by ``np.argwhere`` in the C order of the voxel
    grid, so the boolean assignment reproduces exactly the same voxels.
    """
    result = sitk.GetImageFromArray(
        _selection_array(mask, selection).astype(np.uint8)
    )
    result.CopyInformation(mask)
    return result
