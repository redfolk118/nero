"""Detection of the neck and of the lower boundaries of the head.

The module computes the profile of the cross-sectional areas in *physical*
coordinates (millimetres), so that the result does not depend on the
orientation of the acquisition.  The profile is analysed for a characteristic
change of the geometry: the brain tapers and ends, whereas the neck continues
as a narrow column.  The narrow continuation is measured in millimetres and
the transition is located with a curvature criterion instead of a fixed area
threshold.

The outcome is a *proposal* with a confidence.  An automatic cut is only
performed when the confidence is high enough; otherwise the user is asked to
confirm the proposed plane manually.

The analysis follows the long axis of the head, not the axis of the scanner:
a tilted head would otherwise be cut by an oblique plane, which would clip
parts of the brain.

Three independent operations are provided.  They deliberately do **not** share
a mask and do **not** inherit one cut plane from another:

``head_neck_cut``
    Removes the neck from the external surface of the head.
``brain_mask_correction``
    Corrects the inferior boundary of the brain mask.
``skull_base_cut``
    Limits the reconstruction of the skull to the base of the skull.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import SimpleITK as sitk

__all__ = [
    "NeckProfile",
    "NeckAnalysis",
    "SkullBaseAnalysis",
    "analyze_profile",
    "analyze_neck",
    "analyze_head_neck",
    "analyze_skull_base",
    "apply_cut",
    "cut_position_to_ras",
    "superior_direction",
    "candidate_directions",
    "build_profile",
]


# ---------------------------------------------------------------------------
# Physical helpers
# ---------------------------------------------------------------------------
def superior_axis(image: sitk.Image) -> tuple[int, float]:
    """Array axis that points upwards and the sign of the physical z.

    The array of SimpleITK is indexed ``[z, y, x]``, therefore the array axis
    ``a`` belongs to the physical axis ``2 - a`` and the column ``2 - a`` of
    the direction matrix.  The result does not depend on the orientation of
    the acquisition: an axial, a sagittal and a coronal study give the same
    result.
    """
    direction = np.asarray(image.GetDirection(), dtype=float).reshape(3, 3)
    components = direction[2, :]
    physical = int(np.argmax(np.abs(components)))
    sign = 1.0 if components[physical] >= 0 else -1.0
    return 2 - physical, sign


def superior_direction(image: sitk.Image) -> np.ndarray:
    """The unit vector that points upwards in the scanner frame."""
    direction = np.asarray(image.GetDirection(), dtype=float).reshape(3, 3)
    components = direction[2, :]
    physical = int(np.argmax(np.abs(components)))
    vector = direction[:, physical]
    if components[physical] < 0:
        vector = -vector
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm > 1e-9 else np.array([0.0, 0.0, 1.0])


def _level_height_mm(image: sitk.Image, direction: np.ndarray | None = None) -> float:
    """Physical distance between two neighbouring levels (millimetres).

    For a direction that is not aligned with the grid, the distance between
    two planes perpendicular to it follows from the projection of the
    direction onto the grid axes.
    """
    spacing = np.asarray(image.GetSpacing(), dtype=float)
    grid = np.asarray(image.GetDirection(), dtype=float).reshape(3, 3)
    if direction is None:
        axis, _sign = superior_axis(image)
        physical = 2 - axis
        height = abs(float(grid[2, physical])) * float(spacing[physical])
        return height if height > 1e-6 else float(spacing[physical])

    unit = np.asarray(direction, dtype=float)
    norm = float(np.linalg.norm(unit))
    if norm < 1e-9:
        return float(spacing.mean())
    unit = unit / norm
    inverse = 0.0
    for axis in range(3):
        projection = float(np.dot(unit, grid[:, axis]))
        inverse += (projection / float(spacing[axis])) ** 2
    if inverse <= 1e-12:
        return float(spacing.mean())
    return float(1.0 / np.sqrt(inverse))


def _voxel_volume_mm3(image: sitk.Image) -> float:
    spacing = np.asarray(image.GetSpacing(), dtype=float)
    return float(np.prod(spacing))


def _perpendicular_basis(direction: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two unit vectors perpendicular to ``direction``."""
    unit = np.asarray(direction, dtype=float)
    norm = float(np.linalg.norm(unit))
    unit = unit / norm if norm > 1e-9 else np.array([0.0, 0.0, 1.0])
    helper = np.array([1.0, 0.0, 0.0])
    if abs(float(np.dot(helper, unit))) > 0.9:
        helper = np.array([0.0, 1.0, 0.0])
    first = np.cross(unit, helper)
    first /= max(float(np.linalg.norm(first)), 1e-9)
    second = np.cross(unit, first)
    second /= max(float(np.linalg.norm(second)), 1e-9)
    return first, second


@dataclass
class NeckProfile:
    """Cross-section profile of a mask along a physical direction."""

    #: Position of every level along the direction (millimetres).
    positions_mm: np.ndarray
    #: Area of the cross-section of every level (mm²).
    areas_mm2: np.ndarray
    #: Physical distance between two levels (mm).
    level_mm: float
    #: Number of voxels of every level.
    counts: np.ndarray = field(default_factory=lambda: np.zeros(0))
    #: Lateral extent of every level (mm).
    widths_mm: np.ndarray = field(default_factory=lambda: np.zeros(0))
    #: Anteroposterior extent of every level (mm).
    depths_mm: np.ndarray = field(default_factory=lambda: np.zeros(0))
    #: The unit vector the profile was computed along (points superiorly).
    direction: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 1.0]))

    @property
    def normalised(self) -> np.ndarray:
        """Areas relative to the widest cross-section."""
        widest = float(self.areas_mm2.max()) if self.areas_mm2.size else 0.0
        if widest <= 0.0:
            return np.zeros_like(self.areas_mm2)
        return self.areas_mm2 / widest

    def as_dict(self) -> dict:
        return {
            "positions_mm": [float(v) for v in self.positions_mm],
            "areas_mm2": [float(v) for v in self.areas_mm2],
            "level_mm": float(self.level_mm),
            "direction": [float(v) for v in self.direction],
        }


def build_profile(
    mask: sitk.Image,
    image: sitk.Image,
    direction: np.ndarray | None = None,
) -> NeckProfile:
    """Cross-section profile of ``mask`` along a physical direction.

    The profile is ordered from the superior to the inferior end.  When the
    direction is omitted, the superior axis of the acquisition is used.
    """
    from .anatomy import ras_points_of

    if direction is None:
        direction = superior_direction(image)
    unit = np.asarray(direction, dtype=float)
    norm = float(np.linalg.norm(unit))
    unit = unit / norm if norm > 1e-9 else np.array([0.0, 0.0, 1.0])

    points = ras_points_of(mask, image)
    level_mm = _level_height_mm(image, unit)
    if points.shape[0] == 0:
        return NeckProfile(
            positions_mm=np.zeros(0),
            areas_mm2=np.zeros(0),
            level_mm=level_mm,
            direction=unit,
        )

    projection = points @ unit
    lowest = float(projection.min())
    index = np.floor((projection - lowest) / level_mm).astype(np.int64)
    levels = int(index.max()) + 1

    counts = np.bincount(index, minlength=levels).astype(float)
    areas = counts * _voxel_volume_mm3(image) / level_mm

    totals = np.zeros(levels)
    np.add.at(totals, index, projection)
    valid = counts > 0
    positions = np.zeros(levels)
    positions[valid] = totals[valid] / counts[valid]

    first, second = _perpendicular_basis(unit)
    along_first = points @ first
    along_second = points @ second
    min_first = np.full(levels, np.inf)
    max_first = np.full(levels, -np.inf)
    min_second = np.full(levels, np.inf)
    max_second = np.full(levels, -np.inf)
    np.minimum.at(min_first, index, along_first)
    np.maximum.at(max_first, index, along_first)
    np.minimum.at(min_second, index, along_second)
    np.maximum.at(max_second, index, along_second)
    widths = np.where(valid, max_first - min_first, 0.0)
    depths = np.where(valid, max_second - min_second, 0.0)

    # The bins are ordered by increasing projection; the profile has to start
    # at the superior end, so the order is reversed.  The sign of the
    # direction does not matter for the analysis - only the cut uses it, and
    # the cut always removes the lower part.
    order = np.arange(levels)[::-1]
    positions = positions[order]
    areas = areas[order]
    counts = counts[order]
    widths = widths[order]
    depths = depths[order]

    return NeckProfile(
        positions_mm=positions,
        areas_mm2=areas,
        level_mm=level_mm,
        counts=counts,
        widths_mm=widths,
        depths_mm=depths,
        direction=unit,
    )


def candidate_directions(
    mask: sitk.Image,
    image: sitk.Image,
) -> list[np.ndarray]:
    """The directions along which the neck can be looked for.

    The first candidate is the superior axis of the acquisition.  The other
    candidates are the principal axes of the mask: a head that is tilted in
    the scanner has its long axis (the direction of the neck) in one of them.
    The sign of every candidate is chosen so that the profile starts at the
    rounded top of the head and ends at the end of the narrow column.
    """
    from .anatomy import ras_points_of

    candidates: list[np.ndarray] = [superior_direction(image)]

    points = ras_points_of(mask, image)
    if points.shape[0] < 50:
        return candidates

    centred = points - points.mean(axis=0)
    covariance = np.cov(centred.T)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    for axis in order:
        vector = eigenvectors[:, axis]
        norm = float(np.linalg.norm(vector))
        if norm < 1e-9:
            continue
        vector = vector / norm
        if any(
            float(np.dot(vector, existing)) > 0.999
            for existing in candidates
        ):
            continue
        candidates.append(vector)
        candidates.append(-vector)

    return candidates


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------
@dataclass
class NeckAnalysis:
    """Result of the analysis of a cross-section profile."""

    profile: NeckProfile
    #: ``"not_required"`` - no neck detected,
    #: ``"confident"``   - the neck was found with high confidence,
    #: ``"uncertain"``   - a neck was found but the boundary is ambiguous.
    status: str = "not_required"
    #: Position of the proposed cut along the direction of the profile (mm).
    cut_position_mm: float | None = None
    #: Index of the level in the profile where the cut starts.
    cut_level: int | None = None
    #: The unit vector the cut plane is perpendicular to.
    direction: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 1.0]))
    #: Confidence of the proposal in ``[0, 1]``.
    confidence: float = 0.0
    #: True when the user has to confirm the proposed plane manually.
    requires_confirmation: bool = False
    #: Length of the narrow continuation below the proposed cut (mm).
    narrow_length_mm: float = 0.0
    #: Volume that would be removed by the cut (mm³).
    removed_mm3: float = 0.0
    #: How constant the narrow continuation is (1 = a perfect column).
    flatness: float = 0.0
    reason: str = ""
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "status": self.status,
            "cut_position_mm": self.cut_position_mm,
            "cut_level": self.cut_level,
            "direction": [float(v) for v in self.direction],
            "confidence": float(self.confidence),
            "requires_confirmation": bool(self.requires_confirmation),
            "narrow_length_mm": float(self.narrow_length_mm),
            "removed_mm3": float(self.removed_mm3),
            "flatness": float(self.flatness),
            "reason": self.reason,
            "warnings": list(self.warnings),
        }


@dataclass
class SkullBaseAnalysis:
    """Result of the analysis of the base of the skull."""

    cut_position_mm: float | None = None
    direction: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 1.0]))
    confidence: float = 0.0
    requires_confirmation: bool = False
    removed_mm3: float = 0.0
    reason: str = ""
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "cut_position_mm": self.cut_position_mm,
            "direction": [float(v) for v in self.direction],
            "confidence": float(self.confidence),
            "requires_confirmation": bool(self.requires_confirmation),
            "removed_mm3": float(self.removed_mm3),
            "reason": self.reason,
            "warnings": list(self.warnings),
        }


def _smooth(values: np.ndarray, window: int) -> np.ndarray:
    """Moving average with a reflecting border."""
    if window <= 1 or values.size == 0:
        return values.astype(float)
    window = min(window, values.size)
    kernel = np.ones(window) / float(window)
    padded = np.pad(values.astype(float), window // 2, mode="edge")
    return np.convolve(padded, kernel, mode="valid")[: values.size]


def analyze_profile(
    profile: NeckProfile,
    *,
    min_narrow_length_mm: float = 25.0,
    confidence_threshold: float = 0.70,
    max_relative_area: float = 0.60,
    stationarity_band: float = 0.15,
    min_column_area_mm2: float = 150.0,
) -> NeckAnalysis:
    """Analyse a cross-section profile for a neck.

    The neck is recognised by its *shape*, not by a fixed area threshold: the
    head tapers into a column whose cross-section stays roughly constant
    over a long distance, while the lower pole of the brain simply keeps
    shrinking until it ends.  A level therefore starts a narrow column when
    the area below it stays inside a band around its own value.

    The classic area thresholds are only used as features of the confidence
    estimate - they never trigger a cut on their own.
    """
    areas = profile.areas_mm2
    levels = areas.size
    analysis = NeckAnalysis(profile=profile, direction=profile.direction)

    if levels < 8 or float(areas.max()) <= 0.0:
        analysis.reason = "профиль слишком короткий или пустой"
        return analysis

    relative = profile.normalised
    peak = int(np.argmax(relative))

    occupied = np.nonzero(profile.counts > 0)[0]
    if occupied.size == 0:
        analysis.reason = "маска пуста"
        return analysis
    last = int(occupied.max())

    if peak >= last:
        analysis.reason = "широкое сечение находится на нижней границе данных"
        return analysis

    # The profile is smoothed before the analysis, so that noise does not
    # break the stationarity of the column.
    window = max(3, int(round(3.0 / max(profile.level_mm, 1e-6))))
    smoothed = _smooth(relative, window)

    # -- the narrow column ------------------------------------------------
    band = float(stationarity_band)
    best_level = -1
    best_length = 0
    for start in range(peak + 1, last + 1):
        value = smoothed[start]
        if value <= 0.0:
            continue
        low = value * (1.0 - band)
        high = value * (1.0 + band)
        end = start
        while end + 1 <= last and low <= smoothed[end + 1] <= high:
            end += 1
        length = end - start + 1
        if length > best_length:
            best_length = length
            best_level = start

    if best_level < 0 or best_length == 0:
        analysis.reason = "ниже широкого сечения нет устойчивого узкого участка"
        return analysis

    narrow_length = float(best_length * profile.level_mm)
    if narrow_length < min_narrow_length_mm:
        analysis.reason = (
            f"узкий участок продолжается всего {narrow_length:.0f} мм - "
            "это нижний полюс мозга, а не шея"
        )
        return analysis

    cut_level = best_level
    end_level = best_level + best_length - 1
    column_value = float(smoothed[cut_level])

    # -- verification on the anatomical slices ---------------------------
    # The column has to be clearly narrower than the widest section, it has
    # to be wide enough to be a neck (and not a vessel or the spinal cord),
    # and it has to be compact rather than a thin sliver.
    if column_value > max_relative_area:
        analysis.reason = (
            "сужение недостаточно выражено - шея не распознана "
            f"(площадь в точке перехода {column_value * 100:.0f} % от максимума)"
        )
        return analysis

    column_area = float(profile.areas_mm2[cut_level])
    if column_area < min_column_area_mm2:
        analysis.reason = (
            f"площадь узкого участка ({column_area:.0f} мм²) слишком мала "
            "для шеи - вероятно, это продолжение спинного мозга"
        )
        return analysis

    width = float(profile.widths_mm[cut_level]) if profile.widths_mm.size else 0.0
    depth = float(profile.depths_mm[cut_level]) if profile.depths_mm.size else 0.0
    if width > 0.0 and depth > 0.0:
        compactness = min(width, depth) / max(width, depth)
        if compactness < 0.25:
            analysis.reason = (
                "поперечное сечение узкого участка некомпактно "
                f"({width:.0f}×{depth:.0f} мм) - шея не распознана"
            )
            return analysis

    # -- the confidence ---------------------------------------------------
    narrowing = float(np.clip(1.0 - column_value, 0.0, 1.0))
    length_score = float(np.clip(narrow_length / 60.0, 0.0, 1.0))
    separation_mm = float((cut_level - peak) * profile.level_mm)
    separation = float(np.clip(separation_mm / 25.0, 0.0, 1.0))

    slopes = np.gradient(smoothed, profile.level_mm)
    transition = float(-slopes[cut_level]) if cut_level < slopes.size else 0.0
    steepest = float(-slopes[peak + 1 : cut_level + 1].min()) if cut_level > peak else 0.0
    sharpness = float(np.clip(transition / max(steepest, 1e-9), 0.0, 1.0))

    column = smoothed[cut_level : end_level + 1]
    spread = float(column.std()) if column.size else 1.0
    stability = float(np.clip(1.0 - spread / max(column_value, 1e-6), 0.0, 1.0))
    flatness = float(np.clip(1.0 - spread / max(float(column.mean()), 1e-6), 0.0, 1.0))

    confidence = float(
        np.clip(
            0.20 * narrowing
            + 0.20 * length_score
            + 0.15 * separation
            + 0.10 * sharpness
            + 0.35 * stability,
            0.0,
            1.0,
        )
    )

    removed = float(profile.areas_mm2[cut_level:end_level + 1].sum() * profile.level_mm)

    analysis.cut_position_mm = float(
        profile.positions_mm[cut_level] - 0.5 * profile.level_mm
    )
    analysis.cut_level = int(cut_level)
    analysis.confidence = confidence
    analysis.flatness = flatness
    analysis.narrow_length_mm = narrow_length
    analysis.removed_mm3 = removed
    analysis.reason = (
        f"узкий столб начинается на уровне {analysis.cut_position_mm:.1f} мм "
        f"(площадь {column_value * 100:.0f} % от максимума), "
        f"продолжается {narrow_length:.0f} мм"
    )

    if confidence >= confidence_threshold:
        analysis.status = "confident"
        analysis.requires_confirmation = False
    else:
        analysis.status = "uncertain"
        analysis.requires_confirmation = True
        analysis.warnings.append(
            "Граница шеи определена неуверенно (достоверность "
            f"{confidence * 100:.0f} %) - требуется ручное подтверждение"
        )
    return analysis


def _orient_candidates(mask: sitk.Image, image: sitk.Image) -> list[np.ndarray]:
    """Candidate directions with the sign that puts the head at the top.

    The head ends at the top of the profile: the cross-section shrinks to
    nothing.  The neck continues to the other end: the profile does not end
    there.  This distinguishes the two ends of the long axis of the head.
    """
    from .anatomy import ras_points_of

    points = ras_points_of(mask, image)
    if points.shape[0] < 50:
        return []

    centred = points - points.mean(axis=0)
    covariance = np.cov(centred.T)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]

    directions: list[np.ndarray] = []
    for axis in order:
        vector = eigenvectors[:, axis]
        norm = float(np.linalg.norm(vector))
        if norm < 1e-9:
            continue
        vector = vector / norm
        profile = build_profile(mask, image, vector)
        if profile.areas_mm2.size == 0:
            continue
        occupied = np.nonzero(profile.counts > 0)[0]
        if occupied.size == 0:
            continue
        first = int(occupied.min())
        last = int(occupied.max())
        # The end at which the profile runs out is the top of the head.
        head_end = first if profile.areas_mm2[first] < profile.areas_mm2[last] else last
        if head_end == last:
            vector = -vector
        directions.append(vector)
    return directions


def analyze_neck(
    mask: sitk.Image,
    image: sitk.Image,
    *,
    min_narrow_length_mm: float = 25.0,
    confidence_threshold: float = 0.70,
) -> NeckAnalysis:
    """Analyse a mask for a neck continuation.

    The analysis follows the long axis of the head, so that a tilted head is
    cut by a plane that is perpendicular to the neck instead of an oblique
    plane of the scanner.
    """
    candidates: list[np.ndarray] = [superior_direction(image)]
    candidates.extend(_orient_candidates(mask, image))

    best: NeckAnalysis | None = None
    for candidate in candidates:
        profile = build_profile(mask, image, candidate)
        result = analyze_profile(
            profile,
            min_narrow_length_mm=min_narrow_length_mm,
            confidence_threshold=confidence_threshold,
        )
        if result.cut_level is None:
            if best is None:
                best = result
            continue
        if best is None or best.cut_level is None:
            best = result
            continue
        # The better proposal is the one with the more constant column; the
        # confidence decides between two comparable columns.
        score = (result.flatness, result.confidence)
        best_score = (best.flatness, best.confidence)
        if score > best_score:
            best = result

    if best is None:
        best = analyze_profile(build_profile(mask, image))
    return best


def analyze_head_neck(
    head_mask: sitk.Image,
    image: sitk.Image,
    *,
    min_narrow_length_mm: float = 25.0,
    confidence_threshold: float = 0.70,
) -> NeckAnalysis:
    """Analyse the external head surface for the neck.

    The head tapers into the neck much less abruptly than the brain, so the
    transition is located with the same criterion but evaluated on the
    surface of the head.
    """
    return analyze_neck(
        head_mask,
        image,
        min_narrow_length_mm=min_narrow_length_mm,
        confidence_threshold=confidence_threshold,
    )


def analyze_skull_base(
    brain_mask: sitk.Image,
    image: sitk.Image,
    *,
    confidence_threshold: float = 0.60,
) -> SkullBaseAnalysis:
    """Determine the level of the base of the skull.

    The base of the skull lies at the level of the inferior pole of the brain.
    The level is derived from the brain mask, but it is an independent
    analysis with its own confidence - it is never inherited from the cut of
    the neck.
    """
    analysis = SkullBaseAnalysis()
    profile = build_profile(brain_mask, image)
    if profile.areas_mm2.size == 0:
        analysis.reason = "маска мозга пуста"
        analysis.warnings.append("Маска мозга пуста - основание черепа не определено")
        return analysis

    occupied = np.nonzero(profile.counts > 0)[0]
    if occupied.size == 0:
        analysis.reason = "маска мозга пуста"
        return analysis

    # The profile is ordered superior first, therefore the inferior pole of
    # the brain is the *last* occupied level.
    lowest = int(occupied.max())
    analysis.cut_position_mm = float(
        profile.positions_mm[lowest] - 0.5 * profile.level_mm
    )
    analysis.direction = profile.direction

    # The confidence depends on the shape of the lower pole: a clean, rounded
    # pole is a reliable sign, an abrupt cut is not.
    tail = profile.areas_mm2[lowest : lowest + 5]
    if tail.size:
        relative = tail / max(float(profile.areas_mm2.max()), 1e-6)
        analysis.confidence = float(np.clip(0.5 + 0.5 * relative[0], 0.0, 1.0))
    analysis.reason = (
        "основание черепа определено по нижнему полюсу головного мозга "
        f"({analysis.cut_position_mm:.1f} мм)"
    )
    if analysis.confidence < confidence_threshold:
        analysis.requires_confirmation = True
        analysis.warnings.append(
            "Граница основания черепа определена неуверенно - рекомендуется "
            "ручная проверка"
        )
    return analysis


# ---------------------------------------------------------------------------
# Applying a cut
# ---------------------------------------------------------------------------
def _voxel_projection(
    mask: sitk.Image,
    image: sitk.Image,
    direction: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """The projection of every voxel of a mask onto a direction.

    Returns the indices of the voxels and their projection.
    """
    array = sitk.GetArrayViewFromImage(mask) > 0
    indices = np.argwhere(array)
    if indices.size == 0:
        return indices, np.zeros(0)

    spacing = np.asarray(image.GetSpacing(), dtype=float)
    grid = np.asarray(image.GetDirection(), dtype=float).reshape(3, 3)
    origin = np.asarray(image.GetOrigin(), dtype=float)

    # The indices are [z, y, x]; the physical grid order is [x, y, z].
    ijk = np.stack(
        [indices[:, 2] * spacing[0], indices[:, 1] * spacing[1], indices[:, 0] * spacing[2]],
        axis=1,
    )
    ras = ijk @ grid.T + origin
    unit = np.asarray(direction, dtype=float)
    norm = float(np.linalg.norm(unit))
    unit = unit / norm if norm > 1e-9 else np.array([0.0, 0.0, 1.0])
    return indices, ras @ unit


def apply_cut(
    mask: sitk.Image,
    image: sitk.Image,
    direction: np.ndarray,
    position_mm: float | None,
) -> tuple[sitk.Image, float]:
    """Remove everything below a plane perpendicular to ``direction``.

    Parameters
    ----------
    mask:
        Mask to cut.
    image:
        Volume that defines the geometry.
    direction:
        The unit vector the plane is perpendicular to (pointing superiorly).
    position_mm:
        The position of the plane along the direction; ``None`` leaves the
        mask unchanged.

    Returns
    -------
    (mask, removed_mm3)
    """
    if position_mm is None:
        return mask, 0.0

    indices, projection = _voxel_projection(mask, image, direction)
    if indices.size == 0:
        return mask, 0.0

    keep = projection >= float(position_mm)
    removed_voxels = int((~keep).sum())
    removed_mm3 = removed_voxels * _voxel_volume_mm3(image)

    result_array = sitk.GetArrayViewFromImage(mask).astype(np.uint8).copy()
    if removed_voxels:
        result_array[indices[~keep, 0], indices[~keep, 1], indices[~keep, 2]] = 0

    result = sitk.GetImageFromArray(result_array)
    result.CopyInformation(mask)
    return result, removed_mm3


def cut_position_to_ras(
    mask: sitk.Image,
    image: sitk.Image,
    direction: np.ndarray,
    position_mm: float,
) -> np.ndarray:
    """Physical centre of the cut plane (scanner RAS, millimetres)."""
    indices, projection = _voxel_projection(mask, image, direction)
    if indices.size == 0:
        return np.zeros(3)

    spacing = np.asarray(image.GetSpacing(), dtype=float)
    grid = np.asarray(image.GetDirection(), dtype=float).reshape(3, 3)
    origin = np.asarray(image.GetOrigin(), dtype=float)
    ijk = np.stack(
        [indices[:, 2] * spacing[0], indices[:, 1] * spacing[1], indices[:, 0] * spacing[2]],
        axis=1,
    )
    ras = ijk @ grid.T + origin

    unit = np.asarray(direction, dtype=float)
    norm = float(np.linalg.norm(unit))
    unit = unit / norm if norm > 1e-9 else np.array([0.0, 0.0, 1.0])

    # The centre of the plane is the mean position of the voxels that lie on
    # it; if there are none, the point of the mask that is closest to it is
    # used.
    distance = np.abs(projection - float(position_mm))
    closest = distance <= max(0.5, float(np.min(distance)) + 1e-6)
    if not closest.any():
        closest = distance <= float(distance.min()) + 1e-6
    centre = ras[closest].mean(axis=0)
    # The point is projected onto the plane.
    return centre - unit * float(np.dot(centre - centre, unit))
