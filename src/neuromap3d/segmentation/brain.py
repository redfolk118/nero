"""Brain segmentation.

Two modes are available:

``automatic``
    The brain is extracted with the FreeSurfer backend SynthStrip.  When the
    backend is not installed the mode raises
    :class:`~neuromap3d.segmentation.synthstrip.SynthStripUnavailableError`:
    the application reports the missing backend and lets the user choose the
    legacy method explicitly.  The absence of the backend is never replaced
    silently by a different algorithm.
``legacy``
    The classical morphological algorithm of NeuroMap 3D: erosion, Otsu
    threshold, closing, filling of the holes and the largest connected
    component.

Both modes share the same post-processing: the neck is detected from the
profile of the cross-sections (with a confidence, not with a fixed
threshold), the deep structures are located and the result is described by
its provenance.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import SimpleITK as sitk

from ..mri.thresholds import minimum_intensity_mask
from .anatomy import (
    AnatomicalStructure,
    BrainstemCordTransition,
    analyze_brainstem_cord_transition,
    segment_anatomical_structures,
)
from .neck import NeckAnalysis, analyze_neck, apply_cut
from .synthstrip import (
    BACKEND_VOXSIZE_MM,
    SynthStripUnavailableError,
    detect_synthstrip,
    find_model_weights,
    run_synthstrip,
    run_synthstrip_ex,
)

__all__ = [
    "BrainResult",
    "segment_brain",
    "split_hemispheres",
    "segment_cerebellum_brainstem",
    "split_gray_white",
    "superior_axis",
    "freesurfer_available",
    "run_synthstrip",
    "MODE_AUTOMATIC",
    "MODE_LEGACY",
]

MODE_AUTOMATIC = "automatic"
MODE_LEGACY = "legacy"

#: Share of the widest cross-section below which the mask is considered to
#: have left the cranial cavity.  The value is only used as a feature of the
#: confidence estimate - it never triggers a cut on its own.
NECK_AREA_RATIO = 0.3

#: The lower part of the profile has to be longer than this to be the neck
#: and not the inferior tip of the brain.
NECK_MIN_HEIGHT_MM = 40.0

#: The lower part of the profile counts as tissue only while it carries at
#: least this share of the widest cross-section.
NECK_TAIL_RATIO = 0.05


@dataclass
class BrainResult:
    """Result of the brain segmentation."""

    brain_mask: sitk.Image
    left_mask: sitk.Image | None = None
    right_mask: sitk.Image | None = None
    gray_matter: sitk.Image | None = None
    white_matter: sitk.Image | None = None
    cerebellum: sitk.Image | None = None
    brainstem: sitk.Image | None = None
    spinal_cord: sitk.Image | None = None
    cerebrum: sitk.Image | None = None
    confidence: float = 0.0
    method: str = "morphological"
    warnings: list[str] = field(default_factory=list)
    #: The analysis of the neck that produced the cut (if any).
    neck_analysis: NeckAnalysis | None = None
    #: The transition between the brain stem and the spinal cord.
    transition: BrainstemCordTransition | None = None
    #: The provenance of every produced structure.
    structure_status: dict[str, str] = field(default_factory=dict)
    #: Region structures that have no dedicated field (ventricles and the deep
    #: structures produced by SynthSeg).  The key matches a
    #: :class:`~neuromap3d.core.project.StructureKind`.
    structures: dict = field(default_factory=dict)
    #: Version of the backend that produced the mask.
    backend_version: str | None = None
    #: Parameters of the algorithm, for the report.
    parameters: dict = field(default_factory=dict)

    def structure(self, key: str) -> AnatomicalStructure | None:
        return None


def _otsu(image: sitk.Image, mask: np.ndarray | None = None) -> float:
    from ..mri.thresholds import otsu_threshold_image

    return otsu_threshold_image(image, mask=mask)


def _largest_component(mask: sitk.Image, minimum_size: int = 500) -> sitk.Image:
    from ..mri.morphology import largest_component

    return largest_component(mask, minimum_size=minimum_size)


def _binary(image: sitk.Image, mask: sitk.Image, value: int) -> sitk.Image:
    """Set ``value`` inside ``mask`` and 0 outside, keeping the geometry."""
    array = sitk.GetArrayViewFromImage(mask).astype(bool)
    result = sitk.GetImageFromArray(array.astype(np.uint8))
    result.CopyInformation(image)
    return result


def superior_axis(image: sitk.Image) -> tuple[int, float]:
    """Index axis of the array that points upwards, and the sign of it.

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


def _array_spacing(image: sitk.Image) -> np.ndarray:
    """Spacing of the axes of the array (``[z, y, x]``)."""
    return np.asarray(image.GetSpacing(), dtype=float)[::-1]


def _erode_mm(mask: sitk.Image, radius_mm: float) -> sitk.Image:
    """Erosion by a physical radius."""
    from ..mri.morphology import erode_mm

    return erode_mm(mask, radius_mm)


def _close_mm(mask: sitk.Image, radius_mm: float) -> sitk.Image:
    """Morphological closing by a physical radius."""
    from ..mri.morphology import close_mm

    return close_mm(mask, radius_mm)


def _dilate_mm(mask: sitk.Image, radius_mm: float) -> sitk.Image:
    """Dilation by a physical radius."""
    from ..mri.morphology import dilate_mm

    return dilate_mm(mask, radius_mm)


# ---------------------------------------------------------------------------
# The neck
# ---------------------------------------------------------------------------
def _remove_neck(
    candidate: sitk.Image,
    image: sitk.Image,
    *,
    confidence_threshold: float = 0.70,
) -> tuple[sitk.Image, NeckAnalysis | None, list[str]]:
    """Remove the neck from a candidate mask of the brain.

    A head study often covers the upper neck as well.  The neck is connected
    with the brain through the bright epidural fat of the spinal canal, so the
    simple threshold keeps it, and the brain surface grows a long column below
    the skull base.

    The neck is recognised by the shape of the profile of the cross-sections:
    the brain tapers and ends, whereas the neck continues as a narrow column.
    The cut is only performed when the analysis is confident; otherwise the
    proposed plane is reported and the user has to confirm it manually.
    """
    warnings: list[str] = []
    analysis = analyze_neck(
        candidate, image, confidence_threshold=confidence_threshold
    )

    if analysis.cut_level is None:
        return candidate, analysis, warnings

    if analysis.requires_confirmation:
        warnings.append(
            "Шейный отдел предположительно присутствует ("
            f"{analysis.reason}), но граница определена неуверенно - "
            "требуется ручное подтверждение"
        )
        return candidate, analysis, warnings

    cut, removed = apply_cut(
        candidate, image, analysis.direction, analysis.cut_position_mm
    )
    analysis.removed_mm3 = removed
    where = "ниже" if analysis.cut_position_mm is not None else ""
    warnings.append(
        "В маску головного мозга попал шейный отдел - часть объёмом "
        f"{removed / 1000:.0f} см³ удалена срезом на "
        f"{analysis.cut_position_mm:.0f} мм {where} широкого сечения"
        if analysis.cut_position_mm is not None
        else "Из маски головного мозга удалён шейный отдел"
    )
    return cut, analysis, warnings


# ---------------------------------------------------------------------------
# The legacy algorithm
# ---------------------------------------------------------------------------
def _legacy_candidate(
    image: sitk.Image,
    head_mask: sitk.Image,
    erode_radius_mm: float,
    close_radius_mm: float,
) -> tuple[sitk.Image, float, list[str]]:
    """The classical candidate mask of the brain (before the neck is cut)."""
    warnings: list[str] = []
    interior = _erode_mm(head_mask, erode_radius_mm)

    if int(sitk.GetArrayViewFromImage(interior).sum()) < 1000:
        warnings.append(
            "После эрозии не осталось достаточного объёма - головной мозг не выделен"
        )
        empty = sitk.GetImageFromArray(
            np.zeros(sitk.GetArrayViewFromImage(image).shape, dtype=np.uint8)
        )
        empty.CopyInformation(image)
        return empty, 0.0, warnings

    # The threshold is computed inside the eroded interior only: the
    # background of the image would otherwise shift the threshold towards
    # the brain tissue and the dark skull would be classified as brain.
    interior_array = sitk.GetArrayViewFromImage(interior).astype(bool)
    threshold = _otsu(image, mask=interior_array)
    candidate = minimum_intensity_mask(image, threshold)
    candidate = sitk.And(candidate, interior)
    candidate = _close_mm(candidate, close_radius_mm)

    fill = sitk.BinaryFillholeImageFilter()
    fill.SetForegroundValue(1)
    candidate = fill.Execute(candidate)
    return candidate, threshold, warnings


def segment_brain_legacy(
    image: sitk.Image,
    head_mask: sitk.Image | None = None,
    erode_radius_mm: float = 9.0,
    close_radius_mm: float = 4.0,
    method: str = "morphological",
    *,
    neck_confidence_threshold: float = 0.70,
) -> BrainResult:
    """Extract the brain with the classical morphological algorithm."""
    warnings: list[str] = []
    if head_mask is None:
        from ..mri.preprocessing import compute_head_mask

        head_mask = compute_head_mask(image)

    candidate, threshold, candidate_warnings = _legacy_candidate(
        image, head_mask, erode_radius_mm, close_radius_mm
    )
    warnings.extend(candidate_warnings)

    if not sitk.GetArrayViewFromImage(candidate).any():
        warnings.append("Не удалось выделить головной мозг - проверьте качество исходных данных")
        empty = sitk.GetImageFromArray(
            np.zeros(sitk.GetArrayViewFromImage(image).shape, dtype=np.uint8)
        )
        empty.CopyInformation(image)
        return BrainResult(brain_mask=empty, confidence=0.0, method=method, warnings=warnings)

    # A study that covers the neck would otherwise turn the brain surface into
    # a long column: the neck is connected with the brain through the bright
    # epidural fat of the spinal canal.
    candidate, neck_analysis, neck_warnings = _remove_neck(
        candidate, image, confidence_threshold=neck_confidence_threshold
    )
    warnings.extend(neck_warnings)

    brain = _largest_component(candidate, minimum_size=2000)
    voxels = int(sitk.GetArrayViewFromImage(brain).sum())
    if voxels < 2000:
        warnings.append("Не удалось выделить головной мозг - проверьте качество исходных данных")

    # Confidence: a plausible brain volume is 8-25 % of the head volume.
    head_voxels = float(sitk.GetArrayViewFromImage(head_mask).sum()) or 1.0
    ratio = voxels / head_voxels
    if 0.08 <= ratio <= 0.35:
        confidence = 0.8
    elif 0.03 <= ratio <= 0.5:
        confidence = 0.55
        warnings.append(f"Отношение объёма мозга к голове необычно: {ratio * 100:.1f} %")
    else:
        confidence = 0.25
        warnings.append(f"Сомнительное отношение объёма мозга к голове: {ratio * 100:.1f} %")

    structures = segment_anatomical_structures(image, brain, head_mask)
    warnings.extend(_structure_warnings(structures))

    left, right = split_hemispheres(brain)

    return BrainResult(
        brain_mask=brain,
        left_mask=left,
        right_mask=right,
        gray_matter=structures["gray_matter"].mask,
        white_matter=structures["white_matter"].mask,
        cerebellum=structures["cerebellum"].mask,
        brainstem=structures["brainstem"].mask,
        spinal_cord=structures["spinal_cord"].mask,
        cerebrum=structures["cerebrum"].mask,
        confidence=confidence,
        method=method,
        warnings=warnings,
        neck_analysis=neck_analysis,
        transition=analyze_brainstem_cord_transition(
            structures["brainstem"].mask or brain,
            structures["spinal_cord"].mask or _empty_like(brain),
            image,
        ),
        structure_status={key: value.status.value for key, value in structures.items()},
        parameters={
            "erode_radius_mm": erode_radius_mm,
            "close_radius_mm": close_radius_mm,
            "threshold": float(threshold),
        },
    )


def _empty_like(mask: sitk.Image) -> sitk.Image:
    empty = sitk.GetImageFromArray(
        np.zeros(sitk.GetArrayViewFromImage(mask).shape, dtype=np.uint8)
    )
    empty.CopyInformation(mask)
    return empty


def _structure_warnings(structures: dict[str, AnatomicalStructure]) -> list[str]:
    """Collect the warnings of the anatomical structures."""
    messages: list[str] = []
    for structure in structures.values():
        for warning in structure.warnings:
            messages.append(f"{structure.label}: {warning}")
    return messages


# ---------------------------------------------------------------------------
# The automatic mode (SynthStrip)
# ---------------------------------------------------------------------------
def segment_brain_automatic(
    image: sitk.Image,
    output_path=None,
    *,
    head_mask: sitk.Image | None = None,
    neck_confidence_threshold: float = 0.70,
    timeout_s: float = 3600.0,
    threads: int = 0,
    memory_budget_bytes: int | None = None,
    conform_voxsize_mm: float = 0.0,
    regions_backend: str = "geometric",
) -> BrainResult:
    """Extract the brain with the SynthStrip backend.

    Parameters
    ----------
    image:
        The preprocessed volume.
    output_path:
        Where the mask of the backend is written.
    head_mask:
        The mask of the head.  It is needed to find the spinal cord; the
        structures are located inside the head.
    memory_budget_bytes:
        The memory the inference of the backend may use.  When the tensor of
        the native resolution does not fit, a coarser conform is used.
    conform_voxsize_mm:
        A resolution above zero forces the conform of the backend to that
        value.
    regions_backend:
        ``"geometric"`` derives the brain regions from the intensity and the
        geometry; ``"synthseg"`` uses the SynthSeg atlas-based backend instead.

    Raises
    ------
    SynthStripUnavailableError
        When the backend is not installed.  The error is not caught here on
        purpose: the application has to report it and offer the legacy mode.
    SynthSegUnavailableError
        When ``regions_backend`` is ``"synthseg"`` but SynthSeg is not
        installed.  The error is not caught here either.
    """
    from pathlib import Path

    if output_path is None:
        import tempfile

        output_path = Path(tempfile.mkdtemp(prefix="neuromap3d-")) / "synthstrip.nii.gz"

    info = detect_synthstrip()
    if not info.available:
        raise SynthStripUnavailableError("SynthStrip недоступен: " + info.message)

    use_synthseg = regions_backend == "synthseg"
    if use_synthseg:
        from . import synthseg as synthseg_module

        seg_info = synthseg_module.detect_synthseg()
        if not seg_info.available:
            raise synthseg_module.SynthSegUnavailableError(
                "SynthSeg недоступен: " + seg_info.message
            )

    run = run_synthstrip_ex(
        image,
        output_path,
        timeout_s=timeout_s,
        model_path=find_model_weights(),
        threads=threads if threads and threads > 0 else None,
        memory_budget_bytes=memory_budget_bytes,
        conform_voxsize_mm=conform_voxsize_mm,
    )
    mask_path = run.mask_path

    warnings: list[str] = []
    if run.reduced_resolution:
        warnings.append(
            "Выделение мозга выполнено на объёме с разрешением "
            f"{run.conform_voxsize_mm:g} мм вместо {BACKEND_VOXSIZE_MM:g} мм: "
            "это снижает точность границы, но укладывается в память машины"
        )

    stripped = sitk.ReadImage(str(mask_path))

    # The mask has to live on the grid of the input volume.
    if stripped.GetSize() != image.GetSize():
        resampler = sitk.ResampleImageFilter()
        resampler.SetReferenceImage(image)
        resampler.SetInterpolator(sitk.sitkNearestNeighbor)
        resampler.SetDefaultPixelValue(0)
        stripped = resampler.Execute(stripped)

    array = (sitk.GetArrayFromImage(stripped) > 0).astype(np.uint8)
    brain = sitk.GetImageFromArray(array)
    brain.CopyInformation(image)

    # The output of SynthStrip is a single connected surface, but a small
    # island may survive; only the islands that are too small to be a part of
    # the brain are removed.
    brain = _remove_small_islands(brain, minimum_size=200)

    brain, neck_analysis, neck_warnings = _remove_neck(
        brain, image, confidence_threshold=neck_confidence_threshold
    )
    warnings.extend(neck_warnings)

    voxels = int(sitk.GetArrayViewFromImage(brain).sum())
    if voxels < 2000:
        warnings.append(
            "SynthStrip вернул слишком малую маску - проверьте качество исходных данных"
        )

    if use_synthseg:
        seg_output = Path(output_path).parent / "synthseg.nii.gz"
        synthseg_module.run_synthseg(
            image,
            seg_output,
            threads=threads if threads and threads > 0 else None,
        )
        seg = sitk.ReadImage(str(seg_output))
        seg = sitk.Resample(seg, image, sitk.Transform(), sitk.sitkNearestNeighbor)

        regions = synthseg_module.segment_regions(seg)
        structures = dict(regions)
        structures["spinal_cord"] = _spinal_cord_from_synthseg(
            image, head_mask, regions["brainstem"].mask, brain
        )
        left = regions["cerebral_left"].mask
        right = regions["cerebral_right"].mask
        extra_structures = {
            key: structures[key]
            for key in (
                "ventricles",
                "csf",
                "thalamus",
                "caudate",
                "putamen",
                "pallidum",
                "hippocampus",
                "amygdala",
                "accumbens",
                "ventral_dc",
            )
        }
        method = "synthstrip+synthseg"
    else:
        structures = segment_anatomical_structures(image, brain, head_mask)
        left, right = split_hemispheres(brain)
        extra_structures = {}
        method = "synthstrip"

    warnings.extend(_structure_warnings(structures))

    return BrainResult(
        brain_mask=brain,
        left_mask=left,
        right_mask=right,
        gray_matter=structures["gray_matter"].mask,
        white_matter=structures["white_matter"].mask,
        cerebellum=structures["cerebellum"].mask,
        brainstem=structures["brainstem"].mask,
        spinal_cord=structures["spinal_cord"].mask,
        cerebrum=structures["cerebrum"].mask,
        confidence=0.9 if voxels >= 2000 else 0.3,
        method=method,
        warnings=warnings,
        neck_analysis=neck_analysis,
        transition=analyze_brainstem_cord_transition(
            structures["brainstem"].mask or brain,
            structures["spinal_cord"].mask or _empty_like(brain),
            image,
        ),
        structure_status={key: value.status.value for key, value in structures.items()},
        structures=extra_structures,
        backend_version=info.version,
        parameters={
            "backend": "SynthStrip",
            "version": info.version,
            **run.to_dict(),
        },
    )


def _spinal_cord_from_synthseg(
    image: sitk.Image,
    head_mask: sitk.Image | None,
    brainstem_mask: sitk.Image | None,
    brain_mask: sitk.Image,
) -> AnatomicalStructure:
    """Locate the spinal cord with the geometric detector.

    SynthSeg does not segment the spinal cord, so the cord is found with the
    same geometric detector that the classic pipeline uses: it continues the
    axis of the brain stem downwards through the spinal canal.
    """
    from .anatomy import _detect_spinal_cord, StructureStatus

    unavailable = AnatomicalStructure(
        key="spinal_cord",
        label="Спинной мозг",
        mask=None,
        status=StructureStatus.UNAVAILABLE,
        confidence=0.0,
        notes="Спинной мозг не выделяется SynthSeg и не виден в данных",
    )
    if brainstem_mask is None or not sitk.GetArrayViewFromImage(brainstem_mask).any():
        return unavailable

    brain_array = sitk.GetArrayViewFromImage(brain_mask).astype(bool)
    if not brain_array.any():
        return unavailable
    intensity = sitk.GetArrayViewFromImage(image)
    csf_cut = float(np.percentile(intensity[brain_array], 5))

    cord = _detect_spinal_cord(
        image, head_mask, brainstem_mask, brain_mask, csf_cut
    )
    if not cord.found:
        return unavailable
    return AnatomicalStructure(
        key="spinal_cord",
        label="Спинной мозг",
        mask=cord.mask,
        status=StructureStatus.ESTIMATED,
        confidence=0.45,
        notes="Продолжение ствола мозга в спинномозговом канале",
    )


def _remove_small_islands(mask: sitk.Image, minimum_size: int = 200) -> sitk.Image:
    """Remove the connected components that are too small to be anatomy.

    In contrast to the "largest component" filter, this keeps every
    component that could be a real structure and removes only the noise.
    """
    from ..mri.morphology import label_components

    labels, count = label_components(mask)
    if count <= 1:
        return mask
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    keep = np.isin(labels, np.nonzero(sizes >= minimum_size)[0])
    result = sitk.GetImageFromArray(keep.astype(np.uint8))
    result.CopyInformation(mask)
    return result


# ---------------------------------------------------------------------------
# The public entry point
# ---------------------------------------------------------------------------
def segment_brain(
    image: sitk.Image,
    head_mask: sitk.Image | None = None,
    erode_radius_mm: float = 9.0,
    close_radius_mm: float = 4.0,
    method: str = "morphological",
    *,
    mode: str = MODE_LEGACY,
    output_path=None,
    neck_confidence_threshold: float = 0.70,
    threads: int = 0,
    memory_budget_bytes: int | None = None,
    conform_voxsize_mm: float = 0.0,
    regions_backend: str = "geometric",
) -> BrainResult:
    """Extract the brain from a preprocessed head volume.

    Parameters
    ----------
    image:
        The preprocessed volume.
    head_mask:
        The mask of the head; computed on the fly when omitted.
    mode:
        ``"legacy"`` for the classical morphological algorithm (the default
        keeps the behaviour of the previous versions) or ``"automatic"`` for
        the SynthStrip backend.
    memory_budget_bytes:
        The memory the inference of the backend may use.
    conform_voxsize_mm:
        A resolution above zero forces the conform of the backend to that
        value; 0 lets the backend choose.
    regions_backend:
        ``"geometric"`` for the intensity/geometry heuristics or ``"synthseg"``
        for the SynthSeg atlas-based backend (only used by the automatic mode).
    """
    if mode == MODE_AUTOMATIC:
        return segment_brain_automatic(
            image,
            output_path=output_path,
            head_mask=head_mask,
            neck_confidence_threshold=neck_confidence_threshold,
            threads=threads,
            memory_budget_bytes=memory_budget_bytes,
            conform_voxsize_mm=conform_voxsize_mm,
            regions_backend=regions_backend,
        )
    if mode != MODE_LEGACY:
        raise ValueError(f"unknown brain extraction mode: {mode}")
    return segment_brain_legacy(
        image,
        head_mask=head_mask,
        erode_radius_mm=erode_radius_mm,
        close_radius_mm=close_radius_mm,
        method=method,
        neck_confidence_threshold=neck_confidence_threshold,
    )


# ---------------------------------------------------------------------------
# Hemispheres and tissue
# ---------------------------------------------------------------------------
def ras_voxel_coordinates(image: sitk.Image) -> np.ndarray:
    """Physical RAS coordinates (mm) of every voxel centre.

    Returns an array of shape ``(3,) + array_shape`` where the leading axis
    holds the RAS coordinates (``+x`` to the patient's right, ``+y`` anterior,
    ``+z`` superior).  The result is independent of the order in which the
    slices were acquired: a sagittal volume and an axial volume of the same
    patient produce the same physical positions.
    """
    array_shape = sitk.GetArrayViewFromImage(image).shape  # [z, y, x]
    spacing = image.GetSpacing()  # (x, y, z)
    direction = np.asarray(image.GetDirection(), dtype=float).reshape(3, 3)
    origin = np.asarray(image.GetOrigin(), dtype=float)

    grid = np.ogrid[tuple(slice(0, s) for s in array_shape)]
    index = np.zeros((3,) + array_shape, dtype=float)
    # SimpleITK stores the array as [z, y, x]; the grid axes are reversed.
    index[0] = grid[2] * spacing[0]  # x
    index[1] = grid[1] * spacing[1]  # y
    index[2] = grid[0] * spacing[2]  # z

    # direction[:, j] is the RAS direction of the grid axis j (x=0, y=1, z=2).
    return origin.reshape(3, 1, 1, 1) + np.tensordot(direction, index, axes=(1, 0))


def split_hemispheres(
    brain: sitk.Image, midline_gap_mm: float = 4.0
) -> tuple[sitk.Image, sitk.Image]:
    """Separate the two cerebral hemispheres at the mid-sagittal plane.

    The plane is derived from the physical RAS coordinates of the volume, so
    the split is correct for axial, sagittal and coronal acquisitions alike.
    In RAS, ``+x`` points to the patient's right, therefore the voxels with
    ``x < midline`` belong to the left hemisphere.
    """
    array = sitk.GetArrayViewFromImage(brain).astype(np.uint8)
    inside = array > 0

    empty = sitk.GetImageFromArray(np.zeros(array.shape, dtype=np.uint8))
    empty.CopyInformation(brain)
    if not inside.any():
        return empty, empty

    ras = ras_voxel_coordinates(brain)
    ras_x = ras[0]

    extent = ras_x[inside]
    midline = 0.5 * (float(extent.min()) + float(extent.max()))
    half_gap = 0.5 * float(midline_gap_mm)

    # Patient left is at smaller RAS x than the midline.
    left_array = (inside & (ras_x < midline - half_gap)).astype(np.uint8)
    right_array = (inside & (ras_x > midline + half_gap)).astype(np.uint8)

    left = sitk.GetImageFromArray(left_array)
    left.CopyInformation(brain)
    right = sitk.GetImageFromArray(right_array)
    right.CopyInformation(brain)

    left = _keep_largest_or_all(left, int(left_array.sum()))
    right = _keep_largest_or_all(right, int(right_array.sum()))
    return left, right


def _keep_largest_or_all(mask: sitk.Image, expected_voxels: int) -> sitk.Image:
    """Keep the largest connected component, unless that would drop the mask.

    A hemisphere that is split into several pieces (for example by a lesion or
    by noise) must not silently lose most of its volume, so the unfiltered
    mask is kept when the connectivity filter would discard more than half of
    it.
    """
    if expected_voxels <= 0:
        return mask
    largest = _largest_component(mask, 500)
    kept = int(sitk.GetArrayViewFromImage(largest).sum())
    if kept < 0.5 * expected_voxels:
        return mask
    return largest


def split_gray_white(
    image: sitk.Image, brain: sitk.Image, threshold: float | None = None
) -> tuple[sitk.Image, sitk.Image]:
    """Split the brain mask into grey and white matter by intensity.

    Kept for backward compatibility; the implementation now uses the multi
    class Otsu threshold of :func:`neuromap3d.segmentation.anatomy.split_gray_white`.
    """
    from .anatomy import split_gray_white as _split

    gray, white, _confidence = _split(image, brain, threshold)
    return gray, white


def segment_cerebellum_brainstem(
    brain: sitk.Image, image: sitk.Image
) -> tuple[sitk.Image, sitk.Image]:
    """Locate the cerebellum and the brain stem inside a brain mask.

    The localisation is performed in the scanner RAS frame, therefore it is
    correct for axial, sagittal and coronal acquisitions alike.
    """
    from .anatomy import segment_anatomical_structures

    structures = segment_anatomical_structures(image, brain)
    cerebellum = structures["cerebellum"].mask or _empty_like(brain)
    brainstem = structures["brainstem"].mask or _empty_like(brain)
    return cerebellum, brainstem


# ---------------------------------------------------------------------------
# FreeSurfer integration (optional)
# ---------------------------------------------------------------------------
def freesurfer_available() -> bool:
    """True when a FreeSurfer tool for skull stripping is installed."""
    return detect_synthstrip().available
