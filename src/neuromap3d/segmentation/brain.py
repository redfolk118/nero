"""Brain segmentation: tissue, hemispheres, cerebellum, brain stem.

A classical, fully local pipeline is implemented so that NeuroMap 3D works
out of the box.  When FreeSurfer is available (``mri_synthstrip`` or a
``recon-all`` subject directory) the manager can delegate the skull
stripping to it, which improves the quality of the brain surface
considerably.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import SimpleITK as sitk

__all__ = [
    "BrainResult",
    "segment_brain",
    "split_hemispheres",
    "segment_cerebellum_brainstem",
    "split_gray_white",
    "freesurfer_available",
    "run_synthstrip",
]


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
    confidence: float = 0.0
    method: str = "morphological"
    warnings: list[str] = field(default_factory=list)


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


def segment_brain(
    image: sitk.Image,
    head_mask: sitk.Image | None = None,
    erode_radius_mm: float = 9.0,
    close_radius_mm: float = 4.0,
    method: str = "morphological",
) -> BrainResult:
    """Extract the brain from a preprocessed head volume.

    The classical approach erodes the head mask (which removes scalp and
    skull), thresholds the remaining tissue and keeps the largest connected
    component.
    """
    warnings: list[str] = []
    if head_mask is None:
        from ..mri.preprocessing import compute_head_mask

        head_mask = compute_head_mask(image)

    spacing = image.GetSpacing()
    radius = max(1, int(round(erode_radius_mm / float(np.mean(spacing)))))

    erode = sitk.BinaryErodeImageFilter()
    erode.SetKernelType(sitk.sitkBall)
    erode.SetKernelRadius(radius)
    erode.SetBackgroundValue(0)
    interior = erode.Execute(head_mask)

    if int(sitk.GetArrayViewFromImage(interior).sum()) < 1000:
        warnings.append(
            "После эрозии не осталось достаточного объёма - головной мозг не выделен"
        )
        empty = sitk.GetImageFromArray(
            np.zeros(sitk.GetArrayViewFromImage(image).shape, dtype=np.uint8)
        )
        empty.CopyInformation(image)
        return BrainResult(brain_mask=empty, confidence=0.0, warnings=warnings)

    # The threshold is computed inside the eroded interior only: the
    # background of the image would otherwise shift the threshold towards
    # the brain tissue and the dark skull would be classified as brain.
    interior_array = sitk.GetArrayViewFromImage(interior).astype(bool)
    threshold = _otsu(image, mask=interior_array)
    candidate = sitk.BinaryThreshold(
        image,
        lowerThreshold=threshold,
        upperThreshold=float("inf"),
        insideValue=1,
        outsideValue=0,
    )
    candidate = sitk.And(candidate, interior)

    close = sitk.BinaryMorphologicalClosingImageFilter()
    close.SetKernelType(sitk.sitkBall)
    close.SetKernelRadius(max(1, int(round(close_radius_mm))))
    candidate = close.Execute(candidate)

    fill = sitk.BinaryFillholeImageFilter()
    fill.SetForegroundValue(1)
    candidate = fill.Execute(candidate)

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

    left, right = split_hemispheres(brain)
    gray, white = split_gray_white(image, brain, threshold)
    cerebellum, brainstem = segment_cerebellum_brainstem(brain, image)

    return BrainResult(
        brain_mask=brain,
        left_mask=left,
        right_mask=right,
        gray_matter=gray,
        white_matter=white,
        cerebellum=cerebellum,
        brainstem=brainstem,
        confidence=confidence,
        method=method,
        warnings=warnings,
    )


def split_hemispheres(brain: sitk.Image) -> tuple[sitk.Image, sitk.Image]:
    """Separate the two cerebral hemispheres at the mid-sagittal plane.

    The mid-sagittal plane is derived from the direction matrix of the image
    (the third column is the through-plane axis, the first column is the
    left-right axis of the acquisition).
    """
    array = sitk.GetArrayViewFromImage(brain).astype(np.uint8)
    direction = np.asarray(brain.GetDirection(), dtype=float).reshape(3, 3)
    spacing = brain.GetSpacing()

    # Axis in the voxel grid that corresponds to the left-right direction.
    left_right = direction[:, 0]
    grid = np.ogrid[tuple(slice(0, s) for s in array.shape)]
    coordinates = [np.asarray(g) * sp for g, sp in zip(grid, spacing)]
    projection = sum(coord * comp for coord, comp in zip(coordinates, left_right))
    center = 0.5 * (projection.min() + projection.max())

    slab = 2.0  # mm
    cut = np.abs(projection - center) < slab

    left_array = array.copy()
    right_array = array.copy()
    left_array[cut] = 0
    right_array[cut] = 0

    left = sitk.GetImageFromArray(left_array)
    left.CopyInformation(brain)
    right = sitk.GetImageFromArray(right_array)
    right.CopyInformation(brain)
    return _largest_component(left, 500), _largest_component(right, 500)


def split_gray_white(
    image: sitk.Image, brain: sitk.Image, threshold: float | None = None
) -> tuple[sitk.Image, sitk.Image]:
    """Split the brain mask into grey and white matter by intensity."""
    array = sitk.GetArrayViewFromImage(image)
    brain_array = sitk.GetArrayViewFromImage(brain).astype(bool)
    if threshold is None:
        masked = sitk.Cast(image, sitk.sitkFloat32)
        threshold = _otsu(masked)
    tissue = array[brain_array]
    if tissue.size < 100:
        empty = sitk.GetImageFromArray(
            np.zeros(sitk.GetArrayViewFromImage(brain).shape, dtype=np.uint8)
        )
        empty.CopyInformation(brain)
        return empty, empty

    # In T1 the white matter is brighter; the split point is placed at the
    # intensity that best separates the two populations of the brain mask.
    values = np.sort(tissue)
    lower = values[int(0.10 * values.size)]
    upper = values[int(0.90 * values.size)]
    split = lower + 0.62 * (upper - lower)

    white_array = brain_array & (array >= split)
    gray_array = brain_array & (array < split)

    white = sitk.GetImageFromArray(white_array.astype(np.uint8))
    white.CopyInformation(brain)
    gray = sitk.GetImageFromArray(gray_array.astype(np.uint8))
    gray.CopyInformation(brain)
    return gray, white


def segment_cerebellum_brainstem(
    brain: sitk.Image, image: sitk.Image
) -> tuple[sitk.Image, sitk.Image]:
    """Approximate the cerebellum and the brain stem.

    Both structures are located by their position inside the brain mask
    (posterior-inferior and central-inferior) and by their intensity, which
    separates them from the surrounding cerebrospinal fluid.
    """
    brain_array = sitk.GetArrayViewFromImage(brain).astype(bool)
    if not brain_array.any():
        empty = sitk.GetImageFromArray(
            np.zeros(sitk.GetArrayViewFromImage(brain).shape, dtype=np.uint8)
        )
        empty.CopyInformation(brain)
        return empty, empty

    direction = np.asarray(brain.GetDirection(), dtype=float).reshape(3, 3)
    spacing = brain.GetSpacing()
    shape = brain_array.shape
    grid = np.ogrid[tuple(slice(0, s) for s in shape)]
    coords = [np.asarray(g) * sp for g, sp in zip(grid, spacing)]

    anterior = direction[:, 1]
    superior = direction[:, 2]
    proj_ant = sum(c * a for c, a in zip(coords, anterior))
    proj_sup = sum(c * a for c, a in zip(coords, superior))

    ant_center = 0.5 * (proj_ant.min() + proj_ant.max())
    sup_center = 0.5 * (proj_sup.min() + proj_sup.max())
    ant_range = 0.5 * (proj_ant.max() - proj_ant.min())
    sup_range = 0.5 * (proj_sup.max() - proj_sup.min())

    posterior_low = (proj_ant < ant_center - 0.25 * ant_range) & (
        proj_sup < sup_center - 0.35 * sup_range
    )
    central_low = (
        np.abs(proj_ant - ant_center) < 0.30 * ant_range
    ) & (proj_sup < sup_center - 0.35 * sup_range)

    intensity = sitk.GetArrayViewFromImage(image)
    tissue = intensity[brain_array]
    if tissue.size:
        csr_cut = float(np.percentile(tissue, 25))
    else:
        csr_cut = 0.0

    cerebellum_array = brain_array & posterior_low & (intensity > csr_cut)
    brainstem_array = brain_array & central_low & (intensity > csr_cut)

    cerebellum = sitk.GetImageFromArray(cerebellum_array.astype(np.uint8))
    cerebellum.CopyInformation(brain)
    brainstem = sitk.GetImageFromArray(brainstem_array.astype(np.uint8))
    brainstem.CopyInformation(brain)
    return _largest_component(cerebellum, 200), _largest_component(brainstem, 200)


# ---------------------------------------------------------------------------
# FreeSurfer integration (optional)
# ---------------------------------------------------------------------------
def freesurfer_available() -> bool:
    """True when a FreeSurfer tool for skull stripping is installed."""
    return shutil.which("mri_synthstrip") is not None


def run_synthstrip(image: sitk.Image, output_path: str | Path) -> Path:
    """Run FreeSurfer ``mri_synthstrip`` on a volume.

    Raises
    ------
    FileNotFoundError
        When FreeSurfer is not installed.
    """
    if not freesurfer_available():
        raise FileNotFoundError(
            "FreeSurfer не найден. Установите FreeSurfer и убедитесь, что mri_synthstrip "
            "доступен в PATH, либо используйте классический морфологический метод."
        )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "input.nii.gz"
        sitk.WriteImage(image, str(source))
        subprocess.run(
            [
                "mri_synthstrip",
                "-i",
                str(source),
                "-o",
                str(output_path),
                "--no-csf",
            ],
            check=True,
            capture_output=True,
        )
    return output_path
