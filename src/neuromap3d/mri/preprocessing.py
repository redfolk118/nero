"""Preprocessing of MRI volumes.

The pipeline is deliberately conservative: it never silently changes the
acquisition resolution and every applied operation is written to the
project provenance log so that the result stays reproducible.

Steps
-----
1. correction of the intensity inhomogeneity (N4),
2. noise reduction,
3. intensity normalisation,
4. optional resampling (only when explicitly enabled),
5. computation of a foreground (head) mask used by the segmentation stage.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import SimpleITK as sitk

from ..core.configuration import ProcessingConfig
from ..core.project import ProcessingRecord
from .thresholds import minimum_intensity_mask

__all__ = ["PreprocessResult", "preprocess", "compute_head_mask"]

Progress = Callable[[float, str], None] | None


@dataclass
class PreprocessResult:
    """Result of the preprocessing pipeline."""

    image: sitk.Image
    head_mask: sitk.Image | None = None
    records: list[ProcessingRecord] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _threshold_otsu(image: sitk.Image) -> float:
    from .thresholds import otsu_threshold_image

    return otsu_threshold_image(image)


def compute_head_mask(
    image: sitk.Image,
    threshold: float | None = None,
    closing_radius_mm: float = 6.0,
    fill_holes: bool = True,
) -> sitk.Image:
    """Compute a binary mask of the whole head.

    The mask is built from an Otsu threshold, closed morphologically to join
    the scalp with the neck, and reduced to the largest connected component.
    """
    if threshold is None:
        threshold = _threshold_otsu(image)

    binary = minimum_intensity_mask(image, threshold)

    radius = max(1, int(round(closing_radius_mm)))
    closing = sitk.BinaryMorphologicalClosingImageFilter()
    closing.SetKernelType(sitk.sitkBall)
    closing.SetKernelRadius(radius)
    closed = closing.Execute(binary)

    if fill_holes:
        fill = sitk.BinaryFillholeImageFilter()
        fill.SetForegroundValue(1)
        closed = fill.Execute(closed)

    # Keep the largest connected component (the head).
    from .morphology import largest_component

    return largest_component(closed, minimum_size=1000)


def preprocess(
    image: sitk.Image,
    config: ProcessingConfig | None = None,
    progress: Progress = None,
) -> PreprocessResult:
    """Run the preprocessing pipeline.

    Parameters
    ----------
    image:
        Input volume in RAS convention.
    config:
        Processing parameters; the defaults are used when omitted.
    progress:
        Optional ``(fraction, message)`` callback.
    """
    config = config or ProcessingConfig()
    records: list[ProcessingRecord] = []
    warnings: list[str] = []
    result = image

    def _report(fraction: float, message: str) -> None:
        if progress is not None:
            progress(fraction, message)

    # -- 1. bias field correction ---------------------------------------
    if config.run_bias_correction:
        _report(0.05, "Коррекция неоднородности интенсивности (N4)…")
        try:
            corrector = sitk.N4BiasFieldCorrectionImageFilter()
            iterations = max(1, int(config.bias_field_iterations))
            try:
                # newer SimpleITK builds expect one value per level
                corrector.SetMaximumNumberOfIterations([iterations])
            except TypeError:  # pragma: no cover - depends on the build
                corrector.SetMaximumNumberOfIterations(iterations)
            if hasattr(corrector, "SetSmoothingSigma"):
                corrector.SetSmoothingSigma(float(config.bias_field_smoothing))
            if hasattr(corrector, "SetNumberOfShrinkFactorsPerLevel"):
                shrink = [int(v) for v in config.bias_field_shrink_factors] or [4, 2, 1]
                corrector.SetNumberOfShrinkFactorsPerLevel([[f] for f in shrink])
            n4_input = result
            if result.GetPixelID() not in (sitk.sitkFloat32, sitk.sitkFloat64):
                n4_input = sitk.Cast(result, sitk.sitkFloat32)
            corrected = corrector.Execute(n4_input)
            records.append(
                ProcessingRecord(
                    stage="preprocessing",
                    name="Коррекция неоднородности интенсивности (N4)",
                    parameters={
                        "iterations": config.bias_field_iterations,
                        "shrink_factors": list(config.bias_field_shrink_factors),
                        "smoothing_sigma": config.bias_field_smoothing,
                    },
                )
            )
            result = corrected
        except RuntimeError as exc:  # pragma: no cover - depends on the data
            warnings.append(f"Коррекция поля смещения не выполнена: {exc}")

    # -- 2. denoising ---------------------------------------------------
    if config.denoise and config.denoise_method != "none":
        _report(0.25, "Подавление шума…")
        if config.denoise_method == "median":
            radius = max(1, int(round(config.denoise_sigma_mm)))
            filt = sitk.MedianImageFilter()
            filt.SetRadius(radius)
            result = filt.Execute(result)
            name = "Медианный фильтр"
        else:
            sigma = float(config.denoise_sigma_mm)
            result = sitk.SmoothingRecursiveGaussianImageFilter().Execute(result, sigma)
            name = "Гауссово сглаживание"
        records.append(
            ProcessingRecord(
                stage="preprocessing",
                name=name,
                parameters={"sigma_mm": config.denoise_sigma_mm},
            )
        )

    # -- 3. intensity normalisation -------------------------------------
    if config.normalize and config.normalization_method != "none":
        _report(0.45, "Нормализация интенсивности…")
        array = sitk.GetArrayViewFromImage(result)
        if config.normalization_method == "zscore":
            finite = array[np.isfinite(array)]
            mean = float(finite.mean())
            std = float(finite.std()) or 1.0
            normalised = (array - mean) / std
            name = "Z-нормализация"
            parameters = {"mean": mean, "std": std}
        else:
            low, high = np.percentile(array[np.isfinite(array)], config.normalization_percentiles)
            span = float(high - low) or 1.0
            normalised = np.clip((array - low) / span, 0.0, 1.0)
            name = "Робастная нормализация по перцентилям"
            parameters = {
                "percentiles": list(config.normalization_percentiles),
                "lower": float(low),
                "upper": float(high),
            }
        new_image = sitk.GetImageFromArray(normalised.astype(np.float32))
        new_image.CopyInformation(result)
        result = new_image
        records.append(
            ProcessingRecord(
                stage="preprocessing", name=name, parameters=parameters
            )
        )

    # -- 4. optional resampling -----------------------------------------
    if config.resample:
        _report(0.6, "Изменение разрешения…")
        target = tuple(float(v) for v in config.target_spacing_mm)
        if not np.allclose(target, result.GetSpacing(), atol=1e-3):
            resampler = sitk.ResampleImageFilter()
            resampler.SetOutputDirection(result.GetDirection())
            resampler.SetOutputOrigin(result.GetOrigin())
            resampler.SetOutputSpacing(target)
            resampler.SetInterpolator(sitk.sitkLinear)
            resampler.SetDefaultPixelValue(0)
            resampler.SetSize(
                [
                    int(round(result.GetSize()[i] * result.GetSpacing()[i] / target[i]))
                    for i in range(3)
                ]
            )
            result = resampler.Execute(result)
            records.append(
                ProcessingRecord(
                    stage="preprocessing",
                    name="Изменение разрешения",
                    parameters={
                        "target_spacing_mm": list(target),
                        "previous_spacing_mm": [float(v) for v in image.GetSpacing()],
                    },
                )
            )
        else:
            records.append(
                ProcessingRecord(
                    stage="preprocessing",
                    name="Изменение разрешения",
                    parameters={"note": "запрошенное разрешение совпадает с исходным"},
                )
            )

    # -- 5. head mask ---------------------------------------------------
    _report(0.8, "Определение области головы…")
    head_mask = compute_head_mask(
        result,
        closing_radius_mm=config.close_radius_mm,
        fill_holes=config.fill_holes,
    )
    records.append(
        ProcessingRecord(
            stage="preprocessing",
            name="Маска головы (порог + морфология)",
            parameters={
                "closing_radius_mm": config.close_radius_mm,
                "fill_holes": config.fill_holes,
            },
        )
    )

    _report(1.0, "Предобработка завершена")
    return PreprocessResult(
        image=result, head_mask=head_mask, records=records, warnings=warnings
    )
