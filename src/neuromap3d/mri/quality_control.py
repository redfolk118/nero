"""Quality control of an imported MRI study.

The checks are advisory: they do not block the pipeline but they warn the
user when the data is unlikely to give a reliable reconstruction (for
example a missing skull contrast in a standard T1 sequence).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
import SimpleITK as sitk

from ..core.project import SeriesInfo

__all__ = ["CheckResult", "QualityReport", "run_quality_checks"]


@dataclass
class CheckResult:
    """Outcome of a single quality check."""

    name: str
    status: str  # ok | warning | error
    message: str
    value: float | None = None

    @property
    def ok(self) -> bool:
        return self.status == "ok"


@dataclass
class QualityReport:
    """Aggregated result of all quality checks."""

    checks: list[CheckResult] = field(default_factory=list)

    def add(self, name: str, status: str, message: str, value: float | None = None) -> None:
        self.checks.append(CheckResult(name=name, status=status, message=message, value=value))

    @property
    def ok(self) -> bool:
        return all(check.ok for check in self.checks)

    @property
    def errors(self) -> list[CheckResult]:
        return [c for c in self.checks if c.status == "error"]

    @property
    def warnings(self) -> list[CheckResult]:
        return [c for c in self.checks if c.status == "warning"]

    def summary(self) -> str:
        if not self.checks:
            return "Проверка данных не выполнялась"
        lines = [f"• {c.name}: {c.message}" for c in self.checks]
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "checks": [
                {
                    "name": c.name,
                    "status": c.status,
                    "message": c.message,
                    "value": c.value,
                }
                for c in self.checks
            ]
        }


def _array(image: sitk.Image) -> np.ndarray:
    return sitk.GetArrayViewFromImage(image)


def run_quality_checks(
    image: sitk.Image,
    series: SeriesInfo | None = None,
    progress=None,
) -> QualityReport:
    """Run the standard data quality checks on a loaded volume."""
    report = QualityReport()

    size = image.GetSize()
    spacing = image.GetSpacing()
    array = _array(image)

    # -- geometry --------------------------------------------------------
    slices = int(size[2])
    if slices >= 40:
        report.add("Количество срезов", "ok", f"{slices} срезов - достаточное покрытие", slices)
    elif slices >= 16:
        report.add("Количество срезов", "warning", f"{slices} срезов - покрытие может быть неполным", slices)
    else:
        report.add("Количество срезов", "error", f"{slices} срезов - данных недостаточно для реконструкции", slices)

    anisotropy = max(spacing) / max(min(spacing), 1e-6)
    if anisotropy <= 1.5:
        report.add("Разрешение", "ok", f"Пространственное разрешение {spacing[0]:.2f}×{spacing[1]:.2f}×{spacing[2]:.2f} мм")
    elif anisotropy <= 2.5:
        report.add("Разрешение", "warning", f"Анизотропные срезы: {spacing[0]:.2f}×{spacing[1]:.2f}×{spacing[2]:.2f} мм")
    else:
        report.add("Разрешение", "warning", f"Сильно анизотропные срезы: {spacing[0]:.2f}×{spacing[1]:.2f}×{spacing[2]:.2f} мм - возможны ступеньки на поверхности")

    direction = np.asarray(image.GetDirection(), dtype=float).reshape(3, 3)
    if np.allclose(direction @ direction.T, np.eye(3), atol=1e-3):
        report.add("Геометрия", "ok", "Поворотные матрицы корректны")
    else:
        report.add("Геометрия", "error", "Некорректные поворотные матрицы объёма")

    if image.GetOrigin() is None or not np.all(np.isfinite(image.GetOrigin())):
        report.add("Система координат", "error", "Некорректное начало координат")

    # -- intensities -----------------------------------------------------
    finite = np.isfinite(array)
    if not finite.all():
        report.add("Значения", "warning", "Объём содержит нечисловые значения (NaN/Inf)")
        array = np.nan_to_num(array, nan=0.0, posinf=0.0, neginf=0.0)

    if array.size and float(np.std(array)) < 1e-6:
        report.add("Динамический диапазон", "error", "Изображение не содержит полезного сигнала")
    else:
        report.add("Динамический диапазон", "ok", f"Интенсивность {float(array.min()):.0f}…{float(array.max()):.0f}")

    # -- coverage of the field of view ----------------------------------
    threshold = _otsu_value(array)
    foreground = array > threshold
    coverage = float(foreground.mean())
    if coverage < 0.02:
        report.add("Покрытие поля", "error", "Голова занимает менее 2 % поля - проверьте правильность серии", coverage)
    elif coverage > 0.75:
        report.add("Покрытие поля", "warning", "Объект заполняет более 75 % поля - вероятно выбран неверный срез/серию", coverage)
    else:
        report.add("Покрытие поля", "ok", f"Объект занимает {coverage * 100:.1f} % поля", coverage)

    # -- noise estimate (background) ------------------------------------
    background = array[~foreground]
    if background.size > 100:
        noise = float(np.std(background))
        mean_bg = float(np.mean(background))
        if mean_bg > 1e-6:
            snr = float(np.mean(array[foreground])) / max(noise, 1e-6)
            if snr < 5:
                report.add("Отношение сигнал/шум", "warning", f"SNR ≈ {snr:.1f} - высокий уровень шума", snr)
            else:
                report.add("Отношение сигнал/шум", "ok", f"SNR ≈ {snr:.1f}", snr)
    else:
        report.add("Отношение сигнал/шум", "warning", "Не удалось оценить уровень шума")

    # -- uniformity (bias field estimate) -------------------------------
    if foreground.sum() > 1000:
        values = array[foreground]
        p5, p95 = np.percentile(values, [5, 95])
        if p95 > 0:
            uniformity = float((p95 - p5) / p95)
            if uniformity > 0.95:
                report.add("Однородность", "warning", "Выраженная неоднородность интенсивности - рекомендуется коррекция поля смещения", uniformity)
            else:
                report.add("Однородность", "ok", "Неоднородность интенсивности в норме", uniformity)

    # -- suitability of the sequence ------------------------------------
    contrast = _brain_skull_contrast(image, array)
    if contrast is None:
        report.add("Разделимость структур", "warning", "Не удалось оценить контраст мозга и черепа")
    elif contrast < 0.05:
        report.add(
            "Разделимость структур",
            "warning",
            "Слабый контраст между мозгом и костными структурами - реконструкция черепа будет неточной, "
            "рекомендуется дополнительная КТ",
            contrast,
        )
    else:
        report.add("Разделимость структур", "ok", f"Контраст мозг/череп достаточен ({contrast:.2f})", contrast)

    if series is not None and series.modality.upper() not in {"MR", "MRI"}:
        report.add("Модальность", "warning", f"Ожидалась МРТ, получено: {series.modality}")

    if progress is not None:
        progress(1.0, "Проверка данных завершена")
    return report


def _otsu_value(array: np.ndarray, bins: int = 256) -> float:
    """Otsu threshold of a numpy array."""
    from .thresholds import otsu_threshold_array

    return otsu_threshold_array(array, bins)


def _brain_skull_contrast(image: sitk.Image, array: np.ndarray) -> float | None:
    """Estimate the contrast between the brain interior and the skull region."""
    if array.ndim != 3:
        return None
    center = [int(s / 2) for s in array.shape]
    radius = [int(min(array.shape) * 0.28) for _ in range(3)]
    zz, yy, xx = np.ogrid[
        -radius[0] : radius[0] + 1,
        -radius[1] : radius[1] + 1,
        -radius[2] : radius[2] + 1,
    ]
    ellipsoid = (zz**2 / radius[0] ** 2) + (yy**2 / radius[1] ** 2) + (xx**2 / radius[2] ** 2) <= 1.0
    sl = tuple(slice(c - r, c + r + 1) for c, r in zip(center, radius))
    patch = array[sl]
    if patch.size < 100:
        return None
    core = patch[ellipsoid]
    if core.size < 50:
        return None
    brain_mean = float(np.mean(core))
    ring = patch[~ellipsoid]
    if ring.size < 50:
        return None
    tissue_mean = float(np.mean(ring))
    spread = float(np.std(patch)) or 1.0
    return abs(brain_mean - tissue_mean) / spread
