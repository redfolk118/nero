"""Validation of the placed EEG electrodes.

The checks follow the requirements of the specification: every electrode has
to lie on the scalp surface, to have correct coordinates, a unique name, to
belong to the selected system and to carry information about the origin of
its coordinates.  Deviations from the expected geometry are reported as
warnings - the program never silently "corrects" a position.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..core.coordinate_system import HeadCoordinateSystem
from ..core.project import Electrode
from ..reconstruction.surface_processing import Surface

__all__ = ["ElectrodeIssue", "ValidationReport", "validate_electrodes"]


@dataclass
class ElectrodeIssue:
    """A single validation finding."""

    electrode: str
    severity: str  # warning | error
    message: str
    value: float | None = None

    def to_dict(self) -> dict:
        return {
            "electrode": self.electrode,
            "severity": self.severity,
            "message": self.message,
            "value": self.value,
        }


@dataclass
class ValidationReport:
    """Aggregated validation result."""

    issues: list[ElectrodeIssue] = field(default_factory=list)

    def add(self, electrode: str, severity: str, message: str, value: float | None = None) -> None:
        self.issues.append(ElectrodeIssue(electrode, severity, message, value))

    @property
    def errors(self) -> list[ElectrodeIssue]:
        return [i for i in self.issues if i.severity == "error"]

    @property
    def warnings(self) -> list[ElectrodeIssue]:
        return [i for i in self.issues if i.severity == "warning"]

    @property
    def ok(self) -> bool:
        return not self.errors

    def summary(self) -> str:
        if not self.issues:
            return "Все электроды прошли проверку"
        lines = [f"• {i.electrode}: {i.message}" for i in self.issues]
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {"issues": [i.to_dict() for i in self.issues]}


def validate_electrodes(
    electrodes: list[Electrode],
    surface: Surface | None = None,
    coordinate_system: HeadCoordinateSystem | None = None,
    system_names: list[str] | None = None,
    tolerance_mm: float = 3.0,
    min_spacing_mm: float = 15.0,
    reference_deviations: dict[str, float] | None = None,
    deviation_limit_mm: float = 25.0,
) -> ValidationReport:
    """Validate a set of electrodes.

    Parameters
    ----------
    electrodes:
        The electrodes to check.
    surface:
        The scalp surface used to verify that the electrodes lie on it.
    coordinate_system:
        The head frame, used for the hemisphere and the bounds check.
    system_names:
        Names of the electrodes belonging to the selected system.
    tolerance_mm:
        Maximum accepted distance between the electrode and the surface.
    min_spacing_mm:
        Minimum accepted distance between two electrodes.
    reference_deviations:
        Deviations from the proportional method (mm) used as a cross check.
    """
    report = ValidationReport()

    if not electrodes:
        report.add("-", "error", "Список электродов пуст")
        return report

    # -- unique names ----------------------------------------------------
    seen: dict[str, int] = {}
    for electrode in electrodes:
        seen[electrode.name] = seen.get(electrode.name, 0) + 1
    for name, count in seen.items():
        if count > 1:
            report.add(name, "error", f"Обозначение используется {count} раза - требуется уникальное имя")

    # -- system membership ------------------------------------------------
    if system_names is not None:
        allowed = set(system_names)
        for electrode in electrodes:
            if electrode.name not in allowed:
                report.add(
                    electrode.name,
                    "warning",
                    "Электрод не входит в выбранную систему электродов",
                )

    # -- surface distance -------------------------------------------------
    if surface is not None and surface.n_vertices:
        from ..reconstruction.surface_processing import project_points_to_surface

        points = np.array([e.position for e in electrodes], dtype=float)
        _, _, distances = project_points_to_surface(points, surface)
        for electrode, distance in zip(electrodes, distances):
            electrode.distance_to_surface = float(distance)
            # The reference electrodes (earlobes, mastoids) and the ground
            # electrode are placed relative to the ears and the forehead, not
            # on the scalp, therefore they use a larger tolerance.
            limit = tolerance_mm if electrode.kind == "measurement" else 30.0
            if distance > limit:
                report.add(
                    electrode.name,
                    "warning",
                    f"Электрод удалён от поверхности на {distance:.1f} мм",
                    float(distance),
                )

    # -- hemisphere consistency -------------------------------------------
    if coordinate_system is not None:
        local = coordinate_system.to_head(np.array([e.position for e in electrodes], dtype=float))
        for electrode, point in zip(electrodes, local):
            expected = electrode.hemisphere
            if expected == "midline":
                if abs(point[0]) > 25.0:
                    report.add(
                        electrode.name,
                        "warning",
                        f"Срединный электрод смещён на {abs(point[0]):.1f} мм от срединной плоскости",
                    )
            else:
                sign = point[0]
                if sign > 15.0 and expected == "left":
                    report.add(electrode.name, "warning", "Электрод левого полушария расположен справа")
                if sign < -15.0 and expected == "right":
                    report.add(electrode.name, "warning", "Электрод правого полушария расположен слева")

        # -- bounds ------------------------------------------------------
        bounds = surface.bounds() if surface is not None else None
        if bounds is not None:
            lower, upper = bounds
            margin = 30.0
            for electrode in electrodes:
                if np.any(electrode.position < lower - margin) or np.any(
                    electrode.position > upper + margin
                ):
                    report.add(
                        electrode.name,
                        "warning",
                        "Электрод расположен за пределами модели головы",
                    )

    # -- spacing -----------------------------------------------------------
    if len(electrodes) > 1:
        points = np.array([e.position for e in electrodes], dtype=float)
        distances = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=-1)
        np.fill_diagonal(distances, np.inf)
        for index, electrode in enumerate(electrodes):
            nearest = float(np.min(distances[index]))
            if nearest < min_spacing_mm:
                other = electrodes[int(np.argmin(distances[index]))]
                # The ground electrode is deliberately placed close to Fpz and
                # is not a measurement channel: the spacing rule does not apply.
                if "ground" in (electrode.kind, other.kind):
                    continue
                report.add(
                    electrode.name,
                    "warning",
                    f"Расстояние до электрода {other.name} составляет {nearest:.1f} мм",
                    nearest,
                )

    # -- cross check with the proportional method --------------------------
    if reference_deviations:
        for name, deviation in reference_deviations.items():
            if deviation > deviation_limit_mm:
                report.add(
                    name,
                    "warning",
                    f"Отклонение от пропорционального расчёта {deviation:.1f} мм - "
                    "рекомендуется визуальная проверка",
                    float(deviation),
                )

    # -- provenance --------------------------------------------------------
    for electrode in electrodes:
        if electrode.source not in {"computed", "projected", "manual"}:
            report.add(electrode.name, "error", "Неизвестен источник координат электрода")

    return report
