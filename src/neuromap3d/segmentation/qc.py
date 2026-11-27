"""The control report of a segmentation.

For every structure the report shows the volume, the number of components,
the surface area, the bounding box, the confidence and the anatomical
warnings, together with one of the three states:

``PASS``
    The structure passed all the mandatory checks.
``WARNING``
    Suspicious features were found; the structure has to be reviewed.
``FAIL``
    The structure did not pass a mandatory check.

The quality is never judged by the relation of the volumes alone: the
connectivity, the geometry, the bounds, the intersections with the other
structures and the lower boundary are checked as well.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .masks import MaskStatus, MaskValidation

__all__ = ["StructureQC", "SegmentationQCReport", "build_qc_report"]


@dataclass
class StructureQC:
    """The control result of one structure."""

    key: str
    label: str
    status: str = MaskStatus.PASS
    volume_cm3: float = 0.0
    n_components: int = 0
    surface_area_mm2: float = 0.0
    bounding_box: tuple[tuple[float, float, float], tuple[float, float, float]] = (
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0),
    )
    confidence: float = 0.0
    structure_status: str = "actual"
    warnings: list[str] = field(default_factory=list)
    issues: list[dict] = field(default_factory=list)

    @property
    def status_label(self) -> str:
        return MaskStatus(self.status).label

    def to_dict(self) -> dict:
        return {
            "key": self.key,
            "label": self.label,
            "status": self.status,
            "status_label": self.status_label,
            "volume_cm3": float(self.volume_cm3),
            "n_components": int(self.n_components),
            "surface_area_mm2": float(self.surface_area_mm2),
            "bounding_box": {
                "min": [float(v) for v in self.bounding_box[0]],
                "max": [float(v) for v in self.bounding_box[1]],
            },
            "confidence": float(self.confidence),
            "structure_status": self.structure_status,
            "warnings": list(self.warnings),
            "issues": list(self.issues),
        }

    def summary_row(self) -> str:
        """One line of the textual report."""
        box = self.bounding_box
        return (
            f"{self.status.upper():7s} {self.label:28s} "
            f"{self.volume_cm3:8.1f} см³  "
            f"компонент: {self.n_components:3d}  "
            f"площадь: {self.surface_area_mm2 / 100.0:8.1f} см²  "
            f"достоверность: {self.confidence * 100:3.0f} %  "
            f"габариты: [{box[0][0]:.0f}…{box[1][0]:.0f}] "
            f"[{box[0][1]:.0f}…{box[1][1]:.0f}] "
            f"[{box[0][2]:.0f}…{box[1][2]:.0f}] мм"
        )


@dataclass
class SegmentationQCReport:
    """The complete control report of a segmentation."""

    structures: list[StructureQC] = field(default_factory=list)
    #: Free text warnings of the whole segmentation.
    warnings: list[str] = field(default_factory=list)
    #: The algorithm that produced the segmentation.
    algorithm: str = ""
    #: The version of the backend that produced the segmentation.
    backend_version: str | None = None

    @property
    def passed(self) -> list[StructureQC]:
        return [s for s in self.structures if s.status == MaskStatus.PASS]

    @property
    def with_warnings(self) -> list[StructureQC]:
        return [s for s in self.structures if s.status == MaskStatus.WARNING]

    @property
    def failed(self) -> list[StructureQC]:
        return [s for s in self.structures if s.status == MaskStatus.FAIL]

    @property
    def overall_status(self) -> str:
        """The state of the whole segmentation."""
        if self.failed:
            return MaskStatus.FAIL
        if self.with_warnings:
            return MaskStatus.WARNING
        return MaskStatus.PASS

    def to_dict(self) -> dict:
        return {
            "algorithm": self.algorithm,
            "backend_version": self.backend_version,
            "overall_status": self.overall_status,
            "overall_status_label": MaskStatus(self.overall_status).label,
            "structures": [structure.to_dict() for structure in self.structures],
            "warnings": list(self.warnings),
        }

    def summary(self) -> str:
        """The textual report of the control."""
        lines = [
            "Отчёт контроля качества сегментации",
            f"Алгоритм: {self.algorithm or 'не указан'}",
        ]
        if self.backend_version:
            lines.append(f"Версия backend: {self.backend_version}")
        lines.append(f"Общий статус: {MaskStatus(self.overall_status).label}")
        lines.append("")
        if self.structures:
            lines.append(
                f"{'Статус':7s} {'Структура':28s} {'Объём':>10s}  "
                f"{'Компоненты':>11s}  {'Площадь':>10s}  {'Достоверность':>13s}"
            )
            for structure in self.structures:
                lines.append(structure.summary_row())
        else:
            lines.append("Контроль не выполнялся")
        if self.warnings:
            lines.append("")
            lines.append("Предупреждения:")
            lines.extend(f"  • {warning}" for warning in self.warnings)
        for structure in self.structures:
            if structure.warnings:
                lines.append(f"  {structure.label}:")
                lines.extend(f"    - {warning}" for warning in structure.warnings)
        return "\n".join(lines)


def build_qc_report(
    validations: list[MaskValidation],
    *,
    algorithm: str = "",
    backend_version: str | None = None,
    warnings: list[str] | None = None,
) -> SegmentationQCReport:
    """Build the control report from the results of the mask checks."""
    structures = [
        StructureQC(
            key=validation.key,
            label=validation.label,
            status=validation.status,
            volume_cm3=validation.volume_cm3,
            n_components=validation.n_components,
            surface_area_mm2=validation.surface_area_mm2,
            bounding_box=validation.bounding_box,
            confidence=validation.confidence,
            structure_status=validation.structure_status,
            warnings=list(validation.warnings),
            issues=[issue.to_dict() for issue in validation.issues],
        )
        for validation in validations
    ]
    return SegmentationQCReport(
        structures=structures,
        warnings=list(warnings or []),
        algorithm=algorithm,
        backend_version=backend_version,
    )
