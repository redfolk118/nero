"""The report of the segmentation.

The report makes the whole segmentation transparent: which algorithm produced
it, which backend version was used, which parameters were applied, how large
every structure is, where the cut planes lie in the scanner RAS, how much
tissue was removed, what the control of the masks found, which warnings were
raised, which corrections the user made and how reliable the result is.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from ..core.project import Project

__all__ = [
    "build_segmentation_report",
    "export_segmentation_report",
    "segmentation_report_markdown",
]


def _volume_cm3(mask: sitk.Image | None) -> float:
    if mask is None:
        return 0.0
    voxels = float(sitk.GetArrayViewFromImage(mask).sum())
    spacing = np.asarray(mask.GetSpacing(), dtype=float)
    return voxels * float(np.prod(spacing)) / 1000.0


def _component_count(mask: sitk.Image | None) -> int:
    if mask is None:
        return 0
    from ..mri.morphology import label_components

    _labels, count = label_components(mask)
    return int(count)


def _cut_coordinates_mm(
    mask: sitk.Image | None,
    image: sitk.Image | None,
    direction: np.ndarray | None,
    position_mm: float | None,
) -> dict | None:
    """The position of a cut plane in the scanner RAS."""
    if mask is None or position_mm is None or direction is None:
        return None
    from ..segmentation.neck import cut_position_to_ras

    try:
        point = cut_position_to_ras(mask, image, direction, position_mm)
    except Exception:  # pragma: no cover - defensive
        return None
    return {
        "scanner_ras_mm": [float(v) for v in point],
        "position_along_axis_mm": float(position_mm),
        "axis": [float(v) for v in np.asarray(direction, dtype=float)],
    }


def build_segmentation_report(
    project: Project,
    masks: dict[str, sitk.Image | None] | None = None,
    qc: dict | None = None,
    analyses: dict | None = None,
) -> dict:
    """Build the report of the segmentation as a dictionary.

    Parameters
    ----------
    project:
        The project; the segmentation metadata is taken from its settings and
        from its processing log.
    masks:
        The masks of the structures (used for the volumes and the number of
        components when the control report is not available).
    qc:
        The control report of the masks.
    analyses:
        The analyses of the neck, of the base of the skull and of the
        transition between the brain stem and the spinal cord.
    """
    settings = project.settings.get("segmentation", {}) or {}
    analyses = analyses or settings.get("analyses", {}) or {}

    structures: list[dict] = []
    validation_index = {
        entry.get("key"): entry for entry in (qc or {}).get("structures", [])
    }
    reported: set[str] = set()

    for structure in project.structures:
        entry: dict = {
            "key": structure.key,
            "label": structure.label,
            "status": structure.status,
            "confidence": structure.confidence,
            "notes": structure.notes,
        }
        mask = masks.get(structure.key) if masks else None
        if mask is not None:
            entry["volume_cm3"] = _volume_cm3(mask)
            entry["n_components"] = _component_count(mask)
        validation = validation_index.get(structure.key)
        if validation is not None:
            entry["volume_cm3"] = validation.get("volume_cm3", entry.get("volume_cm3"))
            entry["n_components"] = validation.get(
                "n_components", entry.get("n_components")
            )
            entry["surface_area_mm2"] = validation.get("surface_area_mm2")
            entry["bounding_box"] = validation.get("bounding_box")
            entry["qc_status"] = validation.get("status")
            entry["qc_warnings"] = validation.get("warnings", [])
        structures.append(entry)
        reported.add(structure.key)

    # The structures that were controlled but are not part of the model (the
    # whole brain for example) are reported as well.
    for key, validation in validation_index.items():
        if key in reported:
            continue
        structures.append(
            {
                "key": key,
                "label": validation.get("label", key),
                "status": validation.get("structure_status", "actual"),
                "confidence": validation.get("confidence"),
                "notes": "",
                "volume_cm3": validation.get("volume_cm3"),
                "n_components": validation.get("n_components"),
                "surface_area_mm2": validation.get("surface_area_mm2"),
                "bounding_box": validation.get("bounding_box"),
                "qc_status": validation.get("status"),
                "qc_warnings": validation.get("warnings", []),
            }
        )

    manual = [
        entry
        for entry in project.history
        if str(entry.get("action", "")).endswith("correction")
        or "коррекц" in str(entry.get("description", "")).lower()
    ]

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "algorithm": settings.get("algorithm", ""),
        "backend_version": settings.get("backend_version"),
        "backend": settings.get("backend", {}),
        "parameters": settings.get("parameters", {}),
        "extraction_mode": settings.get("extraction_mode", ""),
        "overall_confidence": settings.get("confidence"),
        "structures": structures,
        "cut_planes": {
            "head_neck_cut": analyses.get("head_neck"),
            "brain_mask_correction": analyses.get("brain_neck"),
            "skull_base_cut": analyses.get("skull_base"),
            "brainstem_to_spinal_cord": analyses.get("transition"),
        },
        "removed_volume_mm3": {
            "head_neck_cut": (analyses.get("head_neck") or {}).get("removed_mm3", 0.0),
            "brain_mask_correction": (analyses.get("brain_neck") or {}).get(
                "removed_mm3", 0.0
            ),
            "skull_base_cut": (analyses.get("skull_base") or {}).get("removed_mm3", 0.0),
        },
        "mask_control": qc or {},
        "warnings": list(project.warnings),
        "manual_corrections": manual,
    }
    return report


def segmentation_report_markdown(report: dict) -> str:
    """The report as a readable text."""
    lines: list[str] = ["# Отчёт сегментации NeuroMap 3D", ""]
    lines.append(f"Сформирован: {report.get('generated_at', '')}")
    lines.append(f"Алгоритм: {report.get('algorithm') or 'не указан'}")
    version = report.get("backend_version")
    if version:
        lines.append(f"Версия backend: {version}")
    mode = report.get("extraction_mode")
    if mode:
        lines.append(f"Режим выделения мозга: {mode}")
    confidence = report.get("overall_confidence")
    if confidence is not None:
        lines.append(f"Общая достоверность: {float(confidence) * 100:.0f} %")
    lines.append("")

    lines.append("## Структуры")
    lines.append("")
    lines.append(
        "| Структура | Статус | Объём, см³ | Компоненты | Достоверность | Контроль |"
    )
    lines.append("|---|---|---|---|---|---|")
    for structure in report.get("structures", []):
        volume = structure.get("volume_cm3")
        lines.append(
            "| {label} | {status} | {volume} | {components} | {confidence} | {qc} |".format(
                label=structure.get("label", ""),
                status=structure.get("status", ""),
                volume=f"{volume:.1f}" if volume is not None else "—",
                components=structure.get("n_components", "—"),
                confidence=(
                    f"{float(structure['confidence']) * 100:.0f} %"
                    if structure.get("confidence") is not None
                    else "—"
                ),
                qc=structure.get("qc_status", "—"),
            )
        )
    lines.append("")

    lines.append("## Плоскости отсечения (scanner RAS)")
    lines.append("")
    for name, cut in (report.get("cut_planes") or {}).items():
        if not cut:
            lines.append(f"- **{name}**: не определена")
            continue
        point = cut.get("scanner_ras_mm")
        position = cut.get("position_along_axis_mm")
        confidence = cut.get("confidence")
        lines.append(
            f"- **{name}**: уровень {position:.1f} мм" if position is not None else
            f"- **{name}**: определена"
        )
        if point:
            lines.append(
                f"  - точка в scanner RAS: ({point[0]:.1f}, {point[1]:.1f}, {point[2]:.1f}) мм"
            )
        if confidence is not None:
            lines.append(f"  - достоверность: {float(confidence) * 100:.0f} %")
        if cut.get("requires_confirmation"):
            lines.append("  - **требуется ручное подтверждение**")
    lines.append("")

    removed = report.get("removed_volume_mm3") or {}
    if removed:
        lines.append("## Удалённый объём")
        lines.append("")
        for name, value in removed.items():
            lines.append(f"- {name}: {float(value) / 1000:.1f} см³")
        lines.append("")

    control = report.get("mask_control") or {}
    if control:
        lines.append("## Контроль масок")
        lines.append("")
        lines.append(f"Общий статус: {control.get('overall_status_label', control.get('overall_status', '—'))}")
        lines.append("")

    warnings = report.get("warnings") or []
    if warnings:
        lines.append("## Предупреждения")
        lines.append("")
        lines.extend(f"- {warning}" for warning in warnings)
        lines.append("")

    corrections = report.get("manual_corrections") or []
    lines.append("## Ручные корректировки")
    lines.append("")
    if corrections:
        for correction in corrections:
            lines.append(
                "- {action}: {previous} → {new}".format(
                    action=correction.get("action", "коррекция"),
                    previous=correction.get("previous_cut_mm", "—"),
                    new=correction.get("new_cut_mm", "—"),
                )
            )
    else:
        lines.append("Ручных корректировок не было.")
    lines.append("")
    return "\n".join(lines)


def export_segmentation_report(
    project: Project,
    directory: str | Path,
    masks: dict[str, sitk.Image | None] | None = None,
    qc: dict | None = None,
    analyses: dict | None = None,
) -> list[Path]:
    """Write the report of the segmentation as JSON and as Markdown."""
    import json

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)

    report = build_segmentation_report(project, masks, qc, analyses)
    json_path = directory / "segmentation_report.json"
    json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), "utf-8"
    )

    markdown_path = directory / "segmentation_report.md"
    markdown_path.write_text(segmentation_report_markdown(report), "utf-8")
    return [json_path, markdown_path]
