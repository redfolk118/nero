"""Panel with the result of the control of the segmentation.

The panel shows for every structure the status (PASS / WARNING / FAIL), the
volume, the number of components, the surface area, the confidence and the
anatomical warnings.
"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHeaderView,
    QLabel,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

__all__ = ["QCPanel", "STATUS_COLORS"]

#: Colour of the three states of the control.
STATUS_COLORS = {
    "pass": QColor(0, 140, 60),
    "warning": QColor(190, 120, 0),
    "fail": QColor(200, 40, 40),
}

_STATUS_LABELS = {
    "pass": "PASS",
    "warning": "WARNING",
    "fail": "FAIL",
}


class QCPanel(QWidget):
    """Shows the control report of the segmentation."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)

        self.summary = QLabel("Контроль качества сегментации ещё не выполнялся")
        self.summary.setWordWrap(True)
        font = self.summary.font()
        font.setBold(True)
        self.summary.setFont(font)
        layout.addWidget(self.summary)

        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(
            [
                "Статус",
                "Структура",
                "Объём, см³",
                "Компоненты",
                "Площадь, см²",
                "Достоверность",
                "Габариты (мм)",
            ]
        )
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        layout.addWidget(self.table)

        self.details = QLabel("")
        self.details.setWordWrap(True)
        self.details.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.details)

    # -- data ------------------------------------------------------------
    def clear(self) -> None:
        self.table.setRowCount(0)
        self.summary.setText("Контроль качества сегментации ещё не выполнялся")
        self.details.setText("")

    def set_report(self, report: dict | None) -> None:
        """Show a control report (the dictionary of the JSON report)."""
        if not report:
            self.clear()
            return

        structures = report.get("structures", [])
        self.table.setRowCount(len(structures))
        for row, structure in enumerate(structures):
            status = str(structure.get("status", "pass"))
            label = _STATUS_LABELS.get(status, status)

            status_item = QTableWidgetItem(label)
            status_item.setForeground(STATUS_COLORS.get(status, QColor(0, 0, 0)))
            status_item.setTextAlignment(Qt.AlignCenter)
            self.table.setItem(row, 0, status_item)

            self.table.setItem(row, 1, QTableWidgetItem(str(structure.get("label", ""))))

            self.table.setItem(
                row, 2, QTableWidgetItem(f"{float(structure.get('volume_cm3', 0.0)):.1f}")
            )
            self.table.setItem(
                row, 3, QTableWidgetItem(str(int(structure.get("n_components", 0))))
            )
            self.table.setItem(
                row, 4,
                QTableWidgetItem(f"{float(structure.get('surface_area_mm2', 0.0)) / 100.0:.1f}"),
            )
            confidence = float(structure.get("confidence", 0.0))
            confidence_item = QTableWidgetItem(f"{confidence * 100:.0f} %")
            if confidence < 0.4:
                confidence_item.setForeground(STATUS_COLORS["fail"])
            elif confidence < 0.7:
                confidence_item.setForeground(STATUS_COLORS["warning"])
            self.table.setItem(row, 5, confidence_item)

            box = structure.get("bounding_box", {})
            lower = box.get("min", [0, 0, 0])
            upper = box.get("max", [0, 0, 0])
            self.table.setItem(
                row,
                6,
                QTableWidgetItem(
                    f"x {lower[0]:.0f}…{upper[0]:.0f}  "
                    f"y {lower[1]:.0f}…{upper[1]:.0f}  "
                    f"z {lower[2]:.0f}…{upper[2]:.0f}"
                ),
            )

            warnings = structure.get("warnings", [])
            if warnings:
                tooltip = "\n".join(str(warning) for warning in warnings)
                for column in range(self.table.columnCount()):
                    item = self.table.item(row, column)
                    if item is not None:
                        item.setToolTip(tooltip)

        overall = str(report.get("overall_status", "pass"))
        self.summary.setText(
            f"Контроль качества: {_STATUS_LABELS.get(overall, overall)} — "
            f"{len(structures)} структур, "
            f"предупреждений: {sum(len(s.get('warnings', [])) for s in structures)}"
        )

        lines: list[str] = []
        algorithm = report.get("algorithm")
        if algorithm:
            lines.append(f"Алгоритм: {algorithm}")
        version = report.get("backend_version")
        if version:
            lines.append(f"Версия backend: {version}")
        for warning in report.get("warnings", []):
            lines.append(f"• {warning}")
        self.details.setText("\n".join(lines))
