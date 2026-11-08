"""Dialog for editing the anatomical landmarks."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from ...core.coordinate_system import LANDMARK_NAMES

__all__ = ["LandmarkDialog"]


class LandmarkDialog(QDialog):
    """Shows and edits the position of the four anatomical landmarks."""

    def __init__(self, project, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Анатомические ориентиры")
        self.resize(640, 320)
        self._project = project
        self.auto_detect_requested = False
        self._positions: dict[str, np.ndarray] = {
            name: np.asarray(landmark.position, dtype=float)
            for name, landmark in project.landmarks.items()
        }

        layout = QVBoxLayout(self)
        layout.addWidget(
            QLabel(
                "Координаты указаны в системе МРТ (RAS, мм). "
                "Назион и инион находятся по срединной линии, "
                "предушные точки - по бокам головы на уровне ушного канала."
            )
        )

        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(
            ["Ориентир", "X", "Y", "Z", "Источник"]
        )
        self.table.horizontalHeader().setStretchLastSection(True)
        layout.addWidget(self.table)

        buttons_row = QHBoxLayout()
        self.auto_button = QPushButton("Определить автоматически")
        self.auto_button.clicked.connect(self._auto_detect)
        buttons_row.addWidget(self.auto_button)
        buttons_row.addStretch(1)
        layout.addLayout(buttons_row)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self._fill_table()

    # -- table -----------------------------------------------------------
    def _fill_table(self) -> None:
        self.table.setRowCount(0)
        for name in LANDMARK_NAMES:
            landmark = self._project.landmarks.get(name)
            position = (
                self._positions.get(name)
                if landmark is None
                else np.asarray(landmark.position, dtype=float)
            )
            row = self.table.rowCount()
            self.table.insertRow(row)
            item = QTableWidgetItem(landmark.label if landmark else name)
            item.setFlags(item.flags() & ~Qt.ItemIsEditable)
            self.table.setItem(row, 0, item)
            for column in range(3):
                cell = QTableWidgetItem("—" if position is None else f"{position[column]:.1f}")
                self.table.setItem(row, column + 1, cell)
            source = QTableWidgetItem(landmark.source if landmark else "—")
            source.setFlags(source.flags() & ~Qt.ItemIsEditable)
            self.table.setItem(row, 4, source)

    def _read_table(self) -> None:
        for row, name in enumerate(LANDMARK_NAMES):
            values = []
            for column in range(3):
                text = self.table.item(row, column + 1).text().replace(",", ".")
                try:
                    values.append(float(text))
                except ValueError:
                    values = []
                    break
            if values:
                self._positions[name] = np.asarray(values, dtype=float)

    def _auto_detect(self) -> None:
        self.auto_detect_requested = True
        self.accept()

    # -- result ----------------------------------------------------------
    def positions(self) -> dict[str, np.ndarray]:
        self._read_table()
        return dict(self._positions)
