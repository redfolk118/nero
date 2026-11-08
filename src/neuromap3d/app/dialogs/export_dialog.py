"""Dialog for exporting the results of a project."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
)

__all__ = ["ExportDialog"]


class ExportDialog(QDialog):
    """Selection of the export directory, formats and coordinate frame."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Экспорт данных")
        self.resize(560, 360)

        layout = QVBoxLayout(self)
        form = QFormLayout()

        directory_row = QHBoxLayout()
        self.directory_edit = QLineEdit()
        self.browse_button = QPushButton("Обзор…")
        self.browse_button.clicked.connect(self._browse)
        directory_row.addWidget(self.directory_edit, 1)
        directory_row.addWidget(self.browse_button)
        form.addRow("Каталог:", directory_row)

        self.meshes_check = QCheckBox("Поверхности (3D-модели)")
        self.meshes_check.setChecked(True)
        form.addRow("", self.meshes_check)

        self.mesh_format = QComboBox()
        self.mesh_format.addItems(["stl", "obj", "ply"])
        form.addRow("Формат поверхностей:", self.mesh_format)

        self.volumes_check = QCheckBox("Объёмные данные (NIfTI)")
        form.addRow("", self.volumes_check)

        self.electrodes_check = QCheckBox("Координаты электродов")
        self.electrodes_check.setChecked(True)
        form.addRow("", self.electrodes_check)

        self.electrode_formats = QComboBox()
        self.electrode_formats.addItems(["csv, json, mne", "csv", "json", "mne"])
        form.addRow("Форматы электродов:", self.electrode_formats)

        self.frame = QComboBox()
        self.frame.addItem("МРТ (RAS, мм)", "scanner_ras")
        self.frame.addItem("Анатомическая система координат головы", "head")
        form.addRow("Система координат:", self.frame)

        layout.addLayout(form)
        layout.addWidget(
            QLabel(
                "Экспортируемые координаты электродов являются расчётными. "
                "Для фактически измеренных положений используйте ручную коррекцию."
            )
        )

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText("Экспортировать")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _browse(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Каталог экспорта")
        if path:
            self.directory_edit.setText(path)

    # -- result ----------------------------------------------------------
    def directory(self) -> Path:
        return Path(self.directory_edit.text().expanduser() or ".")

    def options(self) -> dict:
        formats = self.electrode_formats.currentText()
        return {
            "meshes": self.meshes_check.isChecked(),
            "mesh_format": self.mesh_format.currentText(),
            "volumes": self.volumes_check.isChecked(),
            "electrodes": self.electrodes_check.isChecked(),
            "electrode_formats": tuple(
                part.strip() for part in formats.split(",") if part.strip()
            ),
            "frame": self.frame.currentData(),
        }
