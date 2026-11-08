"""Dialog for importing an MRI study (DICOM folder or NIfTI file)."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from ...mri.dicom_loader import discover_series

__all__ = ["ImportDialog"]


class ImportDialog(QDialog):
    """Selection of the file/folder and of the DICOM series."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Импорт МРТ")
        self.resize(720, 460)
        self._path: Path | None = None
        self._series: list = []

        layout = QVBoxLayout(self)

        row = QHBoxLayout()
        self.path_label = QLabel("Файл или папка не выбрана")
        self.path_label.setWordWrap(True)
        self.file_button = QPushButton("Выбрать файл…")
        self.file_button.clicked.connect(self._choose_file)
        self.folder_button = QPushButton("Выбрать папку…")
        self.folder_button.clicked.connect(self._choose_folder)
        row.addWidget(self.path_label, 1)
        row.addWidget(self.file_button)
        row.addWidget(self.folder_button)
        layout.addLayout(row)

        layout.addWidget(QLabel("Серии в исследовании:"))
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(
            ["Описание", "Модальность", "Срезов", "Ориентация", "Производитель"]
        )
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setSelectionMode(QTableWidget.SingleSelection)
        self.table.itemSelectionChanged.connect(self._on_selection)
        layout.addWidget(self.table)

        buttons = QDialogButtonBox(QDialogButtonBox.Open | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    # -- helpers ---------------------------------------------------------
    def _choose_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Открыть МРТ", "", "Изображения (*.nii *.nii.gz *.dcm);;Все файлы (*)"
        )
        if path:
            self.set_path(Path(path))

    def _choose_folder(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Выбрать папку с исследованием")
        if path:
            self.set_path(Path(path))

    def set_path(self, path: Path) -> None:
        self._path = Path(path)
        self.path_label.setText(str(self._path))
        self._series = discover_series(self._path) if self._path.is_dir() else []
        self._fill_table()

    def _fill_table(self) -> None:
        self.table.setRowCount(0)
        for series in self._series:
            row = self.table.rowCount()
            self.table.insertRow(row)
            self.table.setItem(row, 0, QTableWidgetItem(series.description or series.uid))
            self.table.setItem(row, 1, QTableWidgetItem(series.modality))
            self.table.setItem(row, 2, QTableWidgetItem(str(series.slice_count)))
            self.table.setItem(row, 3, QTableWidgetItem(series.patient_position))
            self.table.setItem(row, 4, QTableWidgetItem(series.metadata.get("manufacturer", "")))
        if self.table.rowCount():
            self.table.selectRow(0)

    def _on_selection(self) -> None:
        pass

    # -- result ----------------------------------------------------------
    def selected_path(self) -> Path | None:
        return self._path

    def selected_series_uid(self) -> str | None:
        row = self.table.currentRow()
        if 0 <= row < len(self._series):
            return self._series[row].uid
        return None
