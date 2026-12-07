"""Left panel: information about the study and the processing controls."""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFormLayout,
    QGroupBox,
    QLabel,
    QPushButton,
    QPlainTextEdit,
    QProgressBar,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

__all__ = ["StudyPanel"]


class StudyPanel(QWidget):
    """Data of the examination and the control of the processing."""

    import_requested = Signal()
    preprocess_requested = Signal()
    segment_requested = Signal()
    reconstruct_requested = Signal()
    series_changed = Signal(str)
    place_electrodes_requested = Signal()
    cancel_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)

        # -- project ------------------------------------------------------
        info_box = QGroupBox("Информация о проекте")
        info_layout = QFormLayout(info_box)
        info_layout.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.project_name = QLabel("—")
        self.patient_id = QLabel("—")
        self.study_date = QLabel("—")
        self.series_count = QLabel("0")
        self.coordinate_system = QLabel("не построена")
        for value in (self.project_name, self.patient_id, self.study_date, self.coordinate_system):
            value.setWordWrap(True)
        info_layout.addRow("Проект:", self.project_name)
        info_layout.addRow("ID пациента:", self.patient_id)
        info_layout.addRow("Дата:", self.study_date)
        info_layout.addRow("Серий:", self.series_count)
        info_layout.addRow("Координаты:", self.coordinate_system)
        layout.addWidget(info_box)

        # -- series -------------------------------------------------------
        series_box = QGroupBox("Загруженные исследования")
        series_layout = QVBoxLayout(series_box)
        self.series_combo = QComboBox()
        self.series_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.series_combo.setMinimumContentsLength(16)
        self.series_combo.currentTextChanged.connect(self._on_series_changed)
        series_layout.addWidget(self.series_combo)
        self.import_button = QPushButton("Импорт МРТ…")
        self.import_button.clicked.connect(self.import_requested.emit)
        series_layout.addWidget(self.import_button)
        layout.addWidget(series_box)

        # -- processing ---------------------------------------------------
        process_box = QGroupBox("Обработка")
        process_layout = QVBoxLayout(process_box)
        self.preprocess_button = QPushButton("Предобработка")
        self.preprocess_button.clicked.connect(self.preprocess_requested.emit)
        self.segment_button = QPushButton("Сегментация структур")
        self.segment_button.clicked.connect(self.segment_requested.emit)
        self.reconstruct_button = QPushButton("Трёхмерная реконструкция")
        self.reconstruct_button.clicked.connect(self.reconstruct_requested.emit)
        self.electrode_button = QPushButton("Разместить электроды")
        self.electrode_button.clicked.connect(self.place_electrodes_requested.emit)
        for button in (
            self.preprocess_button,
            self.segment_button,
            self.reconstruct_button,
            self.electrode_button,
        ):
            process_layout.addWidget(button)
        self.cancel_button = QPushButton("Отменить обработку")
        self.cancel_button.setEnabled(False)
        self.cancel_button.clicked.connect(self.cancel_requested.emit)
        process_layout.addWidget(self.cancel_button)
        self.progress = QProgressBar()
        self.progress.setValue(0)
        self.progress.setTextVisible(True)
        process_layout.addWidget(self.progress)
        self.status_label = QLabel("Готово")
        self.status_label.setWordWrap(True)
        process_layout.addWidget(self.status_label)
        self.log_button = QPushButton("Журнал обработки")
        self.log_button.setCheckable(True)
        self.log_button.hide()
        self.processing_log = QPlainTextEdit()
        self.processing_log.setReadOnly(True)
        self.processing_log.setMaximumBlockCount(2000)
        self.processing_log.setMaximumHeight(160)
        self.processing_log.hide()
        self.log_button.toggled.connect(self.processing_log.setVisible)
        process_layout.addWidget(self.log_button)
        process_layout.addWidget(self.processing_log)
        layout.addWidget(process_box)

        # Whether the processing steps may be used and whether a task runs.
        self._steps_enabled = False
        self._processing_active = False

        # -- quality control ----------------------------------------------
        qc_box = QGroupBox("Проверка данных")
        qc_layout = QVBoxLayout(qc_box)
        self.qc_text = QTextEdit()
        self.qc_text.setReadOnly(True)
        self.qc_text.setMinimumHeight(140)
        qc_layout.addWidget(self.qc_text)
        layout.addWidget(qc_box, 1)

        self.set_buttons_enabled(False)

    # -- state -----------------------------------------------------------
    def set_buttons_enabled(self, enabled: bool) -> None:
        """Remember whether the data needed by the processing steps is there.

        The buttons stay clickable in any case: a disabled button would react
        to a click with nothing at all, while the window can explain what is
        still missing.
        """
        self._steps_enabled = bool(enabled)
        self._apply_button_state()

    def set_processing_active(self, active: bool) -> None:
        """Show whether a background task is running.

        While a task runs, the other buttons are disabled and the cancel
        button becomes available.
        """
        self._processing_active = bool(active)
        self._apply_button_state()

    def _apply_button_state(self) -> None:
        enabled = not self._processing_active
        self.preprocess_button.setEnabled(enabled)
        self.segment_button.setEnabled(enabled)
        self.reconstruct_button.setEnabled(enabled)
        self.electrode_button.setEnabled(enabled)
        self.cancel_button.setEnabled(self._processing_active)

        hint = (
            ""
            if self._steps_enabled
            else "Сначала импортируйте исследование МРТ."
        )
        for button in (
            self.preprocess_button,
            self.segment_button,
            self.reconstruct_button,
            self.electrode_button,
        ):
            button.setToolTip(hint)

    def set_progress(self, value: float, message: str = "") -> None:
        self.progress.setValue(int(max(0.0, min(1.0, value)) * 100))
        if message:
            self.status_label.setText(message)

    def reset_processing_log(self, enabled: bool = False) -> None:
        self.processing_log.clear()
        self.log_button.setChecked(False)
        self.log_button.setVisible(enabled)

    def append_processing_log(self, line: str) -> None:
        self.processing_log.appendPlainText(line)

    def set_status(self, message: str) -> None:
        self.status_label.setText(message)

    def set_quality_report(self, text: str) -> None:
        self.qc_text.setPlainText(text)

    def set_series(self, series: list[tuple[str, str]]) -> None:
        """Fill the series list: list of ``(uid, description)``."""
        current = self.series_combo.currentData()
        self.series_combo.blockSignals(True)
        self.series_combo.clear()
        for uid, description in series:
            self.series_combo.addItem(description, uid)
        index = self.series_combo.findData(current)
        if index >= 0:
            self.series_combo.setCurrentIndex(index)
        self.series_combo.blockSignals(False)
        # Only the imported series is available, so the list is only useful
        # when there is more than one entry.
        self.series_combo.setEnabled(len(series) > 1)
        self.series_combo.setToolTip(
            "Доступна только загруженная серия"
            if len(series) <= 1
            else "Выберите се исследования"
        )

    def _on_series_changed(self, text: str) -> None:
        uid = self.series_combo.currentData()
        if uid is not None:
            self.series_changed.emit(uid)

    def update_project_info(self, project) -> None:
        if project is None:
            return
        self.project_name.setText(project.name)
        self.patient_id.setText(project.study.patient_id or "—")
        self.study_date.setText(project.study.study_date or "—")
        self.series_count.setText(str(len(project.study.series)))
        if project.coordinate_system is not None:
            self.coordinate_system.setText(
                f"{project.coordinate_system.method}; начало "
                f"[{project.coordinate_system.origin[0]:.0f}, "
                f"{project.coordinate_system.origin[1]:.0f}, "
                f"{project.coordinate_system.origin[2]:.0f}] мм"
            )
        else:
            self.coordinate_system.setText("не построена")
