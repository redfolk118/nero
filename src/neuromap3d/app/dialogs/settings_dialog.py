"""Dialog with the parameters of the processing pipeline."""

from __future__ import annotations

from PySide6.QtWidgets import (
    QLabel,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QScrollArea,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ...core.configuration import ProcessingConfig
from ...segmentation.charm import WHOLE_HEAD_MODE
from ...segmentation.combined import COMBINED_MODE, FULL_HEAD_MODES

__all__ = ["SettingsDialog"]


class SettingsDialog(QDialog):
    """Editing of the processing parameters."""

    def __init__(self, config: ProcessingConfig, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Настройки обработки")
        self.resize(560, 480)
        self._config = config

        layout = QVBoxLayout(self)
        tabs = QTabWidget()
        layout.addWidget(tabs)

        # -- preprocessing -------------------------------------------------
        pre = QWidget()
        pre_form = QFormLayout(pre)
        self.bias_check = QCheckBox("Коррекция неоднородности интенсивности (N4)")
        self.bias_check.setChecked(config.run_bias_correction)
        pre_form.addRow(self.bias_check)
        self.bias_iterations = QSpinBox()
        self.bias_iterations.setRange(1, 10)
        self.bias_iterations.setValue(config.bias_field_iterations)
        pre_form.addRow("Итераций N4:", self.bias_iterations)

        self.denoise_check = QCheckBox("Подавление шума")
        self.denoise_check.setChecked(config.denoise)
        pre_form.addRow(self.denoise_check)
        self.denoise_method = QComboBox()
        self.denoise_method.addItems(["median", "gaussian", "none"])
        self.denoise_method.setCurrentText(config.denoise_method)
        pre_form.addRow("Метод:", self.denoise_method)
        self.denoise_sigma = QDoubleSpinBox()
        self.denoise_sigma.setRange(0.1, 5.0)
        self.denoise_sigma.setSingleStep(0.1)
        self.denoise_sigma.setValue(config.denoise_sigma_mm)
        pre_form.addRow("Сигма (мм):", self.denoise_sigma)

        self.normalize_check = QCheckBox("Нормализация интенсивности")
        self.normalize_check.setChecked(config.normalize)
        pre_form.addRow(self.normalize_check)
        self.normalization = QComboBox()
        self.normalization.addItems(["robust", "zscore", "none"])
        self.normalization.setCurrentText(config.normalization_method)
        pre_form.addRow("Метод нормализации:", self.normalization)

        self.resample_check = QCheckBox("Изменить разрешение (изменяет исходную геометрию)")
        self.resample_check.setChecked(config.resample)
        pre_form.addRow(self.resample_check)

        # -- segmentation ---------------------------------------------------
        seg = QWidget()
        seg_form = QFormLayout(seg)
        self.close_radius = QDoubleSpinBox()
        self.close_radius.setRange(0.0, 30.0)
        self.close_radius.setSingleStep(1.0)
        self.close_radius.setValue(config.close_radius_mm)
        seg_form.addRow("Радиус морфологии (мм):", self.close_radius)

        self.brain_extraction = QComboBox()
        self.brain_extraction.addItem(
            "Automatic — SynthStrip (FreeSurfer)", "automatic"
        )
        self.brain_extraction.addItem(
            "Legacy — классический алгоритм NeuroMap 3D", "legacy"
        )
        self.brain_extraction.setCurrentIndex(
            0 if config.brain_extraction_mode == "automatic" else 1
        )
        seg_form.addRow("Выделение мозга:", self.brain_extraction)

        self.brain_regions = QComboBox()
        self.brain_regions.addItem(
            "Геометрический (без внешних инструментов)", "geometric"
        )
        self.brain_regions.addItem(
            "SynthSeg (FreeSurfer) — атласная сегментация", "synthseg"
        )
        self.brain_regions.setCurrentIndex(
            0 if config.brain_regions_mode != "synthseg" else 1
        )
        self.brain_regions.setToolTip(
            "В режиме Automatic SynthSeg выделяет участки мозга, желудочки "
            "и ликвор (метка 24) на T1, T2 и FLAIR. "
            "Для этого требуется mri_synthseg версии 2.0 или новее."
        )
        seg_form.addRow("Участки мозга:", self.brain_regions)

        self.skull_mode = QComboBox()
        self.skull_mode.addItem("FreeSurfer + CHARM — полная анатомическая модель", COMBINED_MODE)
        self.skull_mode.addItem("Встроенный метод по типу снимка", "automatic")
        self.skull_mode.addItem("Только череп — CHARM (T1)", "charm")
        self.skull_mode.addItem("Вся голова — CHARM (T1)", WHOLE_HEAD_MODE)
        index = self.skull_mode.findData(config.skull_mode)
        self.skull_mode.setCurrentIndex(index if index >= 0 else self.skull_mode.findData("automatic"))
        self.skull_mode.setToolTip(
            "В режиме «Вся голова» маски строятся из одной карты тканей CHARM. "
            "Для полной модели также требуется FreeSurfer. CHARM использует снимок T1."
        )
        seg_form.addRow("Сегментация головы:", self.skull_mode)

        self.freesurfer_classic = QCheckBox("Классический recon-all (меньше памяти)")
        self.freesurfer_classic.setChecked(config.freesurfer_classic)
        self.freesurfer_classic.setToolTip(
            "Запускает FreeSurfer с параметром -no-v8. Шаг сетки остаётся 1 мм, "
            "а классическая обработка может занять больше времени."
        )
        seg_form.addRow(self.freesurfer_classic)

        self.synthstrip_threads = QSpinBox()
        self.synthstrip_threads.setRange(0, 64)
        self.synthstrip_threads.setSingleStep(1)
        self.synthstrip_threads.setValue(config.synthstrip_threads)
        self.synthstrip_threads.setSpecialValueText("авто")
        self.synthstrip_threads.setToolTip(
            "Число потоков вывода SynthStrip. 0 — все доступные ядра. "
            "Число потоков влияет на скорость вывода, но не на расход памяти."
        )
        seg_form.addRow("Потоки SynthStrip:", self.synthstrip_threads)

        self.synthstrip_memory = QSpinBox()
        self.synthstrip_memory.setRange(0, 65536)
        self.synthstrip_memory.setSingleStep(256)
        self.synthstrip_memory.setValue(config.synthstrip_memory_budget_mb)
        self.synthstrip_memory.setSpecialValueText("авто")
        self.synthstrip_memory.setToolTip(
            "Предел памяти для вывода SynthStrip, МБ. 0 — по умолчанию "
            "(60 % физической памяти машины). Если объём не помещается, "
            "вывод выполняется с более крупным шагом сетки."
        )
        seg_form.addRow("Память SynthStrip (МБ):", self.synthstrip_memory)

        self.synthstrip_conform = QDoubleSpinBox()
        self.synthstrip_conform.setRange(0.0, 5.0)
        self.synthstrip_conform.setSingleStep(0.5)
        self.synthstrip_conform.setDecimals(1)
        self.synthstrip_conform.setValue(config.synthstrip_conform_mm)
        self.synthstrip_conform.setSpecialValueText("авто")
        self.synthstrip_conform.setToolTip(
            "Шаг сетки, к которому приводится объём перед выводом SynthStrip, мм. "
            "0 — программа выбирает самый крупный шаг, помещающийся в память. "
            "Крупный шаг снижает расход памяти, но уменьшает точность границы мозга."
        )
        seg_form.addRow("Разрешение SynthStrip (мм):", self.synthstrip_conform)

        # The old flag is kept for compatibility with older configuration
        # files, but the mode above is the only one that is evaluated.
        self.freesurfer_check = QCheckBox("Использовать FreeSurfer (если установлен)")
        self.freesurfer_check.setChecked(config.use_freesurfer)
        self.freesurfer_check.setVisible(False)

        self.backend_status = QLabel()
        self.backend_status.setWordWrap(True)
        self._update_backend_status()
        seg_form.addRow(self.backend_status)

        self.neck_threshold = QDoubleSpinBox()
        self.neck_threshold.setRange(0.0, 1.0)
        self.neck_threshold.setSingleStep(0.05)
        self.neck_threshold.setValue(config.neck_confidence_threshold)
        self.neck_threshold.setToolTip(
            "Достоверность, которая требуется для автоматического отсечения шеи. "
            "Ниже порога граница показывается пользователю для ручного подтверждения."
        )
        seg_form.addRow("Порог достоверности отсечения шеи:", self.neck_threshold)

        self.cut_neck = QCheckBox("Удалять шею из внешней модели головы")
        self.cut_neck.setChecked(config.cut_neck_from_head)
        seg_form.addRow(self.cut_neck)
        self.skull_mode.currentIndexChanged.connect(self._update_segmentation_controls)
        self._update_segmentation_controls()

        self.decimation = QDoubleSpinBox()
        self.decimation.setRange(0.05, 1.0)
        self.decimation.setSingleStep(0.05)
        self.decimation.setValue(config.decimation_target)
        seg_form.addRow("Прореживание поверхности:", self.decimation)

        # -- electrodes ------------------------------------------------------
        eeg = QWidget()
        eeg_form = QFormLayout(eeg)
        self.electrode_system = QComboBox()
        self.electrode_system.addItems(["10-20", "10-10"])
        self.electrode_system.setCurrentText(config.electrode_system)
        eeg_form.addRow("Система электродов:", self.electrode_system)

        self.placement_method = QComboBox()
        self.placement_method.addItem(
            "Пропорциональный расчёт по поверхности головы", "proportional_scalp"
        )
        self.placement_method.addItem(
            "Перенос эталонной схемы по анатомическим ориентирам", "template_registration"
        )
        self.placement_method.setCurrentIndex(
            0 if config.placement_method == "proportional_scalp" else 1
        )
        eeg_form.addRow("Метод размещения:", self.placement_method)

        self.project_surface = QCheckBox("Проецировать на поверхность головы")
        self.project_surface.setChecked(config.project_onto_surface)
        eeg_form.addRow(self.project_surface)

        self.surface_offset = QDoubleSpinBox()
        self.surface_offset.setRange(0.0, 20.0)
        self.surface_offset.setSingleStep(0.5)
        self.surface_offset.setValue(config.surface_offset_mm)
        eeg_form.addRow("Отступ над поверхностью (мм):", self.surface_offset)
        for page, title in (
            (pre, "Предобработка"),
            (seg, "Сегментация"),
            (eeg, "Электроды"),
        ):
            page.layout().setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
            scroll = QScrollArea()
            scroll.setFrameShape(QScrollArea.Shape.NoFrame)
            scroll.setWidgetResizable(True)
            scroll.setWidget(page)
            tabs.addTab(scroll, title)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def apply_to(self, config: ProcessingConfig) -> ProcessingConfig:
        """Write the values of the dialog into the configuration."""
        config.run_bias_correction = self.bias_check.isChecked()
        config.bias_field_iterations = self.bias_iterations.value()
        config.denoise = self.denoise_check.isChecked()
        config.denoise_method = self.denoise_method.currentText()
        config.denoise_sigma_mm = self.denoise_sigma.value()
        config.normalize = self.normalize_check.isChecked()
        config.normalization_method = self.normalization.currentText()
        config.resample = self.resample_check.isChecked()
        config.close_radius_mm = self.close_radius.value()
        config.use_freesurfer = self.freesurfer_check.isChecked()
        config.brain_extraction_mode = self.brain_extraction.currentData()
        config.brain_regions_mode = self.brain_regions.currentData()
        config.skull_mode = self.skull_mode.currentData()
        config.freesurfer_classic = self.freesurfer_classic.isChecked()
        config.synthstrip_threads = self.synthstrip_threads.value()
        config.synthstrip_memory_budget_mb = self.synthstrip_memory.value()
        config.synthstrip_conform_mm = self.synthstrip_conform.value()
        config.neck_confidence_threshold = self.neck_threshold.value()
        config.cut_neck_from_head = self.cut_neck.isChecked()
        config.decimation_target = self.decimation.value()
        config.electrode_system = self.electrode_system.currentText()
        config.placement_method = self.placement_method.currentData()
        config.project_onto_surface = self.project_surface.isChecked()
        config.surface_offset_mm = self.surface_offset.value()
        return config

    def _update_segmentation_controls(self) -> None:
        mode = self.skull_mode.currentData()
        standard = mode not in FULL_HEAD_MODES
        self.freesurfer_classic.setVisible(mode == COMBINED_MODE)
        for control in (
            self.brain_extraction, self.brain_regions, self.close_radius,
            self.synthstrip_threads, self.synthstrip_memory, self.synthstrip_conform,
            self.neck_threshold, self.cut_neck,
        ):
            control.setEnabled(standard)
        self.backend_status.setVisible(standard)

    def _update_backend_status(self) -> None:
        """Show whether the SynthStrip backend is available."""
        from ...segmentation.synthstrip import detect_synthstrip

        info = detect_synthstrip()
        if info.available:
            version = info.version or "версия неизвестна"
            self.backend_status.setText(
                f"SynthStrip доступен ({version}). "
                "Режим Automatic выделяет мозг этим backend."
            )
        else:
            self.backend_status.setText(
                "SynthStrip недоступен — режим Automatic работать не будет. "
                "Выберите Legacy или установите FreeSurfer."
            )
