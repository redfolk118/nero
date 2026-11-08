"""Dialog with the parameters of the processing pipeline."""

from __future__ import annotations

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ...core.configuration import ProcessingConfig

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
        tabs.addTab(pre, "Предобработка")

        # -- segmentation ---------------------------------------------------
        seg = QWidget()
        seg_form = QFormLayout(seg)
        self.close_radius = QDoubleSpinBox()
        self.close_radius.setRange(0.0, 30.0)
        self.close_radius.setSingleStep(1.0)
        self.close_radius.setValue(config.close_radius_mm)
        seg_form.addRow("Радиус морфологии (мм):", self.close_radius)

        self.freesurfer_check = QCheckBox("Использовать FreeSurfer (если установлен)")
        self.freesurfer_check.setChecked(config.use_freesurfer)
        seg_form.addRow(self.freesurfer_check)

        self.decimation = QDoubleSpinBox()
        self.decimation.setRange(0.05, 1.0)
        self.decimation.setSingleStep(0.05)
        self.decimation.setValue(config.decimation_target)
        seg_form.addRow("Прореживание поверхности:", self.decimation)
        tabs.addTab(seg, "Сегментация")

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
        tabs.addTab(eeg, "Электроды")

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
        config.decimation_target = self.decimation.value()
        config.electrode_system = self.electrode_system.currentText()
        config.placement_method = self.placement_method.currentData()
        config.project_onto_surface = self.project_surface.isChecked()
        config.surface_offset_mm = self.surface_offset.value()
        return config
