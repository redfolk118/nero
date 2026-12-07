"""Orthogonal MRI views and the controls for their shared crosshair."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSignalBlocker, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QPainter
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QGridLayout, QHBoxLayout, QLabel, QSizePolicy,
    QSlider, QVBoxLayout, QWidget,
)

from ...segmentation.charm import TISSUE_MAP_KEY
from ...visualization.slicing import PLANE_AXES

PLANE_NAMES = {"axial": "Аксиальная", "coronal": "Корональная", "sagittal": "Сагиттальная"}
# Slice axis, horizontal axis, vertical axis are in the physical LPS frame.
_DISPLAY_AXES = {"axial": (0, 1), "coronal": (0, 2), "sagittal": (1, 2)}
_ORIENTATION = {
    "axial": ("R", "L", "A", "P"),
    "coronal": ("R", "L", "S", "I"),
    "sagittal": ("A", "P", "S", "I"),
}


class SliceImage(QWidget):
    clicked = Signal(object)
    stepped = Signal(int)

    def __init__(self, plane, parent=None):
        super().__init__(parent)
        self.plane = plane
        self.setMinimumSize(75, 58)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setToolTip("Щелчок — выбрать точку; колесо — перейти к соседнему срезу")
        self.image = QImage()
        self.image_rect = QRectF()
        self.physical_size = (1.0, 1.0)
        self.crosshair = None
        self.empty_text = "Загрузите МРТ"

    def paintEvent(self, event):  # noqa: N802
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#1a1d23"))
        painter.setPen(QColor("#c1cbd9"))
        if self.image.isNull():
            self.image_rect = QRectF()
            painter.drawText(self.rect(), Qt.AlignCenter, self.empty_text)
            return
        width, height = self.physical_size
        scale = max(0.01, min((self.width() - 28) / width, (self.height() - 26) / height))
        w, h = width * scale, height * scale
        box = QRectF((self.width() - w) / 2, (self.height() - h) / 2, w, h)
        self.image_rect = box
        painter.drawImage(box, self.image)
        if self.crosshair is not None:
            x, y = self.crosshair
            center = QPointF(box.left() + x * w, box.top() + y * h)
            painter.setPen(QColor("#61d8e6"))
            painter.drawLine(QPointF(center.x(), box.top()), QPointF(center.x(), box.bottom()))
            painter.drawLine(QPointF(box.left(), center.y()), QPointF(box.right(), center.y()))
        painter.setPen(QColor("#c1cbd9"))
        left, right, top, bottom = _ORIENTATION[self.plane]
        painter.drawText(QRectF(0, 0, 22, self.height()), Qt.AlignCenter, left)
        painter.drawText(QRectF(self.width() - 22, 0, 22, self.height()), Qt.AlignCenter, right)
        painter.drawText(QRectF(0, 0, self.width(), 14), Qt.AlignCenter, top)
        painter.drawText(QRectF(0, self.height() - 14, self.width(), 14), Qt.AlignCenter, bottom)

    def mousePressEvent(self, event):  # noqa: N802
        point = event.position()
        box = self.image_rect
        if event.button() == Qt.LeftButton and box.contains(point):
            u = (point.x() - box.left()) / box.width()
            v = (point.y() - box.top()) / box.height()
            self.clicked.emit((u, v))

    def wheelEvent(self, event):  # noqa: N802
        amount = event.angleDelta().y()
        if amount and not self.image.isNull():
            self.stepped.emit((1 if amount > 0 else -1) * max(1, abs(amount) // 120))
            event.accept()


class MRIView(QWidget):
    point_selected = Signal(object)
    slice_changed = Signal(str, int)
    plane_toggled = Signal(str, bool)
    source_changed = Signal()

    def __init__(self, slices, parent=None):
        super().__init__(parent)
        self.slices = slices
        self.crosshair = None
        self.images = {}
        self.sliders = {}
        self.labels = {}
        self.checks = {}
        self._show_overlay = True
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 4, 6, 4)
        controls = QHBoxLayout()
        self.source = QComboBox()
        self.source.setAccessibleName("Карта сегментации")
        source_label = QLabel("Источник")
        source_label.setBuddy(self.source)
        controls.addWidget(source_label)
        controls.addWidget(self.source, 1)
        self.overlay_check = QCheckBox("Наложение")
        controls.addWidget(self.overlay_check)
        self.opacity = QSlider(Qt.Horizontal)
        self.opacity.setRange(0, 100)
        self.opacity.setValue(55)
        self.opacity.setToolTip("Непрозрачность наложения")
        self.opacity.setAccessibleName("Непрозрачность наложения")
        self.opacity_label = QLabel("55 %")
        controls.addWidget(self.opacity, 1)
        controls.addWidget(self.opacity_label)
        layout.addLayout(controls)
        self.source.currentIndexChanged.connect(self._source_changed)
        self.overlay_check.toggled.connect(self._overlay_toggled)
        self.opacity.valueChanged.connect(self._opacity_changed)

        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        for i, (plane, title) in enumerate(PLANE_NAMES.items()):
            panel = QWidget()
            box = QVBoxLayout(panel)
            box.setContentsMargins(0, 0, 0, 0)
            box.setSpacing(2)
            header = QHBoxLayout()
            header.addWidget(QLabel(title), 1)
            position = QLabel("—")
            header.addWidget(position)
            box.addLayout(header)
            view = SliceImage(plane)
            box.addWidget(view, 1)
            tools = QHBoxLayout()
            slider = QSlider(Qt.Horizontal)
            slider.setAccessibleName(f"{title} плоскость")
            tools.addWidget(slider, 1)
            check = QCheckBox("В 3D")
            check.setToolTip("Показать плоскость МРТ в 3D")
            tools.addWidget(check)
            box.addLayout(tools)
            if i < 2:
                grid.addWidget(panel, 0, i)
            else:
                grid.addWidget(panel, 1, 0, 1, 2)
            self.images[plane], self.sliders[plane] = view, slider
            self.labels[plane], self.checks[plane] = position, check
            view.clicked.connect(lambda uv, p=plane: self._select_pixel(p, uv))
            view.stepped.connect(lambda amount, s=slider: s.setValue(s.value() + amount))
            slider.valueChanged.connect(lambda value, p=plane: self.slice_changed.emit(p, value))
            check.toggled.connect(lambda checked, p=plane: self.plane_toggled.emit(p, checked))
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        grid.setRowStretch(0, 1)
        grid.setRowStretch(1, 1)
        layout.addLayout(grid, 1)
        self._refresh = QTimer(self)
        self._refresh.setSingleShot(True)
        self._refresh.timeout.connect(self._paint_slices)
        self.update_volume()

    def update_volume(self, empty_text="Загрузите МРТ"):
        old_source = self.source.currentData()
        self.source.blockSignals(True)
        self.source.clear()
        overlay = self.slices.overlay
        if overlay is None or overlay.has_mri:
            self.source.addItem("МРТ", "mri")
        maps = overlay.maps if overlay else {}
        if TISSUE_MAP_KEY in maps:
            self.source.addItem("Ткани CHARM", TISSUE_MAP_KEY)
        if "fs_aparc_aseg" in maps or "fs_aseg" in maps:
            self.source.addItem("Области FreeSurfer", "freesurfer")
        if "masks" in maps:
            self.source.addItem("Маски проекта", "masks")
        index = self.source.findData(old_source)
        self.source.setCurrentIndex(index if index >= 0 else 0)
        self.source.blockSignals(False)
        for plane, image in self.images.items():
            image.empty_text = empty_text
            self.checks[plane].setEnabled(overlay is not None)
        self._source_changed()
        self.refresh()

    def _source_changed(self):
        self._update_overlay_controls()
        self.refresh()
        self.source_changed.emit()

    def _update_overlay_controls(self):
        overlay = self.slices.overlay
        has_mask = overlay is not None and self.source.currentData() not in (None, "mri")
        can_compare = has_mask and overlay.has_mri
        with QSignalBlocker(self.overlay_check):
            self.overlay_check.setChecked(has_mask and (self._show_overlay or not can_compare))
        self.overlay_check.setEnabled(can_compare)
        if has_mask and not can_compare:
            self.overlay_check.setToolTip("Для сравнения нужно исходное МРТ")
        elif can_compare:
            self.overlay_check.setToolTip("Показать или скрыть карту на текущих срезах")
        else:
            self.overlay_check.setToolTip("Выберите карту сегментации")
        self.opacity.setEnabled(self.overlay_check.isChecked())

    def _overlay_toggled(self, checked):
        self._show_overlay = checked
        self.opacity.setEnabled(checked)
        if self.isVisible():
            self._refresh.start(0)

    def _opacity_changed(self, value):
        self.opacity_label.setText(f"{value} %")
        self.refresh()

    def refresh(self):
        overlay = self.slices.overlay
        for plane, slider in self.sliders.items():
            axis = PLANE_AXES[plane]
            slider.blockSignals(True)
            slider.setRange(0, overlay.reference.GetSize()[axis] - 1 if overlay else 0)
            slider.setEnabled(overlay is not None and slider.maximum() > 0)
            if overlay:
                index = self.slices.index(plane)
                slider.setValue(index)
                mm = overlay.reference.GetOrigin()[axis] + index * overlay.reference.GetSpacing()[axis]
                self.labels[plane].setText(f"{mm:.1f} мм")
            else:
                self.labels[plane].setText("—")
            slider.blockSignals(False)
        if self.isVisible():
            self._refresh.start(0)

    def showEvent(self, event):  # noqa: N802
        super().showEvent(event)
        self.refresh()

    def _paint_slices(self):
        overlay = self.slices.overlay
        source = self.source.currentData() if self.overlay_check.isChecked() else "mri"
        for plane, view in self.images.items():
            view.crosshair = None
            if overlay is None:
                view.image = QImage()
                view.update()
                continue
            axis = PLANE_AXES[plane]
            column, row = _DISPLAY_AXES[plane]
            size = overlay.reference.GetSize()
            spacing = overlay.reference.GetSpacing()
            index = self.slices.index(plane)
            pixels = overlay.colors(axis, index, source=source,
                                    opacity=self.opacity.value() / 100, visible_only=False)
            pixels = np.squeeze(pixels, axis=2 - axis)
            if plane != "axial":
                pixels = np.ascontiguousarray(pixels[::-1])
            height, width = pixels.shape[:2]
            view.image = QImage(pixels.data, width, height, pixels.strides[0],
                                QImage.Format_RGB888).copy()
            view.physical_size = (size[column] * spacing[column], size[row] * spacing[row])
            if self.crosshair is not None:
                x = (self.crosshair[column] + 0.5) / size[column]
                y = (self.crosshair[row] + 0.5) / size[row]
                view.crosshair = x, y if plane == "axial" else 1 - y
            view.update()

    def _select_pixel(self, plane, uv):
        if self.slices.overlay is None:
            return
        reference = self.slices.overlay.reference
        size = reference.GetSize()
        axis = PLANE_AXES[plane]
        column, row = _DISPLAY_AXES[plane]
        u, v = uv
        index = [0, 0, 0]
        index[axis] = self.slices.index(plane)
        index[column] = min(size[column] - 1, int(u * size[column]))
        pixel_row = min(size[row] - 1, int(v * size[row]))
        index[row] = pixel_row if plane == "axial" else size[row] - 1 - pixel_row
        self.point_selected.emit(reference.TransformIndexToPhysicalPoint(index))
