"""Visual control of the segmentation masks.

Before the final model is built, the user can look at the masks directly on
the MRI in the three anatomical projections.  The proposed plane of the cut
of the neck is shown on all of them, and it can be moved manually.  Every
change is written into the history of the project.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import SimpleITK as sitk
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QStyle,
    QVBoxLayout,
    QWidget,
)

__all__ = ["SegmentationReviewDialog", "MaskSliceView", "STRUCTURE_COLORS"]

#: Colour of the structures in the overlay.
STRUCTURE_COLORS: dict[str, tuple[int, int, int]] = {
    "skin": (217, 184, 158),
    "skull": (235, 230, 204),
    "brain": (204, 158, 163),
    "cerebrum": (199, 153, 158),
    "gray_matter": (184, 141, 141),
    "white_matter": (230, 217, 199),
    "cerebellum": (166, 191, 158),
    "brainstem": (204, 166, 140),
    "spinal_cord": (191, 140, 115),
    "csf": (153, 204, 230),
    "dura": (217, 140, 140),
    "arachnoid": (204, 204, 242),
    "pia": (242, 191, 217),
}


@dataclass(frozen=True)
class _SlicePlane:
    """One anatomical projection of an axis aligned volume ``[z, y, x]``."""

    name: str
    label: str
    #: The axis of the array that is constant in this projection.
    axis: int
    #: True when the projection shows the superior direction as the row axis.
    vertical_is_superior: bool


#: The three anatomical projections.
PLANES: tuple[_SlicePlane, ...] = (
    _SlicePlane("axial", "Аксиальный", axis=0, vertical_is_superior=False),
    _SlicePlane("sagittal", "Сагиттальный", axis=2, vertical_is_superior=True),
    _SlicePlane("coronal", "Корональный", axis=1, vertical_is_superior=True),
)


def _axis_aligned(image: sitk.Image) -> sitk.Image:
    """Resample a volume into an axis aligned RAS grid (geometry preserved)."""
    from ...visualization.slicing import _axis_aligned_image

    return _axis_aligned_image(image)


class MaskSliceView(QWidget):
    """One anatomical projection of the MRI with the mask overlay."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(160, 160)
        self._image: np.ndarray | None = None
        self._caption = ""
        self._cut_position: float | None = None
        self._cut_is_axial = False
        self._cut_fraction: float | None = None

    # -- data ------------------------------------------------------------
    def set_slice(
        self,
        image: np.ndarray,
        caption: str,
        *,
        cut_position: float | None = None,
        cut_is_axial: bool = False,
        cut_fraction: float | None = None,
    ) -> None:
        self._image = image
        self._caption = caption
        self._cut_position = cut_position
        self._cut_is_axial = cut_is_axial
        self._cut_fraction = cut_fraction
        self.update()

    # -- painting --------------------------------------------------------
    def paintEvent(self, event) -> None:  # noqa: N802 - Qt naming
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(24, 24, 28))
        if self._image is None:
            painter.setPen(QColor(180, 180, 180))
            painter.drawText(self.rect(), Qt.AlignCenter, "нет данных")
            return

        rgb = self._to_rgb(self._image)
        height, width = rgb.shape[:2]
        image = QImage(rgb.data, width, height, 3 * width, QImage.Format_RGB888).copy()
        pixmap = QPixmap.fromImage(image)

        target = self.rect().adjusted(4, 4, -4, -28)
        scaled = pixmap.scaled(
            target.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        offset_x = target.x() + (target.width() - scaled.width()) // 2
        offset_y = target.y() + (target.height() - scaled.height()) // 2
        painter.drawPixmap(offset_x, offset_y, scaled)

        # The proposed plane of the cut of the neck.
        if self._cut_position is not None:
            pen = QPen(QColor(255, 120, 40))
            pen.setWidth(2)
            painter.setPen(pen)
            if self._cut_is_axial:
                # The plane is perpendicular to the view: it is the slice
                # itself and is marked with a frame.
                painter.drawRect(offset_x, offset_y, scaled.width(), scaled.height())
            elif self._cut_fraction is not None:
                # The plane is parallel to the view: it is a horizontal line.
                y = offset_y + int(self._cut_fraction * scaled.height())
                painter.drawLine(offset_x, y, offset_x + scaled.width(), y)

        painter.setPen(QColor(210, 210, 210))
        painter.drawText(
            self.rect().adjusted(6, 0, -6, -4),
            Qt.AlignLeft | Qt.AlignBottom,
            self._caption,
        )

    @staticmethod
    def _to_rgb(image: np.ndarray) -> np.ndarray:
        data = image.astype(np.float32)
        finite = data[np.isfinite(data)]
        if finite.size:
            low, high = np.percentile(finite, [1, 99])
            if high <= low:
                low, high = float(finite.min()), float(finite.max()) or 1.0
        else:
            low, high = 0.0, 1.0
        scaled = np.clip((data - low) / max(high - low, 1e-6), 0.0, 1.0)
        grey = (scaled * 255).astype(np.uint8)
        return np.dstack([grey, grey, grey])


class SegmentationReviewDialog(QDialog):
    """Shows the masks on the MRI and allows the manual correction of the cut."""

    def __init__(
        self,
        image: sitk.Image,
        masks: dict[str, sitk.Image],
        parent: QWidget | None = None,
        *,
        cut_position_mm: float | None = None,
        cut_range_mm: tuple[float, float] | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Проверка сегментации на МРТ")
        available = self.screen().availableGeometry()
        title_height = self.style().pixelMetric(QStyle.PixelMetric.PM_TitleBarHeight)
        self.resize(
            min(1040, available.width() - 16),
            min(740, available.height() - title_height - 16),
        )

        self._image = image
        self._masks = masks
        self._aligned = _axis_aligned(image)
        self._cut_position_mm = cut_position_mm
        self._cut_range = cut_range_mm or (0.0, 0.0)
        self._accepted_cut_mm: float | None = None

        layout = QVBoxLayout(self)

        grid = QGridLayout()
        self.views: dict[str, MaskSliceView] = {}
        for index, plane in enumerate(PLANES):
            view = MaskSliceView()
            self.views[plane.name] = view
            grid.addWidget(view, index // 2, index % 2)
        layout.addLayout(grid, 1)

        controls = QHBoxLayout()
        controls.addWidget(QLabel("Плоскость отсечения шеи:"))
        self.cut_slider = QSlider(Qt.Horizontal)
        self.cut_slider.setMinimum(0)
        self.cut_slider.setMaximum(1000)
        if cut_position_mm is not None and self._cut_range[1] > self._cut_range[0]:
            span = self._cut_range[1] - self._cut_range[0]
            value = int(1000 * (cut_position_mm - self._cut_range[0]) / span)
            self.cut_slider.setValue(max(0, min(1000, value)))
        self.cut_slider.valueChanged.connect(self._on_cut_changed)
        self.cut_slider.setEnabled(cut_position_mm is not None)
        controls.addWidget(self.cut_slider, 1)

        self.cut_label = QLabel("—")
        self.cut_label.setMinimumWidth(190)
        controls.addWidget(self.cut_label)
        layout.addLayout(controls)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        apply_button = QPushButton("Применить границу")
        apply_button.clicked.connect(self._on_apply)
        buttons.addWidget(apply_button)

        close_button = QPushButton("Закрыть")
        close_button.clicked.connect(self.reject)
        buttons.addWidget(close_button)
        layout.addLayout(buttons)

        self._refresh_views()

    # -- the views -------------------------------------------------------
    def _on_cut_changed(self, value: int) -> None:
        low, high = self._cut_range
        self._cut_position_mm = low + (high - low) * value / 1000.0
        self._refresh_views()

    def _refresh_views(self) -> None:
        volume = sitk.GetArrayFromImage(self._aligned).astype(np.float32)
        spacing = np.asarray(self._aligned.GetSpacing(), dtype=float)[::-1]
        origin = np.asarray(self._aligned.GetOrigin(), dtype=float)

        overlay_volume = np.zeros(volume.shape + (3,), dtype=np.uint8)
        for key, mask in self._masks.items():
            if mask is None:
                continue
            aligned = self._align_mask(mask)
            colour = np.asarray(
                STRUCTURE_COLORS.get(key, (200, 200, 200)), dtype=np.uint8
            )
            overlay_volume[aligned] = colour

        z_low = float(origin[2])
        z_high = float(origin[2] + spacing[2] * (volume.shape[0] - 1))

        for plane in PLANES:
            index = self._slice_index(plane)
            grey = self._take(volume, plane, index)
            overlay = self._take(overlay_volume, plane, index)

            # The overlay is blended with a transparency of 45 %.
            rgb = np.dstack([grey, grey, grey]).astype(np.float32)
            has_overlay = overlay.any(axis=2)
            rgb[has_overlay] = (
                0.55 * rgb[has_overlay] + 0.45 * overlay[has_overlay]
            )

            fraction = None
            if self._cut_position_mm is not None and plane.vertical_is_superior:
                # The row axis is the superior direction and is flipped, so the
                # plane is drawn from the top of the image.
                fraction = float(
                    np.clip(
                        (z_high - self._cut_position_mm) / max(z_high - z_low, 1e-6),
                        0.0,
                        1.0,
                    )
                )

            self.views[plane.name].set_slice(
                rgb.astype(np.uint8),
                f"{plane.label}: {self._caption_for(plane, index)}",
                cut_position=self._cut_position_mm,
                cut_is_axial=plane.axis == 0,
                cut_fraction=fraction,
            )

        if self._cut_position_mm is None:
            self.cut_label.setText("граница не определена")
        else:
            self.cut_label.setText(f"{self._cut_position_mm:.1f} мм (scanner RAS z)")

    def _caption_for(self, plane: _SlicePlane, index: int) -> str:
        spacing = np.asarray(self._aligned.GetSpacing(), dtype=float)[::-1]
        origin = np.asarray(self._aligned.GetOrigin(), dtype=float)
        # The physical axis of the array axis (the array is [z, y, x]).
        physical_axis = 2 - plane.axis
        position = float(origin[physical_axis] + index * spacing[plane.axis])
        return f"позиция {position:.1f} мм"

    def _slice_index(self, plane: _SlicePlane) -> int:
        """Index of the slice that is shown, in the middle of the volume."""
        shape = sitk.GetArrayViewFromImage(self._aligned).shape
        return shape[plane.axis] // 2

    def _take(self, volume: np.ndarray, plane: _SlicePlane, index: int) -> np.ndarray:
        """Take the slice of a volume in the given projection.

        The row axis is flipped in the projections that show the superior
        direction, so that the superior side is at the top of the image.
        """
        slices = [slice(None)] * volume.ndim
        slices[plane.axis] = index
        taken = volume[tuple(slices)]
        if plane.vertical_is_superior:
            # The row axis of the taken slice is the first axis.
            taken = np.flip(taken, axis=0)
        return taken

    def _align_mask(self, mask: sitk.Image) -> np.ndarray:
        """Resample a mask onto the axis aligned grid of the volume."""
        if mask.GetSize() == self._aligned.GetSize() and np.allclose(
            np.asarray(mask.GetOrigin()), np.asarray(self._aligned.GetOrigin())
        ):
            return sitk.GetArrayFromImage(mask) > 0
        resampler = sitk.ResampleImageFilter()
        resampler.SetReferenceImage(self._aligned)
        resampler.SetInterpolator(sitk.sitkNearestNeighbor)
        resampler.SetDefaultPixelValue(0)
        return sitk.GetArrayFromImage(resampler.Execute(mask)) > 0

    # -- the result ------------------------------------------------------
    def _on_apply(self) -> None:
        self._accepted_cut_mm = self._cut_position_mm
        self.accept()

    @property
    def accepted_cut_mm(self) -> float | None:
        """The manually chosen position of the cut (millimetres)."""
        return self._accepted_cut_mm
