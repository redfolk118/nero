"""The 3D viewer widget.

The scene is rendered offscreen and the resulting image is painted into a
plain Qt widget.

A native OpenGL view (``QVTKRenderWindowInteractor``) is deliberately *not*
used: on macOS the first repaint of such a view deadlocks the whole
application as soon as a native modal dialog is opened.  The deadlock happens
in ``-[NSView wantsBestResolutionOpenGLSurface]``, which asks dyld for the
image that contains an address while the lazy loader already holds its own
lock.  Rendering offscreen avoids the native context completely and has the
advantage that the view also works on machines without a display.
"""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QImage, QPainter, QPixmap
from PySide6.QtWidgets import QSizePolicy, QWidget

from ...core.project import Electrode
from ...reconstruction.surface_processing import Surface
from ...visualization.scene_3d import Scene3D
from ...visualization.slicing import SliceController

__all__ = ["ViewerWidget"]

#: A drag shorter than this many pixels counts as a click, not a drag.
_CLICK_THRESHOLD = 4


class ViewerWidget(QWidget):
    """Interactive 3D view of the anatomical model and the electrodes."""

    electrode_picked = Signal(str)
    electrode_moved = Signal(str, object)
    landmark_picked = Signal(str)
    empty_clicked = Signal()
    camera_changed = Signal()
    anatomy_picked = Signal(str, object)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.scene = Scene3D()
        self.slices = SliceController(self.scene.renderer)
        self.setMinimumSize(280, 220)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)

        self._image: QImage | None = None
        self._render_error: str | None = None
        self._drag_state: dict | None = None
        self._edit_electrodes = False
        self._pick_landmarks = False

        # All render requests of an event loop turn are merged into one.
        self._render_timer = QTimer(self)
        self._render_timer.setSingleShot(True)
        self._render_timer.setInterval(0)
        self._render_timer.timeout.connect(self._render_if_visible)

        self._check_renderer()

    # -- capability check -------------------------------------------------
    def _check_renderer(self) -> None:
        """Verify that the offscreen renderer works on this machine."""
        try:
            self.scene.set_viewport_size(64, 64)
            self.scene.render()
        except Exception as exc:  # noqa: BLE001 - depends on the graphics stack
            self._render_error = f"{type(exc).__name__}: {exc}"

    @property
    def available(self) -> bool:
        """True when the scene can be rendered."""
        return self._render_error is None

    # -- rendering -------------------------------------------------------
    def render(self) -> None:
        """Request a new frame (the actual rendering happens once)."""
        if self._render_error is not None:
            return
        self._render_timer.start(0)

    def _render_if_visible(self) -> None:
        if self.isVisible():
            self._do_render()

    def _do_render(self) -> None:
        if self._render_error is not None:
            return
        ratio = float(self.devicePixelRatioF() or 1.0)
        if self._drag_state and self._drag_state["moved"]:
            ratio = min(ratio, 1.0)
        width = max(int(self.width() * ratio), 16)
        height = max(int(self.height() * ratio), 16)
        try:
            self.scene.set_viewport_size(width, height)
            array = self.scene.render_to_array()
        except Exception as exc:  # noqa: BLE001
            self._render_error = f"{type(exc).__name__}: {exc}"
            self.update()
            return

        if array.size == 0:
            self._image = None
        else:
            image = QImage(
                array.data, array.shape[1], array.shape[0], QImage.Format_RGBA8888
            )
            # The array is a temporary, the copy makes the image independent.
            self._image = image.copy()
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt naming
        painter = QPainter(self)
        painter.fillRect(self.rect(), Qt.black)
        if self._image is not None:
            painter.drawPixmap(self.rect(), QPixmap.fromImage(self._image))
        elif self._render_error is not None:
            painter.setPen(Qt.white)
            painter.drawText(
                self.rect(),
                Qt.AlignCenter,
                "3D-вид недоступен.\n" + self._render_error,
            )

    # -- content ---------------------------------------------------------
    def add_surface(
        self,
        key: str,
        surface: Surface,
        color=None,
        opacity: float = 1.0,
        visible: bool = True,
    ) -> None:
        self.scene.add_surface(key, surface, color=color, opacity=opacity, visible=visible)
        self.render()

    def remove_surface(self, key: str) -> None:
        self.scene.remove_surface(key)
        self.render()

    def set_surface_visibility(self, key: str, visible: bool) -> None:
        self.scene.set_surface_visibility(key, visible)
        self.render()

    def set_surface_opacity(self, key: str, opacity: float) -> None:
        self.scene.set_surface_opacity(key, opacity)
        self.render()

    def set_surface_color(self, key: str, color) -> None:
        self.scene.set_surface_color(key, color)
        self.render()

    def add_electrode(self, electrode: Electrode, color=None, visible: bool = True) -> None:
        self.scene.add_electrode(
            electrode.name, electrode.position, color=color, visible=visible
        )
        self.render()

    def update_electrode(self, electrode: Electrode) -> None:
        self.scene.update_electrode_position(electrode.name, electrode.position)
        self.render()

    def set_electrode_visible(self, name: str, visible: bool) -> None:
        self.scene.set_electrode_visible(name, visible)
        self.render()

    def set_selected_electrode(self, name: str | None) -> None:
        """Highlight the selected electrode on the model."""
        self.scene.set_selected_electrode(name)
        self.render()

    def set_labels_visible(self, visible: bool) -> None:
        self.scene.set_labels_visible(visible)
        self.render()

    def add_landmark(self, name: str, position) -> None:
        self.scene.add_landmark(name, position)
        self.render()

    def clear_landmarks(self) -> None:
        self.scene.clear_landmarks()
        self.render()

    # -- camera ------------------------------------------------------------
    def reset_camera(self) -> None:
        self.scene.reset_camera()
        self.render()
        self.camera_changed.emit()

    def set_view(self, preset: str) -> None:
        self.scene.set_view(preset)
        self.render()
        self.camera_changed.emit()

    def zoom(self, factor: float) -> None:
        """Change the magnification of the model."""
        self.scene.zoom(factor)
        self.render()
        self.camera_changed.emit()

    def zoom_factor(self) -> float:
        """Current magnification relative to the reset view."""
        return self.scene.zoom_factor()

    # -- interaction -------------------------------------------------------
    def set_edit_electrodes(self, enabled: bool) -> None:
        """Enable the drag & drop editing of the electrodes."""
        self._edit_electrodes = bool(enabled)

    def set_pick_landmarks(self, enabled: bool) -> None:
        """Enable the selection of the anatomical landmarks."""
        self._pick_landmarks = bool(enabled)

    def _render_coordinates(self, x: int, y: int) -> tuple[int, int]:
        """Convert widget coordinates into render window coordinates."""
        ratio = float(self.devicePixelRatioF() or 1.0)
        width, height = self.scene.render_window.GetSize()
        if self.width() > 0 and self.height() > 0:
            scale_x = width / float(self.width())
            scale_y = height / float(self.height())
        else:  # pragma: no cover - the widget always has a size when shown
            scale_x = scale_y = ratio
        render_x = max(0, min(width - 1, int(x * scale_x)))
        render_y = max(0, min(height - 1, height - 1 - int(y * scale_y)))
        return render_x, render_y

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt naming
        if event.button() == Qt.RightButton:
            position = event.position()
            self._drag_state = {
                "start": (int(position.x()), int(position.y())),
                "last": (int(position.x()), int(position.y())),
                "moved": False,
                "picked": None,
                "button": "pan",
            }
            return
        if event.button() != Qt.LeftButton:
            return
        position = event.position()
        x, y = int(position.x()), int(position.y())
        render_x, render_y = self._render_coordinates(x, y)

        picked = self.scene.pick(render_x, render_y)
        self._drag_state = {
            "start": (x, y),
            "last": (x, y),
            "moved": False,
            "picked": picked,
            "button": "rotate",
        }

        if picked and picked[0] == "electrode":
            self.electrode_picked.emit(picked[1])

        if self._pick_landmarks:
            landmark = self._landmark_at(render_x, render_y)
            if landmark is not None:
                self.landmark_picked.emit(landmark)
                self._drag_state = None

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 - Qt naming
        if not self._drag_state:
            return
        position = event.position()
        x, y = int(position.x()), int(position.y())
        last_x, last_y = self._drag_state["last"]

        if abs(x - self._drag_state["start"][0]) > _CLICK_THRESHOLD or abs(
            y - self._drag_state["start"][1]
        ) > _CLICK_THRESHOLD:
            self._drag_state["moved"] = True

        if self._drag_state.get("button") == "pan":
            self.scene.pan(x - last_x, y - last_y)
            self.render()
            self.camera_changed.emit()
        else:
            picked = self._drag_state.get("picked")
            if (
                picked
                and picked[0] == "electrode"
                and self._edit_electrodes
                and self._drag_state["moved"]
            ):
                render_x, render_y = self._render_coordinates(x, y)
                world = self.scene.world_position(render_x, render_y)
                if np.all(np.isfinite(world)):
                    self.electrode_moved.emit(picked[1], world)
            elif self._drag_state["moved"]:
                self.scene.rotate(x - last_x, y - last_y)
                self.render()
                self.camera_changed.emit()

        self._drag_state["last"] = (x, y)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 - Qt naming
        if not self._drag_state:
            return
        if not self._drag_state["moved"] and self._drag_state.get("button") != "pan":
            position = event.position()
            render_x, render_y = self._render_coordinates(
                int(position.x()), int(position.y())
            )
            picked = self.scene.pick(render_x, render_y)
            if picked is None:
                self.empty_clicked.emit()
            elif picked[0] in {"structure", "section"}:
                key = picked[1]
                point = self.scene.pick_anatomy(render_x, render_y, key)
                if point is not None:
                    self.anatomy_picked.emit(key, point)
        self._drag_state = None
        self.render()

    def wheelEvent(self, event) -> None:  # noqa: N802 - Qt naming
        steps = event.angleDelta().y() / 120.0
        if not steps:
            return
        self.scene.zoom(1.1 ** steps)
        self.render()
        self.camera_changed.emit()

    def _landmark_at(self, x: int, y: int) -> str | None:
        import vtk

        picker = vtk.vtkPropPicker()
        picker.Pick(x, y, 0, self.scene.renderer)
        actor = picker.GetActor()
        if actor is None:
            return None
        for name, candidate in self.scene.landmark_actors.items():
            if candidate is actor:
                return name
        return None

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        self.render()

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt naming
        super().resizeEvent(event)
        self.render()

    def closeEvent(self, event) -> None:  # pragma: no cover - GUI lifecycle
        self._render_timer.stop()
        self._image = None
        self.scene.finalize()
        super().closeEvent(event)
