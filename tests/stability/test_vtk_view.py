"""The 3D view.

Since the scene is rendered offscreen, the view can be tested on every
platform — including a build machine without a display.  The test also checks
that the application survives a modal dialog, which is the situation that
deadlocked the native OpenGL widget.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]


def _surface():
    import numpy as np

    from neuromap3d.reconstruction.surface_processing import Surface

    n_u, n_v = 30, 22
    u = np.linspace(0, np.pi, n_u)
    v = np.linspace(0, 2 * np.pi, n_v)
    uu, vv = np.meshgrid(u, v, indexing="ij")
    x = 70.0 * np.sin(uu) * np.cos(vv)
    y = 90.0 * np.cos(uu)
    z = 80.0 * np.sin(uu) * np.sin(vv)
    vertices = np.stack([x.ravel(), y.ravel(), z.ravel()], axis=1)

    faces = []
    for i in range(n_u - 1):
        for j in range(n_v - 1):
            a = i * n_v + j
            b = a + n_v
            faces.append([a, b, b + 1])
            faces.append([a, b + 1, a + 1])
    return Surface(
        vertices=vertices, faces=np.array(faces), color=(0.8, 0.7, 0.6), opacity=0.5
    )


def test_the_scene_renders_a_real_image(qt_app):
    """The offscreen renderer must produce pixels, not an empty buffer."""
    from neuromap3d.app.widgets.viewer import ViewerWidget

    viewer = ViewerWidget()
    assert viewer.available, viewer._render_error

    viewer.add_surface("skin", _surface(), opacity=0.5)
    viewer.resize(320, 240)
    viewer._do_render()

    assert viewer._image is not None
    # The widget has a minimum size, so the actual size is used.
    assert viewer._image.width() == viewer.width()
    assert viewer._image.height() == viewer.height()
    assert viewer._image.width() >= 16

    # The image must not be uniformly black: something has to be visible.
    array = viewer._image.bits().tobytes()
    assert any(byte != 0 for byte in array[: 320 * 4 * 4])


def test_the_camera_presets_work(qt_app):
    from neuromap3d.app.widgets.viewer import ViewerWidget

    viewer = ViewerWidget()
    viewer.add_surface("skin", _surface(), opacity=0.5)
    viewer.reset_camera()

    positions = []
    for preset in ("front", "back", "left", "right", "top", "bottom"):
        viewer.set_view(preset)
        positions.append(tuple(viewer.scene.renderer.GetActiveCamera().GetPosition()))
    assert len(set(positions)) == len(positions)


def test_an_electrode_can_be_picked(qt_app):
    """The pick must find the electrode that is displayed."""
    import numpy as np

    from neuromap3d.app.widgets.viewer import ViewerWidget
    from neuromap3d.core.project import Electrode

    viewer = ViewerWidget()
    viewer.add_surface("skin", _surface(), opacity=0.5)
    viewer.add_electrode(Electrode(name="Cz", position=np.array([0.0, 0.0, 85.0])))
    viewer.reset_camera()
    viewer._do_render()

    renderer = viewer.scene.renderer
    renderer.SetWorldPoint(0.0, 0.0, 85.0, 1.0)
    renderer.WorldToDisplay()
    dx, dy, _ = renderer.GetDisplayPoint()

    # The surface is in front of the electrode, so it is hidden for the check.
    viewer.set_surface_visibility("skin", False)
    viewer._do_render()
    renderer.SetWorldPoint(0.0, 0.0, 85.0, 1.0)
    renderer.WorldToDisplay()
    dx, dy, _ = renderer.GetDisplayPoint()

    assert viewer.scene.pick(int(dx), int(dy)) == ("electrode", "Cz")


def test_the_mouse_interaction_works(qt_app):
    """Dragging has to rotate the model, the wheel has to zoom."""
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtGui import QMouseEvent, QWheelEvent

    from neuromap3d.app.widgets.viewer import ViewerWidget

    viewer = ViewerWidget()
    viewer.add_surface("skin", _surface(), opacity=0.5)
    viewer.resize(640, 480)
    viewer.reset_camera()
    viewer._do_render()

    camera = viewer.scene.renderer.GetActiveCamera()
    before = tuple(camera.GetPosition())

    press = QMouseEvent(
        QMouseEvent.Type.MouseButtonPress,
        QPoint(300.0, 240.0),
        QPoint(300.0, 240.0),
        Qt.LeftButton,
        Qt.LeftButton,
        Qt.NoModifier,
    )
    viewer.mousePressEvent(press)
    move = QMouseEvent(
        QMouseEvent.Type.MouseMove,
        QPoint(380.0, 260.0),
        QPoint(380.0, 260.0),
        Qt.LeftButton,
        Qt.LeftButton,
        Qt.NoModifier,
    )
    viewer.mouseMoveEvent(move)
    viewer.mouseReleaseEvent(move)

    assert tuple(camera.GetPosition()) != before, "the model was not rotated"

    angle_before = camera.GetViewAngle()
    wheel = QWheelEvent(
        QPointF(300.0, 240.0),
        QPointF(300.0, 240.0),
        QPoint(0, 0),
        QPoint(0, 120),
        Qt.NoButton,
        Qt.NoModifier,
        Qt.NoScrollPhase,
        False,
    )
    viewer.wheelEvent(wheel)
    # Zoom changes the view angle of the camera, not its distance.
    assert camera.GetViewAngle() != angle_before, "the model was not zoomed"


def test_the_application_survives_a_modal_dialog(qt_app):
    """A modal dialog must not deadlock the application.

    This is the situation that killed the native OpenGL widget: the repaint
    of the OpenGL view during the modal session deadlocked the process.
    """
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QMessageBox

    from neuromap3d.app.windows.main_window import MainWindow
    from neuromap3d.core.configuration import AppConfig

    window = MainWindow(AppConfig())
    window.show()

    state = {"dismissed": False}

    def _dismiss():
        for widget in QApplication_top_level():
            if isinstance(widget, QMessageBox) and widget.isVisible():
                state["dismissed"] = True
                widget.close()
                return
        QTimer.singleShot(100, _dismiss)

    def _open():
        box = QMessageBox(window)
        box.setText("Проверка")
        box.setStandardButtons(QMessageBox.Ok)
        box.show()
        QTimer.singleShot(100, _dismiss)

    def QApplication_top_level():
        from PySide6.QtWidgets import QApplication

        return QApplication.topLevelWidgets()

    QTimer.singleShot(100, _open)

    deadline = time.monotonic() + 10
    while not state["dismissed"] and time.monotonic() < deadline:
        qt_app.processEvents()
        time.sleep(0.02)

    window.close()
    assert state["dismissed"], "the modal dialog blocked the application"


def test_the_application_starts_without_a_native_opengl_window():
    """The application has to start even where OpenGL views are unusable."""
    script = _ROOT / "tests" / "stability" / "native_check.py"
    env = dict(os.environ)
    env.pop("QT_QPA_PLATFORM", None)
    env["PYTHONPATH"] = str(_ROOT / "src")

    completed = subprocess.run(
        [sys.executable, str(script)],
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
    )

    assert "RESULT: ok" in completed.stdout, (
        f"the application did not start:\n{completed.stdout}\n{completed.stderr}"
    )
