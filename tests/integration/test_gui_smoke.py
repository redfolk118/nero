"""Smoke test of the graphical interface.

The test runs with the offscreen Qt platform, so it can be executed on a
build machine without a display.
"""

from __future__ import annotations

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication, QDockWidget, QScrollArea, QToolButton  # noqa: E402

from neuromap3d.app.windows.main_window import MainWindow  # noqa: E402
from neuromap3d.app.widgets.viewer import ViewerWidget  # noqa: E402
from neuromap3d.core.configuration import AppConfig  # noqa: E402


@pytest.fixture(scope="module")
def qt_app():
    app = QApplication.instance() or QApplication([])
    yield app


def test_main_window_creates(qt_app):
    window = MainWindow(AppConfig())
    assert window.windowTitle() == "NeuroMap 3D"
    assert window.study_panel is not None
    assert window.anatomy_panel is not None
    assert window.viewer is not None
    assert window.toolbar is not None
    window.close()


def test_main_window_fits_a_small_display(qt_app, monkeypatch):
    # Window geometry can be tested without initializing the rendering context.
    monkeypatch.setattr(ViewerWidget, "_check_renderer", lambda self: None)
    monkeypatch.setattr(ViewerWidget, "_do_render", lambda self: None)
    config = AppConfig(window_geometry={"x": 5000, "y": 5000, "width": 1440, "height": 900})
    window = MainWindow(config)
    try:
        window.show()
        qt_app.processEvents()
        assert window.screen().availableGeometry().contains(window.frameGeometry())

        window.resize(800, 600)
        qt_app.processEvents()
        assert (window.width(), window.height()) == (800, 600)
        assert window.statusBar().isVisible()
        assert not window.findChild(QDockWidget, "bottom_dock")
        assert window.anatomy_dock.isVisible()
        window.view_mode_combo.setCurrentIndex(window.view_mode_combo.findData("joint"))
        qt_app.processEvents()
        assert window.viewer.isVisible() and window.mri_view.isVisible()
        assert (window.width(), window.height()) == (800, 600)
        window.anatomy_dock.toggleViewAction().trigger()
        assert not window.anatomy_dock.isVisible()
        study = window.findChild(QDockWidget, "study_dock")
        scroll = study.widget()
        assert isinstance(scroll, QScrollArea)
        assert not study.isVisible()
        study.toggleViewAction().trigger()
        qt_app.processEvents()
        assert study.isVisible()
        assert scroll.verticalScrollBar().maximum() > 0
        assert scroll.horizontalScrollBar().maximum() == 0
        study.toggleViewAction().trigger()
        assert not study.isVisible()
    finally:
        window.close()


def test_view_actions_exist(qt_app):
    window = MainWindow(AppConfig())
    names = [action.text() for action in window.toolbar.actions() if action.text()]
    assert {"Открыть проект…", "Сохранить проект", "Разрез", "Сброс камеры",
            "Настройки…", "Анатомия"} <= set(names)
    menus = [button.menu() for button in window.toolbar.findChildren(QToolButton) if button.menu()]
    assert any("Сегментация структур" in [action.text() for action in menu.actions()]
               for menu in menus)
    window.close()


def test_scene_manages_electrodes(qt_app):
    import numpy as np

    from neuromap3d.core.project import Electrode

    window = MainWindow(AppConfig())
    electrode = Electrode(name="Cz", position=np.array([0.0, 0.0, 80.0]))
    window.viewer.add_electrode(electrode)
    assert "Cz" in window.viewer.scene.electrode_actors
    window.viewer.scene.set_electrode_visible("Cz", False)
    assert not window.viewer.scene.electrode_actors["Cz"].GetVisibility()
    window.close()


def test_project_can_be_created_and_edited(qt_app):
    window = MainWindow(AppConfig())
    window.new_project()
    assert window.project is not None
    assert window.project.name == "Новый проект"
    window.close()
