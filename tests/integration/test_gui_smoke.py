"""Smoke test of the graphical interface.

The test runs with the offscreen Qt platform, so it can be executed on a
build machine without a display.
"""

from __future__ import annotations

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication  # noqa: E402

from neuromap3d.app.windows.main_window import MainWindow  # noqa: E402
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


def test_view_actions_exist(qt_app):
    window = MainWindow(AppConfig())
    names = [action.text() for action in window.toolbar.actions() if action.text()]
    assert "Новый проект" in names
    assert "Импорт МРТ…" in names
    assert "Экспорт…" in names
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
