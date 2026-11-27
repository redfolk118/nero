"""Tests of the view controls of the main window.

The tests run with the offscreen Qt platform.  They cover the controls that
are wired to Qt signals: the view presets, the slice sliders and their
checkboxes, the colour of a structure, the highlight of the selected
electrode and the magnification.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("PySide6")

from PySide6.QtGui import QColor  # noqa: E402
from PySide6.QtWidgets import QApplication, QColorDialog, QPushButton  # noqa: E402

from neuromap3d.app.windows.main_window import MainWindow  # noqa: E402
from neuromap3d.core.configuration import AppConfig  # noqa: E402
from neuromap3d.core.project import Electrode, Structure, StructureKind  # noqa: E402
from neuromap3d.reconstruction.surface_processing import Surface  # noqa: E402


@pytest.fixture(scope="module")
def qt_app():
    app = QApplication.instance() or QApplication([])
    yield app


def _ellipsoid_surface() -> Surface:
    """A simple closed surface, enough to give the camera some bounds."""
    n = 24
    theta, phi = np.meshgrid(
        np.linspace(0.0, np.pi, n), np.linspace(0.0, 2 * np.pi, n), indexing="ij"
    )
    vertices = np.stack(
        [80 * np.sin(theta) * np.cos(phi), 100 * np.sin(theta) * np.sin(phi), 90 * np.cos(theta)],
        axis=-1,
    ).reshape(-1, 3)

    faces = []
    for i in range(n - 1):
        for j in range(n - 1):
            a = i * n + j
            b = (i + 1) * n + j
            c = (i + 1) * n + j + 1
            d = i * n + j + 1
            faces.append([a, b, c])
            faces.append([a, c, d])

    return Surface(
        vertices=vertices,
        faces=np.asarray(faces, dtype=int),
        color=(0.8, 0.7, 0.6),
        opacity=1.0,
        name="skin",
    )


@pytest.fixture()
def window(qt_app):
    win = MainWindow(AppConfig())
    win.new_project()
    win.viewer.add_surface("skin", _ellipsoid_surface())
    win.viewer.scene.reset_camera()
    yield win
    win.close()


def _view_button(window: MainWindow, preset: str) -> QPushButton:
    for button in window.findChildren(QPushButton):
        if button.property("viewPreset") == preset:
            return button
    raise AssertionError(f"the button of the view {preset!r} was not found")


def test_view_preset_button_moves_the_camera(window):
    """The button has to pass itself to the slot, not the check state."""
    camera = window.viewer.scene.renderer.GetActiveCamera()
    before = tuple(camera.GetPosition())

    _view_button(window, "front").click()

    assert tuple(camera.GetPosition()) != before


def test_slice_slider_moves_the_plane(window):
    """The slider has to pass its value to the slot."""
    import SimpleITK as sitk

    array = np.zeros((16, 16, 16), dtype=np.float32)
    array[4:12, 4:12, 4:12] = 1.0
    image = sitk.GetImageFromArray(array)
    image.SetSpacing((1.0, 1.0, 1.0))
    image.SetOrigin((-8.0, -8.0, -8.0))
    window.viewer.slices.set_volume(image)
    window._refresh_slice_sliders()

    before = window.viewer.slices.position("axial")
    window.slice_sliders["axial"].setValue(500)

    assert window.viewer.slices.position("axial") != before
    assert window.slice_labels["axial"].text() != "—"


def test_slice_checkbox_controls_the_visibility(window):
    import SimpleITK as sitk

    array = np.zeros((16, 16, 16), dtype=np.float32)
    array[4:12, 4:12, 4:12] = 1.0
    image = sitk.GetImageFromArray(array)
    image.SetSpacing((1.0, 1.0, 1.0))
    image.SetOrigin((-8.0, -8.0, -8.0))
    window.viewer.slices.set_volume(image)
    window._refresh_slice_sliders()

    window.slice_checks["sagittal"].setChecked(True)
    assert window.viewer.slices.is_visible("sagittal")

    window.slice_checks["sagittal"].setChecked(False)
    assert not window.viewer.slices.is_visible("sagittal")


def test_structure_colour_is_shown_in_the_panel(window, monkeypatch):
    structure = Structure(key="skin", kind=StructureKind.SKIN, color=(0.8, 0.7, 0.6))
    window.project.add_structure(structure)
    window._refresh_anatomy_panel()
    window.anatomy_panel.tree.setCurrentItem(window.anatomy_panel.tree.topLevelItem(0))

    monkeypatch.setattr(
        QColorDialog, "getColor", staticmethod(lambda *args, **kwargs: QColor(0, 255, 0))
    )
    window.anatomy_panel._on_color_clicked()

    assert structure.color == (0.0, 1.0, 0.0)
    item = window.anatomy_panel.tree.topLevelItem(0)
    assert item.foreground(0).color().green() > 200


def test_selected_electrode_is_highlighted(window):
    """The selection brightens the electrode but does not move or enlarge it."""
    electrode = Electrode(name="Cz", position=np.array([0.0, 0.0, 80.0]))
    window.project.add_electrode(electrode)
    window._refresh_electrodes()

    window._on_electrode_selected("Cz")
    actor = window.viewer.scene.electrode_actors["Cz"]
    # The electrode must stay on the scalp: no enlargement, no shift.
    assert actor.GetScale()[0] == pytest.approx(1.0)
    assert tuple(actor.GetPosition()) == pytest.approx((0.0, 0.0, 80.0))
    assert actor.GetProperty().GetAmbient() > 0.4

    window._on_empty_clicked()
    assert actor.GetScale()[0] == pytest.approx(1.0)
    assert actor.GetProperty().GetAmbient() == pytest.approx(0.15)


def test_zoom_buttons_change_the_magnification(window):
    assert window.viewer.zoom_factor() == pytest.approx(1.0, abs=0.01)

    window._on_zoom_in()
    assert window.viewer.zoom_factor() > 1.05

    window._on_zoom_out()
    assert window.viewer.zoom_factor() == pytest.approx(1.0, abs=0.05)

    window._on_zoom_in()
    window._on_reset_view()
    assert window.viewer.zoom_factor() == pytest.approx(1.0, abs=0.01)
    assert "Масштаб" in window.view_label.text()
