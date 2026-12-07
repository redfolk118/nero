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

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor  # noqa: E402
from PySide6.QtWidgets import QApplication, QColorDialog  # noqa: E402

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


def test_view_preset_button_moves_the_camera(window):
    """The button has to pass itself to the slot, not the check state."""
    camera = window.viewer.scene.renderer.GetActiveCamera()
    before = tuple(camera.GetPosition())

    window.camera_actions["front"].trigger()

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
    window.anatomy_panel.select_structure("skin")

    monkeypatch.setattr(
        QColorDialog, "getColor", staticmethod(lambda *args, **kwargs: QColor(0, 255, 0))
    )
    window.anatomy_panel._on_color_clicked()

    assert structure.color == (0.0, 1.0, 0.0)
    item = window.anatomy_panel.tree.currentItem()
    assert item.data(0, Qt.DecorationRole).green() > 200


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


def test_modes_keep_camera_slices_and_structure_state(window):
    import SimpleITK as sitk

    image = sitk.Image([16, 20, 24], sitk.sitkFloat32)
    image.SetSpacing((1.5, 2.0, 3.0))
    image.SetOrigin((-11.0, -21.0, -36.0))
    window.viewer.slices.set_volume(image)
    window._refresh_slice_sliders()
    skin = Structure("skin", StructureKind.SKIN, opacity=0.45)
    skull = Structure("skull", StructureKind.SKULL, visible=False)
    window.project.structures.extend([skin, skull])
    window._refresh_anatomy_panel()
    window.anatomy_panel.select_structure("skin")
    window.viewer.zoom(1.3)
    camera = window.viewer.scene.renderer.GetActiveCamera()
    state = camera.GetPosition(), camera.GetViewAngle()

    window._on_mri_point((1.0, -3.0, 12.0))
    assert tuple(window.viewer.scene._point.GetPosition()) == (1.0, -3.0, 12.0)
    assert window.mri_view.crosshair == (8, 9, 16)
    assert [window.slice_sliders[p].value() for p in ("axial", "coronal", "sagittal")] == [16, 9, 8]

    for mode in ("mri", "joint", "3d"):
        window.view_mode_combo.setCurrentIndex(window.view_mode_combo.findData(mode))
    assert state == (camera.GetPosition(), camera.GetViewAngle())
    assert skin.visible and not skull.visible and skin.opacity == 0.45
    assert window.anatomy_panel.tree.currentItem().data(0, Qt.UserRole) == "skin"
    assert window.viewer.slices.position("axial") == 12.0


def test_cut_moves_one_shared_plane_and_shows_label_pixels(window, tmp_path):
    import SimpleITK as sitk

    array = np.zeros((10, 12, 14), dtype=np.uint8)
    array[2:8, 2:10, 2:12] = 4
    array[3:7, 4:8, 4:10] = 2
    labels = sitk.GetImageFromArray(array)
    path = tmp_path / "charm.nii.gz"
    sitk.WriteImage(labels, str(path))
    skull = Structure("skull", StructureKind.SKULL, color=(1.0, 0.9, 0.7))
    gray = Structure("gray_matter", StructureKind.GRAY_MATTER, color=(0.8, 0.3, 0.4))
    window.viewer.slices.set_volume(labels, {"charm_tissues": str(path)}, [skull, gray])
    window.viewer.add_surface("skull", _ellipsoid_surface())
    window.clip_action.setChecked(True)

    scene = window.viewer.scene
    actors = list(scene.structure_actors.values())
    assert all(actor.GetMapper().GetNumberOfClippingPlanes() == 1 for actor in actors)
    assert scene._section.GetVisibility()
    window.clip_direction.setCurrentIndex(window.clip_direction.findData("sagittal"))
    window.clip_slider.setValue(6)
    assert scene._clip_plane.GetOrigin() == (6.0, 0.0, 0.0)
    assert scene._clip_plane.GetNormal() == (1.0, 0.0, 0.0)
    assert "6.0" in window.clip_mm.text()
    section = scene._section.GetInput()
    assert section.GetDimensions() == (1, 12, 10)
    assert section.GetScalarComponentAsDouble(0, 6, 5, 0) == 204
    assert section.GetScalarComponentAsDouble(0, 0, 0, 3) == 0
    window.clip_reverse.setChecked(True)
    assert scene._clip_plane.GetNormal() == (-1.0, 0.0, 0.0)

    window.clip_action.setChecked(False)
    assert all(actor.GetMapper().GetNumberOfClippingPlanes() == 0 for actor in actors)
    assert not scene._section.GetVisibility()
    np.testing.assert_array_equal(sitk.GetArrayFromImage(sitk.ReadImage(str(path))), array)


def test_group_visibility_and_isolation_preserve_layer_settings(window):
    cortex = Structure("fs_label_1001", StructureKind.ANATOMICAL_REGION, visible=False,
                       mask_key="fs_aparc_aseg", label_value=1001, display_name="ctx-lh-bankssts")
    skin = Structure("skin", StructureKind.SKIN)
    window.project.structures.extend([skin, cortex])
    window._refresh_anatomy_panel()
    window.viewer.add_surface(cortex.key, _ellipsoid_surface(), visible=False)
    panel = window.anatomy_panel
    panel.select_structure(cortex.key)
    leaf = panel.tree.currentItem()
    assert leaf.parent().text(0) == "Левое полушарие"
    assert leaf.text(1) == "FreeSurfer"
    panel.isolate_button.setChecked(True)
    assert not window.viewer.scene.structure_actors["skin"].GetVisibility()
    assert window.viewer.scene.structure_actors[cortex.key].GetVisibility()
    assert skin.visible and not cortex.visible
    panel.isolate_button.setChecked(False)
    assert window.viewer.scene.structure_actors["skin"].GetVisibility()
    assert not window.viewer.scene.structure_actors[cortex.key].GetVisibility()

    leaf.parent().setCheckState(0, Qt.Checked)
    assert cortex.visible
    panel.search.setText("bankssts")
    assert not leaf.isHidden()
    assert panel._items["skin"].isHidden()


def test_mri_atlas_choice_and_overlay_opacity(qt_app, tmp_path):
    import SimpleITK as sitk
    from vtkmodules.vtkRenderingCore import vtkRenderer

    from neuromap3d.app.widgets.mri_view import MRIView
    from neuromap3d.visualization.slicing import SliceController

    raw = np.tile(np.arange(16, dtype=np.float32), (8, 10, 1))
    image = sitk.GetImageFromArray(raw)
    charm = sitk.GetImageFromArray(np.full(raw.shape, 2, dtype=np.uint8))
    fs = sitk.GetImageFromArray(np.full(raw.shape, 1001, dtype=np.uint16))
    paths = {}
    for key, labels in (("charm_tissues", charm), ("fs_aparc_aseg", fs)):
        path = tmp_path / f"{key}.nii.gz"
        sitk.WriteImage(labels, str(path))
        paths[key] = str(path)
    structures = [
        Structure("gray_matter", StructureKind.GRAY_MATTER, color=(1.0, 0.0, 0.0)),
        Structure("fs_label_1001", StructureKind.ANATOMICAL_REGION, color=(0.0, 1.0, 0.0),
                  mask_key="fs_aparc_aseg", label_value=1001, visible=False),
    ]
    slices = SliceController(vtkRenderer())
    slices.set_volume(image, paths, structures)
    view = MRIView(slices)
    view.resize(600, 450)
    view.show()
    qt_app.processEvents()
    assert {view.source.itemData(i) for i in range(view.source.count())} == {
        "mri", "charm_tissues", "freesurfer"
    }

    def pixel(source, opacity):
        view.source.setCurrentIndex(view.source.findData(source))
        view.opacity.setValue(opacity)
        qt_app.processEvents()
        return view.images["axial"].image.pixelColor(5, 5)

    gray = pixel("mri", 100)
    assert gray.red() == gray.green() == gray.blue()
    assert pixel("charm_tissues", 0) == gray
    assert pixel("charm_tissues", 100) == QColor(255, 0, 0)
    assert pixel("freesurfer", 100) == QColor(0, 255, 0)

    slices.set_position("axial", 3)
    view.crosshair = (5, 5, 3)
    view.refresh()
    qt_app.processEvents()
    view.grab()
    axial = view.images["axial"]
    crosshair = axial.crosshair
    image_rect = axial.image_rect
    positions = {plane: slider.value() for plane, slider in view.sliders.items()}
    assert view.overlay_check.isEnabled()
    view.overlay_check.click()
    qt_app.processEvents()
    view.grab()
    assert axial.image.pixelColor(5, 5) == gray
    assert view.source.currentData() == "freesurfer"
    assert view.opacity.value() == 100
    assert not view.opacity.isEnabled()
    assert axial.crosshair == crosshair
    assert axial.image_rect == image_rect
    assert {plane: slider.value() for plane, slider in view.sliders.items()} == positions

    view.overlay_check.click()
    qt_app.processEvents()
    assert axial.image.pixelColor(5, 5) == QColor(0, 255, 0)
    assert view.opacity.isEnabled()

    view.overlay_check.click()
    slices.overlay.has_mri = False
    view.update_volume()
    assert not view.overlay_check.isEnabled()
    assert view.overlay_check.isChecked()
    qt_app.processEvents()
    assert axial.image.pixelColor(5, 5) == QColor(0, 255, 0)
    view.close()
