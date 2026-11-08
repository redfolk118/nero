"""Regression tests for the defects found during the stability review.

Every test in this module guards one concrete defect: it must fail on the
unfixed code and pass after the fix.
"""

from __future__ import annotations

import gc
import inspect
from pathlib import Path

import numpy as np


# ---------------------------------------------------------------------------
# The 3D view must not use a native OpenGL window
# ---------------------------------------------------------------------------
def test_the_3d_view_does_not_use_a_native_opengl_widget(qt_app):
    """A native OpenGL view deadlocks the application on macOS.

    As soon as a native modal dialog is opened, the repaint of the OpenGL
    view ends up in ``-[NSView wantsBestResolutionOpenGLSurface]`` and
    deadlocks on the dyld loader lock.  The scene therefore has to render
    offscreen.
    """
    from neuromap3d.app.widgets.viewer import ViewerWidget

    viewer = ViewerWidget()

    assert not hasattr(viewer, "_vtk_widget"), (
        "the viewer must not embed a native OpenGL widget"
    )
    render_window = viewer.scene.render_window
    assert render_window.GetOffScreenRendering() == 1

    source = Path(inspect.getsourcefile(ViewerWidget)).read_text(encoding="utf-8")
    assert "QVTKRenderWindowInteractor" not in source.replace(
        "``QVTKRenderWindowInteractor``", ""
    ), "the viewer must not import the native VTK widget"


def test_the_3d_view_renders_an_image(qt_app):
    """The offscreen renderer has to produce a usable image."""
    from neuromap3d.app.widgets.viewer import ViewerWidget

    viewer = ViewerWidget()
    assert viewer.available, viewer._render_error

    viewer.resize(320, 240)
    viewer._do_render()

    assert viewer._image is not None
    assert viewer._image.width() >= 16
    assert viewer._image.height() >= 16


def test_the_viewer_reports_why_the_3d_view_is_unavailable(qt_app):
    """A broken 3D view must not be silently replaced by a placeholder."""
    from neuromap3d.app.widgets.viewer import ViewerWidget

    viewer = ViewerWidget()
    assert viewer.available == (viewer._render_error is None)
    if not viewer.available:
        assert isinstance(viewer._render_error, str)


# ---------------------------------------------------------------------------
# The landmark and the electrode editor were mixed up
# ---------------------------------------------------------------------------
def test_landmark_editor_provides_the_landmark_operations(window):
    """``auto_detect``/``build_coordinate_system`` live on the landmark editor."""
    from neuromap3d.editing.electrode_editor import ElectrodeEditor
    from neuromap3d.editing.landmark_editor import LandmarkEditor

    assert hasattr(LandmarkEditor, "auto_detect")
    assert hasattr(LandmarkEditor, "build_coordinate_system")
    assert hasattr(LandmarkEditor, "set_landmark")
    assert not hasattr(ElectrodeEditor, "auto_detect")
    assert not hasattr(ElectrodeEditor, "build_coordinate_system")


def test_auto_detection_of_landmarks_does_not_raise(window, tmp_path):
    """``_auto_detect_landmarks`` used to raise an AttributeError."""
    from neuromap3d.core.project import Project
    window.project = Project(name="Проверка")
    window.landmark_editor = None
    window.electrode_editor = None

    surface = _ellipsoid_surface()
    window.surfaces["skin"] = surface

    window._auto_detect_landmarks()

    assert set(window.project.landmarks) >= {"nasion", "inion", "lpa", "rpa"}
    assert window.project.coordinate_system is not None


def test_manual_landmarks_build_the_coordinate_system(window):
    """Entering the landmarks by hand must not raise either."""
    from neuromap3d.core.project import Project

    window.project = Project(name="Проверка")
    window.landmark_editor = None
    window.electrode_editor = None

    editor = window._ensure_landmark_editor()
    for name, position in (
        ("nasion", (0.0, 80.0, -10.0)),
        ("inion", (0.0, -80.0, -10.0)),
        ("lpa", (-70.0, 0.0, -10.0)),
        ("rpa", (70.0, 0.0, -10.0)),
    ):
        editor.set_landmark(name, position, source="manual")

    window._rebuild_coordinate_system()
    assert window.project.coordinate_system is not None


# ---------------------------------------------------------------------------
# The working directory moved when the project was saved
# ---------------------------------------------------------------------------
def test_cache_directory_survives_saving_the_project(window, tmp_path):
    """Saving the project must not move the imported data out of reach."""
    from neuromap3d.core.project_manager import save_project

    window.new_project()
    cache_before = window._cache_dir()
    (cache_before / "source.nii.gz").write_bytes(b"volume")

    save_project(window.project, tmp_path / "project.nm3d")
    cache_after = window._cache_dir()

    assert cache_after == cache_before
    assert (cache_after / "source.nii.gz").exists()


def test_two_projects_do_not_share_the_cache(window):
    """Different projects must not overwrite each other's data."""
    window.new_project()
    first = window._cache_dir()
    window.new_project()
    second = window._cache_dir()

    assert first != second


def test_reopened_project_uses_its_own_cache(window, tmp_path):
    """The payloads of an archive are extracted into the cache of the project."""
    from neuromap3d.core.project_manager import open_project, save_project

    window.new_project()
    save_project(window.project, tmp_path / "project.nm3d")

    restored = open_project(tmp_path / "project.nm3d")
    assert restored.cache_id == window.project.cache_id
    assert window._cache_dir().name == restored.cache_id


# ---------------------------------------------------------------------------
# The main window could not be released
# ---------------------------------------------------------------------------
def test_closed_window_is_released(qt_app):
    """A closed main window must not be kept alive by its own signals."""
    from neuromap3d.app.windows.main_window import MainWindow
    from neuromap3d.core.configuration import AppConfig

    window = MainWindow(AppConfig())
    window.close()
    del window
    gc.collect()

    alive = [o for o in gc.get_objects() if type(o).__name__ == "MainWindow"]
    assert alive == [], f"{len(alive)} main window(s) were not released"


def test_history_does_not_keep_its_owner_alive():
    """The history must not keep the window alive through the callbacks."""
    from neuromap3d.editing.history import History

    class Owner:
        def capture(self):
            return {}

        def restore(self, state):
            return None

    owner = Owner()
    history = History(capture=owner.capture, restore=owner.restore)
    history.on_change = owner.capture

    assert history._capture.alive
    del owner
    gc.collect()
    assert not history._capture.alive


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _ellipsoid_surface():
    """A simple closed ellipsoid surface used as a head model."""
    from neuromap3d.reconstruction.surface_processing import Surface

    n_u, n_v = 24, 18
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
        vertices=vertices,
        faces=np.array(faces),
        color=(0.8, 0.7, 0.6),
        opacity=0.5,
    )
