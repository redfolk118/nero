"""Regressions of the electrode placement and of the undo/redo.

The scenarios covered here were reported by the user:

* pressing Cmd+Z after the placement removed the electrodes and left the
  yellow landmark markers on the model; a second placement then failed with
  the bare word ``nasion``;
* the placement crashed (``float * None``) on meshes with degenerate
  triangles;
* selecting an electrode lifted it away from the scalp.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from neuromap3d.app.windows.main_window import MainWindow  # noqa: E402
from neuromap3d.core.configuration import AppConfig  # noqa: E402
from neuromap3d.core.coordinate_system import Landmark  # noqa: E402
from neuromap3d.eeg.electrode_placement import (  # noqa: E402
    missing_landmarks,
    place_electrodes,
)
from neuromap3d.eeg.electrode_system import get_system  # noqa: E402
from neuromap3d.reconstruction.surface_processing import (  # noqa: E402
    Surface,
    project_points_to_surface,
)


@pytest.fixture(scope="module")
def qt_app():
    app = QApplication.instance() or QApplication([])
    yield app


def _ellipsoid_surface(resolution: int = 40) -> Surface:
    """A closed ellipsoid; the poles consist of degenerate triangles."""
    n = resolution
    theta, phi = np.meshgrid(
        np.linspace(0.0, np.pi, n), np.linspace(0.0, 2 * np.pi, n), indexing="ij"
    )
    vertices = np.stack(
        [
            75 * np.sin(theta) * np.cos(phi),
            95 * np.sin(theta) * np.sin(phi),
            90 * np.cos(theta),
        ],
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
def window(qt_app, monkeypatch):
    """A window with a scalp surface; the message boxes are recorded."""
    messages: list[tuple[str, str]] = []

    def _record(kind):
        def handler(parent, title, text, *args, **kwargs):
            messages.append((title, str(text)))
            return QMessageBox.Ok

        return staticmethod(handler)

    for kind in ("information", "warning", "critical", "question"):
        monkeypatch.setattr(QMessageBox, kind, _record(kind))

    win = MainWindow(AppConfig())
    win.new_project()
    win.surfaces["skin"] = _ellipsoid_surface()
    win.viewer.add_surface("skin", win.surfaces["skin"])
    win.test_messages = messages
    yield win
    win.close()


# -- the placement ------------------------------------------------------------


def test_the_proportional_method_survives_degenerate_triangles():
    """The projection used to fail with ``float * None`` on the poles."""
    surface = _ellipsoid_surface()
    points = np.array([[0.0, 0.0, 90.0], [0.0, 0.0, -90.0], [60.0, 0.0, 0.0]])

    projected, normals, distances = project_points_to_surface(points, surface, offset_mm=1.5)

    assert projected.shape == (3, 3)
    assert np.all(np.isfinite(projected))
    assert np.all(np.isfinite(normals))
    assert np.allclose(np.linalg.norm(normals, axis=1), 1.0)
    assert np.all(distances >= 0.0)


def test_the_placement_reports_missing_landmarks_instead_of_raising_a_key_error():
    """A missing landmark must not end up as the bare word ``nasion``."""
    surface = _ellipsoid_surface()
    system = get_system("10-20")
    landmarks = {
        "lpa": Landmark(name="lpa", position=np.array([-70.0, 0.0, 0.0])),
        "rpa": Landmark(name="rpa", position=np.array([70.0, 0.0, 0.0])),
    }
    from neuromap3d.core.coordinate_system import HeadCoordinateSystem

    coordinate_system = HeadCoordinateSystem(
        origin=np.zeros(3), axes=np.eye(3), landmarks=landmarks
    )

    assert missing_landmarks(landmarks, "proportional_scalp") == ["nasion", "inion"]

    with pytest.raises(ValueError) as error:
        place_electrodes(
            system,
            landmarks,
            coordinate_system,
            surface=surface,
            method="proportional_scalp",
        )
    assert "назион" in str(error.value)


# -- the undo / redo ----------------------------------------------------------


def test_undo_after_the_placement_keeps_the_landmarks_and_allows_a_new_placement(window):
    """Cmd+Z removes the electrodes, but the landmarks stay usable."""
    window.place_electrodes()
    assert len(window.project.electrodes) > 20
    assert set(window.project.landmarks) >= {"nasion", "inion", "lpa", "rpa"}

    window.undo()

    assert window.project.electrodes == []
    assert set(window.project.landmarks) >= {"nasion", "inion", "lpa", "rpa"}
    assert window.project.coordinate_system is not None

    # The placement has to work again.
    window.place_electrodes()
    assert len(window.project.electrodes) > 20


def test_a_full_undo_removes_the_landmarks_and_their_markers(window):
    """A complete undo must not leave the yellow markers on the model."""
    window.place_electrodes()
    assert window.viewer.scene.landmark_actors

    for _ in range(4):
        window.undo()

    assert window.project.landmarks == {}
    assert window.project.coordinate_system is None
    assert window.viewer.scene.landmark_actors == {}

    # And the placement still works from scratch.
    window.place_electrodes()
    assert len(window.project.electrodes) > 20


# -- the selection ------------------------------------------------------------


def test_selecting_an_electrode_does_not_lift_it(window):
    """The electrode has to stay where it is when it is selected."""
    window.place_electrodes()
    name = window.project.electrodes[0].name
    actor = window.viewer.scene.electrode_actors[name]
    position = tuple(actor.GetPosition())

    window._on_electrode_selected(name)

    assert actor.GetScale()[0] == pytest.approx(1.0)
    assert tuple(actor.GetPosition()) == pytest.approx(position)
    assert actor.GetProperty().GetAmbient() > 0.4
