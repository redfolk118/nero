"""Tests of the undo/redo history and the editors."""

from __future__ import annotations

import numpy as np
import pytest

from neuromap3d.core.project import Electrode, Project
from neuromap3d.editing.electrode_editor import ElectrodeEditor
from neuromap3d.editing.history import History
from neuromap3d.editing.landmark_editor import LandmarkEditor


def _project_with_electrode() -> Project:
    project = Project(name="Правка")
    project.electrodes.append(
        Electrode(name="Cz", position=np.array([0.0, 0.0, 0.0]), hemisphere="midline")
    )
    return project


def test_history_undo_redo():
    state = {"value": 0}
    history = History(capture=lambda: dict(state), restore=lambda s: state.update(s))
    before = history.capture()
    state["value"] = 1
    history.commit("изменение", before)

    assert history.can_undo and not history.can_redo
    history.undo()
    assert state["value"] == 0
    assert history.can_redo
    history.redo()
    assert state["value"] == 1


def test_electrode_editor_move_and_undo():
    project = _project_with_electrode()
    history = History(
        capture=lambda: {"e": [x.to_dict() for x in project.electrodes]},
        restore=lambda s: setattr(
            project, "electrodes", [Electrode.from_dict(d) for d in s["e"]]
        ),
    )
    editor = ElectrodeEditor(project=project, history=history)
    editor.set_position("Cz", [10.0, 20.0, 30.0])
    assert np.allclose(project.electrode("Cz").position, [10.0, 20.0, 30.0])
    assert project.electrode("Cz").source == "manual"

    history.undo()
    assert np.allclose(project.electrode("Cz").position, [0.0, 0.0, 0.0])


def test_locked_electrode_cannot_be_moved():
    project = _project_with_electrode()
    project.electrode("Cz").locked = True
    history = History(capture=lambda: {}, restore=lambda s: None)
    editor = ElectrodeEditor(project=project, history=history)
    with pytest.raises(PermissionError):
        editor.set_position("Cz", [1.0, 1.0, 1.0])


def test_electrode_editor_add_and_remove():
    project = _project_with_electrode()
    history = History(
        capture=lambda: {"e": [x.to_dict() for x in project.electrodes]},
        restore=lambda s: setattr(
            project, "electrodes", [Electrode.from_dict(d) for d in s["e"]]
        ),
    )
    editor = ElectrodeEditor(project=project, history=history)
    editor.add_electrode("Fz", [1.0, 2.0, 3.0])
    assert len(project.electrodes) == 2
    editor.remove_electrode("Fz")
    assert len(project.electrodes) == 1


def test_landmark_editor_builds_coordinate_system(phantom_landmark_positions):
    project = Project(name="Ориентиры")
    history = History(capture=lambda: {}, restore=lambda s: None)
    editor = LandmarkEditor(project, history)
    for name, position in phantom_landmark_positions.items():
        editor.set_landmark(name, position)
    system = editor.build_coordinate_system()
    assert system is project.coordinate_system
    assert np.allclose(system.x_axis[0], 1.0, atol=1e-6)
