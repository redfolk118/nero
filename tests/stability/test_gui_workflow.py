"""End-to-end stability of the graphical workflow.

The complete pipeline is driven through the *real* user interface: the stages
run in the background worker (a separate process) and the results are applied
by the handlers of the main window.  This is the path a user takes, and it is
not covered by the in-process end-to-end test of ``tests/integration``.
"""

from __future__ import annotations

import json

import pytest
import SimpleITK as sitk

from harness import make_phantom, run_task


@pytest.fixture(scope="module")
def phantom_file(tmp_path_factory):
    """A small synthetic head volume."""
    target = tmp_path_factory.mktemp("phantom") / "phantom.nii.gz"
    sitk.WriteImage(make_phantom(3.0), str(target), True)
    return target


@pytest.fixture(scope="module")
def processed(window_factory, phantom_file, tmp_path_factory):
    """Run the pipeline through the worker and return the finished window."""
    from neuromap3d.mri.pipeline import (
        run_import,
        run_preprocessing,
        run_reconstruction,
        run_segmentation,
    )

    window = window_factory()
    cache = window._cache_dir()

    outcome = run_task(
        window, "Импорт", run_import, (str(phantom_file), str(cache), None),
        window._on_import_done, timeout=300,
    )
    assert not outcome.failed, outcome.error
    assert (cache / "source.nii.gz").exists()

    outcome = run_task(
        window, "Предобработка", run_preprocessing,
        (str(cache / "source.nii.gz"), str(cache), {"denoise": False, "bias_field_iterations": 2, "brain_extraction_mode": "legacy"}),
        window._on_preprocess_done, timeout=300,
    )
    assert not outcome.failed, outcome.error
    assert (cache / "preprocessed.nii.gz").exists()

    outcome = run_task(
        window, "Сегментация", run_segmentation,
        (str(cache / "preprocessed.nii.gz"), str(cache), {"denoise": False, "brain_extraction_mode": "legacy"}),
        window._on_segmentation_done, timeout=300,
    )
    assert not outcome.failed, outcome.error

    outcome = run_task(
        window, "Реконструкция", run_reconstruction,
        (str(cache / "preprocessed.nii.gz"), str(cache), {"denoise": False, "brain_extraction_mode": "legacy"}),
        window._on_reconstruction_done, timeout=300,
    )
    assert not outcome.failed, outcome.error

    yield window

    window.close()


def test_the_pipeline_produces_the_expected_surfaces(processed):
    window = processed
    assert window.project is not None
    assert set(window.surfaces) >= {"skin", "skull", "brain"}
    assert "3D" not in window.status_label.text()  # no error in the status bar


def test_landmarks_and_electrodes(processed):
    """The landmarks and the electrodes must be placed without an error."""
    window = processed

    window._auto_detect_landmarks()
    assert set(window.project.landmarks) >= {"nasion", "inion", "lpa", "rpa"}
    assert window.project.coordinate_system is not None

    window.place_electrodes()
    assert len(window.project.electrodes) > 20

    positions = [e.position for e in window.project.electrodes]
    assert all(len(p) == 3 for p in positions)


def test_undo_and_redo_work(processed):
    window = processed
    before = len(window.project.electrodes)
    assert before > 0

    editor = window._ensure_electrode_editor()
    editor.remove_electrode(window.project.electrodes[0].name)
    assert len(window.project.electrodes) == before - 1

    window.undo()
    assert len(window.project.electrodes) == before

    window.redo()
    assert len(window.project.electrodes) == before - 1


def test_export_and_reopen(processed, tmp_path):
    """The project can be exported, saved and opened again."""
    window = processed

    from neuromap3d.core.project_manager import open_project, save_project
    from neuromap3d.export.project_export import export_project

    directory = tmp_path / "export"
    result = export_project(
        window.project,
        directory,
        meshes={key: window.surfaces[key] for key in window.surfaces},
        mesh_format="stl",
        electrode_formats=("csv", "json"),
    )
    assert sum(len(v) for v in result.values()) > 0
    assert (directory / "electrodes.csv").exists()
    assert (directory / "electrodes.json").exists()

    payload = json.loads((directory / "electrodes.json").read_text("utf-8"))
    assert payload["unit"] == "mm"

    target = tmp_path / "project.nm3d"
    save_project(window.project, target)
    assert target.exists()

    restored = open_project(target)
    assert len(restored.electrodes) == len(window.project.electrodes)
    assert restored.coordinate_system is not None
    assert restored.cache_id == window.project.cache_id


def test_the_anatomical_slices_work(processed):
    """The slice planes need the volume, otherwise they stay empty."""
    window = processed

    assert "slice_source" in window.volumes, (
        "the processed volume was not handed to the slice controller"
    )

    for plane in ("axial", "coronal", "sagittal"):
        low, high = window.viewer.slices.range(plane)
        assert high > low, f"the range of {plane} is empty"

    window._on_slice_moved("axial", 0)
    window._on_slice_moved("coronal", 400)
    window._on_slice_moved("sagittal", -400)

    for plane in ("axial", "coronal", "sagittal"):
        assert window.viewer.slices.is_visible(plane), f"{plane} was not shown"


def test_the_working_directory_is_still_usable_after_saving(processed, tmp_path):
    """After saving, the pipeline data must still be reachable."""
    window = processed
    from neuromap3d.core.project_manager import save_project

    save_project(window.project, tmp_path / "saved.nm3d")
    assert (window._cache_dir() / "preprocessed.nii.gz").exists()
