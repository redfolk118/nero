"""End-to-end test of the complete pipeline on the synthetic phantom.

The test covers the acceptance criteria of the specification: import ->
preprocessing -> segmentation -> 3D reconstruction -> landmarks -> electrode
placement -> validation -> export -> saving and reopening the project.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import SimpleITK as sitk

from neuromap3d.core.coordinate_system import Landmark, build_head_coordinate_system
from neuromap3d.core.project import Project
from neuromap3d.core.project_manager import open_project, save_project
from neuromap3d.eeg.electrode_placement import place_electrodes
from neuromap3d.eeg.electrode_system import get_system
from neuromap3d.eeg.electrode_validation import validate_electrodes
from neuromap3d.export.project_export import export_project
from neuromap3d.mri.pipeline import (
    load_surface_npz,
    run_import,
    run_preprocessing,
    run_reconstruction,
    run_segmentation,
)


@pytest.fixture(scope="module")
def pipeline_output(tmp_path_factory, phantom_image_path):
    """Run the whole pipeline once and reuse the result."""
    workdir = tmp_path_factory.mktemp("pipeline")

    import_result = run_import(str(phantom_image_path), str(workdir))
    preprocess_result = run_preprocessing(
        import_result["volume"], str(workdir), {"denoise": False, "bias_field_iterations": 2, "brain_extraction_mode": "legacy"}
    )
    from neuromap3d.core.project import SeriesInfo, StudyInfo

    series = SeriesInfo.from_dict(import_result["series"])
    series.weighting = "T1w"
    study = StudyInfo(series=[series], active_series_uid=series.uid)
    segmentation_result = run_segmentation(
        preprocess_result["volume"],
        str(workdir),
        {"denoise": False, "brain_extraction_mode": "legacy"},
        study=study,
    )
    reconstruction_result = run_reconstruction(
        preprocess_result["volume"], str(workdir), {"denoise": False, "brain_extraction_mode": "legacy"}
    )
    return {
        "dir": workdir,
        "import": import_result,
        "preprocess": preprocess_result,
        "segmentation": segmentation_result,
        "reconstruction": reconstruction_result,
    }


def test_import_reports_geometry(pipeline_output):
    info = pipeline_output["import"]["series"]
    assert info["slice_count"] > 20
    assert info["spacing"][0] == pytest.approx(2.0, rel=1e-6)
    assert Path(pipeline_output["import"]["volume"]).exists()


def test_preprocessing_keeps_resolution(pipeline_output):
    result = pipeline_output["preprocess"]
    image = sitk.ReadImage(result["volume"])
    assert image.GetSpacing()[0] == pytest.approx(2.0, rel=1e-6)
    assert result["quality"]["checks"]


def test_segmentation_produces_masks(pipeline_output):
    assert pipeline_output["segmentation"]["parameters"]["skull_method"] == "dark_band"
    masks = pipeline_output["segmentation"]["masks"]
    for key in ("skin", "brain", "skull"):
        assert key in masks, f"missing mask: {key}"
        assert Path(masks[key]).exists()


def test_reconstruction_produces_surfaces(pipeline_output):
    meshes = pipeline_output["reconstruction"]["meshes"]
    assert "skin" in meshes
    surface = load_surface_npz(meshes["skin"])
    assert surface.n_vertices > 100
    assert surface.n_faces > 100
    # the head of the phantom is about 150 mm wide
    extent = surface.vertices.max(axis=0) - surface.vertices.min(axis=0)
    assert 100.0 < extent[0] < 220.0


def test_electrode_placement_on_the_scalp(pipeline_output, phantom_landmark_positions):
    surface = load_surface_npz(pipeline_output["reconstruction"]["meshes"]["skin"])
    landmarks = {
        name: Landmark(name=name, position=position, source="manual")
        for name, position in phantom_landmark_positions.items()
    }
    system = build_head_coordinate_system(landmarks)

    system_electodes = get_system("10-20")
    result = place_electrodes(
        system_electodes,
        landmarks,
        system,
        surface=surface,
        surface_offset_mm=1.5,
    )
    assert len(result.electrodes) == len(system_electodes.all_names())

    positions = np.array([e.position for e in result.electrodes])
    assert np.all(np.isfinite(positions))

    # every measurement electrode must lie on the scalp surface; the reference
    # electrodes sit at the earlobes and the mastoids, which are outside of the
    # scalp (the phantom has no ears), and the ground sits on the forehead
    measurement = [e.distance_to_surface for e in result.electrodes if e.kind == "measurement"]
    others = [e.distance_to_surface for e in result.electrodes if e.kind != "measurement"]
    assert max(measurement) < 2.0
    assert max(others) < 15.0

    # the midline electrodes must be close to the sagittal plane
    for electrode in result.electrodes:
        if electrode.hemisphere == "midline":
            local = system.to_head(electrode.position.reshape(1, 3))[0]
            assert abs(local[0]) < 30.0

    # the left electrodes must be on the left side of the head
    for electrode in result.electrodes:
        if electrode.hemisphere == "left":
            local = system.to_head(electrode.position.reshape(1, 3))[0]
            assert local[0] < 15.0

    # the vertex electrode has to be on the top of the head
    cz_position = next(e.position for e in result.electrodes if e.name == "Cz")
    cz_local = system.to_head(cz_position.reshape(1, 3))[0]
    assert cz_local[2] > 60.0


def test_validation_reports_no_errors(pipeline_output, phantom_landmark_positions):
    surface = load_surface_npz(pipeline_output["reconstruction"]["meshes"]["skin"])
    landmarks = {
        name: Landmark(name=name, position=position, source="manual")
        for name, position in phantom_landmark_positions.items()
    }
    system = build_head_coordinate_system(landmarks)
    result = place_electrodes(get_system("10-20"), landmarks, system, surface=surface)
    report = validate_electrodes(
        result.electrodes,
        surface=surface,
        coordinate_system=system,
        system_names=get_system("10-20").all_names(),
    )
    assert report.ok, report.summary()


def test_export_and_reopen(pipeline_output, tmp_path, phantom_landmark_positions):
    project = Project(name="Экспорт")
    surface = load_surface_npz(pipeline_output["reconstruction"]["meshes"]["skin"])
    landmarks = {
        name: Landmark(name=name, position=position, source="manual")
        for name, position in phantom_landmark_positions.items()
    }
    project.landmarks = landmarks
    project.coordinate_system = build_head_coordinate_system(landmarks)
    result = place_electrodes(
        get_system("10-20"),
        landmarks,
        project.coordinate_system,
        surface=surface,
    )
    project.electrodes = result.electrodes
    project.electrode_system = "10-20"

    directory = tmp_path / "export"
    export_project(
        project,
        directory,
        meshes={"skin": surface},
        mesh_format="stl",
        electrode_formats=("csv", "json", "mne"),
    )
    assert (directory / "electrodes.csv").exists()
    assert (directory / "electrodes.json").exists()
    assert (directory / "electrodes_mne.json").exists()
    assert (directory / "meshes" / "skin.stl").exists()

    payload = json.loads((directory / "electrodes.json").read_text("utf-8"))
    assert payload["unit"] == "mm"
    assert payload["frame"]
    assert len(payload["electrodes"]) == len(project.electrodes)

    mne_payload = json.loads((directory / "electrodes_mne.json").read_text("utf-8"))
    assert "ch_pos" in mne_payload and "Cz" in mne_payload["ch_pos"]

    save_project(project, tmp_path / "project.nm3d")
    restored = open_project(tmp_path / "project.nm3d")
    assert len(restored.electrodes) == len(project.electrodes)
    assert restored.coordinate_system is not None
