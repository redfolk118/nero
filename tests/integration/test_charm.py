"""Verify that the CHARM skull mode uses the original scan and saves bone labels."""

import os
from pathlib import Path
import shlex
import signal

import numpy as np
import pytest
import SimpleITK as sitk

from neuromap3d.core.project import Project, StudyInfo
from neuromap3d.core import project_manager
from neuromap3d.mri.pipeline import run_reconstruction, run_segmentation
from neuromap3d.segmentation import charm
from neuromap3d.segmentation.charm import CharmError, run_charm, skull_from_labels


def test_charm_bone_labels_are_mapped_to_the_mri_grid():
    labels = sitk.GetImageFromArray(np.array([[[4, 7, 8, 5]]], dtype=np.uint8))
    labels.SetOrigin((1.0, 0.0, 0.0))
    reference = sitk.Image([5, 1, 1], sitk.sitkInt16)

    mask = skull_from_labels(labels, reference)

    assert mask.GetOrigin() == reference.GetOrigin()
    assert sitk.GetArrayFromImage(mask).ravel().tolist() == [0, 1, 1, 1, 0]


@pytest.mark.skipif(os.name != "posix", reason="fake CHARM is a shell executable")
def test_pipeline_runs_charm_and_registers_skull_mask(tmp_path, monkeypatch, phantom_image_path):
    source = Path(phantom_image_path).resolve()
    image = sitk.ReadImage(str(source))
    labels = np.zeros_like(sitk.GetArrayViewFromImage(image), dtype=np.uint8)
    labels[6:16, 6:16, 6:16] = 7
    labels[16:26, 6:16, 6:16] = 8
    volume = sitk.GetImageFromArray(labels)
    volume.CopyInformation(image)
    labels_path = tmp_path / "labels.nii.gz"
    sitk.WriteImage(volume, str(labels_path))

    executable = tmp_path / "charm"
    executable.write_text(
        "#!/bin/sh\nset -eu\n"
        '[ "$OPENBLAS_NUM_THREADS" = 1 ]\n'
        '[ "$OMP_NUM_THREADS" = 4 ]\n'
        f'[ "$2" = {shlex.quote(str(source))} ]\n'
        '[ "$3" = --initatlas ] && [ "$4" = --segment ]\n'
        'mkdir -p "m2m_$1/label_prep"\n'
        f'cp {shlex.quote(str(labels_path))} "m2m_$1/label_prep/tissue_labeling_upsampled.nii.gz"\n',
        encoding="utf-8",
    )
    executable.chmod(0o755)
    monkeypatch.setenv("CHARM_BIN", str(executable))
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "128")
    monkeypatch.setenv("OMP_NUM_THREADS", "128")
    processing_input = tmp_path / "preprocessed.nii.gz"
    sitk.WriteImage(sitk.Cast(image * 1000, sitk.sitkInt16), str(processing_input))

    result = run_segmentation(
        str(processing_input),
        str(tmp_path / "output"),
        {"skull_mode": "charm", "brain_extraction_mode": "legacy"},
        source_path=str(source),
    )

    assert "error" not in result, result.get("error")
    assert os.environ["OPENBLAS_NUM_THREADS"] == "128"
    assert os.environ["OMP_NUM_THREADS"] == "128"
    assert result["parameters"]["skull_method"] == "charm"
    mask = sitk.ReadImage(result["masks"]["skull"])
    np.testing.assert_array_equal(sitk.GetArrayFromImage(mask), labels > 0)
    assert any("CHARM" in item["notes"] for item in result["structures"] if item["key"] == "skull")
    project = Project(name="CHARM")
    project.register_volume("skull", result["masks"]["skull"])
    archive = project_manager.write_project_archive(project, tmp_path / "charm.nm3d")
    monkeypatch.setattr(project_manager, "project_cache_dir", lambda _: tmp_path / "reopened")
    reopened = project_manager.read_project_archive(archive)
    restored = sitk.ReadImage(reopened._volume_payloads["skull"])
    np.testing.assert_array_equal(sitk.GetArrayFromImage(restored), labels > 0)


def test_charm_refuses_known_t2_before_writing_masks(tmp_path, phantom_image_path):
    result = run_segmentation(
        str(phantom_image_path), str(tmp_path),
        {"skull_mode": "charm"},
        study=StudyInfo(study_description="T2"),
    )

    assert "T1" in result["error"]
    assert not (tmp_path / "masks").exists()


def test_missing_charm_preserves_existing_mask(tmp_path, monkeypatch, phantom_image_path):
    monkeypatch.setenv("CHARM_BIN", str(tmp_path / "missing-charm"))
    mask = tmp_path / "masks" / "skull.nii.gz"
    mask.parent.mkdir()
    mask.write_bytes(b"old mask")

    result = run_segmentation(str(phantom_image_path), str(tmp_path), {"skull_mode": "charm"})

    assert "CHARM не найден" in result["error"]
    assert mask.read_bytes() == b"old mask"


def test_whole_head_charm_drives_the_pipeline_and_archive(tmp_path, monkeypatch):
    labels = np.zeros((40, 40, 40), dtype=np.uint8)
    labels[3:37, 3:37, 3:37] = 5
    labels[6:34, 6:34, 6:34] = 7
    labels[8:32, 8:32, 8:32] = 3
    labels[10:30, 10:30, 10:30] = 2
    labels[14:26, 14:26, 14:26] = 1
    source = tmp_path / "T1.nii.gz"
    label_image = sitk.GetImageFromArray(labels)
    sitk.WriteImage(label_image, str(source))
    calls = []

    def fake_charm(source_path, reference, *, return_labels, **options):
        assert source_path == str(source)
        assert reference.GetSize() == label_image.GetSize()
        assert return_labels
        calls.append("charm")
        return label_image

    monkeypatch.setattr(charm, "run_charm", fake_charm)
    out = tmp_path / "cache"
    old_mask = out / "masks" / "hippocampus.nii.gz"
    old_mask.parent.mkdir(parents=True)
    old_mask.write_bytes(b"old mask")
    config = {"skull_mode": charm.WHOLE_HEAD_MODE, "brain_regions_mode": "synthseg"}
    result = run_segmentation(str(source), str(out), config, source_path=str(source))

    assert "error" not in result, result.get("error")
    assert calls == ["charm"]
    assert result["algorithm"] == "charm"
    assert not old_mask.exists()
    assert {s["key"] for s in result["structures"]} == {
        "skin", "skull", "brain", "gray_matter", "white_matter", "csf",
    }
    masks = {
        key: sitk.GetArrayFromImage(sitk.ReadImage(path))
        for key, path in result["masks"].items()
    }
    np.testing.assert_array_equal(masks[charm.TISSUE_MAP_KEY], labels)
    np.testing.assert_array_equal(masks["scalp"], labels == 5)
    np.testing.assert_array_equal(masks["skin"], labels > 0)
    np.testing.assert_array_equal(masks["brain"], (labels == 1) | (labels == 2))
    assert not (masks["brain"] & masks["skull"]).any()

    model = run_reconstruction(str(source), str(out), {"smoothing_iterations": 0})
    assert set(model["meshes"]) == {"skin", "skull", "brain", "gray_matter", "white_matter", "csf"}
    project = Project(name="CHARM")
    project.settings["segmentation"] = result["segmentation"]
    for key, path in result["masks"].items():
        project.register_volume(key, path)
    archive = project_manager.write_project_archive(project, tmp_path / "whole-head.nm3d")
    monkeypatch.setattr(project_manager, "project_cache_dir", lambda _: tmp_path / "reopened")
    reopened = project_manager.read_project_archive(archive)
    restored = sitk.ReadImage(reopened._volume_payloads[charm.TISSUE_MAP_KEY])
    np.testing.assert_array_equal(sitk.GetArrayFromImage(restored), labels)


@pytest.mark.skipif(os.name != "posix", reason="SIGBUS wrapper exit status is POSIX-specific")
@pytest.mark.parametrize(
    ("completion_logged", "valid_labels"),
    [(True, True), (False, True), (True, False)],
)
def test_sigbus_only_preserves_completed_readable_labels(
    tmp_path, monkeypatch, completion_logged, valid_labels
):
    reference = sitk.Image([5, 5, 5], sitk.sitkUInt8)
    labels = tmp_path / "labels.nii.gz"
    if valid_labels:
        sitk.WriteImage(reference + 7, str(labels))
    else:
        labels.write_text("invalid NIfTI")
    executable = tmp_path / "charm"
    completion = "echo '[ simnibs ] INFO: charm run finished: test'\n" if completion_logged else ""
    executable.write_text(
        "#!/bin/sh\nset -eu\n"
        'mkdir -p "m2m_$1/label_prep"\n'
        f'cp {shlex.quote(str(labels))} "m2m_$1/label_prep/tissue_labeling_upsampled.nii.gz"\n'
        f"{completion}exit {128 + signal.SIGBUS}\n",
        encoding="utf-8",
    )
    executable.chmod(0o755)
    monkeypatch.setenv("CHARM_BIN", str(executable))
    warnings = []

    if completion_logged and valid_labels:
        mask = run_charm(None, reference, on_warning=warnings.append)
        assert sitk.GetArrayViewFromImage(mask).all()
        assert len(warnings) == 1
    else:
        with pytest.raises(CharmError):
            run_charm(None, reference, on_warning=warnings.append)
        assert not warnings
