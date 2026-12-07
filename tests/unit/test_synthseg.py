"""The SynthSeg backend and the mapping of its labels to the structures.

SynthSeg is an optional external dependency.  The module follows the same
contract as SynthStrip: the availability is probed explicitly and a missing
installation raises :class:`SynthSegUnavailableError` instead of silently
falling back to the geometric heuristics.

The label values of SynthSeg follow the FreeSurfer ``aseg`` classification, so
the mapping from labels to structures has to be exact.
"""

from __future__ import annotations

import shutil
from subprocess import CompletedProcess

import numpy as np
import pytest
import SimpleITK as sitk

from neuromap3d.segmentation import synthseg
from neuromap3d.segmentation.synthseg import (
    SYNTHSEG_LABELS,
    STRUCTURE_LABELS,
    SynthSegUnavailableError,
    detect_synthseg,
    run_synthseg,
    segment_regions,
)

from phantoms import make_phantom_image


def _labeled_volume() -> sitk.Image:
    """A small synthetic volume with non-overlapping SynthSeg labels."""
    labels = np.zeros((32, 32, 32), dtype=np.int32)
    labels[2:7, 2:7, 2:7] = 3          # left cerebral cortex: 5^3 = 125
    labels[25:30, 2:7, 2:7] = 42       # right cerebral cortex: 125
    labels[2:7, 10:15, 2:7] = 2        # left cerebral white matter: 125
    labels[10:13, 2:7, 2:7] = 10       # left thalamus: 3 * 5 * 5 = 75
    labels[20:23, 2:7, 2:7] = 49       # right thalamus: 75
    labels[14:18, 14:18, 14:18] = 16   # brain stem: 4^3 = 64
    labels[2:3, 20:21, 2:3] = 4        # left lateral ventricle: 1
    labels[3:5, 20:22, 3:5] = 24      # cerebrospinal fluid: 8
    seg = sitk.GetImageFromArray(labels)
    return seg


def test_the_availability_of_the_backend_is_reported() -> None:
    """The probe always returns a usable answer."""
    info = detect_synthseg()

    assert isinstance(info.available, bool)
    assert info.message
    assert "SynthSeg" in info.describe()


def test_a_missing_backend_is_not_replaced(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without SynthSeg the run has to fail explicitly."""
    monkeypatch.setattr(synthseg, "_resolve_executable", lambda *a, **k: None)
    image = make_phantom_image()

    with pytest.raises(SynthSegUnavailableError) as error:
        run_synthseg(image, "/tmp/unused.nii.gz")

    assert "SynthSeg" in str(error.value)


def test_finds_versioned_macos_installation_with_an_old_freesurfer_home(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    old_home = tmp_path / "synthstrip-only"
    old_home.mkdir()
    home = tmp_path / "8.1.0"
    binary = home / "bin" / "mri_synthseg"
    binary.parent.mkdir(parents=True)
    binary.write_text("#!/bin/sh\n")
    (home / "build-stamp.txt").write_text("freesurfer-macOS-8.1.0")
    (home / "models").mkdir()
    (home / "models" / "synthseg_2.0.h5").touch()
    monkeypatch.setenv("FREESURFER_HOME", str(old_home))
    monkeypatch.delenv("SYNTHSEG_BIN", raising=False)
    monkeypatch.setattr(synthseg, "_MAC_FREESURFER_DIR", tmp_path)
    monkeypatch.setattr(synthseg.shutil, "which", lambda _: None)

    def fake_run(command, *, env, **kwargs):
        assert command[0] == str(binary)
        assert env["FREESURFER_HOME"] == str(home)
        shutil.copyfile(command[2], command[4])
        return CompletedProcess(command, 0)

    monkeypatch.setattr(synthseg.subprocess, "run", fake_run)

    info = detect_synthseg()
    assert info.available
    assert info.executable == str(binary)
    assert info.version == "freesurfer-macOS-8.1.0"
    assert run_synthseg(_labeled_volume(), tmp_path / "output.nii.gz").is_file()


def test_the_label_values_follow_the_freesurfer_classification() -> None:
    """The aseg labels of SynthSeg have to be the FreeSurfer ones."""
    assert SYNTHSEG_LABELS[3] == "Left-Cerebral-Cortex"
    assert SYNTHSEG_LABELS[16] == "Brain-Stem"
    assert SYNTHSEG_LABELS[24] == "CSF"
    assert SYNTHSEG_LABELS[42] == "Right-Cerebral-Cortex"
    # The background and the gaps of the aseg scheme are absent.
    assert 1 not in SYNTHSEG_LABELS
    assert 6 not in SYNTHSEG_LABELS


def test_the_labels_are_mapped_to_the_structures() -> None:
    """Every structure is built from the correct labels."""
    regions = segment_regions(_labeled_volume())

    def voxels(key: str) -> int:
        structure = regions[key]
        if structure.mask is None:
            return 0
        return int(sitk.GetArrayViewFromImage(structure.mask).sum())

    # Tissue classes.
    assert regions["gray_matter"].status.value == "actual"
    assert voxels("gray_matter") == 250
    assert voxels("white_matter") == 125
    assert voxels("brainstem") == 64
    assert voxels("ventricles") == 1
    assert voxels("csf") == 8
    assert voxels("thalamus") == 150

    # The hemispheres are split by the SynthSeg labels, not by the midline.
    left = voxels("cerebral_left")
    right = voxels("cerebral_right")
    assert left == 326
    assert right == 200
    assert voxels("cerebrum") == left + right


def test_a_missing_structure_is_reported_as_unavailable() -> None:
    """A structure with no voxels is unavailable, not a fake empty mask."""
    regions = segment_regions(_labeled_volume())

    assert regions["cerebellum"].mask is None
    assert regions["cerebellum"].status.value == "unavailable"
    assert regions["hippocampus"].mask is None


def test_the_grouping_covers_the_foreground() -> None:
    """Every foreground label belongs to exactly one tissue or fluid group."""
    seen: set[int] = set()
    for key, labels in STRUCTURE_LABELS.items():
        for label in labels:
            assert label not in seen, f"label {label} appears in more than one group"
            assert label in SYNTHSEG_LABELS, f"label {label} is not a SynthSeg label"
            seen.add(label)
    assert set(SYNTHSEG_LABELS) - seen == {0}


def test_the_regions_mode_is_a_part_of_the_configuration() -> None:
    """The choice of the region backend is a setting."""
    from neuromap3d.core.configuration import ProcessingConfig

    config = ProcessingConfig()
    assert config.brain_regions_mode == "geometric"

    config.brain_regions_mode = "synthseg"
    restored = ProcessingConfig.from_dict(config.to_dict())

    assert restored.brain_regions_mode == "synthseg"


@pytest.fixture
def fake_synthstrip(monkeypatch: pytest.MonkeyPatch) -> None:
    from neuromap3d.segmentation import brain as brain_module
    from neuromap3d.segmentation import segmentation_manager as manager_module

    class _Available:
        available = True
        message = "backend доступен"
        version = "1.0"

    class _Run:
        def __init__(self, mask_path):
            self.mask_path = mask_path
            self.reduced_resolution = False
            self.conform_voxsize_mm = 1.0
            self.tensor_shape = (256, 256, 256)
            self.estimated_peak_bytes = 0
            self.budget_bytes = None
            self.patched_backend = False

        def to_dict(self):
            return {"conform_voxsize_mm": 1.0}

    def fake_run_strip(image, output_path, **kwargs):
        mask = sitk.GetArrayFromImage(image) > 0.7
        mask_img = sitk.GetImageFromArray(mask.astype(np.uint8))
        mask_img.CopyInformation(image)
        sitk.WriteImage(mask_img, str(output_path), True)
        return _Run(str(output_path))

    monkeypatch.setattr(brain_module, "detect_synthstrip", lambda: _Available())
    monkeypatch.setattr(manager_module, "detect_synthstrip", lambda: _Available())
    monkeypatch.setattr(brain_module, "run_synthstrip_ex", fake_run_strip)


def test_the_regions_mode_reaches_the_brain_segmentation(
    monkeypatch: pytest.MonkeyPatch, fake_synthstrip, tmp_path
) -> None:
    from neuromap3d.segmentation import brain as brain_module

    image = make_phantom_image(scale=0.4)
    monkeypatch.setattr(synthseg, "_resolve_executable", lambda: None)
    with pytest.raises(SynthSegUnavailableError):
        brain_module.segment_brain(
            image, mode="automatic", regions_backend="synthseg",
            output_path=tmp_path / "synthstrip.nii.gz",
        )


def test_the_pipeline_uses_only_synthseg_csf_in_atlas_mode(
    tmp_path, monkeypatch: pytest.MonkeyPatch, fake_synthstrip
) -> None:
    from neuromap3d.mri.pipeline import run_reconstruction, run_segmentation

    image = make_phantom_image(scale=0.4)
    source = tmp_path / "input.nii.gz"
    sitk.WriteImage(image, str(source))
    cache = tmp_path / "cache"
    config = {"brain_extraction_mode": "automatic", "brain_regions_mode": "synthseg"}
    geometric = {**config, "brain_regions_mode": "geometric"}
    baseline = run_segmentation(str(source), str(cache), geometric)
    baseline_csf = sitk.GetArrayFromImage(sitk.ReadImage(baseline["masks"]["csf"]))

    label_array = np.zeros_like(baseline_csf)
    label_array[5:8, 5:8, 5:8] = 24
    label_array[9:12, 9:12, 9:12] = 4
    label_array[13:16, 13:16, 13:16] = 16

    def fake_run_seg(image, output_path, **kwargs):
        labels = sitk.GetImageFromArray(label_array)
        labels.CopyInformation(image)
        x, y, z = image.GetOrigin()
        labels.SetOrigin((x + image.GetSpacing()[0], y, z))
        sitk.WriteImage(labels, str(output_path))

    monkeypatch.setattr(
        synthseg, "detect_synthseg", lambda: synthseg.SynthSegInfo(available=True)
    )
    monkeypatch.setattr(synthseg, "run_synthseg", fake_run_seg)
    outcome = run_segmentation(str(source), str(cache), config)
    csf = sitk.ReadImage(outcome["masks"]["csf"])
    assert csf.GetSize() == image.GetSize()
    assert csf.GetOrigin() == pytest.approx(image.GetOrigin())
    assert csf.GetSpacing() == pytest.approx(image.GetSpacing())
    assert csf.GetDirection() == pytest.approx(image.GetDirection())
    np.testing.assert_array_equal(
        sitk.GetArrayFromImage(csf), np.roll(label_array == 24, 1, axis=2)
    )
    assert {"dura", "arachnoid", "pia", "ventricles"} <= outcome["masks"].keys()
    info = next(s for s in outcome["structures"] if s["key"] == "csf")
    assert "SynthSeg" in info["notes"]
    assert info["status"] == "actual"
    reconstruction = run_reconstruction(str(source), str(cache))
    assert "csf" in reconstruction["meshes"]

    label_array[label_array == 24] = 0
    outcome = run_segmentation(str(source), str(cache), config)
    assert "csf" not in outcome["masks"]
    assert not (cache / "masks" / "csf.nii.gz").exists()
    assert not (cache / "meshes" / "csf.npz").exists()
    assert outcome["segmentation"]["structure_status"]["csf"] == "unavailable"
    assert any("SynthSeg не выделил" in warning for warning in outcome["warnings"])

    outcome = run_segmentation(str(source), str(cache), geometric)
    np.testing.assert_array_equal(
        sitk.GetArrayFromImage(sitk.ReadImage(outcome["masks"]["csf"])), baseline_csf
    )


def test_the_manager_registers_the_deep_structures(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The SynthSeg structures are saved and registered by the manager."""
    from neuromap3d.core.configuration import ProcessingConfig
    from neuromap3d.core.project import Project, StructureKind
    from neuromap3d.segmentation import brain as brain_module
    from neuromap3d.segmentation import segmentation_manager as manager_module
    from neuromap3d.segmentation.anatomy import AnatomicalStructure, StructureStatus

    image = make_phantom_image()

    class _Available:
        available = True
        message = "backend доступен"

    def fake_segment_brain(image, **kwargs):
        brain = sitk.GetArrayFromImage(image) > 0.3
        brain_mask = sitk.GetImageFromArray(brain.astype(np.uint8))
        brain_mask.CopyInformation(image)
        thalamus = sitk.GetImageFromArray(brain.astype(np.uint8))
        thalamus.CopyInformation(image)
        return brain_module.BrainResult(
            brain_mask=brain_mask,
            method="synthstrip+synthseg",
            structures={
                "thalamus": AnatomicalStructure(
                    key="thalamus",
                    label="Таламус",
                    mask=thalamus,
                    status=StructureStatus.ACTUAL,
                    confidence=0.85,
                ),
                "hippocampus": AnatomicalStructure(
                    key="hippocampus",
                    label="Гиппокамп",
                    mask=None,
                    status=StructureStatus.UNAVAILABLE,
                ),
            },
        )

    monkeypatch.setattr(manager_module, "detect_synthstrip", lambda: _Available())
    monkeypatch.setattr(manager_module.brain_module, "segment_brain", fake_segment_brain)

    cache = tmp_path / "cache"
    (cache / "masks").mkdir(parents=True)
    sitk.WriteImage(image, str(cache / "masks" / "head_mask.nii.gz"), True)

    config = ProcessingConfig()
    config.brain_extraction_mode = "automatic"

    manager = manager_module.SegmentationManager(
        Project(), image, config, cache_dir=cache
    )
    manager.segment_brain()

    keys = [s.key for s in manager.project.structures]
    kinds = [s.kind for s in manager.project.structures]
    assert "thalamus" in keys
    assert StructureKind.THALAMUS in kinds
    # The unavailable structure is not registered.
    assert "hippocampus" not in keys
    # The mask of the deep structure is cached.
    assert (cache / "masks" / "thalamus.nii.gz").exists()
