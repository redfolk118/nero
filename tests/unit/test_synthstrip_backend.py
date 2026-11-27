"""The SynthStrip backend and the explicit selection of the mode.

The absence of the backend must never be replaced silently by another
algorithm: the application has to report it and offer the legacy mode.
"""

from __future__ import annotations

import shutil

import pytest

from neuromap3d.mri.pipeline import run_segmentation
from neuromap3d.segmentation.brain import segment_brain
from neuromap3d.segmentation.synthstrip import (
    SynthStripUnavailableError,
    detect_synthstrip,
)

from phantoms import make_phantom_image


def test_the_availability_of_the_backend_is_reported() -> None:
    """The probe always returns a usable answer."""
    info = detect_synthstrip()

    assert isinstance(info.available, bool)
    assert info.message
    if not info.available:
        assert info.executable is None
        assert "SynthStrip" in info.describe()


def test_a_missing_backend_is_not_replaced_by_another_algorithm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without SynthStrip the automatic mode has to fail explicitly."""
    monkeypatch.setattr(shutil, "which", lambda name: None)
    image = make_phantom_image()

    with pytest.raises(SynthStripUnavailableError) as error:
        segment_brain(image, mode="automatic")

    assert "SynthStrip" in str(error.value)


def test_the_legacy_mode_works_without_the_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The legacy mode does not need the backend."""
    monkeypatch.setattr(shutil, "which", lambda name: None)
    image = make_phantom_image()

    result = segment_brain(image, mode="legacy")

    assert result.brain_mask is not None
    assert int(result.brain_mask.GetSize()[0]) > 0


def test_the_pipeline_reports_the_missing_backend(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The pipeline returns a structured error, not a crash and not a fallback."""
    import SimpleITK as sitk

    monkeypatch.setattr(shutil, "which", lambda name: None)
    image = make_phantom_image()
    source = tmp_path / "source.nii.gz"
    sitk.WriteImage(image, str(source), True)

    result = run_segmentation(
        str(source),
        str(tmp_path / "work"),
        {"denoise": False, "brain_extraction_mode": "automatic"},
    )

    assert result["error"]
    assert result["requires_mode_selection"] is True
    assert "legacy" in result["available_modes"]
    # Nothing was segmented with a different algorithm behind the user's back.
    assert result["structures"] == []


def test_the_pipeline_segments_with_the_legacy_mode(tmp_path) -> None:
    """The legacy mode produces the structures and the control report."""
    import SimpleITK as sitk

    image = make_phantom_image()
    source = tmp_path / "source.nii.gz"
    sitk.WriteImage(image, str(source), True)

    result = run_segmentation(
        str(source),
        str(tmp_path / "work"),
        {"denoise": False, "brain_extraction_mode": "legacy"},
    )

    assert "error" not in result
    assert result["structures"]
    assert result["qc"]["structures"]
    assert result["qc"]["overall_status"] in {"pass", "warning", "fail"}
    assert result["brain_neck"]["status"] in {"not_required", "confident", "uncertain"}


def test_the_thread_limit_is_a_part_of_the_configuration() -> None:
    """The limit of the threads is a setting and not a constant of a module."""
    from neuromap3d.core.configuration import ProcessingConfig

    config = ProcessingConfig()

    # 0 means: the backend decides, it uses all available cores.
    assert config.synthstrip_threads == 0

    config.synthstrip_threads = 3
    restored = ProcessingConfig.from_dict(config.to_dict())

    assert restored.synthstrip_threads == 3


def test_the_configured_thread_limit_reaches_the_backend(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The limit from the configuration has to reach the inference.

    The activations of the network are kept at the full resolution, so the
    peak memory of the inference depends on the number of the threads.
    """
    import SimpleITK as sitk

    from neuromap3d.core.configuration import ProcessingConfig
    from neuromap3d.core.project import Project
    from neuromap3d.segmentation import brain as brain_module
    from neuromap3d.segmentation import segmentation_manager as manager_module

    recorded: dict = {}

    def fake_segment_brain(image, **kwargs):
        recorded.update(kwargs)
        mask = sitk.Image(image.GetSize(), sitk.sitkUInt8)
        mask.CopyInformation(image)
        return brain_module.BrainResult(brain_mask=mask, method="synthstrip")

    class _Available:
        available = True
        message = "backend доступен"

    monkeypatch.setattr(manager_module, "detect_synthstrip", lambda: _Available())
    monkeypatch.setattr(
        manager_module.brain_module, "segment_brain", fake_segment_brain
    )

    image = make_phantom_image()
    cache = tmp_path / "cache"
    (cache / "masks").mkdir(parents=True)
    # The head mask is cached, so that the skin is not segmented here.
    sitk.WriteImage(image, str(cache / "masks" / "head_mask.nii.gz"), True)

    config = ProcessingConfig()
    config.brain_extraction_mode = "automatic"
    config.synthstrip_threads = 3

    manager = manager_module.SegmentationManager(
        Project(), image, config, cache_dir=cache
    )
    manager.segment_brain()

    assert recorded["mode"] == brain_module.MODE_AUTOMATIC
    assert recorded["threads"] == 3
