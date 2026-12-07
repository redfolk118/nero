"""The memory of the SynthStrip inference.

The backend builds a tensor whose size follows from the physical extent of
the head: it conforms the volume to a grid of 1 mm and rounds the shape up
to a multiple of 64 voxels.  The peak memory of the inference is
proportional to the number of the voxels of that tensor, so the program has
to know the size before the backend is started - otherwise the process is
killed by the system ("killing ... due to low-swap") and the user only sees
a cryptic exit code.
"""

from __future__ import annotations

import os
import stat
import sys
from pathlib import Path

import pytest
import SimpleITK as sitk

from neuromap3d.segmentation import synthstrip
from neuromap3d.segmentation.synthstrip import (
    BACKEND_MIN_SHAPE,
    estimate_peak_bytes,
    predict_tensor_shape,
)

from phantoms import make_phantom_image


def _install_fake_synthstrip(directory: Path, log: Path) -> Path:
    """A stand-in for ``mri_synthstrip`` that records its arguments."""
    script = directory / "mri_synthstrip"
    script.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        "import numpy as np\n"
        "import SimpleITK as sitk\n"
        f"open({str(log)!r}, 'a').write(' '.join(sys.argv[1:]) + '\\n')\n"
        "args = sys.argv[1:]\n"
        "source = args[args.index('--image') + 1]\n"
        "mask = args[args.index('--mask') + 1]\n"
        "image = sitk.ReadImage(source)\n"
        "array = sitk.GetArrayViewFromImage(image)\n"
        "result = (array > 0.6).astype(np.uint8)\n"
        "out = sitk.GetImageFromArray(result)\n"
        "out.CopyInformation(image)\n"
        "sitk.WriteImage(out, mask, True)\n"
    )
    script.chmod(script.stat().st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)
    return script


def test_the_tensor_of_the_backend_is_known_before_the_run() -> None:
    """The size of the tensor has to be calculable from the volume."""
    image = make_phantom_image()

    shape = predict_tensor_shape(image, 1.0)

    # The phantom covers about 230 mm, so the backend rounds it up to 256.
    assert shape == (256, 256, 256)
    # A coarser conform produces a smaller tensor.
    assert predict_tensor_shape(image, 2.0) == (BACKEND_MIN_SHAPE,) * 3


def test_the_peak_memory_follows_the_tensor() -> None:
    """The estimate of the memory has to grow with the tensor."""
    small = estimate_peak_bytes((128, 128, 128))
    large = estimate_peak_bytes((256, 256, 256))

    assert large > small

    # With the oneDNN backend the peak follows the number of the voxels, and a
    # tensor of 256^3 stays within a few gigabytes.
    onednn_small = estimate_peak_bytes((128, 128, 128), one_dnn=True)
    onednn_large = estimate_peak_bytes((256, 256, 256), one_dnn=True)
    assert onednn_large > onednn_small * 7
    assert 1.0 < onednn_large / (1024**3) < 8.0

    # Without oneDNN the naive convolution fallback is estimated more
    # conservatively: it always costs at least the fixed floor of the forward
    # pass, so a small tensor is no longer assumed to be cheap.
    assert small > onednn_small
    assert large > onednn_large


def test_a_small_budget_leads_to_a_coarser_conform() -> None:
    """When the tensor does not fit, the conform has to become coarser."""
    image = make_phantom_image()

    native = synthstrip.choose_conform_level(image, None)
    assert native.voxsize_mm == 1.0
    assert native.peak_bytes == estimate_peak_bytes(native.tensor_shape)

    coarse = synthstrip.choose_conform_level(image, int(native.peak_bytes * 0.5))

    assert coarse.voxsize_mm > native.voxsize_mm
    assert coarse.peak_bytes < native.peak_bytes
    assert coarse.tensor_shape[0] <= native.tensor_shape[0]


def test_a_forced_resolution_is_honoured() -> None:
    """A configured resolution wins over the automatic choice."""
    image = make_phantom_image()

    level = synthstrip.choose_conform_level(image, int(1e12), preferred_mm=2.0)

    assert level.voxsize_mm == 2.0
    # A forced 2 mm conform lowers the tensor floor as well, otherwise the
    # backend would still build a tensor of 192^3 voxels.
    assert level.min_shape == 128


def test_the_backend_script_is_patched_and_the_original_is_kept(
    tmp_path: Path,
) -> None:
    """A coarser conform needs a patched copy of the script."""
    script = tmp_path / "mri_synthstrip"
    script.write_text(
        "#!/usr/bin/env python3\n"
        "conformed = frame.conform(voxsize=1.0, dtype='float32')\n"
        "target_shape = np.clip(np.ceil(np.array(conformed.shape[:3]) / 64)"
        ".astype(int) * 64, 192, 320)\n"
    )
    original = script.read_text()

    patched = synthstrip._patched_script(script, 2.0, 128, tmp_path)

    assert patched is not None
    assert patched != script
    assert "voxsize=2.0" in patched.read_text()
    assert "128, 320" in patched.read_text()
    # The file of the installation is never changed.
    assert script.read_text() == original


def test_a_script_without_the_expected_call_is_not_patched(tmp_path: Path) -> None:
    """An unknown script must not be patched silently."""
    script = tmp_path / "mri_synthstrip"
    script.write_text("#!/usr/bin/env python3\nprint('hello')\n")

    assert synthstrip._patched_script(script, 2.0, 128, tmp_path) is None


def test_the_run_reports_the_memory_and_the_resolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The report of the segmentation has to show what the backend cost."""
    log = tmp_path / "args.txt"
    _install_fake_synthstrip(tmp_path, log)
    monkeypatch.setenv("SYNTHSTRIP_BIN", str(tmp_path / "mri_synthstrip"))

    image = make_phantom_image()
    run = synthstrip.run_synthstrip_ex(
        image,
        tmp_path / "mask.nii.gz",
        memory_budget_bytes=64 * 1024 * 1024,
    )

    assert run.mask_path.exists()
    assert run.conform_voxsize_mm > 1.0
    assert run.reduced_resolution
    assert run.estimated_peak_bytes > 0
    assert run.to_dict()["reduced_resolution"] is True


def test_a_mask_of_an_earlier_run_is_not_accepted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A backend that fails without writing must not leave the old mask."""
    script = tmp_path / "mri_synthstrip"
    script.write_text("#!/bin/sh\nexit 0\n")
    script.chmod(script.stat().st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)
    monkeypatch.setenv("SYNTHSTRIP_BIN", str(script))

    output = tmp_path / "mask.nii.gz"
    sitk.WriteImage(make_phantom_image(), str(output), True)
    stale = output.stat().st_mtime

    with pytest.raises(synthstrip.SynthStripError):
        synthstrip.run_synthstrip_ex(make_phantom_image(), output)

    # The file of the earlier run is gone: it cannot be taken for the result.
    assert not output.exists() or output.stat().st_mtime != stale


def test_the_weights_without_the_fluid_are_used(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The backend ignores ``--no-csf`` when a model is given.

    The weights of the model without the cerebrospinal fluid are therefore
    chosen by the program, so that the flag does not contradict the result.
    """
    log = tmp_path / "args.txt"
    _install_fake_synthstrip(tmp_path, log)
    monkeypatch.setenv("SYNTHSTRIP_BIN", str(tmp_path / "mri_synthstrip"))

    weights = tmp_path / "synthstrip.1.pt"
    weights.write_bytes(b"stub")
    without_csf = tmp_path / "synthstrip.nocsf.1.pt"
    without_csf.write_bytes(b"stub")

    synthstrip.run_synthstrip_ex(
        make_phantom_image(),
        tmp_path / "mask.nii.gz",
        model_path=weights,
        no_csf=True,
    )

    arguments = log.read_text()
    assert "--model" in arguments
    assert "synthstrip.nocsf.1.pt" in arguments
    assert "--no-csf" in arguments


def test_a_model_with_the_fluid_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Weights with the cerebrospinal fluid contradict the requested mode."""
    log = tmp_path / "args.txt"
    _install_fake_synthstrip(tmp_path, log)
    monkeypatch.setenv("SYNTHSTRIP_BIN", str(tmp_path / "mri_synthstrip"))

    weights = tmp_path / "synthstrip.1.pt"
    weights.write_bytes(b"stub")

    with pytest.raises(synthstrip.SynthStripError) as error:
        synthstrip.run_synthstrip_ex(
            make_phantom_image(),
            tmp_path / "mask.nii.gz",
            model_path=weights,
            no_csf=True,
        )

    assert "nocsf" in str(error.value)
    assert not log.exists()
