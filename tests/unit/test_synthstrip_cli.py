"""The command line contract of the SynthStrip backend.

The backend calls the external tool, so the contract between the two is
checked with a stand-in executable: it records the arguments it was called
with and writes a mask.

The contract matters: ``mri_synthstrip -o`` writes the *stripped image*,
while the binary brain mask is written by ``-m``.  Using the wrong flag
produces a silently wrong mask.
"""

from __future__ import annotations

import os
import stat
import sys
from pathlib import Path

import numpy as np
import pytest
import SimpleITK as sitk

from neuromap3d.segmentation.brain import segment_brain
from neuromap3d.segmentation.synthstrip import (
    detect_synthstrip,
    run_synthstrip,
)

from phantoms import make_phantom_image


def _install_fake_synthstrip(directory: Path, log: Path) -> Path:
    """Create a stand-in for ``mri_synthstrip``."""
    script = directory / "mri_synthstrip"
    script.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        "import numpy as np\n"
        "import SimpleITK as sitk\n"
        f"open({str(log)!r}, 'w').write(' '.join(sys.argv[1:]))\n"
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


def test_the_backend_asks_for_the_binary_mask(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The mask has to be requested with ``--m``, not with ``--o``."""
    log = tmp_path / "args.txt"
    _install_fake_synthstrip(tmp_path, log)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    monkeypatch.delenv("SYNTHSTRIP_BIN", raising=False)
    monkeypatch.delenv("FREESURFER_HOME", raising=False)

    image = make_phantom_image()
    output = tmp_path / "mask.nii.gz"

    run_synthstrip(image, output)

    arguments = log.read_text().split()
    assert "--mask" in arguments
    assert "--image" in arguments
    assert "--no-csf" in arguments
    # The stripped image is not the mask.
    assert "--out" not in arguments
    # ``--m`` is ambiguous for argparse (it matches --mask and --model) and
    # must never be used.
    assert "--m" not in arguments


def test_the_produced_mask_is_read_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The file written by the tool has to be the mask of the brain."""
    log = tmp_path / "args.txt"
    _install_fake_synthstrip(tmp_path, log)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    monkeypatch.delenv("SYNTHSTRIP_BIN", raising=False)
    monkeypatch.delenv("FREESURFER_HOME", raising=False)

    image = make_phantom_image()
    output = tmp_path / "mask.nii.gz"

    run_synthstrip(image, output)

    mask = sitk.ReadImage(str(output))
    assert mask.GetSize() == image.GetSize()
    assert np.allclose(mask.GetOrigin(), image.GetOrigin())
    voxels = int(sitk.GetArrayViewFromImage(mask).sum())
    assert voxels > 1000


def test_the_automatic_mode_uses_the_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The automatic mode has to produce a brain mask through the backend."""
    log = tmp_path / "args.txt"
    _install_fake_synthstrip(tmp_path, log)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    monkeypatch.delenv("SYNTHSTRIP_BIN", raising=False)
    monkeypatch.delenv("FREESURFER_HOME", raising=False)

    image = make_phantom_image()

    result = segment_brain(image, mode="automatic", output_path=tmp_path / "out.nii.gz")

    assert result.method == "synthstrip"
    assert int(result.brain_mask.GetSize()[0]) > 0
    assert "--mask" in log.read_text()


def test_the_executable_can_be_given_explicitly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``SYNTHSTRIP_BIN`` points to the script explicitly."""
    log = tmp_path / "args.txt"
    script = _install_fake_synthstrip(tmp_path, log)
    monkeypatch.setenv("SYNTHSTRIP_BIN", str(script))
    monkeypatch.setenv("PATH", "/nonexistent")

    info = detect_synthstrip()

    assert info.available
    assert info.executable == str(script)


def test_the_model_weights_are_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The weights of the model have to be found in the FreeSurfer tree."""
    log = tmp_path / "args.txt"
    _install_fake_synthstrip(tmp_path, log)
    home = tmp_path / "freesurfer"
    (home / "models").mkdir(parents=True)
    weights = home / "models" / "synthstrip.nocsf.1.pt"
    weights.write_bytes(b"stub")
    monkeypatch.setenv("FREESURFER_HOME", str(home))
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])

    image = make_phantom_image()
    output = tmp_path / "mask.nii.gz"

    run_synthstrip(image, output, model_path=weights)

    assert "--model" in log.read_text()


def test_the_number_of_threads_is_passed_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The number of threads has to reach the model.

    The activations of the network are kept at the full resolution, so the
    peak memory of the inference depends on the number of threads.  On a
    machine with little free memory the limit is the difference between a
    completed run and a process that is killed.
    """
    log = tmp_path / "args.txt"
    _install_fake_synthstrip(tmp_path, log)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    monkeypatch.delenv("SYNTHSTRIP_BIN", raising=False)
    monkeypatch.delenv("FREESURFER_HOME", raising=False)

    image = make_phantom_image()
    run_synthstrip(image, tmp_path / "mask.nii.gz", threads=2)

    arguments = log.read_text().split()
    assert "--threads" in arguments
    assert arguments[arguments.index("--threads") + 1] == "2"
