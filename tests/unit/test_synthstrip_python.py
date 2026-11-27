"""The interpreter that runs the SynthStrip backend.

The script of FreeSurfer starts with ``#!/usr/bin/env python3`` and therefore
uses the Python of the environment of the application.  A virtual environment
of the application usually has no torch, so the backend would die with a
``ModuleNotFoundError`` even though the machine has a Python with torch.

The backend therefore checks the modules that the script needs and starts it
with an interpreter that provides them.
"""

from __future__ import annotations

import os
import stat
import sys
from pathlib import Path

import pytest

from neuromap3d.segmentation.synthstrip import (
    SYNTHSTRIP_PYTHON_ENV,
    SynthStripError,
    detect_synthstrip,
    run_synthstrip,
)

from phantoms import make_phantom_image


def _install_script(directory: Path, body: str, shebang: str | None = None) -> Path:
    """Create a stand-in for ``mri_synthstrip``."""
    directory.mkdir(parents=True, exist_ok=True)
    script = directory / "mri_synthstrip"
    header = f"#!{shebang}\n" if shebang else f"#!{sys.executable}\n"
    script.write_text(header + body)
    script.chmod(script.stat().st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)
    return script


#: A script that writes a mask and records the interpreter that ran it.
_WRITES_A_MASK = (
    "import sys\n"
    "import numpy as np\n"
    "import SimpleITK as sitk\n"
    "args = sys.argv[1:]\n"
    "source = args[args.index('--image') + 1]\n"
    "mask = args[args.index('--mask') + 1]\n"
    "image = sitk.ReadImage(source)\n"
    "array = (sitk.GetArrayViewFromImage(image) > 0.6).astype(np.uint8)\n"
    "out = sitk.GetImageFromArray(array)\n"
    "out.CopyInformation(image)\n"
    "sitk.WriteImage(out, mask, True)\n"
)


def _records_the_interpreter(log: Path) -> str:
    """The body of a script that writes the interpreter into ``log``."""
    return (
        "import sys\n"
        f"open({str(log)!r}, 'w').write(sys.executable)\n"
        + _WRITES_A_MASK.split("import sys\n", 1)[1]
    )



def _prepare(monkeypatch: pytest.MonkeyPatch, directory: Path) -> None:
    """The backend is looked up in ``PATH`` only."""
    monkeypatch.setenv("PATH", str(directory) + os.pathsep + os.environ["PATH"])
    monkeypatch.delenv("SYNTHSTRIP_BIN", raising=False)
    monkeypatch.delenv("FREESURFER_HOME", raising=False)
    monkeypatch.delenv(SYNTHSTRIP_PYTHON_ENV, raising=False)


def test_the_interpreter_of_the_override_is_used(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An explicit interpreter has to be honoured."""
    log = tmp_path / "python.txt"
    _install_script(tmp_path, _records_the_interpreter(log))
    _prepare(monkeypatch, tmp_path)
    monkeypatch.setenv(SYNTHSTRIP_PYTHON_ENV, sys.executable)

    run_synthstrip(make_phantom_image(), tmp_path / "mask.nii.gz")

    assert Path(log.read_text().strip()) == Path(sys.executable)


def test_a_shebang_without_the_modules_is_not_the_last_word(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A shebang without the modules must not decide which Python is used.

    The script of FreeSurfer uses ``/usr/bin/env python3``, so it inherits the
    Python of the environment of the application - a virtual environment
    without torch, for example.
    """
    # A python3 in front of PATH that cannot import anything: it stands for
    # an environment without the modules of the backend.
    broken = tmp_path / "bin"
    broken.mkdir()
    fake_python = broken / "python3"
    fake_python.write_text("#!/bin/sh\nexit 1\n")
    fake_python.chmod(0o755)

    log = tmp_path / "python.txt"
    _install_script(
        tmp_path,
        _records_the_interpreter(log),
        shebang="/usr/bin/env python3",
    )
    _prepare(monkeypatch, tmp_path)
    monkeypatch.setenv("PATH", str(broken) + os.pathsep + os.environ["PATH"])

    run_synthstrip(make_phantom_image(), tmp_path / "mask.nii.gz")

    # The interpreter of the application provides SimpleITK, so it was used.
    assert Path(log.read_text().strip()) == Path(sys.executable)


def test_a_missing_module_is_reported_in_a_readable_way(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The error has to name the module and the way to fix it."""
    _install_script(
        tmp_path,
        "import sys\n"
        "sys.stderr.write(\"ModuleNotFoundError: No module named 'torch'\\n\")\n"
        "sys.exit(1)\n",
        shebang="/usr/bin/env python3",
    )
    _prepare(monkeypatch, tmp_path)

    with pytest.raises(SynthStripError) as error:
        run_synthstrip(make_phantom_image(), tmp_path / "mask.nii.gz")

    message = str(error.value)
    assert "torch" in message
    assert SYNTHSTRIP_PYTHON_ENV in message


def test_the_backend_is_unavailable_when_no_interpreter_has_the_modules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A backend that cannot run must be reported, not pretended."""
    _install_script(
        tmp_path,
        "import totally_missing_backend_module\n",
        shebang="/usr/bin/env python3",
    )
    _prepare(monkeypatch, tmp_path)

    info = detect_synthstrip()

    assert not info.available
    assert "totally_missing_backend_module" in info.message
    assert SYNTHSTRIP_PYTHON_ENV in info.message
    assert info.details["requirements"] == ["totally_missing_backend_module"]
