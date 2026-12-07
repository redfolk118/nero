"""FreeSurfer SynthSeg backend for the segmentation of the brain regions.

SynthSeg is an optional external dependency, just like SynthStrip.  Unlike
SynthStrip, it does not only strip the skull: it segments the whole brain into
tissue classes and deep structures (cerebral cortex and white matter,
cerebellum, brain stem, ventricles, thalamus, caudate, putamen, pallidum,
hippocampus, amygdala and so on) with a single contrast-agnostic network, so it
works on T1, T2, FLAIR and other sequences without retraining.

The module therefore follows the same contract as :mod:`synthstrip`: the
availability is probed explicitly, the version of the backend is reported, a
missing installation raises :class:`SynthSegUnavailableError` instead of
silently falling back to the geometric heuristics, and the backend runs as an
external process.

The label values of SynthSeg follow the FreeSurfer ``aseg`` classification.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from .anatomy import AnatomicalStructure, StructureStatus
from .synthstrip import (
    resolve_python,
    _choose_python,
    _script_requirements,
)

__all__ = [
    "SynthSegInfo",
    "SynthSegError",
    "SynthSegUnavailableError",
    "detect_synthseg",
    "run_synthseg",
    "segment_regions",
    "SYNTHSEG_EXECUTABLE",
    "SYNTHSEG_PYTHON_ENV",
    "SYNTHSEG_LABELS",
    "STRUCTURE_LABELS",
]

#: Name of the SynthSeg executable of FreeSurfer.
SYNTHSEG_EXECUTABLE = "mri_synthseg"
_MAC_FREESURFER_DIR = Path("/Applications/freesurfer")

#: Environment variable with the interpreter that has to run the backend.
#:
#: It mirrors :data:`neuromap3d.segmentation.synthstrip.SYNTHSTRIP_PYTHON_ENV`:
#: the script of FreeSurfer starts with ``#!/usr/bin/env python3``, so it uses
#: the Python of the environment of the application, which often has no torch.
SYNTHSEG_PYTHON_ENV = "SYNTHSEG_PYTHON"

#: Default timeout of the external process (seconds).
DEFAULT_TIMEOUT_S = 3600.0

#: The SynthSeg label values follow the FreeSurfer ``aseg`` classification.
SYNTHSEG_LABELS: dict[int, str] = {
    0: "background",
    2: "Left-Cerebral-White-Matter",
    3: "Left-Cerebral-Cortex",
    4: "Left-Lateral-Ventricle",
    5: "Left-Inf-Lat-Vent",
    7: "Left-Cerebellum-White-Matter",
    8: "Left-Cerebellum-Cortex",
    10: "Left-Thalamus",
    11: "Left-Caudate",
    12: "Left-Putamen",
    13: "Left-Pallidum",
    14: "3rd-Ventricle",
    15: "4th-Ventricle",
    16: "Brain-Stem",
    17: "Left-Hippocampus",
    18: "Left-Amygdala",
    24: "CSF",
    26: "Left-Accumbens-area",
    28: "Left-VentralDC",
    41: "Right-Cerebral-White-Matter",
    42: "Right-Cerebral-Cortex",
    43: "Right-Lateral-Ventricle",
    44: "Right-Inf-Lat-Vent",
    46: "Right-Cerebellum-White-Matter",
    47: "Right-Cerebellum-Cortex",
    49: "Right-Thalamus",
    50: "Right-Caudate",
    51: "Right-Putamen",
    52: "Right-Pallidum",
    53: "Right-Hippocampus",
    54: "Right-Amygdala",
    58: "Right-Accumbens-area",
    60: "Right-VentralDC",
}

#: The labels of the left and the right cerebral hemisphere.  SynthSeg already
#: separates the two hemispheres, so the split does not have to rely on the
#: mid-sagittal plane as the geometric fallback does.
_LEFT_CEREBRAL = (2, 3, 4, 5, 10, 11, 12, 13, 17, 18, 26, 28)
_RIGHT_CEREBRAL = (41, 42, 43, 44, 49, 50, 51, 52, 53, 54, 58, 60)

#: The SynthSeg labels grouped into the structures of NeuroMap 3D.
#:
#: The key is the structure key (which matches a
#: :class:`~neuromap3d.core.project.StructureKind` where one exists), the value
#: is the tuple of labels that belong to it.  The cerebrospinal fluid
#: (label 24) is an atlas-based segmentation and therefore replaces the
#: intensity-based fluid of the meninges module when SynthSeg is active.
STRUCTURE_LABELS: dict[str, tuple[int, ...]] = {
    "gray_matter": (3, 42),
    "white_matter": (2, 41),
    "cerebellum": (7, 8, 46, 47),
    "brainstem": (16,),
    "ventricles": (4, 5, 14, 15, 43, 44),
    "csf": (24,),
    "thalamus": (10, 49),
    "caudate": (11, 50),
    "putamen": (12, 51),
    "pallidum": (13, 52),
    "hippocampus": (17, 53),
    "amygdala": (18, 54),
    "accumbens": (26, 58),
    "ventral_dc": (28, 60),
}

#: The label and the confidence of every structure produced from SynthSeg.
#:
#: SynthSeg produces an atlas-based segmentation, so the structures are
#: reported as ``actual`` with a high (but not perfect) confidence.
_STRUCTURE_META: dict[str, tuple[str, float]] = {
    "gray_matter": ("Серое вещество", 0.90),
    "white_matter": ("Белое вещество", 0.90),
    "cerebellum": ("Мозжечок", 0.90),
    "brainstem": ("Ствол мозга", 0.85),
    "ventricles": ("Желудочковая система", 0.85),
    "csf": ("Спинномозговая жидкость", 0.85),
    "cerebrum": ("Большие полушария", 0.90),
    "cerebral_left": ("Левое полушарие", 0.90),
    "cerebral_right": ("Правое полушарие", 0.90),
    "thalamus": ("Таламус", 0.85),
    "caudate": ("Хвостатое ядро", 0.80),
    "putamen": ("Скорлупа", 0.80),
    "pallidum": ("Бледный шар", 0.80),
    "hippocampus": ("Гиппокамп", 0.80),
    "amygdala": ("Миндалина", 0.80),
    "accumbens": ("Прилежащее ядро", 0.75),
    "ventral_dc": ("Вентральный промежуточный мозг", 0.70),
}


class SynthSegError(RuntimeError):
    """The SynthSeg backend failed."""


class SynthSegUnavailableError(SynthSegError):
    """SynthSeg is not installed or not reachable."""


@dataclass
class SynthSegInfo:
    """Availability and version of the SynthSeg backend."""

    available: bool = False
    executable: str | None = None
    version: str | None = None
    message: str = ""
    details: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "available": bool(self.available),
            "executable": self.executable,
            "version": self.version,
            "message": self.message,
            "details": dict(self.details),
        }

    def describe(self) -> str:
        if not self.available:
            return f"SynthSeg недоступен: {self.message}"
        version = self.version or "версия неизвестна"
        return f"SynthSeg доступен ({version}): {self.executable}"


def _resolve_executable(executable: str | Path | None = None) -> Path | None:
    """Locate the ``mri_synthseg`` script."""
    if executable is not None:
        path = Path(executable)
        return path if path.exists() else None

    from_env = os.environ.get("SYNTHSEG_BIN", "").strip()
    if from_env:
        path = Path(from_env)
        if path.exists():
            return path

    freesurfer_home = os.environ.get("FREESURFER_HOME", "").strip()
    if freesurfer_home:
        for candidate in (
            Path(freesurfer_home) / "bin" / SYNTHSEG_EXECUTABLE,
            Path(freesurfer_home) / SYNTHSEG_EXECUTABLE,
        ):
            if candidate.exists():
                return candidate

    found = shutil.which(SYNTHSEG_EXECUTABLE)
    if found:
        return Path(found)

    # The macOS installer uses versioned folders and does not add them to PATH.
    installations = []
    for candidate in _MAC_FREESURFER_DIR.glob(f"*/bin/{SYNTHSEG_EXECUTABLE}"):
        version_name = candidate.parent.parent.name
        if candidate.is_file() and re.fullmatch(r"\d+(?:\.\d+)+", version_name):
            version = tuple(int(part) for part in version_name.split("."))
            installations.append((version, candidate))
    return max(installations)[1] if installations else None


def _freesurfer_home(executable: Path) -> Path | None:
    """Use the installation next to the executable when it has its own models."""
    for directory in (executable.resolve().parent, executable.parent):
        home = directory.parent if directory.name == "bin" else directory
        if (home / "models" / "synthseg_2.0.h5").is_file():
            return home
    configured_home = os.environ.get("FREESURFER_HOME")
    return Path(configured_home) if configured_home else None


def _freesurfer_version(home: Path | None) -> str | None:
    """Version of the FreeSurfer installation (best effort)."""
    if home is not None:
        stamp = home / "build-stamp.txt"
        try:
            if stamp.exists():
                text = stamp.read_text("utf-8", errors="ignore").strip()
                if text:
                    return text.splitlines()[0].strip()
        except OSError:
            pass

    for command in (["freesurfer", "--version"], ["freesurfer-version"]):
        if shutil.which(command[0]) is None:
            continue
        try:
            completed = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=20.0,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            continue
        text = (completed.stdout or "") + (completed.stderr or "")
        match = re.search(r"(?:version\s+)?(\d+\.\d+(?:\.\d+)?)", text, re.IGNORECASE)
        if match:
            return match.group(1)
    return None


def detect_synthseg() -> SynthSegInfo:
    """Probe whether SynthSeg can be used."""
    executable = _resolve_executable()
    if executable is None:
        return SynthSegInfo(
            available=False,
            message=(
                f"исполняемый файл {SYNTHSEG_EXECUTABLE} не найден в PATH; "
                "установите FreeSurfer, укажите путь в переменной "
                "SYNTHSEG_BIN или используйте геометрическую сегментацию"
            ),
        )

    version = _freesurfer_version(_freesurfer_home(executable))
    details: dict = {}

    # The FreeSurfer script needs its own environment (TensorFlow, surfa). When no
    # interpreter provides them, the backend cannot run and the user has to
    # know it before the segmentation starts.
    requirements = _script_requirements(executable)
    if requirements:
        details["requirements"] = sorted(requirements)
        python, missing = _choose_python(
            executable, requirements, override_env=SYNTHSEG_PYTHON_ENV
        )
        details["python"] = python
        if missing:
            override = os.environ.get(SYNTHSEG_PYTHON_ENV, "").strip()
            reason = (
                f"интерпретатор из {SYNTHSEG_PYTHON_ENV} ({override}) не содержит их"
                if override
                else "ни один интерпретатор Python не содержит их"
            )
            return SynthSegInfo(
                available=False,
                executable=str(executable),
                version=version,
                message=(
                    f"{SYNTHSEG_EXECUTABLE} найден, но {reason}: "
                    f"{', '.join(sorted(missing))}. Установите их в интерпретатор "
                    f"SynthSeg или укажите нужный Python в переменной "
                    f"{SYNTHSEG_PYTHON_ENV}."
                ),
                details=details,
            )

    return SynthSegInfo(
        available=True,
        executable=str(executable),
        version=version,
        message="backend доступен",
        details=details,
    )


def run_synthseg(
    image: sitk.Image,
    output_path: str | Path,
    *,
    robust: bool = False,
    threads: int | None = None,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    executable: str | Path | None = None,
) -> Path:
    """Run SynthSeg on a volume and return the path of the labeled volume.

    Parameters
    ----------
    image:
        Input volume (the preprocessed head).  SynthStrip is **not** needed:
        SynthSeg segments the brain tissue directly and ignores the skull and
        the scalp.  Its geometry is preserved.
    output_path:
        Target of the segmentation.  The extension selects the format; a
        ``.nii.gz`` file is written and read back with SimpleITK.
    robust:
        Use the robust variant of the model (heavier augmentation, better for
        images with artefacts, slower).
    threads:
        Number of CPU threads for the inference.
    executable:
        Explicit path to the ``mri_synthseg`` script.

    Raises
    ------
    SynthSegUnavailableError
        When SynthSeg is not installed.
    SynthSegError
        When the backend fails or produces no usable segmentation.
    """
    resolved = _resolve_executable(executable)
    if resolved is None:
        raise SynthSegUnavailableError(
            "SynthSeg недоступен: исполняемый файл mri_synthseg не найден "
            "в PATH. Установите FreeSurfer или укажите путь в переменной "
            "SYNTHSEG_BIN."
        )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Use the same interpreter selection as SynthStrip with SynthSeg's imports.
    python = resolve_python(resolved, override_env=SYNTHSEG_PYTHON_ENV)
    home = _freesurfer_home(resolved)
    backend_env = {**os.environ, "FREESURFER_HOME": str(home)} if home is not None else None

    with tempfile.TemporaryDirectory(prefix="neuromap3d-synthseg-") as tmp:
        directory = Path(tmp)
        source = directory / "input.nii.gz"
        sitk.WriteImage(image, str(source), True)

        command = []
        if python:
            command.append(python)
        command.extend(
            [
                str(resolved),
                "--i",
                str(source),
                "--o",
                str(output_path),
            ]
        )
        if robust:
            command.append("--robust")
        if threads is not None and threads > 0:
            command.extend(["--threads", str(int(threads))])

        if output_path.exists():
            try:
                output_path.unlink()
            except OSError:  # pragma: no cover - depends on the system
                pass

        try:
            completed = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
                env=backend_env,
            )
        except subprocess.TimeoutExpired as exc:
            raise SynthSegError(
                f"SynthSeg не завершился за {timeout_s:.0f} с"
            ) from exc
        except OSError as exc:  # pragma: no cover - depends on the system
            raise SynthSegError(f"SynthSeg не удалось запустить: {exc}") from exc

        if completed.returncode != 0:
            message = (completed.stderr or completed.stdout or "").strip()
            raise SynthSegError(
                f"SynthSeg завершился с кодом {completed.returncode}: {message[-500:]}"
            )

    if not output_path.exists():
        raise SynthSegError("SynthSeg не создал файл сегментации")

    return output_path


def _binary_mask(
    labels: np.ndarray,
    selected: tuple[int, ...],
    reference: sitk.Image,
) -> sitk.Image:
    """A binary mask for the given labels, on the grid of ``reference``."""
    mask = np.isin(labels, selected).astype(np.uint8)
    result = sitk.GetImageFromArray(mask)
    result.CopyInformation(reference)
    return result


def _structure(
    key: str,
    labels: np.ndarray,
    reference: sitk.Image,
    selected: tuple[int, ...],
) -> AnatomicalStructure:
    label, confidence = _STRUCTURE_META[key]
    mask = _binary_mask(labels, selected, reference)
    if not sitk.GetArrayViewFromImage(mask).any():
        return AnatomicalStructure(
            key=key,
            label=label,
            mask=None,
            status=StructureStatus.UNAVAILABLE,
            confidence=0.0,
            notes="Структура не выделена на этих данных",
        )
    return AnatomicalStructure(
        key=key,
        label=label,
        mask=mask,
        status=StructureStatus.ACTUAL,
        confidence=confidence,
        notes="Атласная сегментация SynthSeg (FreeSurfer)",
    )


def segment_regions(
    seg: sitk.Image,
) -> dict[str, AnatomicalStructure]:
    """Map a labeled SynthSeg volume to the structures of NeuroMap 3D.

    Parameters
    ----------
    seg:
        The labeled volume written by ``mri_synthseg``.  It shares the grid of
        the input volume; a different grid is resampled onto the reference
        geometry by the caller.

    Returns
    -------
    dict
        Mapping of the structure key to an :class:`AnatomicalStructure`.  The
        keys ``cerebrum``, ``cerebral_left`` and ``cerebral_right`` carry the
        cerebral hemispheres; the remaining keys are the tissue classes and the
        deep structures (see :data:`STRUCTURE_LABELS`).
    """
    labels = np.round(sitk.GetArrayFromImage(seg)).astype(np.int32)

    structures: dict[str, AnatomicalStructure] = {}
    for key, selected in STRUCTURE_LABELS.items():
        structures[key] = _structure(key, labels, seg, selected)

    # The cerebral hemispheres: the cerebrum is the union of the two, the left
    # and the right masks come directly from the SynthSeg labels.
    cerebrum = _binary_mask(labels, _LEFT_CEREBRAL + _RIGHT_CEREBRAL, seg)
    left = _binary_mask(labels, _LEFT_CEREBRAL, seg)
    right = _binary_mask(labels, _RIGHT_CEREBRAL, seg)
    for key, mask in (
        ("cerebrum", cerebrum),
        ("cerebral_left", left),
        ("cerebral_right", right),
    ):
        label, confidence = _STRUCTURE_META[key]
        has_voxels = bool(sitk.GetArrayViewFromImage(mask).any())
        structures[key] = AnatomicalStructure(
            key=key,
            label=label,
            mask=mask if has_voxels else None,
            status=StructureStatus.ACTUAL if has_voxels else StructureStatus.UNAVAILABLE,
            confidence=confidence if has_voxels else 0.0,
            notes="Атласная сегментация SynthSeg (FreeSurfer)",
        )

    return structures
