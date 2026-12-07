"""FreeSurfer SynthStrip backend for the brain extraction.

SynthStrip is an optional external dependency.  The module therefore never
pretends that the tool is present: the availability is probed explicitly, the
version of the backend is reported, and a missing installation raises
:class:`SynthStripUnavailableError` instead of silently falling back to a
different algorithm.

The backend is executed as an external process, so the call never blocks the
user interface: the segmentation stage itself already runs inside a worker
process (see :mod:`neuromap3d.core.task_runner`).
"""

from __future__ import annotations

import ast
import os
import re
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import SimpleITK as sitk

__all__ = [
    "SynthStripInfo",
    "SynthStripError",
    "SynthStripUnavailableError",
    "SynthStripRun",
    "detect_synthstrip",
    "run_synthstrip",
    "run_synthstrip_ex",
    "synthstrip_mask",
    "resolve_python",
    "predict_tensor_shape",
    "estimate_peak_bytes",
    "choose_conform_level",
    "physical_memory_bytes",
    "default_memory_budget",
    "SYNTHSTRIP_EXECUTABLE",
    "SYNTHSTRIP_PYTHON_ENV",
]

#: Name of the SynthStrip executable of FreeSurfer.
SYNTHSTRIP_EXECUTABLE = "mri_synthstrip"

#: Environment variable with the interpreter that has to run the backend.
#:
#: It is only needed when the interpreter of the script cannot import the
#: modules of the backend - the typical case is a virtual environment
#: without torch, while the machine has a system Python with torch.
SYNTHSTRIP_PYTHON_ENV = "SYNTHSTRIP_PYTHON"

#: Default timeout of the external process (seconds).
#:
#: The inference of the model runs on the CPU and needs a few minutes for a
#: volume of a typical head study, so the limit is generous.
DEFAULT_TIMEOUT_S = 3600.0

#: The resolution of the grid the backend conforms the volume to before the
#: inference.  The script hard-codes ``voxsize=1.0``, so the physical size of
#: the head decides the size of the tensor and with it the peak memory.
BACKEND_VOXSIZE_MM = 1.0

#: The tensor of the backend is rounded up to a multiple of this grid.
BACKEND_GRID = 64

#: The tensor of the backend is never smaller than this and never larger.
BACKEND_MIN_SHAPE = 192
BACKEND_MAX_SHAPE = 320

#: Peak memory of the inference per voxel of the tensor, for a backend whose
#: torch provides the oneDNN backend (``torch.backends.mkldnn``).
#:
#: The value was measured on the reference implementation (Linux, oneDNN):
#: a tensor of 256^3 voxels needs about 3 GB.  It is deliberately generous,
#: because the estimate is used to decide whether the inference can be
#: started at all.
PEAK_BYTES_PER_VOXEL_ONEDNN = 192

#: Peak memory of the inference without the oneDNN backend.
#:
#: The macOS wheels of torch do not ship oneDNN, so the 3D convolutions fall
#: back to a naive implementation whose scratch buffers dominate the memory.
#: Measured on Apple Silicon: 128^3 -> ~8.9 GB, 192^3 -> ~11.7 GB and
#: 256^3 -> ~12 GB (the process is killed beyond that on a 16 GB machine).
#: The estimate is therefore a fixed floor (the scratch of the full-resolution
#: layers) plus a per-voxel term.  It is deliberately generous: an
#: underestimated peak ends in the process being killed by the system.
PEAK_FIXED_BYTES_NAIVE = 8_000_000_000
PEAK_BYTES_PER_VOXEL_NAIVE = 600

#: The steps of the fallback ladder of the backend.  Every step is a pair of
#: the conform resolution and the smallest tensor the backend may build.
#:
#: The backend rounds the shape of the tensor up to a multiple of 64 voxels
#: and never below 192.  The last two steps lower that limit as well: with
#: the limit of the backend a conform of 2 mm still produces a tensor of
#: 192^3 voxels, so the coarser conform would not save any memory.
CONFORM_LADDER = (
    (1.0, 192),
    (1.5, 192),
    (2.0, 128),
    (3.0, 128),
)

#: Share of the memory that is free that the inference is allowed to use.
DEFAULT_MEMORY_SHARE = 0.6

#: The probe of an interpreter.  The modules are only looked for, they are
#: not imported: the check stays fast and does not load the neural network
#: library into the memory of the application.
_PROBE_CODE = (
    "import importlib.util, sys;"
    "mods = sys.argv[1:];"
    "missing = [m for m in mods if importlib.util.find_spec(m) is None];"
    "print(','.join(missing));"
    "sys.exit(0 if not missing else 1)"
)

#: Cache of the interpreter resolution (the key contains the script, the
#: override and the requirements of the script).
_PYTHON_CACHE: dict[tuple, tuple[str | None, set[str]]] = {}


class SynthStripError(RuntimeError):
    """The SynthStrip backend failed."""


class SynthStripUnavailableError(SynthStripError):
    """SynthStrip is not installed or not reachable.

    The error is raised instead of falling back to another algorithm: the
    application has to report the missing backend and let the user choose the
    legacy method explicitly.
    """


@dataclass
class SynthStripInfo:
    """Availability and version of the SynthStrip backend."""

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
            return f"SynthStrip недоступен: {self.message}"
        version = self.version or "версия неизвестна"
        return f"SynthStrip доступен ({version}): {self.executable}"


def _freesurfer_version() -> str | None:
    """Version of the FreeSurfer installation (best effort)."""
    home = os.environ.get("FREESURFER_HOME", "")
    if home:
        stamp = Path(home) / "build-stamp.txt"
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


def _resolve_executable(executable: str | Path | None = None) -> Path | None:
    """Locate the ``mri_synthstrip`` script.

    The lookup order is: the explicit path, the environment variable
    ``SYNTHSTRIP_BIN``, the directory of ``FREESURFER_HOME`` and finally
    ``PATH``.
    """
    if executable is not None:
        path = Path(executable)
        return path if path.exists() else None

    from_env = os.environ.get("SYNTHSTRIP_BIN", "").strip()
    if from_env:
        path = Path(from_env)
        if path.exists():
            return path

    freesurfer_home = os.environ.get("FREESURFER_HOME", "").strip()
    if freesurfer_home:
        # A complete FreeSurfer installation keeps the scripts in ``bin``,
        # the standalone layout (the one of the official Docker image) keeps
        # the script in the root of the tree.
        for candidate in (
            Path(freesurfer_home) / "bin" / SYNTHSTRIP_EXECUTABLE,
            Path(freesurfer_home) / SYNTHSTRIP_EXECUTABLE,
        ):
            if candidate.exists():
                return candidate

    found = shutil.which(SYNTHSTRIP_EXECUTABLE)
    return Path(found) if found else None


def find_model_weights() -> Path | None:
    """Locate the weights of the SynthStrip model.

    The lookup order is the environment variable ``SYNTHSTRIP_MODEL``, then
    ``$FREESURFER_HOME/models/synthstrip*.pt``.  When the weights are found,
    the environment variable ``FREESURFER_HOME`` is not needed any more: the
    path is passed to the script explicitly.
    """
    from_env = os.environ.get("SYNTHSTRIP_MODEL", "").strip()
    if from_env:
        path = Path(from_env)
        if path.exists():
            return path

    freesurfer_home = os.environ.get("FREESURFER_HOME", "").strip()
    if freesurfer_home:
        models = Path(freesurfer_home) / "models"
        for name in ("synthstrip.nocsf.1.pt", "synthstrip.1.pt"):
            candidate = models / name
            if candidate.exists():
                return candidate
    return None


# ---------------------------------------------------------------------------
# The memory of the inference
# ---------------------------------------------------------------------------
def _tissue_extent_mm(image: sitk.Image) -> np.ndarray:
    """The physical extent of the tissue of a volume, per axis.

    The backend crops the volume to the bounding box of the tissue before
    the inference, so only the tissue decides the size of the tensor.  The
    extent is returned in the order of the axes of the volume (x, y, z).
    """
    size = np.asarray(image.GetSize(), dtype=float)
    spacing = np.asarray(image.GetSpacing(), dtype=float)
    extent = size * spacing

    array = sitk.GetArrayViewFromImage(image)
    if array.size == 0:
        return extent
    tissue = np.isfinite(array) & (array != 0)
    if not tissue.any():
        return extent

    # The array of SimpleITK is indexed ``[z, y, x]``, so the array axis
    # ``a`` belongs to the physical axis ``2 - a``.
    for axis in range(3):
        others = tuple(index for index in range(3) if index != axis)
        along = np.where(tissue.any(axis=others))[0]
        if along.size == 0:
            continue
        length = int(along.max() - along.min() + 1)
        extent[2 - axis] = length * spacing[2 - axis]
    return extent


def predict_tensor_shape(
    image: sitk.Image,
    voxsize_mm: float = BACKEND_VOXSIZE_MM,
    min_shape: int = BACKEND_MIN_SHAPE,
) -> tuple[int, int, int]:
    """The shape of the tensor that the backend builds for a volume.

    The backend conforms the volume to an isotropic grid (1 mm by default),
    crops it to the bounding box of the tissue and rounds the shape up to a
    multiple of 64 voxels - never below ``min_shape`` and never above 320
    voxels per axis.  The peak memory of the inference is proportional to
    the number of voxels of that tensor, so the shape has to be known before
    the backend is started.

    The result is given in the order of the axes of the volume (x, y, z).
    The number of voxels does not depend on the orientation, but the axes
    of the result are not interchangeable.
    """
    extent = _tissue_extent_mm(image)
    at_voxsize = np.ceil(extent / max(float(voxsize_mm), 1e-6))
    shape = np.clip(
        np.ceil(at_voxsize / BACKEND_GRID).astype(int) * BACKEND_GRID,
        int(min_shape),
        BACKEND_MAX_SHAPE,
    )
    return int(shape[0]), int(shape[1]), int(shape[2])


def estimate_peak_bytes(
    tensor_shape: tuple[int, int, int], *, one_dnn: bool = False
) -> int:
    """The peak memory of the inference for a tensor of that shape.

    ``one_dnn`` selects the calibration of the backend.  With the oneDNN
    backend the peak follows the number of the voxels.  Without it (the macOS
    wheels of torch) the naive convolution fallback adds a large fixed floor,
    so the estimate is the floor plus a per-voxel term and stays conservative.
    """
    voxels = int(tensor_shape[0]) * int(tensor_shape[1]) * int(tensor_shape[2])
    if one_dnn:
        return voxels * PEAK_BYTES_PER_VOXEL_ONEDNN
    return PEAK_FIXED_BYTES_NAIVE + voxels * PEAK_BYTES_PER_VOXEL_NAIVE


def physical_memory_bytes() -> int | None:
    """The physical memory of the machine, when it can be determined."""
    try:
        page_size = os.sysconf("SC_PAGE_SIZE")
        pages = os.sysconf("SC_PHYS_PAGES")
        if page_size > 0 and pages > 0:
            return int(page_size) * int(pages)
    except (AttributeError, ValueError, OSError):
        pass

    try:
        completed = subprocess.run(
            ["sysctl", "-n", "hw.memsize"],
            capture_output=True,
            text=True,
            timeout=10.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    value = (completed.stdout or "").strip()
    return int(value) if value.isdigit() else None


def available_memory_bytes() -> int | None:
    """The memory that can be handed to the inference right now.

    The physical memory is not the limit: the machine can be busy, and macOS
    compresses the memory instead of swapping it out.  A process that holds
    more than a half of the compressed memory is killed by the system
    ("killing ... due to low-swap"), so the free memory is what decides
    whether the inference can be started at all.
    """
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        try:
            for line in meminfo.read_text("utf-8", errors="ignore").splitlines():
                if line.startswith("MemAvailable:"):
                    value = line.split()[1]
                    return int(value) * 1024
        except (OSError, ValueError, IndexError):
            return None
        return None

    if not sys.platform.startswith("darwin"):
        return None

    try:
        completed = subprocess.run(
            ["vm_stat"], capture_output=True, text=True, timeout=10.0, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return None

    counters: dict[str, int] = {}
    for line in (completed.stdout or "").splitlines():
        if ":" not in line:
            continue
        name, _, value = line.partition(":")
        digits = value.strip().rstrip(".")
        if digits.isdigit():
            counters[name.strip()] = int(digits)
    if not counters:
        return None

    try:
        page_size = os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, ValueError, OSError):
        page_size = 4096
    # The pages that can be used for a new allocation without a swap.
    usable = (
        counters.get("Pages free", 0)
        + counters.get("Pages inactive", 0)
        + counters.get("Pages speculative", 0)
        + counters.get("Pages purgeable", 0)
    )
    return usable * page_size


def default_memory_budget() -> int | None:
    """The memory that the inference may use, when nothing is configured.

    The budget follows the memory that is free at the moment: a machine that
    is busy with other programs gets a coarser conform instead of a killed
    process.
    """
    available = available_memory_bytes()
    if available is not None:
        return int(available * DEFAULT_MEMORY_SHARE)
    total = physical_memory_bytes()
    if total is None:
        return None
    return int(total * DEFAULT_MEMORY_SHARE)


@dataclass(frozen=True)
class ConformStep:
    """One step of the fallback ladder of the backend."""

    #: The resolution the volume is conformed to, in millimetres.
    voxsize_mm: float
    #: The smallest tensor the backend may build at that resolution.
    min_shape: int
    #: The shape of the tensor.
    tensor_shape: tuple[int, int, int]
    #: The estimated peak memory of the inference, in bytes.
    peak_bytes: int

    @property
    def key(self) -> tuple[float, int]:
        return (self.voxsize_mm, self.min_shape)

    @property
    def voxels(self) -> int:
        return int(np.prod(self.tensor_shape))


def conform_steps(
    image: sitk.Image,
    budget_bytes: int | None = None,
    preferred_mm: float = 0.0,
    *,
    one_dnn: bool = False,
) -> list[ConformStep]:
    """The steps of the fallback ladder for a volume, from fine to coarse."""
    ladder = list(CONFORM_LADDER)
    if preferred_mm and preferred_mm > 0:
        forced = float(preferred_mm)
        # The forced resolution keeps the tensor floor of the ladder for that
        # resolution (2 mm and coarser lower it to 128): without that floor the
        # backend would still build a tensor of 192^3 voxels and the coarser
        # conform would not save any memory.
        forced_min = next(
            (min_shape for voxsize_mm, min_shape in CONFORM_LADDER if voxsize_mm == forced),
            BACKEND_MIN_SHAPE,
        )
        ladder = [(forced, forced_min)] + [
            step for step in ladder if step[0] != forced
        ]

    steps: list[ConformStep] = []
    for voxsize_mm, min_shape in ladder:
        shape = predict_tensor_shape(image, voxsize_mm, min_shape)
        steps.append(
            ConformStep(
                voxsize_mm=voxsize_mm,
                min_shape=min_shape,
                tensor_shape=shape,
                peak_bytes=estimate_peak_bytes(shape, one_dnn=one_dnn),
            )
        )
    return steps


def choose_conform_level(
    image: sitk.Image,
    budget_bytes: int | None,
    preferred_mm: float = 0.0,
    *,
    one_dnn: bool = False,
) -> ConformStep:
    """The conform the backend should use for a volume.

    The native resolution of the backend (1 mm) is used whenever its tensor
    fits into the budget.  A coarser resolution reduces the number of the
    voxels of the tensor and with it the peak memory; the coarsest step that
    still fits is chosen.  A ``preferred_mm`` above zero forces a
    resolution.

    The result carries the resolution, the smallest tensor the backend may
    build at that resolution, the shape of the tensor and the estimated peak
    memory of the inference.
    """
    steps = conform_steps(image, budget_bytes, preferred_mm, one_dnn=one_dnn)
    if budget_bytes is None:
        return steps[0]

    for step in steps:
        if step.peak_bytes <= budget_bytes:
            return step

    # Not a single step fits: the least memory is used.  When several steps
    # share that minimum (for example a conform of 2 mm and of 3 mm both
    # produce a tensor of 128^3 voxels), the finest resolution keeps the most
    # accuracy, so it wins.
    return min(steps, key=lambda s: (s.peak_bytes, s.voxsize_mm))


def _patched_script(
    script: Path,
    voxsize_mm: float,
    min_shape: int,
    directory: Path,
) -> Path | None:
    """A copy of the backend script with a coarser conform resolution.

    The script of the backend conforms the volume to an isotropic grid of
    1 mm and never builds a tensor below 192 voxels per axis; the size of
    the tensor follows from both, and with it the peak memory of the
    inference.  The copy changes the conform resolution and the lower limit
    of the tensor.

    The copy is patched only when the source really contains the expected
    calls, so that an update of the backend cannot be mis-patched silently.
    The original file is never changed.
    """
    try:
        source = script.read_text("utf-8", errors="ignore")
    except OSError:
        return None

    needle = f"voxsize={BACKEND_VOXSIZE_MM!r}"
    floor = f"* {BACKEND_GRID}, {BACKEND_MIN_SHAPE}, {BACKEND_MAX_SHAPE})"
    if needle not in source or floor not in source:
        return None

    patched = source.replace(needle, f"voxsize={float(voxsize_mm)!r}")
    patched = patched.replace(
        floor, f"* {BACKEND_GRID}, {int(min_shape)}, {BACKEND_MAX_SHAPE})"
    )

    # The copy goes into a directory of its own: the script of the
    # installation must never be overwritten.
    patched_dir = directory / "patched"
    try:
        patched_dir.mkdir(parents=True, exist_ok=True)
        target = patched_dir / script.name
        target.write_text(patched, "utf-8")
        target.chmod(target.stat().st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)
    except OSError:
        return None
    return target


# ---------------------------------------------------------------------------
# The interpreter of the backend
# ---------------------------------------------------------------------------
def _script_requirements(script: Path) -> set[str]:
    """The third party modules that the backend script needs.

    The modules are looked up statically, so that the check of an
    interpreter stays cheap.  The imports inside the functions of the script
    (the backend imports torch only when it really runs) are found as well.
    """
    try:
        source = script.read_text("utf-8", errors="ignore")
    except OSError:
        return set()
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return set()

    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                modules.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module:
                modules.add(node.module.split(".")[0])

    standard = set(sys.stdlib_module_names)
    return {
        name for name in modules if name not in standard and not name.startswith("_")
    }


def _shebang_interpreter(script: Path) -> str | None:
    """The interpreter that the script would use with its shebang."""
    try:
        with script.open("r", encoding="utf-8", errors="ignore") as handle:
            first = handle.readline()
    except OSError:
        return None
    if not first.startswith("#!"):
        return None

    parts = first[2:].strip().split()
    if not parts:
        return None
    program = parts[0]
    if Path(program).name == "env":
        # ``#!/usr/bin/env python3``: the interpreter is looked up in PATH.
        if len(parts) < 2:
            return None
        return shutil.which(parts[1])
    return program if Path(program).exists() else None


def _missing_modules(python: str, modules: set[str]) -> set[str]:
    """The modules that an interpreter cannot provide."""
    if not modules:
        return set()
    try:
        completed = subprocess.run(
            [python, "-c", _PROBE_CODE, *sorted(modules)],
            capture_output=True,
            text=True,
            timeout=30.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return set(modules)

    missing = {name for name in (completed.stdout or "").strip().split(",") if name}
    if not missing and completed.returncode != 0:
        # The interpreter did not run the probe at all.
        return set(modules)
    return missing


def _interpreter_candidates(script: Path) -> list[str]:
    """The interpreters that are able to run the backend, in order."""
    candidates: list[str] = []
    shebang = _shebang_interpreter(script)
    if shebang:
        candidates.append(shebang)
    found = shutil.which("python3")
    if found:
        candidates.append(found)
    if sys.executable:
        candidates.append(sys.executable)
    candidates.extend(
        [
            "/usr/bin/python3",
            "/usr/local/bin/python3",
            "/opt/homebrew/bin/python3",
        ]
    )

    unique: list[str] = []
    for candidate in candidates:
        if candidate and candidate not in unique:
            unique.append(candidate)
    return unique


def _choose_python(
    script: Path,
    requirements: set[str],
    override_env: str = SYNTHSTRIP_PYTHON_ENV,
) -> tuple[str | None, set[str]]:
    """The interpreter for the script and the modules it cannot provide.

    The interpreter is ``None`` when the script has to be started with its
    own shebang, because the shebang interpreter already provides the
    modules.  Otherwise the interpreter of the first candidate that provides
    them is returned.

    ``override_env`` names the environment variable that holds the explicit
    interpreter; SynthStrip and SynthSeg use their own.
    """
    if not requirements:
        return None, set()

    override = os.environ.get(override_env, "").strip()
    shebang = _shebang_interpreter(script)

    if override:
        # The explicit choice of the user is honoured, but only when the
        # interpreter really provides the modules of the backend.
        missing = _missing_modules(override, requirements)
        return (override, set()) if not missing else (None, missing)

    if shebang:
        missing = _missing_modules(shebang, requirements)
        if not missing:
            return None, set()

    for candidate in _interpreter_candidates(script):
        if candidate == shebang:
            continue
        missing = _missing_modules(candidate, requirements)
        if not missing:
            return candidate, set()

    return None, set(requirements)


def resolve_python(
    script: str | Path | None = None,
    override_env: str = SYNTHSTRIP_PYTHON_ENV,
) -> str | None:
    """The interpreter that is able to run the backend script.

    ``None`` means that the script is started with its own shebang, which is
    the normal case.  An interpreter is only returned when the shebang
    interpreter cannot provide the modules of the backend: the script of
    FreeSurfer starts with ``#!/usr/bin/env python3``, so it uses the Python
    of the environment of the application - and a virtual environment
    usually has no torch.

    ``override_env`` names the environment variable that holds the explicit
    interpreter; SynthStrip and SynthSeg use their own.
    """
    if script is None:
        resolved = _resolve_executable()
        if resolved is None:
            return None
        script = resolved
    path = Path(script)

    requirements = _script_requirements(path)
    if not requirements:
        return None

    override = os.environ.get(override_env, "").strip()
    shebang = _shebang_interpreter(path)
    key = (str(path), shebang or "", override, tuple(sorted(requirements)))
    if key not in _PYTHON_CACHE:
        _PYTHON_CACHE[key] = _choose_python(path, requirements, override_env=override_env)
    return _PYTHON_CACHE[key][0]


def _missing_from_traceback(text: str) -> str | None:
    """The module that the traceback of the backend complains about."""
    match = re.search(r"No module named '([^']+)'", text)
    return match.group(1) if match else None


def _interpreter_has_onednn(python: str | None) -> bool:
    """Whether the torch of an interpreter provides the oneDNN backend.

    The oneDNN backend (``torch.backends.mkldnn``) makes the 3D convolutions
    of the model memory-efficient; without it the naive fallback needs
    several times more memory.  The peak memory is therefore estimated per
    regime.  The check is one short subprocess call; the result is cheap and
    safe to cache, but the interpreter is only resolved once per run anyway.
    """
    if not python:
        return False
    code = (
        "import torch;"
        "backend = getattr(torch.backends, 'mkldnn', None);"
        "print('1' if backend is not None and backend.is_available() else '0')"
    )
    try:
        completed = subprocess.run(
            [python, "-c", code],
            capture_output=True,
            text=True,
            timeout=30.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return (completed.stdout or "").strip() == "1"


def detect_synthstrip() -> SynthStripInfo:
    """Probe whether SynthStrip can be used.

    The check is cheap (a lookup in ``PATH`` plus, at most, one short
    subprocess call for the version) and is safe to call repeatedly.
    """
    executable = _resolve_executable()
    if executable is None:
        return SynthStripInfo(
            available=False,
            message=(
                f"исполняемый файл {SYNTHSTRIP_EXECUTABLE} не найден в PATH; "
                "установите FreeSurfer, укажите путь в переменной "
                "SYNTHSTRIP_BIN или выберите режим Legacy"
            ),
        )

    version = _freesurfer_version()
    weights = find_model_weights()
    details = {"model_weights": str(weights) if weights else None}
    if weights is None:
        details["hint"] = (
            "веса модели не найдены: укажите FREESURFER_HOME или передайте путь "
            "к файлу synthstrip.nocsf.1.pt"
        )

    # The backend needs the modules of its own environment (torch, surfa).
    # When no interpreter provides them, the backend cannot run at all and
    # the user has to know it before the segmentation starts.
    requirements = _script_requirements(executable)
    if requirements:
        details["requirements"] = sorted(requirements)
        python, missing = _choose_python(executable, requirements)
        details["python"] = python
        if missing:
            override = os.environ.get(SYNTHSTRIP_PYTHON_ENV, "").strip()
            reason = (
                f"интерпретатор из {SYNTHSTRIP_PYTHON_ENV} ({override}) не "
                "содержит их"
                if override
                else "ни один интерпретатор Python не содержит их"
            )
            return SynthStripInfo(
                available=False,
                executable=str(executable),
                version=version,
                message=(
                    f"{SYNTHSTRIP_EXECUTABLE} найден, но {reason}: "
                    f"{', '.join(sorted(missing))}. Установите их в интерпретатор "
                    f"SynthStrip или укажите нужный Python в переменной "
                    f"{SYNTHSTRIP_PYTHON_ENV}."
                ),
                details=details,
            )

    return SynthStripInfo(
        available=True,
        executable=str(executable),
        version=version,
        message="backend доступен",
        details=details,
    )


@dataclass
class SynthStripRun:
    """The outcome of a run of the backend.

    The provenance of the run is part of the result: the conform resolution
    that was used and the memory the inference needed are reported, so that
    a reduced resolution is visible in the report of the segmentation.
    """

    mask_path: Path
    #: The resolution the volume was conformed to, in millimetres.
    conform_voxsize_mm: float = BACKEND_VOXSIZE_MM
    #: The shape of the tensor of the inference.
    tensor_shape: tuple[int, int, int] = (0, 0, 0)
    #: The estimated peak memory of the inference, in bytes.
    estimated_peak_bytes: int = 0
    #: The budget the estimate was checked against, in bytes.
    budget_bytes: int | None = None
    #: True when a coarser conform was used than the native one.
    reduced_resolution: bool = False
    #: True when the backend was started with a patched copy of its script.
    patched_backend: bool = False

    def to_dict(self) -> dict:
        return {
            "conform_voxsize_mm": self.conform_voxsize_mm,
            "tensor_shape": list(self.tensor_shape),
            "estimated_peak_mb": round(self.estimated_peak_bytes / (1024 * 1024)),
            "budget_mb": (
                None if self.budget_bytes is None
                else round(self.budget_bytes / (1024 * 1024))
            ),
            "reduced_resolution": self.reduced_resolution,
        }


def _is_csf_free_model(path: Path) -> bool:
    """True when the file with the weights belongs to the model without CSF."""
    return "nocsf" in path.name.lower()


def _cfs_free_weights(model: Path) -> Path | None:
    """The weights of the model without the cerebrospinal fluid.

    The backend only uses the ``--no-csf`` flag to choose the weights, and
    it ignores the flag as soon as a model is given.  A mask without the
    cerebrospinal fluid therefore needs the weights of the model without it.
    """
    for name in ("synthstrip.nocsf.1.pt", "synthstrip.nocsf.pt"):
        candidate = model.parent / name
        if candidate.exists():
            return candidate
    return None


def run_synthstrip_ex(
    image: sitk.Image,
    output_path: str | Path,
    *,
    no_csf: bool = True,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    extra_args: list[str] | None = None,
    model_path: str | Path | None = None,
    executable: str | Path | None = None,
    threads: int | None = None,
    memory_budget_bytes: int | None = None,
    conform_voxsize_mm: float = 0.0,
) -> SynthStripRun:
    """Run SynthStrip on a volume and describe the run.

    Parameters
    ----------
    image:
        Input volume in the RAS convention.  Its geometry is preserved.
    output_path:
        Target of the **binary brain mask** (the ``-m`` output of SynthStrip).
    no_csf:
        Remove the cerebrospinal fluid from the mask (the default of
        SynthStrip, which is what a brain mask needs).
    timeout_s:
        Timeout of the external process.
    model_path:
        Explicit path to the model weights.  When the weights are inside
        ``$FREESURFER_HOME/models`` the backend finds them itself and honours
        the ``--no-csf`` flag; otherwise the path is passed explicitly.
    executable:
        Explicit path to the ``mri_synthstrip`` script.  When it is omitted,
        the script is looked up in ``PATH`` and in ``$SYNTHSTRIP_BIN``.
    threads:
        Number of CPU threads for the inference.  The threads influence the
        speed of the inference, **not** its peak memory: the memory is
        decided by the size of the tensor, which follows from the resolution
        of the conform.
    memory_budget_bytes:
        The memory the inference may use.  When the tensor of the native
        resolution does not fit, a coarser conform is used.  ``None`` leaves
        the choice to the backend.
    conform_voxsize_mm:
        A resolution above zero forces the conform of the backend to that
        value; 0 lets the backend use its own resolution.

    Raises
    ------
    SynthStripUnavailableError
        When SynthStrip is not installed.
    SynthStripError
        When the backend fails or produces no usable mask.
    """
    resolved = _resolve_executable(executable)
    if resolved is None:
        raise SynthStripUnavailableError(
            "SynthStrip недоступен: исполняемый файл mri_synthstrip не найден "
            "в PATH. Установите FreeSurfer или укажите путь в переменной "
            "SYNTHSTRIP_BIN."
        )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # The backend only uses the ``--no-csf`` flag to choose the weights and
    # ignores the flag as soon as a model is given.  A mask without the
    # cerebrospinal fluid therefore needs the weights of the model without it:
    # they are chosen here, so that the flag never contradicts the result.
    model = Path(model_path) if model_path is not None else None
    if model is not None and no_csf and not _is_csf_free_model(model):
        without_csf = _cfs_free_weights(model)
        if without_csf is None:
            raise SynthStripError(
                f"Веса модели {model.name} содержат ликвор, а запрошена маска "
                "без ликвора. Укажите synthstrip.nocsf.1.pt в переменной "
                "SYNTHSTRIP_MODEL или положите веса в $FREESURFER_HOME/models."
            )
        model = without_csf
    pass_model = model is not None

    # The script of FreeSurfer starts with ``#!/usr/bin/env python3`` and
    # therefore uses the Python of the environment of the application.  When
    # that interpreter cannot provide the modules of the backend (torch,
    # surfa), the script is started with an interpreter that can.
    python = resolve_python(resolved)

    # Whether the torch of that interpreter has oneDNN decides how much memory
    # the inference needs: without it the naive convolution fallback of the
    # macOS wheels needs several times more.  The estimate is calibrated per
    # regime, so it has to be known before the conform level is chosen.
    interpreter = python or _shebang_interpreter(resolved)
    one_dnn = _interpreter_has_onednn(interpreter)

    # The size of the tensor of the inference decides its peak memory, so it
    # is calculated before the backend is started.  A coarser conform reduces
    # it; the backend itself always uses a grid of 1 mm.
    conform = choose_conform_level(
        image, memory_budget_bytes, preferred_mm=conform_voxsize_mm, one_dnn=one_dnn
    )
    level = conform.voxsize_mm
    tensor_shape = conform.tensor_shape
    peak = conform.peak_bytes

    with tempfile.TemporaryDirectory(prefix="neuromap3d-synthstrip-") as tmp:
        directory = Path(tmp)
        source = directory / "input.nii.gz"
        sitk.WriteImage(image, str(source), True)

        backend = resolved
        patched = False
        if level > BACKEND_VOXSIZE_MM:
            patched_backend = _patched_script(
                resolved, level, conform.min_shape, directory
            )
            if patched_backend is not None:
                backend = patched_backend
                patched = True

        command = []
        if python:
            command.append(python)
        command.extend(
            [
                str(backend),
                # The long names have to be spelled out: argparse accepts
                # unambiguous abbreviations, but ``--m`` matches both ``--mask``
                # and ``--model`` and is therefore rejected.
                "--image",
                str(source),
                # The binary mask is the ``--mask`` output; ``--out`` would write
                # the stripped image, which is not what the mask needs.
                "--mask",
                str(output_path),
            ]
        )
        if no_csf:
            command.append("--no-csf")
        if pass_model and model is not None:
            command.extend(["--model", str(model)])
        if threads is not None and threads > 0:
            command.extend(["--threads", str(int(threads))])
        if extra_args:
            command.extend(str(a) for a in extra_args)

        # A mask of a previous run must not be mistaken for the result of
        # this one: the file is removed before the backend is started.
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
            )
        except subprocess.TimeoutExpired as exc:
            raise SynthStripError(
                f"SynthStrip не завершился за {timeout_s:.0f} с"
            ) from exc
        except OSError as exc:  # pragma: no cover - depends on the system
            raise SynthStripError(f"SynthStrip не удалось запустить: {exc}") from exc

        if completed.returncode != 0:
            message = (completed.stderr or completed.stdout or "").strip()
            missing = _missing_from_traceback(message)
            if missing:
                interpreter = python or "интерпретатор скрипта"
                raise SynthStripError(
                    f"SynthStrip не может быть запущен: {interpreter} не "
                    f"содержит модуль {missing}. Установите его в этот "
                    f"интерпретатор или укажите нужный Python в переменной "
                    f"{SYNTHSTRIP_PYTHON_ENV}."
                )
            if completed.returncode == -signal.SIGKILL:
                raise SynthStripError(
                    "SynthStrip был принудительно завершён системой "
                    f"(нехватка памяти: оценка требовала "
                    f"{peak / (1024 * 1024):.0f} МБ, "
                    f"тензор {tensor_shape[0]}x{tensor_shape[1]}x"
                    f"{tensor_shape[2]}). Освободите память или уменьшите "
                    "разрешение вывода (настройка «Разрешение SynthStrip»)."
                )
            raise SynthStripError(
                f"SynthStrip завершился с кодом {completed.returncode}: {message[-500:]}"
            )

    if not output_path.exists():
        raise SynthStripError("SynthStrip не создал файл маски")

    return SynthStripRun(
        mask_path=output_path,
        conform_voxsize_mm=level,
        tensor_shape=tensor_shape,
        estimated_peak_bytes=peak,
        budget_bytes=memory_budget_bytes,
        reduced_resolution=level > BACKEND_VOXSIZE_MM,
        patched_backend=patched,
    )


def run_synthstrip(
    image: sitk.Image,
    output_path: str | Path,
    *,
    no_csf: bool = True,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    extra_args: list[str] | None = None,
    model_path: str | Path | None = None,
    executable: str | Path | None = None,
    threads: int | None = None,
    memory_budget_bytes: int | None = None,
    conform_voxsize_mm: float = 0.0,
) -> Path:
    """Run SynthStrip on a volume and return the path of the brain mask.

    See :func:`run_synthstrip_ex` for the description of the parameters.
    """
    return run_synthstrip_ex(
        image,
        output_path,
        no_csf=no_csf,
        timeout_s=timeout_s,
        extra_args=extra_args,
        model_path=model_path,
        executable=executable,
        threads=threads,
        memory_budget_bytes=memory_budget_bytes,
        conform_voxsize_mm=conform_voxsize_mm,
    ).mask_path


def synthstrip_mask(
    image: sitk.Image,
    output_path: str | Path,
    *,
    no_csf: bool = True,
    timeout_s: float = DEFAULT_TIMEOUT_S,
) -> sitk.Image:
    """Run SynthStrip and return the brain mask as a SimpleITK image.

    The geometry of the input volume is restored: SynthStrip writes a mask
    with a slightly different header, but the mask belongs to the same voxel
    grid as the input.
    """
    path = run_synthstrip(
        image, output_path, no_csf=no_csf, timeout_s=timeout_s
    )
    mask = sitk.ReadImage(str(path))

    # The mask has to live on the grid of the input volume.  SynthStrip keeps
    # the geometry, but a corrupted or hand-made file may not - the mask is
    # then resampled onto the original grid (nearest neighbour, so that the
    # binary character of the mask survives).
    if mask.GetSize() != image.GetSize():
        resampler = sitk.ResampleImageFilter()
        resampler.SetReferenceImage(image)
        resampler.SetInterpolator(sitk.sitkNearestNeighbor)
        resampler.SetDefaultPixelValue(0)
        mask = resampler.Execute(mask)

    array = (sitk.GetArrayFromImage(mask) > 0).astype(np.uint8)
    result = sitk.GetImageFromArray(array)
    result.CopyInformation(image)
    return result
