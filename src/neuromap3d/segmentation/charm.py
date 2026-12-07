"""Run the optional SimNIBS CHARM tissue segmentation backend."""

from __future__ import annotations

from contextlib import nullcontext
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from typing import Callable

import SimpleITK as sitk

from ..mri.morphology import largest_component
from .backend_process import log_tail, run_logged

WHOLE_HEAD_MODE = "charm_head"
TISSUE_MAP_KEY = "charm_tissues"
_TISSUE_LABELS = {
    "white_matter": 1,
    "gray_matter": 2,
    "csf": 3,
    "scalp": 5,
}


class CharmError(RuntimeError):
    """CHARM could not produce a usable skull mask."""


def find_charm() -> Path | None:
    """Locate CHARM in PATH or in a standard SimNIBS installation on macOS."""
    override = os.environ.get("CHARM_BIN")
    if override:
        found = shutil.which(os.path.expanduser(override))
        return Path(found).resolve() if found else None
    found = shutil.which("charm")
    if found:
        return Path(found).resolve()
    candidates = [
        path
        for root in (Path.home() / "Applications", Path("/Applications"))
        for path in root.glob("SimNIBS-*/bin/charm")
        if path.is_file() and os.access(path, os.X_OK)
    ]
    return max(
        candidates,
        key=lambda path: tuple(int(n) for n in re.findall(r"\d+", path.parents[1].name)),
        default=None,
    )


def charm_environment() -> dict[str, str]:
    # OpenBLAS builds using OpenMP read OMP_NUM_THREADS instead.
    return {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "4"}


def require_freesurfer_support() -> tuple[Path, str]:
    executable = find_charm()
    if executable is None:
        raise CharmError("SimNIBS CHARM не найден. Укажите путь к charm через CHARM_BIN.")
    try:
        result = subprocess.run(
            [str(executable), "--help"], env=charm_environment(), timeout=60,
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            encoding="utf-8", errors="replace",
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise CharmError(f"Не удалось проверить запуск CHARM: {exc}") from exc
    if "--fs-dir" not in result.stdout:
        if result.returncode:
            raise CharmError(f"Не удалось запустить CHARM --help.\n{result.stdout[-2400:]}")
        raise CharmError(f"Установленный CHARM ({executable}) не поддерживает --fs-dir.")
    version = subprocess.run(
        [str(executable), "--version"], env=charm_environment(), timeout=60,
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        encoding="utf-8", errors="replace",
    )
    lines = version.stdout.strip().splitlines()
    return executable, lines[0] if lines and version.returncode == 0 else str(executable)


def full_result_paths(work: Path) -> tuple[Path, Path]:
    subject = work / "m2m_skull"
    return subject / "label_prep/tissue_labeling_upsampled.nii.gz", subject / "skull.msh"


def _bone_labels(labels: sitk.Image) -> sitk.Image:
    return (labels == 4) | (labels == 7) | (labels == 8)


def skull_from_labels(labels: sitk.Image, reference: sitk.Image) -> sitk.Image:
    """Select the SimNIBS bone classes and align the mask to the MRI grid."""
    if labels.GetDimension() != 3:
        raise CharmError("CHARM вернул разметку с неверной размерностью.")
    mask = sitk.Resample(_bone_labels(labels), reference, sitk.Transform(), sitk.sitkNearestNeighbor)
    if not sitk.GetArrayViewFromImage(mask).any():
        raise CharmError("В разметке CHARM не найдено ткани кости в пределах выбранного МРТ.")
    return mask


def head_masks_from_labels(labels: sitk.Image) -> dict[str, sitk.Image]:
    """Derive the display masks from one label map on the project grid."""
    masks = {key: labels == value for key, value in _TISSUE_LABELS.items()}
    masks["skull"] = _bone_labels(labels)
    if any(not sitk.GetArrayViewFromImage(mask).any() for mask in masks.values()):
        raise CharmError("В карте CHARM отсутствуют обязательные ткани головы.")
    masks["brain"] = masks["gray_matter"] | masks["white_matter"]
    # The 3D viewer and electrode placement need the outer contour, while
    # the separate scalp mask retains just the SimNIBS tissue class.
    masks["skin"] = largest_component(sitk.BinaryFillhole(labels != 0), minimum_size=1)
    return masks


def run_charm(
    source: str | Path | None,
    reference: sitk.Image,
    *,
    progress: Callable[[str], None] | None = None,
    on_warning: Callable[[str], None] | None = None,
    timeout_s: float = 7200,
    return_labels: bool = False,
    fs_dir: Path | None = None,
    work_dir: Path | None = None,
    executable: Path | None = None,
) -> sitk.Image:
    """Return a skull mask or the complete tissue map on the reference grid."""
    executable = executable or (require_freesurfer_support()[0] if fs_dir else find_charm())
    if executable is None:
        raise CharmError(
            "SimNIBS CHARM не найден. Установите SimNIBS или укажите путь к charm через CHARM_BIN."
        )

    if fs_dir is not None and work_dir is None:
        raise ValueError("A full CHARM run needs a persistent output directory")
    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
    workspace = (nullcontext(work_dir) if work_dir is not None else
                 tempfile.TemporaryDirectory(prefix="neuromap3d-charm-"))
    with workspace as directory:
        work = Path(directory).resolve()
        input_path = Path(source).resolve() if source is not None else work / "input.nii.gz"
        if source is None:
            sitk.WriteImage(reference, str(input_path), True)
        command = [str(executable), "skull", str(input_path), "--initatlas", "--segment"]
        environment = charm_environment()
        log_path = work / "charm.log"
        if fs_dir is not None:
            command += ["--surfaces", "--mesh", "--fs-dir", str(fs_dir.resolve())]
            (work / "command.txt").write_text("\n".join(command) + "\n", encoding="utf-8")
            try:
                code = run_logged(command, work, log_path, environment, timeout_s, progress)
            except (OSError, subprocess.TimeoutExpired) as exc:
                raise CharmError(f"Ошибка запуска CHARM. Журнал {log_path}. {exc}") from exc
        else:
            code = _run_tissue_segmentation(command, work, log_path, environment, timeout_s, progress)

        bus_signal = getattr(signal, "SIGBUS", None)
        recovered = False
        if code:
            detail = log_tail(log_path)
            # Some macOS builds report SIGBUS at shutdown after saving the results.
            recovered = (
                bus_signal is not None
                and code in (-bus_signal, 128 + bus_signal)
                and "INFO: charm run finished:" in detail
            )
            if not recovered:
                raise CharmError(f"CHARM завершился с кодом {code}.\n{detail}")

        labels_path, mesh_path = full_result_paths(work)
        if fs_dir and (not mesh_path.is_file() or not mesh_path.stat().st_size):
            raise CharmError(f"CHARM не создал FEM-сетку {mesh_path}.")
        try:
            labels = sitk.ReadImage(str(labels_path))
        except RuntimeError as exc:
            raise CharmError("Не удалось прочитать карту тканей CHARM.") from exc
        if return_labels:
            if labels.GetDimension() != 3:
                raise CharmError("CHARM вернул разметку с неверной размерностью.")
            result = sitk.Resample(labels, reference, sitk.Transform(), sitk.sitkNearestNeighbor)
        else:
            result = skull_from_labels(labels, reference)
        if recovered and on_warning:
            on_warning(
                f"CHARM аварийно завершился после записи результатов (код {code})."
            )
        return result


def _run_tissue_segmentation(command, work, log_path, environment, timeout_s, progress):
    """Keep the original CHARM tissue-only invocation and progress reporting."""
    grouped = os.name == "posix"
    handle_term = grouped and threading.current_thread() is threading.main_thread()

    def terminate_worker(_signum, _frame):
        raise SystemExit(1)

    previous_handler = signal.signal(signal.SIGTERM, terminate_worker) if handle_term else None
    try:
        with log_path.open("wb") as log, subprocess.Popen(
            command,
            cwd=work,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=environment,
            start_new_session=grouped,
        ) as process:
            try:
                started = time.monotonic()
                last_update = 0.0
                while process.poll() is None:
                    elapsed = time.monotonic() - started
                    if elapsed >= timeout_s:
                        raise CharmError(f"CHARM не завершился за {timeout_s / 60:g} мин.")
                    if progress and elapsed >= last_update:
                        minutes, seconds = divmod(int(elapsed), 60)
                        progress(f"CHARM: сегментация тканей головы… {minutes}:{seconds:02d}")
                        last_update = elapsed + 5.0
                    time.sleep(0.25)
            finally:
                if process.poll() is None:
                    if grouped:
                        try:
                            os.killpg(process.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                    else:
                        process.kill()
            code = process.returncode
    except OSError as exc:
        raise CharmError(f"Не удалось запустить CHARM: {exc}") from exc
    finally:
        if handle_term:
            signal.signal(signal.SIGTERM, previous_handler)

    return code
