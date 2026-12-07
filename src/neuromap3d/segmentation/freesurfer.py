"""Locate and run FreeSurfer, with a content-addressed subject cache."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from .backend_process import log_tail, run_logged

VOLUMES = ("orig", "aseg", "aparc+aseg")
HEMISPHERES = ("lh", "rh")
SURFACES = ("white", "pial")
LUT = "FreeSurferColorLUT.txt"
REQUIRED = (
    *(f"mri/{name}.mgz" for name in VOLUMES),
    *(f"surf/{hemi}.{name}" for hemi in HEMISPHERES
      for name in (*SURFACES, "sphere", "sphere.reg")),
    *(f"label/{hemi}.aparc.annot" for hemi in HEMISPHERES),
)


class FreeSurferError(RuntimeError):
    """FreeSurfer is unavailable or its reconstruction is incomplete."""


def find_freesurfer() -> Path:
    candidates = []
    configured = os.environ.get("FREESURFER_HOME")
    if configured:
        candidates.append(Path(configured).expanduser())
    executable = shutil.which("recon-all")
    if executable:
        candidates.append(Path(executable).resolve().parents[1])
    candidates.extend(sorted(Path("/Applications/freesurfer").glob("*"), reverse=True))
    candidates += [Path("/usr/local/freesurfer"), Path("/opt/freesurfer")]
    for root in candidates:
        if os.access(root / "bin/recon-all", os.X_OK) and (root / LUT).is_file():
            return root.resolve()
    raise FreeSurferError("FreeSurfer не найден. Укажите каталог установки в FREESURFER_HOME.")


def find_license(home: Path) -> Path:
    explicit = os.environ.get("FS_LICENSE")
    candidates = (
        [Path(explicit).expanduser()] if explicit else
        [home / ".license", home / "license.txt", Path.home() / ".license",
         Path.home() / ".freesurfer/license.txt", Path.home() / "freesurfer/license.txt"]
    )
    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.R_OK):
            return candidate.resolve()
    raise FreeSurferError(
        "Лицензия FreeSurfer не найдена. Укажите путь к выданной лицензии в FS_LICENSE."
    )


def source_digest(source: Path) -> str:
    digest = hashlib.sha256()
    with source.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_subject(subject: Path) -> None:
    missing = [name for name in REQUIRED
               if not (subject / name).is_file() or not (subject / name).stat().st_size]
    if missing:
        raise FreeSurferError("Неполный результат FreeSurfer: " + ", ".join(missing))


def run_freesurfer(
    source: Path, cache: Path, progress=None, *, classic: bool = False,
) -> Path:
    """Return a cache directory holding a completed subject, LUT and run metadata."""
    digest = source_digest(source)
    key = f"{digest}-classic" if classic else digest
    target = cache / key
    if (target / "run.json").is_file() and (target / LUT).is_file():
        validate_subject(target / "subject")
        if progress:
            progress("Повторно используются результаты FreeSurfer")
        return target

    home = find_freesurfer()
    license_path = find_license(home)
    cache = cache.resolve()
    target = cache / key
    cache.mkdir(parents=True, exist_ok=True)
    # recon-all's tcsh scripts use unquoted subject paths. The macOS GUI cache
    # lives in Application Support, so stage such runs in a space-free directory.
    stage_in_cache = not any(char.isspace() for char in str(cache))
    stage_dir = cache if stage_in_cache else Path("/tmp")
    work = Path(tempfile.mkdtemp(prefix=f"nm3d-{key[:12]}-", dir=stage_dir))
    log = work / "recon-all.stdout.log"
    staged_source = work / ("input.nii.gz" if source.name.endswith(".nii.gz") else "input.nii")
    shutil.copyfile(source, staged_source)
    command = [str(home / "bin/recon-all"), "-sd", str(work), "-s", "subject",
               "-i", str(staged_source), "-all"]
    if classic:
        command.append("-no-v8")
    # recon-all records printenv in the subject directory. Pass only FreeSurfer
    # settings and the platform environment required by its executables.
    forwarded = ("HOME", "USER", "LOGNAME", "SHELL", "TMPDIR", "TMP", "TEMP",
                 "LANG", "LC_ALL", "FSLDIR", "FSL_DIR", "FREESURFER_FSPYTHON",
                 "FS_V8_XOPTS", "ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS")
    env = {name: os.environ[name] for name in forwarded if name in os.environ}
    env.update(FREESURFER_HOME=str(home), FS_LICENSE=str(license_path),
               SUBJECTS_DIR=str(work), PATH=f"{home / 'bin'}{os.pathsep}"
               f"{os.environ.get('PATH', os.defpath)}", NO_FSFAST="1")
    stamp = home / "build-stamp.txt"
    version = stamp.read_text().strip() if stamp.is_file() else None
    if sys.platform == "darwin" and version and "-8.1.0-" in version:
        # 8.1.0 ships a tcsh syntax error in the fallback FSL discovery.
        # Structural recon-all uses its bundled tools.
        env.setdefault("FSL_DIR", env.get("FSLDIR", "/usr/local/fsl"))
    try:
        code = run_logged(command, work, log, env, 24 * 3600, progress)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise FreeSurferError(f"Ошибка запуска FreeSurfer. Журнал {log}. {exc}") from exc
    if code:
        raise FreeSurferError(f"recon-all завершился с кодом {code}. Журнал {log}.\n{log_tail(log)}")
    validate_subject(work / "subject")
    staged_source.unlink()
    shutil.copyfile(home / LUT, work / LUT)
    (work / "run.json").write_text(json.dumps({
        "source_sha256": digest,
        "classic": classic,
        "version": version,
        "command": command,
    }), encoding="utf-8")
    if not stage_in_cache:
        destination = Path(tempfile.mkdtemp(prefix=f".{key[:12]}-", dir=cache))
        shutil.copytree(work, destination, dirs_exist_ok=True, symlinks=True)
        shutil.rmtree(work)
        work = destination
    try:
        work.rename(target)
    except OSError:
        # A concurrent worker may have finished the same input first.
        if not (target / "run.json").is_file():
            raise
        validate_subject(target / "subject")
        shutil.rmtree(work)
    return target
