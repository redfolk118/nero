"""Project persistence and the recent-projects registry."""

from __future__ import annotations

import json
import os
import shutil
import uuid
import zipfile
from pathlib import Path, PurePosixPath
from .project import PROJECT_SUFFIX, Project

__all__ = [
    "create_project",
    "open_project",
    "save_project",
    "write_project_archive",
    "read_project_archive",
    "project_cache_dir",
    "recent_projects",
    "add_recent_project",
    "remove_recent_project",
    "user_data_dir",
    "user_config_dir",
]

_MAX_RECENT = 20


def user_data_dir() -> Path:
    """Per-user directory for application data (projects, cache, logs)."""
    if os.name == "nt":
        base = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming"))
    elif os.sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
    path = base / "NeuroMap3D"
    path.mkdir(parents=True, exist_ok=True)
    return path


def user_config_dir() -> Path:
    """Per-user directory for the configuration files."""
    if os.name == "nt":
        base = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming"))
    elif os.sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
    path = base / "NeuroMap3D"
    path.mkdir(parents=True, exist_ok=True)
    return path


def create_project(name: str, directory: str | Path | None = None) -> Project:
    """Create an empty project and register it in the recent list."""
    project = Project(name=name)
    project.study.patient_id = "anonymous"
    project.cache_id = uuid.uuid4().hex[:12]
    if directory is not None:
        base = Path(directory)
        base.mkdir(parents=True, exist_ok=True)
        project.path = base / f"{_slug(name)}{PROJECT_SUFFIX}"
    return project


def project_cache_dir(project) -> Path:
    """Return the working directory of a project.

    The directory is derived from the stable ``cache_id`` of the project and
    not from the name of the file, so that saving a project under a new name
    does not orphan the imported and processed data.
    """
    key = getattr(project, "cache_id", "") or "default"
    path = user_data_dir() / "cache" / key
    path.mkdir(parents=True, exist_ok=True)
    return path


def _slug(name: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in "-_ " else "_" for ch in name).strip()
    return (cleaned.replace(" ", "_") or "project")


def open_project(path: str | Path) -> Project:
    """Open a project archive."""
    project = Project.load(Path(path))
    add_recent_project(Path(path))
    return project


def save_project(project: Project, path: str | Path | None = None) -> Path:
    """Save a project and register it in the recent list."""
    target = project.save(path)
    add_recent_project(target)
    return target


# ---------------------------------------------------------------------------
# archive handling
# ---------------------------------------------------------------------------
def write_project_archive(project: Project, target: Path) -> Path:
    """Serialise ``project`` into a zip archive at ``target``."""
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")

    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(
            "project.json",
            json.dumps(project.to_dict(), ensure_ascii=False, indent=2),
        )
        _write_payloads(archive, project)

    os.replace(tmp, target)
    return target


def _write_payloads(archive: zipfile.ZipFile, project: Project) -> None:
    """Copy volumes and meshes referenced by the project into the archive.

    The payload registries (``_volume_payloads`` / ``_mesh_payloads``) are
    filled by the processing pipeline; the structure entries only reference
    them by key.
    """
    for key, source in getattr(project, "_volume_payloads", {}).items():
        source = Path(source)
        if source.exists():
            archive.write(source, f"volumes/{key}")
    for key, source in getattr(project, "_mesh_payloads", {}).items():
        source = Path(source)
        if source.exists():
            archive.write(source, f"meshes/{key}")
    for key, source in project.anatomy_payloads.items():
        archive.write(source, f"anatomy/{key}")


def read_project_archive(source: Path) -> Project:
    """Read a project archive from disk."""
    source = Path(source)
    if not source.exists():
        raise FileNotFoundError(source)
    with zipfile.ZipFile(source, "r") as archive:
        with archive.open("project.json") as handle:
            data = json.loads(handle.read().decode("utf-8"))
        project = Project.from_dict(data)
        if not project.cache_id:
            # Projects written before the cache identifier was introduced keep
            # using the name of the file as their working directory.
            project.cache_id = source.stem

        volumes: dict[str, str] = {}
        meshes: dict[str, str] = {}
        cache = project_cache_dir(project)
        segmentation = project.settings.get("segmentation") or {}
        algorithm = segmentation.get("algorithm")
        whole_charm = algorithm == "charm"
        combined = algorithm == "freesurfer_charm"
        mask_keys = {structure.mask_key for structure in project.structures if structure.mask_key}
        for member in archive.namelist():
            if member.startswith("volumes/"):
                name = Path(member).name
                if combined:
                    target = cache / "anatomy-display/masks" / f"{name}.nii.gz"
                elif name == "skull" or name in mask_keys or whole_charm:
                    target = cache / "masks" / f"{name}.nii.gz"
                else:
                    target = cache / "volumes" / name
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(member) as src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                volumes[name] = str(target)
            elif member.startswith("meshes/"):
                name = Path(member).name
                target = cache / "meshes" / name
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(member) as src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                meshes[name] = str(target)
            elif member.startswith("anatomy/") and not member.endswith("/"):
                relative = PurePosixPath(member.removeprefix("anatomy/"))
                root = (cache / "anatomy").resolve()
                target = root.joinpath(*relative.parts)
                if (relative.is_absolute() or "\\" in str(relative)
                        or not relative.parts or ".." in relative.parts
                        or not target.resolve().is_relative_to(root)):
                    raise ValueError(f"Недопустимый путь результата анатомии: {member}")
                target.parent.mkdir(parents=True, exist_ok=True)
                scratch = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
                try:
                    with archive.open(member) as src, scratch.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
                    os.replace(scratch, target)
                finally:
                    scratch.unlink(missing_ok=True)
                project.anatomy_payloads[relative.as_posix()] = str(target)

    project._volume_payloads = volumes  # type: ignore[attr-defined]
    project._mesh_payloads = meshes  # type: ignore[attr-defined]
    return project


# ---------------------------------------------------------------------------
# recent projects
# ---------------------------------------------------------------------------
def _recent_file() -> Path:
    return user_config_dir() / "recent_projects.json"


def recent_projects() -> list[Path]:
    """Return the list of recently used project files (newest first)."""
    path = _recent_file()
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text("utf-8"))
    except (json.JSONDecodeError, OSError):
        return []
    entries = [Path(p) for p in data.get("projects", [])]
    return [p for p in entries if p.exists()]


def add_recent_project(path: str | Path) -> None:
    """Add a project to the recent list."""
    path = Path(path).expanduser().resolve()
    entries = [p for p in recent_projects() if p != path]
    entries.insert(0, path)
    entries = entries[:_MAX_RECENT]
    _recent_file().write_text(
        json.dumps({"projects": [str(p) for p in entries]}, ensure_ascii=False, indent=2),
        "utf-8",
    )


def remove_recent_project(path: str | Path) -> None:
    """Remove a project from the recent list."""
    path = Path(path).expanduser().resolve()
    entries = [p for p in recent_projects() if p != path]
    _recent_file().write_text(
        json.dumps({"projects": [str(p) for p in entries]}, ensure_ascii=False, indent=2),
        "utf-8",
    )
