"""High level export of a complete project."""

from __future__ import annotations

from pathlib import Path

import SimpleITK as sitk

from ..core.project import Project
from .electrode_export import export_electrodes
from .mesh_export import export_surface
from .segmentation_report import export_segmentation_report

__all__ = ["export_project"]


def export_project(
    project: Project,
    directory: str | Path,
    meshes: dict[str, object] | None = None,
    volumes: dict[str, sitk.Image] | None = None,
    mesh_format: str = "stl",
    electrode_formats: tuple[str, ...] = ("csv", "json", "mne"),
    frame: str = "scanner_ras",
    qc: dict | None = None,
) -> dict[str, list[Path]]:
    """Export all artefacts of a project.

    Parameters
    ----------
    project:
        The project to export.
    directory:
        Target directory.
    meshes:
        Mapping ``structure key -> Surface`` to write as 3D meshes.
    volumes:
        Mapping ``key -> image`` to write as NIfTI volumes.
    mesh_format:
        ``stl``, ``obj`` or ``ply``.
    electrode_formats:
        Subset of ``csv``, ``json``, ``mne``.
    frame:
        Coordinate frame of the exported coordinates.

    Returns
    -------
    dict
        Mapping ``"meshes" / "volumes" / "electrodes" / "reports"`` to the
        written files.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    result: dict[str, list[Path]] = {
        "meshes": [],
        "volumes": [],
        "electrodes": [],
        "reports": [],
    }

    mesh_dir = directory / "meshes"
    if meshes:
        mesh_dir.mkdir(parents=True, exist_ok=True)
        for key, surface in meshes.items():
            if surface is None:
                continue
            result["meshes"].append(
                export_surface(surface, mesh_dir / f"{key}.{mesh_format}")
            )

    volume_dir = directory / "volumes"
    if volumes:
        volume_dir.mkdir(parents=True, exist_ok=True)
        for key, image in volumes.items():
            if image is None:
                continue
            target = volume_dir / f"{key}.nii.gz"
            sitk.WriteImage(image, str(target), True)
            result["volumes"].append(target)

    result["electrodes"] = export_electrodes(
        project, directory, electrode_formats, project.coordinate_system, frame
    )

    # The report of the segmentation: the algorithm, the backend version, the
    # parameters, the volumes, the cut planes, the control of the masks, the
    # warnings and the manual corrections.
    result["reports"] = export_segmentation_report(
        project,
        directory,
        masks=volumes,
        qc=qc if qc is not None else project.settings.get("qc"),
    )
    return result
