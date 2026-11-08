"""Export of the electrode coordinates.

Supported formats:

``csv``
    Tab separated table with the coordinates, the hemisphere, the type and
    the origin of every electrode.
``json``
    Full description including the coordinate frame and the units.
``mne``
    Montage in the format used by MNE-Python
    (``mne.channels.make_dig_montage``).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from ..core.coordinate_system import HeadCoordinateSystem
from ..core.project import Project

__all__ = [
    "export_electrodes_csv",
    "export_electrodes_json",
    "export_mne_montage",
    "export_electrodes",
]


def _rows(project: Project, frame: str) -> list[dict]:
    rows = []
    for electrode in project.electrodes:
        position = np.asarray(electrode.position, dtype=float)
        rows.append(
            {
                "name": electrode.name,
                "x_mm": round(float(position[0]), 3),
                "y_mm": round(float(position[1]), 3),
                "z_mm": round(float(position[2]), 3),
                "hemisphere": electrode.hemisphere,
                "type": electrode.kind,
                "system": electrode.system,
                "source": electrode.source,
                "locked": bool(electrode.locked),
                "distance_to_surface_mm": (
                    None if electrode.distance_to_surface is None
                    else round(float(electrode.distance_to_surface), 3)
                ),
                "frame": frame,
            }
        )
    return rows


def export_electrodes_csv(
    project: Project,
    path: str | Path,
    coordinate_system: HeadCoordinateSystem | None = None,
    frame: str = "scanner_ras",
) -> Path:
    """Write the electrode coordinates as CSV."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = _rows(project, frame)
    fieldnames = [
        "name", "x_mm", "y_mm", "z_mm", "hemisphere", "type", "system",
        "source", "locked", "distance_to_surface_mm", "frame",
    ]
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter=";")
        writer.writeheader()
        writer.writerows(rows)
    return path


def export_electrodes_json(
    project: Project,
    path: str | Path,
    coordinate_system: HeadCoordinateSystem | None = None,
    frame: str = "scanner_ras",
) -> Path:
    """Write the electrode coordinates and the frame description as JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "project": project.name,
        "electrode_system": project.electrode_system,
        "unit": "mm",
        "frame": frame,
        "frame_description": (
            "RAS, +x вправо, +y вперёд (антериально), +z вверх (супериально)"
            if frame == "scanner_ras"
            else "RAS, начало в точке межоушной точки"
        ),
        "coordinate_system": (
            coordinate_system.to_dict() if coordinate_system else None
        ),
        "landmarks": {k: v.to_dict() for k, v in project.landmarks.items()},
        "electrodes": _rows(project, frame),
        "notes": (
            "Расчётные координаты не являются фактически измеренными положением "
            "электродов на пациенте."
        ),
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), "utf-8")
    return path


def export_mne_montage(
    project: Project,
    path: str | Path,
    coordinate_system: HeadCoordinateSystem | None = None,
    frame: str = "head",
) -> Path:
    """Write a montage that can be loaded with MNE-Python.

    The file contains the electrode positions in the head coordinate frame
    together with the fiducial points, so that
    ``mne.channels.make_dig_montage(ch_pos=..., nasion=..., lpa=..., rpa=...)``
    can rebuild the montage.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def _convert(position) -> list[float]:
        point = np.asarray(position, dtype=float)
        if frame == "head" and coordinate_system is not None:
            point = coordinate_system.to_head(point)
        return [round(float(v), 4) for v in point]

    ch_pos = {
        electrode.name: _convert(electrode.position) for electrode in project.electrodes
    }
    landmarks = project.landmarks
    payload = {
        "ch_pos": ch_pos,
        "nasion": _convert(landmarks["nasion"].position) if "nasion" in landmarks else None,
        "lpa": _convert(landmarks["lpa"].position) if "lpa" in landmarks else None,
        "rpa": _convert(landmarks["rpa"].position) if "rpa" in landmarks else None,
        "coord_frame": frame,
        "unit": "mm",
        "comment": "NeuroMap 3D montage",
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), "utf-8")
    return path


def export_electrodes(
    project: Project,
    directory: str | Path,
    formats: tuple[str, ...] = ("csv", "json", "mne"),
    coordinate_system: HeadCoordinateSystem | None = None,
    frame: str = "scanner_ras",
) -> list[Path]:
    """Export the electrodes in several formats at once."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for fmt in formats:
        key = fmt.lower()
        if key == "csv":
            written.append(
                export_electrodes_csv(project, directory / "electrodes.csv", coordinate_system, frame)
            )
        elif key == "json":
            written.append(
                export_electrodes_json(project, directory / "electrodes.json", coordinate_system, frame)
            )
        elif key == "mne":
            written.append(
                export_mne_montage(project, directory / "electrodes_mne.json", coordinate_system, frame)
            )
        else:
            raise ValueError(f"unsupported electrode export format: {fmt}")
    return written
