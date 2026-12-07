"""Project data model, serialisation and on-disk layout.

A NeuroMap 3D project is a single archive file with the extension
``.nm3d``.  It is a ZIP container that holds

``project.json``
    Human readable metadata: study information, processing provenance,
    structures, electrode positions, landmarks, coordinate system, settings
    and the change history.
``volumes/*.nii.gz``
    Preprocessed volumes and segmentation masks (NIfTI, so they can be opened
    in any external tool).
``meshes/*.npz``
    Triangular surfaces (vertices/faces) produced by the reconstruction
    stage.
``anatomy/``
    For combined models, the original T1, native backend files, and
    derived annotations, spatial transforms and logs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np

from .coordinate_system import HeadCoordinateSystem, Landmark

__all__ = [
    "StructureKind",
    "Structure",
    "Electrode",
    "SeriesInfo",
    "StudyInfo",
    "ProcessingRecord",
    "Project",
    "PROJECT_SUFFIX",
]

PROJECT_SUFFIX = ".nm3d"
_PROJECT_FORMAT_VERSION = 1


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class StructureKind(str, Enum):
    """Anatomical structures that NeuroMap 3D can reconstruct."""

    SKIN = "skin"
    SKULL = "skull"
    BRAIN = "brain"
    DURA = "dura"
    ARACHNOID = "arachnoid"
    PIA = "pia"
    CEREBRAL_LEFT = "cerebral_left"
    CEREBRAL_RIGHT = "cerebral_right"
    GRAY_MATTER = "gray_matter"
    WHITE_MATTER = "white_matter"
    CEREBELLUM = "cerebellum"
    BRAINSTEM = "brainstem"
    SPINAL_CORD = "spinal_cord"
    VENTRICLES = "ventricles"
    CSF = "csf"
    THALAMUS = "thalamus"
    CAUDATE = "caudate"
    PUTAMEN = "putamen"
    PALLIDUM = "pallidum"
    HIPPOCAMPUS = "hippocampus"
    AMYGDALA = "amygdala"
    ACCUMBENS = "accumbens"
    VENTRAL_DC = "ventral_dc"
    ANATOMICAL_REGION = "anatomical_region"
    CORTICAL_SURFACE = "cortical_surface"

    @property
    def label(self) -> str:
        return {
            StructureKind.SKIN: "Кожа / наружная поверхность головы",
            StructureKind.SKULL: "Череп",
            StructureKind.BRAIN: "Головной мозг",
            StructureKind.DURA: "Твёрдая мозговая оболочка",
            StructureKind.ARACHNOID: "Паутинная оболочка",
            StructureKind.PIA: "Мягкая мозговая оболочка",
            StructureKind.CEREBRAL_LEFT: "Левое полушарие",
            StructureKind.CEREBRAL_RIGHT: "Правое полушарие",
            StructureKind.GRAY_MATTER: "Серое вещество",
            StructureKind.WHITE_MATTER: "Белое вещество",
            StructureKind.CEREBELLUM: "Мозжечок",
            StructureKind.BRAINSTEM: "Ствол мозга",
            StructureKind.SPINAL_CORD: "Спинной мозг",
            StructureKind.VENTRICLES: "Желудочковая система",
            StructureKind.CSF: "Спинномозговая жидкость",
            StructureKind.THALAMUS: "Таламус",
            StructureKind.CAUDATE: "Хвостатое ядро",
            StructureKind.PUTAMEN: "Скорлупа",
            StructureKind.PALLIDUM: "Бледный шар",
            StructureKind.HIPPOCAMPUS: "Гиппокамп",
            StructureKind.AMYGDALA: "Миндалина",
            StructureKind.ACCUMBENS: "Прилежащее ядро",
            StructureKind.ANATOMICAL_REGION: "Анатомическая область",
            StructureKind.CORTICAL_SURFACE: "Кортикальная поверхность",
            StructureKind.VENTRAL_DC: "Вентральный промежуточный мозг",
        }[self]


@dataclass
class Structure:
    """One anatomical structure of the reconstructed model."""

    key: str
    kind: StructureKind
    color: tuple[float, float, float] = (0.8, 0.75, 0.7)
    opacity: float = 1.0
    visible: bool = True
    mask_key: str | None = None
    mesh_key: str | None = None
    confidence: float | None = None
    notes: str = ""
    #: Provenance of the structure: ``actual`` (derived from the image
    #: data), ``estimated`` (geometric approximation) or ``unavailable``.
    status: str = "actual"
    display_name: str | None = None
    label_value: int | None = None

    @property
    def label(self) -> str:
        return self.display_name or self.kind.label

    @property
    def is_estimated(self) -> bool:
        """True when the structure is only an approximation."""
        return self.status == "estimated"

    def to_dict(self) -> dict:
        return {
            "key": self.key,
            "kind": self.kind.value,
            "label": self.label,
            "color": [float(c) for c in self.color],
            "opacity": float(self.opacity),
            "visible": bool(self.visible),
            "mask_key": self.mask_key,
            "mesh_key": self.mesh_key,
            "confidence": self.confidence,
            "notes": self.notes,
            "status": self.status,
            "display_name": self.display_name,
            "label_value": self.label_value,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Structure":
        return cls(
            key=data["key"],
            kind=StructureKind(data["kind"]),
            color=tuple(data.get("color", (0.8, 0.75, 0.7))),
            opacity=float(data.get("opacity", 1.0)),
            visible=bool(data.get("visible", True)),
            mask_key=data.get("mask_key"),
            mesh_key=data.get("mesh_key"),
            confidence=data.get("confidence"),
            notes=data.get("notes", ""),
            status=data.get("status", "actual"),
            display_name=data.get("display_name"),
            label_value=data.get("label_value"),
        )


@dataclass
class Electrode:
    """A single EEG electrode placed on the scalp surface."""

    name: str
    position: np.ndarray
    hemisphere: str = "midline"  # left | right | midline
    kind: str = "measurement"  # measurement | reference | ground
    system: str = "10-20"
    source: str = "computed"  # computed | projected | manual
    locked: bool = False
    normal: np.ndarray | None = None
    distance_to_surface: float | None = None
    notes: str = ""

    def __post_init__(self) -> None:
        self.position = np.asarray(self.position, dtype=float).reshape(3)
        if self.hemisphere not in {"left", "right", "midline"}:
            raise ValueError(f"unknown hemisphere: {self.hemisphere}")
        if self.kind not in {"measurement", "reference", "ground"}:
            raise ValueError(f"unknown electrode kind: {self.kind}")
        if self.source not in {"computed", "projected", "manual"}:
            raise ValueError(f"unknown electrode source: {self.source}")
        if self.normal is not None:
            self.normal = np.asarray(self.normal, dtype=float).reshape(3)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "position": [float(v) for v in self.position],
            "hemisphere": self.hemisphere,
            "kind": self.kind,
            "system": self.system,
            "source": self.source,
            "locked": bool(self.locked),
            "normal": None if self.normal is None else [float(v) for v in self.normal],
            "distance_to_surface": self.distance_to_surface,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Electrode":
        return cls(
            name=data["name"],
            position=np.asarray(data["position"], dtype=float),
            hemisphere=data.get("hemisphere", "midline"),
            kind=data.get("kind", "measurement"),
            system=data.get("system", "10-20"),
            source=data.get("source", "computed"),
            locked=bool(data.get("locked", False)),
            normal=data.get("normal"),
            distance_to_surface=data.get("distance_to_surface"),
            notes=data.get("notes", ""),
        )


@dataclass
class SeriesInfo:
    """Metadata of one imaging series."""

    uid: str
    description: str = ""
    modality: str = "MR"
    number: int = 0
    slice_count: int = 0
    spacing: tuple[float, float, float] = (0.0, 0.0, 0.0)
    orientation: str = ""
    patient_position: str = ""
    source_path: str = ""
    volume_key: str | None = None
    manufacturer: str = ""
    sequence: str = ""
    weighting: str = ""

    def to_dict(self) -> dict:
        data = dict(self.__dict__)
        data["spacing"] = [float(v) for v in self.spacing]
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "SeriesInfo":
        data = dict(data)
        data["spacing"] = tuple(data.get("spacing", (0.0, 0.0, 0.0)))
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in known})


@dataclass
class StudyInfo:
    """Metadata of the imported examination."""

    patient_id: str = "anonymous"
    patient_name: str = ""
    study_date: str = ""
    study_description: str = ""
    series: list[SeriesInfo] = field(default_factory=list)
    active_series_uid: str | None = None

    def to_dict(self) -> dict:
        return {
            "patient_id": self.patient_id,
            "patient_name": self.patient_name,
            "study_date": self.study_date,
            "study_description": self.study_description,
            "series": [s.to_dict() for s in self.series],
            "active_series_uid": self.active_series_uid,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "StudyInfo":
        return cls(
            patient_id=data.get("patient_id", "anonymous"),
            patient_name=data.get("patient_name", ""),
            study_date=data.get("study_date", ""),
            study_description=data.get("study_description", ""),
            series=[SeriesInfo.from_dict(s) for s in data.get("series", [])],
            active_series_uid=data.get("active_series_uid"),
        )


@dataclass
class ProcessingRecord:
    """One entry of the processing provenance log."""

    stage: str
    name: str
    timestamp: str = field(default_factory=_now)
    parameters: dict = field(default_factory=dict)
    duration_s: float | None = None
    message: str = ""

    def to_dict(self) -> dict:
        return dict(self.__dict__)

    @classmethod
    def from_dict(cls, data: dict) -> "ProcessingRecord":
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in known})


@dataclass
class Project:
    """In-memory representation of a NeuroMap 3D project."""

    name: str = "Новый проект"
    path: Path | None = None
    created_at: str = field(default_factory=_now)
    modified_at: str = field(default_factory=_now)
    study: StudyInfo = field(default_factory=StudyInfo)
    structures: list[Structure] = field(default_factory=list)
    electrodes: list[Electrode] = field(default_factory=list)
    landmarks: dict[str, Landmark] = field(default_factory=dict)
    coordinate_system: HeadCoordinateSystem | None = None
    electrode_system: str = "10-20"
    processing_log: list[ProcessingRecord] = field(default_factory=list)
    settings: dict[str, Any] = field(default_factory=dict)
    history: list[dict[str, Any]] = field(default_factory=list)
    source_paths: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    #: Stable identifier of the working directory of the project.  It must not
    #: depend on the name of the file: saving a project under a new name would
    #: otherwise move the cache and orphan the imported volume.
    cache_id: str = ""
    anatomy_payloads: dict[str, str] = field(default_factory=dict, repr=False)

    # -- convenience ----------------------------------------------------
    def __post_init__(self) -> None:
        # Payload registries: key -> path of the file that will be stored in
        # the project archive (volumes and meshes respectively).
        if not hasattr(self, "_volume_payloads"):
            self._volume_payloads: dict[str, str] = {}
        if not hasattr(self, "_mesh_payloads"):
            self._mesh_payloads: dict[str, str] = {}

    def register_volume(self, key: str, path: str | Path) -> None:
        """Register an external volume (mask or preprocessed image) payload."""
        self._volume_payloads[key] = str(path)

    def register_mesh(self, key: str, path: str | Path) -> None:
        """Register an external mesh payload."""
        self._mesh_payloads[key] = str(path)

    def structure(self, key: str) -> Structure | None:
        for struct in self.structures:
            if struct.key == key:
                return struct
        return None

    def structures_of(self, kind: StructureKind) -> list[Structure]:
        return [s for s in self.structures if s.kind == kind]

    def electrode(self, name: str) -> Electrode | None:
        for el in self.electrodes:
            if el.name == name:
                return el
        return None

    def add_structure(self, structure: Structure) -> None:
        existing = self.structure(structure.key)
        if existing is not None:
            self.structures[self.structures.index(existing)] = structure
        else:
            self.structures.append(structure)

    def add_electrode(self, electrode: Electrode) -> None:
        existing = self.electrode(electrode.name)
        if existing is not None:
            self.electrodes[self.electrodes.index(existing)] = electrode
        else:
            self.electrodes.append(electrode)

    def log(self, stage: str, name: str, **kwargs) -> ProcessingRecord:
        record = ProcessingRecord(stage=stage, name=name, **kwargs)
        self.processing_log.append(record)
        return record

    # -- serialisation --------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "format_version": _PROJECT_FORMAT_VERSION,
            "name": self.name,
            "created_at": self.created_at,
            "modified_at": self.modified_at,
            "study": self.study.to_dict(),
            "structures": [s.to_dict() for s in self.structures],
            "electrodes": [e.to_dict() for e in self.electrodes],
            "landmarks": {k: v.to_dict() for k, v in self.landmarks.items()},
            "coordinate_system": (
                self.coordinate_system.to_dict() if self.coordinate_system else None
            ),
            "electrode_system": self.electrode_system,
            "processing_log": [r.to_dict() for r in self.processing_log],
            "settings": self.settings,
            "history": self.history,
            "source_paths": list(self.source_paths),
            "warnings": list(self.warnings),
            "cache_id": self.cache_id,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Project":
        project = cls(
            name=data.get("name", "Новый проект"),
            created_at=data.get("created_at", _now()),
            modified_at=data.get("modified_at", _now()),
            study=StudyInfo.from_dict(data.get("study", {})),
            structures=[Structure.from_dict(s) for s in data.get("structures", [])],
            electrodes=[Electrode.from_dict(e) for e in data.get("electrodes", [])],
            landmarks={
                k: Landmark.from_dict(v) for k, v in data.get("landmarks", {}).items()
            },
            coordinate_system=(
                HeadCoordinateSystem.from_dict(data["coordinate_system"])
                if data.get("coordinate_system")
                else None
            ),
            electrode_system=data.get("electrode_system", "10-20"),
            processing_log=[
                ProcessingRecord.from_dict(r) for r in data.get("processing_log", [])
            ],
            settings=data.get("settings", {}),
            history=data.get("history", []),
            source_paths=data.get("source_paths", []),
            warnings=data.get("warnings", []),
            cache_id=data.get("cache_id", ""),
        )
        return project

    def save(self, path: str | Path | None = None) -> Path:
        """Write the project to a ``.nm3d`` archive."""
        from .project_manager import write_project_archive

        target = Path(path) if path is not None else self.path
        if target is None:
            raise ValueError("no path given for the project")
        target = target.with_suffix(PROJECT_SUFFIX) if target.suffix != PROJECT_SUFFIX else target
        write_project_archive(self, target)
        self.path = target
        self.modified_at = _now()
        return target

    @classmethod
    def load(cls, path: str | Path) -> "Project":
        """Read a project archive from disk."""
        from .project_manager import read_project_archive

        project = read_project_archive(Path(path))
        project.path = Path(path)
        return project
