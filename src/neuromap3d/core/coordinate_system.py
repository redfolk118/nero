"""Anatomical coordinate system: landmarks and the patient head frame."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Iterable

import numpy as np

from .transformations import Frame, as_points, unit

__all__ = [
    "Landmark",
    "HeadCoordinateSystem",
    "LANDMARK_NAMES",
    "build_head_coordinate_system",
    "estimate_landmarks",
]

#: Anatomical landmarks required to build the head coordinate system.
LANDMARK_NAMES: tuple[str, ...] = ("nasion", "inion", "lpa", "rpa")

_HUMAN_LABELS = {
    "nasion": "Nasion",
    "inion": "Inion",
    "lpa": "Left Preauricular Point",
    "rpa": "Right Preauricular Point",
}


@dataclass
class Landmark:
    """A single anatomical landmark.

    Attributes
    ----------
    name:
        One of :data:`LANDMARK_NAMES`.
    position:
        ``(3,)`` position in the scanner RAS frame, in millimetres.
    source:
        ``"manual"``, ``"auto"`` or ``"imported"`` - kept so that the origin of
        every coordinate can be traced (required by the specification).
    confidence:
        Optional confidence in ``[0, 1]`` for automatically detected landmarks.
    """

    name: str
    position: np.ndarray
    source: str = "manual"
    confidence: float | None = None
    modified_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def __post_init__(self) -> None:
        self.position = np.asarray(self.position, dtype=float).reshape(3)
        if self.source not in {"manual", "auto", "imported"}:
            raise ValueError(f"unknown landmark source: {self.source}")

    @property
    def label(self) -> str:
        return _HUMAN_LABELS.get(self.name, self.name)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "label": self.label,
            "position": [float(v) for v in self.position],
            "source": self.source,
            "confidence": self.confidence,
            "modified_at": self.modified_at,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Landmark":
        return cls(
            name=data["name"],
            position=np.asarray(data["position"], dtype=float),
            source=data.get("source", "manual"),
            confidence=data.get("confidence"),
            modified_at=data.get("modified_at", datetime.now(timezone.utc).isoformat()),
        )


@dataclass
class HeadCoordinateSystem:
    """Patient specific head frame with an auditable transformation chain.

    The frame is stored as :class:`~neuromap3d.core.transformations.Frame`
    (origin + orthonormal axes).  The chain ``scanner RAS -> head RAS`` is
    always derivable, and the landmarks used to build it are kept together
    with the method that produced them.
    """

    origin: np.ndarray
    axes: np.ndarray
    landmarks: dict[str, Landmark] = field(default_factory=dict)
    method: str = "landmark-based"
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    notes: str = ""

    def __post_init__(self) -> None:
        self.origin = np.asarray(self.origin, dtype=float).reshape(3)
        self.axes = np.asarray(self.axes, dtype=float)

    # -- frame access ---------------------------------------------------
    @property
    def frame(self) -> Frame:
        return Frame(origin=self.origin, axes=self.axes)

    @property
    def x_axis(self) -> np.ndarray:
        """Direction of the local ``+x`` axis (to the patient's right)."""
        return self.axes[:, 0]

    @property
    def y_axis(self) -> np.ndarray:
        """Direction of the local ``+y`` axis (anterior)."""
        return self.axes[:, 1]

    @property
    def z_axis(self) -> np.ndarray:
        """Direction of the local ``+z`` axis (superior)."""
        return self.axes[:, 2]

    def to_head(self, points) -> np.ndarray:
        """Scanner RAS points -> head RAS points."""
        return self.frame.to_local(points)

    def from_head(self, points) -> np.ndarray:
        """Head RAS points -> scanner RAS points."""
        return self.frame.to_parent(points)

    def describe(self) -> str:
        axes = "\n".join(
            f"  +{name}: [{self.axes[0, i]: .4f} {self.axes[1, i]: .4f} {self.axes[2, i]: .4f}]"
            for i, name in enumerate("xyz")
        )
        return (
            "Head coordinate system (RAS-like, origin = inter-auricular point)\n"
            f"Origin (mm): [{self.origin[0]: .3f} {self.origin[1]: .3f} {self.origin[2]: .3f}]\n"
            f"{axes}\n"
            f"Method: {self.method}"
        )

    # -- serialisation --------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "origin": [float(v) for v in self.origin],
            "axes": [[float(v) for v in row] for row in self.axes],
            "landmarks": {k: v.to_dict() for k, v in self.landmarks.items()},
            "method": self.method,
            "created_at": self.created_at,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "HeadCoordinateSystem":
        return cls(
            origin=np.asarray(data["origin"], dtype=float),
            axes=np.asarray(data["axes"], dtype=float),
            landmarks={
                k: Landmark.from_dict(v) for k, v in data.get("landmarks", {}).items()
            },
            method=data.get("method", "landmark-based"),
            created_at=data.get("created_at", datetime.now(timezone.utc).isoformat()),
            notes=data.get("notes", ""),
        )


def build_head_coordinate_system(
    landmarks: dict[str, Landmark] | Iterable[Landmark],
    method: str = "landmark-based",
    notes: str = "",
) -> HeadCoordinateSystem:
    """Build the patient head frame from anatomical landmarks.

    The construction follows the usual electro-encephalographic convention:

    * the origin is the inter-auricular point (midpoint of LPA and RPA),
    * ``+x`` points to the patient's right,
    * ``+y`` points anteriorly (derived from the nasion),
    * ``+z`` points superiorly (right handed completion).

    The inion is not used to define the axes but is required to be present so
    that the anterior/posterior orientation can be sanity checked.
    """
    if not isinstance(landmarks, dict):
        landmarks = {lm.name: lm for lm in landmarks}

    missing = [n for n in LANDMARK_NAMES if n not in landmarks]
    if missing:
        raise ValueError(
            "cannot build the head coordinate system, missing landmarks: "
            + ", ".join(missing)
        )

    lpa = np.asarray(landmarks["lpa"].position, dtype=float)
    rpa = np.asarray(landmarks["rpa"].position, dtype=float)
    nasion = np.asarray(landmarks["nasion"].position, dtype=float)
    inion = np.asarray(landmarks["inion"].position, dtype=float)

    origin = 0.5 * (lpa + rpa)

    # +x: from the left preauricular point towards the right one.
    x_axis = unit(rpa - lpa)

    # +y: anterior, orthogonal to the left-right axis.
    y_tmp = nasion - origin
    y_tmp = y_tmp - float(np.dot(y_tmp, x_axis)) * x_axis
    if np.linalg.norm(y_tmp) < 1e-6:
        # Degenerate configuration (nasion on the LPA-RPA axis): fall back to
        # the nasion-inion axis which is always well defined.
        y_tmp = inion - nasion
        y_tmp = y_tmp - float(np.dot(y_tmp, x_axis)) * x_axis
    y_axis = unit(y_tmp)

    # +z: right handed completion (right x anterior -> superior).
    z_axis = unit(np.cross(x_axis, y_axis))

    axes = np.column_stack([x_axis, y_axis, z_axis])

    # Consistency check: the inion must lie behind the head and reasonably
    # close to the sagittal plane.
    checks = []
    inion_dir = inion - origin
    if float(np.dot(inion_dir, y_axis)) >= 0:
        checks.append("inion is anterior to the nasion")
    lateral = abs(float(np.dot(inion_dir, x_axis)))
    if lateral > 60.0:
        checks.append(f"inion is {lateral:.0f} mm off the midline")
    note = "; ".join(checks)
    if notes:
        note = f"{notes}; {note}" if note else notes

    return HeadCoordinateSystem(
        origin=origin,
        axes=axes,
        landmarks={k: v for k, v in landmarks.items()},
        method=method,
        notes=note,
    )


def estimate_landmarks(
    scalp_mesh: "object",
    coordinate_system: HeadCoordinateSystem | None = None,
    head_mesh: "object" = None,
) -> dict[str, Landmark]:
    """Estimate anatomical landmarks automatically from a scalp surface.

    The estimation is geometric and deliberately conservative: it uses the
    extreme points of the scalp mesh along the anatomical axes.  Every
    landmark is returned with ``source="auto"`` and a confidence value so the
    user can review and correct it - automatic landmarks never replace manual
    ones silently.

    Parameters
    ----------
    scalp_mesh:
        Object exposing ``vertices`` (``(N, 3)`` numpy array) in scanner RAS.
    coordinate_system:
        Optional head frame; when given, the search is performed in head
        coordinates which makes the result independent of head pose.
    head_mesh:
        Optional full head mesh used to refine the ear points.
    """
    vertices = getattr(scalp_mesh, "vertices", scalp_mesh)
    verts = as_points(vertices)
    if verts.shape[0] < 10:
        raise ValueError("not enough vertices to estimate landmarks")

    if coordinate_system is not None:
        local = coordinate_system.to_head(verts)
        origin, axes = coordinate_system.origin, coordinate_system.axes
    else:
        local = verts - verts.mean(axis=0)
        origin, axes = verts.mean(axis=0), np.eye(3)

    # The preauricular points are the most lateral vertices; they also give the
    # height of the ears, which is the reference level for the other landmarks.
    lpa_idx = int(np.argmin(local[:, 0]))
    rpa_idx = int(np.argmax(local[:, 0]))
    lpa = local[lpa_idx]
    rpa = local[rpa_idx]
    ear_level = float((lpa[2] + rpa[2]) / 2.0)
    head_height = float(local[:, 2].max() - ear_level)
    if head_height <= 1e-6:
        head_height = float(local[:, 2].max() - local[:, 2].min())
    half_width = float(max(abs(lpa[0]), abs(rpa[0]), 1.0))
    midline = np.abs(local[:, 0]) <= 0.25 * half_width

    def _profile_point(mask: np.ndarray, anterior: bool) -> np.ndarray:
        """Most extreme midline point of the front or the back of the head.

        The nasion and the inion are located on the mid-sagittal profile at the
        height of the eyes and of the ears respectively.  Searching the whole
        front of the head would end up on the nose or on the crown, therefore
        the search is limited to a band above the ears.
        """
        idx = np.where(mask)[0]
        if idx.size == 0:
            raise ValueError("empty landmark search region")
        column = 1 if anterior else -1
        best = idx[np.argmax(column * local[idx, 1])]
        return local[best]

    # The nasion sits roughly 30 % of the ear-to-vertex distance above the
    # ears, the inion roughly at the height of the ears.
    front = local[:, 1] > np.percentile(local[:, 1], 80)
    back = local[:, 1] < np.percentile(local[:, 1], 20)
    nasion_band = midline & (local[:, 2] > ear_level + 0.12 * head_height)
    inion_band = midline & (local[:, 2] > ear_level - 0.05 * head_height) & (
        local[:, 2] < ear_level + 0.30 * head_height
    )

    # The bands are empty for unusual surfaces (for example a cropped head);
    # in that case the plain front and back regions are used.
    nasion_mask = nasion_band & front
    if not nasion_mask.any():
        nasion_mask = front
    inion_mask = inion_band & back
    if not inion_mask.any():
        inion_mask = back

    candidates = {
        "nasion": _profile_point(nasion_mask, anterior=True),
        "inion": _profile_point(inion_mask, anterior=False),
        "lpa": lpa,
        "rpa": rpa,
    }

    landmarks: dict[str, Landmark] = {}
    for name, point in candidates.items():
        world = axes @ point + origin
        landmarks[name] = Landmark(
            name=name,
            position=world,
            source="auto",
            confidence=0.4,
        )
    return landmarks
