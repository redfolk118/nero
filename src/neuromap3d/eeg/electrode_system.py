"""Common infrastructure of the EEG electrode systems."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

__all__ = [
    "ElectrodeSystem",
    "TemplateData",
    "load_template",
    "ground_position",
    "get_system",
    "available_systems",
]

_TEMPLATE_PATH = (
    Path(__file__).resolve().parents[1] / "data" / "templates" / "standard_1020.json"
)


@dataclass
class TemplateData:
    """Reference positions of the standard electrode template (millimetres)."""

    name: str
    frame: str
    fiducials: dict[str, np.ndarray]
    electrodes: dict[str, np.ndarray]
    system_1020: list[str]
    description: str = ""
    source: str = ""

    def positions(self, names: list[str]) -> dict[str, np.ndarray]:
        """Return the template positions of the requested electrodes."""
        missing = [n for n in names if n not in self.electrodes]
        if missing:
            raise KeyError(
                "the reference template does not contain: " + ", ".join(missing)
            )
        return {name: self.electrodes[name].copy() for name in names}


def _estimate_template_inion(electrodes: dict[str, np.ndarray]) -> np.ndarray:
    """Estimate the inion of the reference template.

    The inion is not part of the template, but it can be derived from the
    geometry of the midline electrodes: an ellipse is fitted through
    Fpz, Fz, Cz, Pz and Oz in the sagittal plane and its posterior-most
    point is taken as the inion.
    """
    from scipy.optimize import least_squares

    midline = [name for name in ("Fpz", "Fz", "Cz", "Pz", "Oz") if name in electrodes]
    if len(midline) < 4:
        return np.zeros(3)
    points = np.array([electrodes[name][1:3] for name in midline], dtype=float)

    def _residual(parameters: np.ndarray) -> np.ndarray:
        center_y, center_z, log_a, log_b = parameters
        a, b = np.exp(log_a), np.exp(log_b)
        return ((points[:, 0] - center_y) / a) ** 2 + (
            (points[:, 1] - center_z) / b
        ) ** 2 - 1.0

    solution = least_squares(
        _residual,
        x0=[0.0, 0.0, np.log(120.0), np.log(100.0)],
        method="lm",
        max_nfev=2000,
    )
    center_y, center_z = solution.x[0], solution.x[1]
    semi_axis = float(np.exp(solution.x[2]))
    return np.array([0.0, center_y - semi_axis, center_z])


def ground_position(template: TemplateData) -> np.ndarray:
    """Position of the ground electrode on the forehead.

    The ground is not part of the reference template, it is synthesised: it
    lies between Fpz and the brow, on the line through the nasion, so that it
    sits on the forehead and does not overlap the measurement electrodes.  The
    distance is a fraction of the vertex-to-Fpz distance, which keeps the
    ground on the forehead for every head size.
    """
    fpz = template.electrodes["Fpz"]
    cz = template.electrodes["Cz"]
    nasion = template.fiducials["nasion"]
    direction = nasion - fpz
    length = float(np.linalg.norm(direction))
    if length < 1e-6:
        return fpz.copy()
    step = 0.15 * float(np.linalg.norm(cz - fpz))
    return fpz + step * (direction / length)


@lru_cache(maxsize=1)
def load_template(path: str | None = None) -> TemplateData:
    """Load the reference electrode template shipped with the package."""
    target = Path(path) if path else _TEMPLATE_PATH
    data = json.loads(target.read_text("utf-8"))
    electrodes = {k: np.asarray(v, dtype=float) for k, v in data["electrodes"].items()}
    fiducials = {k: np.asarray(v, dtype=float) for k, v in data["fiducials"].items()}
    if "inion" not in fiducials:
        fiducials["inion"] = _estimate_template_inion(electrodes)
    return TemplateData(
        name=data["name"],
        frame=data.get("frame", "RAS"),
        fiducials=fiducials,
        electrodes=electrodes,
        system_1020=list(data.get("system_1020", [])),
        description=data.get("description", ""),
        source=data.get("source", ""),
    )


class ElectrodeSystem(ABC):
    """Base class of the supported electrode systems."""

    #: identifier used in the project file
    name: str = ""
    #: human readable name
    label: str = ""
    #: names of the measurement electrodes
    measurement: tuple[str, ...] = ()
    #: names of the reference electrodes
    references: tuple[str, ...] = ()
    #: names of the ground electrodes
    grounds: tuple[str, ...] = ()

    @abstractmethod
    def template_positions(self) -> dict[str, np.ndarray]:
        """Reference positions of all electrodes of the system (millimetres)."""

    # -- classification --------------------------------------------------
    def kind_of(self, name: str) -> str:
        """``measurement``, ``reference`` or ``ground``."""
        if name in self.references:
            return "reference"
        if name in self.grounds:
            return "ground"
        return "measurement"

    @staticmethod
    def hemisphere_of(name: str) -> str:
        """Hemisphere derived from the label.

        Odd numbers and the letters ``T``/``P`` with odd numbers belong to
        the left hemisphere, even numbers to the right one.  ``z`` marks the
        midline.
        """
        if name.endswith("z") or name.endswith("Z"):
            return "midline"
        digits = "".join(ch for ch in name if ch.isdigit())
        if not digits:
            return "midline"
        return "left" if int(digits[-1]) % 2 == 1 else "right"

    def all_names(self) -> list[str]:
        return [*self.measurement, *self.references, *self.grounds]

    def __repr__(self) -> str:  # pragma: no cover - debug helper
        return f"<{type(self).__name__} {self.name}: {len(self.measurement)} электродов>"


def available_systems() -> list[str]:
    """Identifiers of all supported electrode systems."""
    return ["10-20", "10-10"]


def get_system(name: str) -> ElectrodeSystem:
    """Return the electrode system with the given identifier."""
    key = (name or "").strip().lower().replace("–", "-").replace("—", "-")
    if key in {"10-20", "1020", "system-1020"}:
        from .system_1020 import System1020

        return System1020()
    if key in {"10-10", "1010", "system-1010"}:
        from .system_1010 import System1010

        return System1010()
    raise ValueError(f"unknown electrode system: {name}")
