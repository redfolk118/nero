"""Manual editing of the EEG electrodes."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.coordinate_system import HeadCoordinateSystem
from ..core.project import Electrode, Project
from ..reconstruction.surface_processing import Surface, project_points_to_surface
from .history import History

__all__ = ["ElectrodeEditor"]


@dataclass
class ElectrodeEditor:
    """All manual modifications of the electrode positions.

    Every modification is recorded in the history, so that it can be undone
    and redone, and every modification keeps the electrode bound to the
    scalp surface.
    """

    project: Project
    history: History
    surface: Surface | None = None
    coordinate_system: HeadCoordinateSystem | None = None
    surface_offset_mm: float = 1.5

    # -- helpers ---------------------------------------------------------
    def _electrode(self, name: str) -> Electrode:
        electrode = self.project.electrode(name)
        if electrode is None:
            raise KeyError(f"electrode not found: {name}")
        return electrode

    def snap_to_surface(self, name: str) -> np.ndarray:
        """Project the electrode onto the scalp surface."""
        electrode = self._electrode(name)
        if self.surface is None or self.surface.n_vertices == 0:
            raise ValueError("the scalp surface is not available")
        projected, normals, distances = project_points_to_surface(
            electrode.position.reshape(1, 3), self.surface, offset_mm=self.surface_offset_mm
        )
        electrode.position = projected[0]
        electrode.normal = normals[0]
        electrode.distance_to_surface = float(distances[0])
        electrode.source = "manual"
        return electrode.position

    # -- operations ------------------------------------------------------
    def move_to_point(self, name: str, point) -> np.ndarray:
        """Move an electrode to a new position (projected onto the surface)."""
        before = self.history.capture()
        electrode = self._electrode(name)
        if electrode.locked:
            raise PermissionError(f"the electrode {name} is locked")
        electrode.position = np.asarray(point, dtype=float).reshape(3)
        if self.surface is not None and self.surface.n_vertices:
            self.snap_to_surface(name)
        else:
            electrode.source = "manual"
        self.history.commit(f"Перемещение электрода {name}", before)
        return electrode.position

    def set_position(self, name: str, position) -> np.ndarray:
        """Set the coordinates of an electrode directly."""
        before = self.history.capture()
        electrode = self._electrode(name)
        if electrode.locked:
            raise PermissionError(f"the electrode {name} is locked")
        electrode.position = np.asarray(position, dtype=float).reshape(3)
        electrode.source = "manual"
        self.history.commit(f"Изменение координат {name}", before)
        return electrode.position

    def add_electrode(
        self,
        name: str,
        position=None,
        kind: str = "measurement",
        hemisphere: str | None = None,
    ) -> Electrode:
        """Add a new electrode."""
        before = self.history.capture()
        if self.project.electrode(name) is not None:
            raise ValueError(f"the electrode {name} already exists")
        if position is None:
            raise ValueError("the position of the new electrode is required")
        point = np.asarray(position, dtype=float).reshape(3)
        if hemisphere is None:
            hemisphere = self._hemisphere_of(name, point)
        electrode = Electrode(
            name=name,
            position=point,
            hemisphere=hemisphere,
            kind=kind,
            system=self.project.electrode_system,
            source="manual",
        )
        if self.surface is not None and self.surface.n_vertices:
            self.snap_to_surface(name)
        self.project.add_electrode(electrode)
        self.history.commit(f"Добавление электрода {name}", before)
        return electrode

    def remove_electrode(self, name: str) -> None:
        """Delete an electrode."""
        before = self.history.capture()
        electrode = self._electrode(name)
        if electrode.locked:
            raise PermissionError(f"the electrode {name} is locked")
        self.project.electrodes.remove(electrode)
        self.history.commit(f"Удаление электрода {name}", before)

    def set_locked(self, name: str, locked: bool = True) -> None:
        """Lock or unlock the position of an electrode."""
        before = self.history.capture()
        electrode = self._electrode(name)
        electrode.locked = bool(locked)
        self.history.commit(
            f"{'Блокировка' if locked else 'Разблокировка'} электрода {name}", before
        )

    def restore_position(self, name: str, position) -> np.ndarray:
        """Restore the original (computed) position of an electrode."""
        before = self.history.capture()
        electrode = self._electrode(name)
        electrode.position = np.asarray(position, dtype=float).reshape(3)
        electrode.source = "computed"
        if self.surface is not None and self.surface.n_vertices:
            self.snap_to_surface(name)
            electrode.source = "projected"
        self.history.commit(f"Восстановление положения {name}", before)
        return electrode.position

    # -- helpers ---------------------------------------------------------
    def _hemisphere_of(self, name: str, point: np.ndarray) -> str:
        from ..eeg.electrode_system import ElectrodeSystem

        hemisphere = ElectrodeSystem.hemisphere_of(name)
        if hemisphere != "midline" or self.coordinate_system is None:
            return hemisphere
        local = self.coordinate_system.to_head(point.reshape(1, 3))[0]
        if abs(local[0]) < 5.0:
            return "midline"
        return "left" if local[0] < 0 else "right"
