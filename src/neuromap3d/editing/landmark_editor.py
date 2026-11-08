"""Manual editing of the anatomical landmarks and of the head coordinate system."""

from __future__ import annotations

import numpy as np

from ..core.coordinate_system import (
    HeadCoordinateSystem,
    Landmark,
    build_head_coordinate_system,
    estimate_landmarks,
)
from ..core.project import Project
from ..reconstruction.surface_processing import Surface
from .history import History

__all__ = ["LandmarkEditor"]


class LandmarkEditor:
    """Modification of the landmarks and rebuilding of the head frame."""

    def __init__(self, project: Project, history: History) -> None:
        self.project = project
        self.history = history

    # -- landmarks -------------------------------------------------------
    def set_landmark(
        self, name: str, position, source: str = "manual", confidence: float | None = None
    ) -> Landmark:
        """Move a landmark to a new position."""
        before = self.history.capture()
        point = np.asarray(position, dtype=float).reshape(3)
        landmark = self.project.landmarks.get(name)
        if landmark is None:
            landmark = Landmark(name=name, position=point, source=source, confidence=confidence)
        else:
            landmark.position = point
            landmark.source = source
            landmark.confidence = confidence
        self.project.landmarks[name] = landmark
        self.history.commit(f"Перемещение ориентира {name}", before)
        return landmark

    def auto_detect(self, surface: Surface, coordinate_system: HeadCoordinateSystem | None = None):
        """Detect the landmarks automatically from the head surface."""
        before = self.history.capture()
        detected = estimate_landmarks(surface, coordinate_system)
        for name, landmark in detected.items():
            self.project.landmarks[name] = landmark
        self.history.commit("Автоматическое определение ориентиров", before)
        return detected

    # -- coordinate system -----------------------------------------------
    def build_coordinate_system(
        self, method: str = "landmark-based", notes: str = ""
    ) -> HeadCoordinateSystem:
        """(Re)build the head coordinate system from the current landmarks."""
        before = self.history.capture()
        system = build_head_coordinate_system(
            self.project.landmarks, method=method, notes=notes
        )
        self.project.coordinate_system = system
        self.history.commit("Построение системы координат", before)
        return system

    def describe(self) -> str:
        if self.project.coordinate_system is None:
            return "Система координат не построена"
        return self.project.coordinate_system.describe()
