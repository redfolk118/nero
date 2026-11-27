"""Probe: what does Cmd+Z do after the electrodes have been placed?

The scenario reported by the user: the electrodes were placed, then Cmd+Z was
pressed.  Afterwards only the yellow landmark markers were left on the model,
the electrodes could not be placed again and the window showed the bare word
``nasion``.

Run with ``PYTHONPATH=src python tests/stability/probe_undo_bug.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from harness import StableApp  # noqa: E402


def _ellipsoid_surface() -> "object":
    """A closed head-like surface."""
    from neuromap3d.reconstruction.surface_processing import Surface

    n = 40
    theta, phi = np.meshgrid(
        np.linspace(0.0, np.pi, n), np.linspace(0.0, 2 * np.pi, n), indexing="ij"
    )
    vertices = np.stack(
        [
            75 * np.sin(theta) * np.cos(phi),
            95 * np.sin(theta) * np.sin(phi),
            90 * np.cos(theta),
        ],
        axis=-1,
    ).reshape(-1, 3)
    faces = []
    for i in range(n - 1):
        for j in range(n - 1):
            a = i * n + j
            b = (i + 1) * n + j
            c = (i + 1) * n + j + 1
            d = i * n + j + 1
            faces.append([a, b, c])
            faces.append([a, c, d])
    return Surface(
        vertices=vertices,
        faces=np.asarray(faces, dtype=int),
        color=(0.8, 0.7, 0.6),
        opacity=1.0,
        name="skin",
    )


def main() -> int:
    app = StableApp()
    window = app.make_window()
    window.new_project()
    window.surfaces["skin"] = _ellipsoid_surface()
    window.viewer.add_surface("skin", window.surfaces["skin"])

    window.place_electrodes()
    print("electrodes after the placement:", len(window.project.electrodes))
    print("landmarks:", sorted(window.project.landmarks))
    print("coordinate system:", window.project.coordinate_system is not None)
    print("history:", [entry.label for entry in window.history.entries()])

    window.undo()
    print("--- after Cmd+Z ---")
    print("electrodes:", len(window.project.electrodes))
    print("landmarks:", sorted(window.project.landmarks))
    print("coordinate system:", window.project.coordinate_system is not None)
    print("landmark markers in the scene:", sorted(window.viewer.scene.landmark_actors))

    window.place_electrodes()
    print("placing again worked:", len(window.project.electrodes))

    print("--- undoing everything ---")
    for _ in range(4):
        window.undo()
    print("landmarks:", sorted(window.project.landmarks))
    print("coordinate system:", window.project.coordinate_system is not None)
    print("landmark markers in the scene:", sorted(window.viewer.scene.landmark_actors))

    window.place_electrodes()
    print("placing after the full undo worked:", len(window.project.electrodes))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
