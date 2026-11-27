"""Rendering of the EEG electrodes as individual objects."""

from __future__ import annotations

import vtk

__all__ = [
    "create_electrode_actor",
    "create_label_actor",
    "create_landmark_actor",
    "HEMISPHERE_COLORS",
    "color_for_hemisphere",
]

#: Default colours of the electrodes (RGB, 0-1).
HEMISPHERE_COLORS = {
    "left": (0.88, 0.36, 0.36),
    "right": (0.30, 0.56, 0.88),
    "midline": (0.85, 0.76, 0.29),
}


def color_for_hemisphere(hemisphere: str) -> tuple[float, float, float]:
    """Colour of an electrode depending on its hemisphere."""
    return HEMISPHERE_COLORS.get(hemisphere, (0.8, 0.8, 0.8))


def create_electrode_actor(
    position,
    radius: float = 4.0,
    color: tuple[float, float, float] = (0.8, 0.8, 0.8),
    resolution: int = 24,
) -> vtk.vtkActor:
    """Create the sphere of a single electrode.

    The sphere is built around the origin and the actor is placed at the
    position of the electrode.  The transform of an actor is added to its
    geometry, so a sphere that already carries the position would be shifted
    by it a second time - and scaling the actor would move the electrode away
    from the scalp instead of enlarging it in place.
    """
    source = vtk.vtkSphereSource()
    source.SetCenter(0.0, 0.0, 0.0)
    source.SetRadius(float(radius))
    source.SetThetaResolution(resolution)
    source.SetPhiResolution(resolution)

    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputConnection(source.GetOutputPort())

    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    actor.SetPosition(*[float(v) for v in position])
    actor.GetProperty().SetColor(*color)
    actor.GetProperty().SetSpecular(0.25)
    actor.GetProperty().SetSpecularPower(12)
    actor.GetProperty().SetAmbient(0.15)
    actor.SetPickable(True)
    return actor


def create_label_actor(
    text: str,
    position,
    color: tuple[float, float, float] = (1.0, 1.0, 1.0),
    size: float = 12.0,
) -> vtk.vtkActor:
    """Create a 3D label that always faces the camera."""
    actor = vtk.vtkBillboardTextActor3D()
    actor.SetInput(text)
    actor.SetPosition(*[float(v) for v in position])
    properties = actor.GetTextProperty()
    properties.SetFontSize(int(size))
    properties.SetColor(*color)
    properties.SetBold(True)
    properties.SetShadow(True)
    actor.SetPickable(False)
    return actor


def create_landmark_actor(
    position,
    color: tuple[float, float, float] = (1.0, 0.85, 0.2),
    radius: float = 3.0,
) -> vtk.vtkActor:
    """Create the marker of an anatomical landmark.

    As with the electrodes the sphere is built around the origin and the actor
    carries the position, so that moving the marker does not shift it twice.
    """
    source = vtk.vtkSphereSource()
    source.SetCenter(0.0, 0.0, 0.0)
    source.SetRadius(float(radius))
    source.SetThetaResolution(16)
    source.SetPhiResolution(16)

    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputConnection(source.GetOutputPort())

    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    actor.SetPosition(*[float(v) for v in position])
    actor.GetProperty().SetColor(*color)
    actor.GetProperty().SetAmbient(0.4)
    actor.SetPickable(True)
    return actor
