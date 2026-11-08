"""Anatomical slice planes (axial, coronal, sagittal).

The planes are displayed directly in the 3D scene, so the user always sees
where the slice is located on the model.  The slices are cut from the
preprocessed volume and coloured by intensity.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import SimpleITK as sitk
import vtk
from vtk.util import numpy_support

__all__ = ["SliceController", "PLANE_NORMALS"]

#: Normals of the anatomical planes in the RAS convention.
PLANE_NORMALS = {
    "axial": (0.0, 0.0, 1.0),
    "coronal": (0.0, 1.0, 0.0),
    "sagittal": (1.0, 0.0, 0.0),
}


def _axis_aligned_image(image: sitk.Image) -> sitk.Image:
    """Resample a volume into an axis aligned RAS grid (geometry preserved)."""
    spacing = np.asarray(image.GetSpacing(), dtype=float)
    direction = np.asarray(image.GetDirection(), dtype=float).reshape(3, 3)
    origin = np.asarray(image.GetOrigin(), dtype=float)
    size = np.asarray(image.GetSize(), dtype=int)

    corners = []
    for i in (0, size[0] - 1):
        for j in (0, size[1] - 1):
            for k in (0, size[2] - 1):
                corners.append(origin + direction @ (np.array([i, j, k]) * spacing))
    corners = np.array(corners)
    minimum = corners.min(axis=0)
    maximum = corners.max(axis=0)

    new_origin = np.floor(minimum / spacing) * spacing
    new_size = np.ceil((maximum - new_origin) / spacing).astype(int) + 1
    new_size = np.maximum(new_size, 1)

    resampler = sitk.ResampleImageFilter()
    resampler.SetOutputDirection(tuple(np.eye(3).flatten()))
    resampler.SetOutputOrigin(tuple(float(v) for v in new_origin))
    resampler.SetOutputSpacing(tuple(float(v) for v in spacing))
    resampler.SetOutputPixelType(image.GetPixelID())
    resampler.SetInterpolator(sitk.sitkLinear)
    resampler.SetDefaultPixelValue(0)
    resampler.SetSize([int(v) for v in new_size])
    return resampler.Execute(image)


def _sitk_to_vtk(image: sitk.Image) -> vtk.vtkImageData:
    """Convert an axis aligned SimpleITK image into ``vtkImageData``."""
    array = sitk.GetArrayFromImage(image).astype(np.float32)
    z, y, x = array.shape

    data = vtk.vtkImageData()
    data.SetDimensions(x, y, z)
    data.AllocateScalars(vtk.VTK_FLOAT, 1)
    scalars = data.GetPointData().GetScalars()
    # SimpleITK arrays are [z, y, x] in C order, i.e. x varies fastest,
    # which is exactly the memory layout expected by VTK.
    numpy_support.vtk_to_numpy(scalars)[:] = array.ravel()
    data.SetSpacing(*[float(v) for v in image.GetSpacing()])
    data.SetOrigin(*[float(v) for v in image.GetOrigin()])
    return data


@dataclass
class SliceController:
    """Manages the three anatomical slice planes of the scene."""

    renderer: vtk.vtkRenderer

    def __post_init__(self) -> None:
        self._actors: dict[str, vtk.vtkActor] = {}
        self._planes: dict[str, vtk.vtkPlane] = {}
        self._cutters: dict[str, vtk.vtkCutter] = {}
        self._volume: vtk.vtkImageData | None = None
        self._axis_aligned: sitk.Image | None = None
        self._positions: dict[str, float] = {"axial": 0.0, "coronal": 0.0, "sagittal": 0.0}
        self._ranges: dict[str, tuple[float, float]] = {
            "axial": (-1.0, 1.0),
            "coronal": (-1.0, 1.0),
            "sagittal": (-1.0, 1.0),
        }

    # -- volume ----------------------------------------------------------
    def set_volume(self, image: sitk.Image | None) -> None:
        """Set the volume the slices are cut from."""
        self._axis_aligned = None if image is None else _axis_aligned_image(image)
        self._volume = None if image is None else _sitk_to_vtk(self._axis_aligned)

        if self._axis_aligned is not None:
            origin = np.asarray(self._axis_aligned.GetOrigin(), dtype=float)
            spacing = np.asarray(self._axis_aligned.GetSpacing(), dtype=float)
            size = np.asarray(self._axis_aligned.GetSize(), dtype=int)
            maximum = origin + spacing * (size - 1)
            for plane, axis in (("axial", 2), ("coronal", 1), ("sagittal", 0)):
                self._ranges[plane] = (float(origin[axis]), float(maximum[axis]))
                self._positions[plane] = 0.5 * (origin[axis] + maximum[axis])
                if plane in self._planes:
                    self._apply_position(plane)

    # -- planes ----------------------------------------------------------
    def set_plane(self, plane: str, visible: bool = True) -> None:
        """Show or hide one of the slice planes."""
        if plane not in PLANE_NORMALS:
            raise ValueError(f"unknown plane: {plane}")
        if self._volume is None:
            return

        actor = self._actors.get(plane)
        if actor is None:
            cutter = vtk.vtkCutter()
            cutter.SetInputData(self._volume)
            cutter.SetValue(0, 0.5)

            plane_obj = vtk.vtkPlane()
            plane_obj.SetNormal(*PLANE_NORMALS[plane])
            cutter.SetCutFunction(plane_obj)

            mapper = vtk.vtkPolyDataMapper()
            mapper.SetInputConnection(cutter.GetOutputPort())
            mapper.ScalarVisibilityOn()
            mapper.SetLookupTable(self._lookup_table())

            actor = vtk.vtkActor()
            actor.SetMapper(mapper)
            actor.GetProperty().SetOpacity(0.85)
            actor.SetPickable(False)

            self._actors[plane] = actor
            self._planes[plane] = plane_obj
            self._cutters[plane] = cutter
            self.renderer.AddActor(actor)

        actor.SetVisibility(bool(visible))
        self._apply_position(plane)

    def hide_all(self) -> None:
        for actor in self._actors.values():
            actor.SetVisibility(False)

    def _lookup_table(self) -> vtk.vtkLookupTable:
        table = vtk.vtkLookupTable()
        table.SetNumberOfTableValues(256)
        table.SetRange(0.0, 1.0)
        table.SetHueRange(0.0, 0.0)
        table.SetSaturationRange(0.0, 0.0)
        table.SetValueRange(0.05, 1.0)
        table.Build()
        return table

    def _apply_position(self, plane: str) -> None:
        plane_obj = self._planes.get(plane)
        if plane_obj is None:
            return
        normal = np.asarray(PLANE_NORMALS[plane], dtype=float)
        position = self._positions[plane]
        origin = normal * position
        plane_obj.SetOrigin(*origin)
        plane_obj.SetNormal(*normal)

    # -- interaction -----------------------------------------------------
    def set_position(self, plane: str, value: float) -> float:
        """Move a slice plane (millimetres along its normal)."""
        if plane not in PLANE_NORMALS:
            raise ValueError(f"unknown plane: {plane}")
        low, high = self._ranges[plane]
        self._positions[plane] = float(min(max(value, low), high))
        self._apply_position(plane)
        return self._positions[plane]

    def position(self, plane: str) -> float:
        return self._positions[plane]

    def range(self, plane: str) -> tuple[float, float]:
        return self._ranges[plane]

    def is_visible(self, plane: str) -> bool:
        actor = self._actors.get(plane)
        return bool(actor and actor.GetVisibility())
