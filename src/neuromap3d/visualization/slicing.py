"""Anatomical slices in the shared physical LPS frame."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import SimpleITK as sitk
import vtk
from vtk.util import numpy_support

from .slice_overlay import SliceOverlay

__all__ = ["SliceController", "PLANE_NORMALS"]

#: Normals of the anatomical planes in the LPS scene.
PLANE_NORMALS = {
    "axial": (0.0, 0.0, 1.0),
    "coronal": (0.0, 1.0, 0.0),
    "sagittal": (1.0, 0.0, 0.0),
}


PLANE_AXES = {"axial": 2, "coronal": 1, "sagittal": 0}


def _axis_aligned_image(image: sitk.Image) -> sitk.Image:
    """Resample a volume into an axis aligned LPS grid (geometry preserved)."""
    if image.GetDirection() == (1, 0, 0, 0, 1, 0, 0, 0, 1):
        return image

    image = sitk.DICOMOrient(image, "LPS")
    direction = np.asarray(image.GetDirection(), dtype=float).reshape(3, 3)
    if np.array_equal(direction, np.eye(3)):
        return image

    spacing = np.asarray(image.GetSpacing(), dtype=float)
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


def prepare_slices(image, maps=None, structures=()) -> SliceOverlay:
    return SliceOverlay(_axis_aligned_image(image), maps or {}, structures)


@dataclass
class SliceController:
    """Manages the three anatomical slice planes of the scene."""

    renderer: vtk.vtkRenderer

    def __post_init__(self) -> None:
        self._overlays: dict[str, vtk.vtkImageActor] = {}
        self._overlay: SliceOverlay | None = None
        self._axis_aligned: sitk.Image | None = None
        self._positions = dict.fromkeys(PLANE_AXES, 0.0)

    # -- volume ----------------------------------------------------------
    def set_volume(self, image: sitk.Image | None, maps=None, structures=()) -> None:
        """Set the volume the slices are cut from."""
        overlay = prepare_slices(image, maps, structures) if image is not None else None
        self.set_overlay(overlay)

    def set_overlay(self, overlay: SliceOverlay | None) -> None:
        visible = {plane: self.is_visible(plane) for plane in self._overlays}
        for actor in self._overlays.values():
            self.renderer.RemoveActor(actor)
        self._overlays.clear()
        self._overlay = overlay
        self._axis_aligned = overlay.reference if overlay is not None else None
        for plane in PLANE_AXES:
            low, high = self.range(plane)
            self._positions[plane] = (low + high) / 2
            if visible.get(plane):
                self.set_plane(plane)

    @property
    def overlay(self) -> SliceOverlay | None:
        return self._overlay

    def index(self, plane: str, position: float | None = None) -> int:
        axis = PLANE_AXES[plane]
        image = self._axis_aligned
        if position is None:
            position = self.position(plane)
        index = round((position - image.GetOrigin()[axis]) / image.GetSpacing()[axis])
        return int(np.clip(index, 0, image.GetSize()[axis] - 1))

    def point_index(self, point) -> tuple[int, int, int] | None:
        image = self._axis_aligned
        if image is None:
            return None
        index = image.TransformPhysicalPointToIndex(tuple(float(v) for v in point))
        if all(0 <= i < n for i, n in zip(index, image.GetSize())):
            return index
        return None

    def image_data(self, plane: str, position: float, **options) -> vtk.vtkImageData:
        axis = PLANE_AXES[plane]
        index = self.index(plane, position)
        origin = np.array(self._axis_aligned.GetOrigin())
        spacing = self._axis_aligned.GetSpacing()
        origin[axis] += index * spacing[axis]
        pixels = self._overlay.colors(axis, index, **options)
        data = vtk.vtkImageData()
        data.SetDimensions(*reversed(pixels.shape[:3]))
        data.SetOrigin(*origin)
        data.SetSpacing(*spacing)
        scalars = numpy_support.numpy_to_vtk(pixels.reshape(-1, pixels.shape[-1]), deep=True)
        data.GetPointData().SetScalars(scalars)
        return data

    # -- planes ----------------------------------------------------------
    def set_plane(self, plane: str, visible: bool = True) -> None:
        """Show or hide one of the slice planes."""
        if plane not in PLANE_NORMALS:
            raise ValueError(f"unknown plane: {plane}")
        if self._overlay is None:
            return

        actor = self._overlays.get(plane)
        if actor is None:
            if not visible:
                return
            actor = vtk.vtkImageActor()
            actor.InterpolateOff()
            actor.SetPickable(False)
            self._overlays[plane] = actor
            self.renderer.AddActor(actor)
        actor.SetVisibility(visible)
        self._update_overlay(plane)

    def hide_all(self) -> None:
        for actor in self._overlays.values():
            actor.SetVisibility(False)

    def refresh_overlays(self) -> None:
        for plane in self._overlays:
            self._update_overlay(plane)

    def _update_overlay(self, plane: str) -> None:
        actor = self._overlays.get(plane)
        if actor is not None and actor.GetVisibility():
            data = self.image_data(plane, self.position(plane))
            actor.SetInputData(data)
            actor.SetDisplayExtent(*data.GetExtent())

    # -- interaction -----------------------------------------------------
    def set_position(self, plane: str, value: float) -> float:
        """Move a slice plane (millimetres along its normal)."""
        if plane not in PLANE_NORMALS:
            raise ValueError(f"unknown plane: {plane}")
        low, high = self.range(plane)
        self._positions[plane] = float(min(max(value, low), high))
        if plane in self._overlays:
            self._update_overlay(plane)
        return self._positions[plane]

    def position(self, plane: str) -> float:
        return self._positions[plane]

    def range(self, plane: str) -> tuple[float, float]:
        image = self._axis_aligned
        if image is None:
            return 0.0, 0.0
        axis = PLANE_AXES[plane]
        low = image.GetOrigin()[axis]
        return low, low + (image.GetSize()[axis] - 1) * image.GetSpacing()[axis]

    def is_visible(self, plane: str) -> bool:
        actor = self._overlays.get(plane)
        return bool(actor and actor.GetVisibility())
