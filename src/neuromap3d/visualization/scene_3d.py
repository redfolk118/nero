"""The 3D scene: anatomical structures, electrodes and landmarks."""

from __future__ import annotations

import numpy as np
import vtk

from ..reconstruction.surface_processing import Surface
from .electrode_renderer import (
    color_for_hemisphere,
    create_electrode_actor,
    create_landmark_actor,
    create_label_actor,
)

__all__ = ["Scene3D", "VIEW_PRESETS"]


#: The scene uses physical LPS (+x left, +y posterior, +z superior).
VIEW_PRESETS: dict[str, dict] = {
    "front": {"position": (0.0, -1.0, 0.0), "up": (0.0, 0.0, 1.0)},
    "back": {"position": (0.0, 1.0, 0.0), "up": (0.0, 0.0, 1.0)},
    "left": {"position": (1.0, 0.0, 0.0), "up": (0.0, 0.0, 1.0)},
    "right": {"position": (-1.0, 0.0, 0.0), "up": (0.0, 0.0, 1.0)},
    "top": {"position": (0.0, 0.0, 1.0), "up": (0.0, 1.0, 0.0)},
    "bottom": {"position": (0.0, 0.0, -1.0), "up": (0.0, 1.0, 0.0)},
}


#: Ambient term of an electrode sphere; the selected one is brighter.
_ELECTRODE_AMBIENT = 0.15


class Scene3D:
    """Manages everything that is displayed in the 3D view.

    The scene owns an *offscreen* render window.  A native OpenGL view
    (``QVTKRenderWindowInteractor``) cannot be used inside a Qt window on
    macOS: as soon as a native modal dialog is opened, the repaint of the
    OpenGL view deadlocks the application in
    ``-[NSView wantsBestResolutionOpenGLSurface]``.  Rendering offscreen and
    showing the resulting image avoids the native context completely.
    """

    def __init__(self) -> None:
        self.renderer = vtk.vtkRenderer()
        self.renderer.SetBackground(0.13, 0.14, 0.17)
        self.renderer.SetUseDepthPeeling(True)
        self.renderer.SetMaximumNumberOfPeels(8)
        self.renderer.SetOcclusionRatio(0.1)

        self.render_window = vtk.vtkRenderWindow()
        self.render_window.SetOffScreenRendering(1)
        self.render_window.SetAlphaBitPlanes(1)
        self.render_window.SetMultiSamples(0)
        self.render_window.AddRenderer(self.renderer)
        self.render_window.SetSize(800, 600)

        self.structure_actors: dict[str, vtk.vtkActor] = {}
        self.structure_surfaces: dict[str, Surface] = {}
        self.electrode_actors: dict[str, vtk.vtkActor] = {}
        self.electrode_labels: dict[str, vtk.vtkActor] = {}
        self.electrode_colors: dict[str, tuple[float, float, float]] = {}
        self.landmark_actors: dict[str, vtk.vtkActor] = {}
        self.show_labels = False
        self.electrode_radius = 4.0
        self._selected_electrode: str | None = None
        self._halo_actor: vtk.vtkActor | None = None
        self._base_view_angle = 30.0
        self._clip_plane = vtk.vtkPlane()
        self._clipping = False
        self._section = vtk.vtkImageActor()
        self._section.InterpolateOff()
        self._section.SetVisibility(False)
        self._section.UseBoundsOff()
        self.renderer.AddActor(self._section)
        marker = vtk.vtkCursor3D()
        marker.AllOff()
        marker.AxesOn()
        marker.SetModelBounds(-5, 5, -5, 5, -5, 5)
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputConnection(marker.GetOutputPort())
        self._point = vtk.vtkActor()
        self._point.SetMapper(mapper)
        self._point.GetProperty().SetColor(0.38, 0.85, 0.90)
        self._point.GetProperty().SetLineWidth(2)
        self._point.SetVisibility(False)
        self._point.PickableOff()
        self._point.UseBoundsOff()
        self.render_window.SetNumberOfLayers(2)
        self._marker_renderer = vtk.vtkRenderer()
        self._marker_renderer.SetLayer(1)
        self._marker_renderer.SetInteractive(False)
        self._marker_renderer.SetActiveCamera(self.renderer.GetActiveCamera())
        self._marker_renderer.AddActor(self._point)
        self.render_window.AddRenderer(self._marker_renderer)
        self._selected_structure = None

    # -- rendering -------------------------------------------------------
    def set_viewport_size(self, width: int, height: int) -> None:
        """Set the size of the offscreen render window (pixels)."""
        width = max(int(width), 16)
        height = max(int(height), 16)
        if self.render_window.GetSize() != (width, height):
            self.render_window.SetSize(width, height)

    def render(self) -> None:
        """Render the scene into the offscreen window."""
        self.render_window.Render()

    def render_to_array(self) -> np.ndarray:
        """Render and return the image as an RGBA array (top row first)."""
        self.render()
        grabber = vtk.vtkWindowToImageFilter()
        grabber.SetInput(self.render_window)
        grabber.SetInputBufferTypeToRGBA()
        grabber.ReadFrontBufferOff()
        grabber.ShouldRerenderOff()
        grabber.Update()

        image = grabber.GetOutput()
        width, height = image.GetDimensions()[0], image.GetDimensions()[1]
        scalars = image.GetPointData().GetScalars()
        if scalars is None:
            return np.zeros((max(height, 1), max(width, 1), 4), dtype=np.uint8)

        from vtk.util import numpy_support

        flat = numpy_support.vtk_to_numpy(scalars)
        array = flat.reshape(height, width, -1)
        if array.shape[2] == 3:
            alpha = np.full((height, width, 1), 255, dtype=array.dtype)
            array = np.concatenate([array, alpha], axis=2)
        # VTK stores the image bottom-up, the top-down order is expected here.
        return np.ascontiguousarray(array[::-1, :, :4])

    def finalize(self) -> None:
        """Release the offscreen render window."""
        try:
            self.render_window.Finalize()
        except Exception:  # noqa: BLE001 - already destroyed
            pass

    # -- structures ------------------------------------------------------
    def add_surface(
        self,
        key: str,
        surface: Surface,
        color: tuple[float, float, float] | None = None,
        opacity: float = 1.0,
        visible: bool = True,
    ) -> vtk.vtkActor:
        """Add (or replace) an anatomical structure."""
        if key in self.structure_actors:
            self.remove_surface(key)

        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputData(surface.to_vtk())
        if self._clipping:
            mapper.AddClippingPlane(self._clip_plane)
        mapper.ScalarVisibilityOff()

        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        actor.GetProperty().SetColor(*(color or surface.color))
        actor.GetProperty().SetOpacity(float(opacity))
        actor.GetProperty().SetSpecular(0.15)
        actor.GetProperty().SetSpecularPower(15)
        actor.SetPickable(True)

        self.structure_actors[key] = actor
        self.structure_surfaces[key] = surface
        self.renderer.AddActor(actor)
        actor.SetVisibility(bool(visible))
        self._highlight_surface(key)
        self.renderer.ResetCameraClippingRange()
        return actor

    def set_surface_visibility(self, key: str, visible: bool) -> None:
        actor = self.structure_actors.get(key)
        if actor is not None:
            actor.SetVisibility(bool(visible))
            self.renderer.ResetCameraClippingRange()

    def set_surface_opacity(self, key: str, opacity: float) -> None:
        actor = self.structure_actors.get(key)
        if actor is not None:
            actor.GetProperty().SetOpacity(float(opacity))

    def set_surface_color(self, key: str, color) -> None:
        actor = self.structure_actors.get(key)
        if actor is not None:
            actor.GetProperty().SetColor(*[float(c) for c in color])

    def remove_surface(self, key: str) -> None:
        actor = self.structure_actors.pop(key, None)
        if actor is not None:
            self.renderer.RemoveActor(actor)
        self.structure_surfaces.pop(key, None)

    def clear_structures(self) -> None:
        for key in list(self.structure_actors):
            self.remove_surface(key)

    def _highlight_surface(self, key) -> None:
        actor = self.structure_actors.get(key)
        if actor is not None:
            selected = key == self._selected_structure
            prop = actor.GetProperty()
            prop.SetAmbient(0.45 if selected else 0.0)
            prop.SetEdgeVisibility(selected)
            prop.SetEdgeColor(0.38, 0.85, 0.90)

    def select_structure(self, key: str | None) -> None:
        previous = self._selected_structure
        self._selected_structure = key
        self._highlight_surface(previous)
        self._highlight_surface(key)

    def set_clip(self, normal=None, origin=None, section=None) -> None:
        enabled = normal is not None
        if enabled:
            self._clip_plane.SetNormal(*normal)
            self._clip_plane.SetOrigin(*origin)
        if self._clipping != enabled:
            for actor in self.structure_actors.values():
                mapper = actor.GetMapper()
                if enabled:
                    mapper.AddClippingPlane(self._clip_plane)
                else:
                    mapper.RemoveClippingPlane(self._clip_plane)
        self._clipping = enabled
        self._section.SetVisibility(section is not None)
        self._section.SetInputData(section)
        if section is not None:
            self._section.SetDisplayExtent(*section.GetExtent())

    def mark_point(self, point) -> None:
        self._point.SetVisibility(point is not None)
        if point is not None:
            self._point.SetPosition(*point)

    def focus_structure(self, key: str) -> None:
        actor = self.structure_actors.get(key)
        if actor is not None:
            self.renderer.ResetCamera(actor.GetBounds())
            self.renderer.ResetCameraClippingRange()

    # -- electrodes ------------------------------------------------------
    def add_electrode(
        self,
        name: str,
        position,
        color: tuple[float, float, float] | None = None,
        radius: float | None = None,
        visible: bool = True,
    ) -> vtk.vtkActor:
        """Add (or move) an electrode."""
        rgb = color or color_for_hemisphere("midline")
        if name in self.electrode_actors:
            self._move_electrode_actor(name, position)
            self.electrode_colors[name] = rgb
            return self.electrode_actors[name]

        actor = create_electrode_actor(
            position, radius=radius or self.electrode_radius, color=rgb
        )
        self.electrode_actors[name] = actor
        self.electrode_colors[name] = rgb
        self.renderer.AddActor(actor)
        actor.SetVisibility(bool(visible))

        label = create_label_actor(name, np.asarray(position, dtype=float) + np.array([0.0, 0.0, 8.0]))
        self.electrode_labels[name] = label
        self.renderer.AddActor(label)
        label.SetVisibility(bool(visible) and self.show_labels)
        return actor

    def _move_electrode_actor(self, name: str, position) -> None:
        actor = self.electrode_actors.get(name)
        if actor is None:
            return
        point = np.asarray(position, dtype=float)
        actor.SetPosition(*point)
        label = self.electrode_labels.get(name)
        if label is not None:
            label.SetPosition(*(point + np.array([0.0, 0.0, 8.0])))

    def update_electrode_position(self, name: str, position) -> None:
        """Move an existing electrode."""
        self._move_electrode_actor(name, position)

    def set_electrode_color(self, name: str, color) -> None:
        actor = self.electrode_actors.get(name)
        if actor is not None:
            actor.GetProperty().SetColor(*[float(c) for c in color])
        self.electrode_colors[name] = tuple(float(c) for c in color)

    def set_electrode_visible(self, name: str, visible: bool) -> None:
        actor = self.electrode_actors.get(name)
        if actor is not None:
            actor.SetVisibility(bool(visible))
        label = self.electrode_labels.get(name)
        if label is not None:
            label.SetVisibility(bool(visible) and self.show_labels)

    # -- selection --------------------------------------------------------
    def set_selected_electrode(self, name: str | None) -> None:
        """Highlight the selected electrode on the model.

        The electrode keeps its position and its size: it is only brightened
        and surrounded by a thin halo that hugs it.  Enlarging it would lift it
        visually off the scalp and would no longer show where the electrode
        really sits.  The previous selection is restored.
        """
        name = name or None
        if name == self._selected_electrode:
            return

        previous = self._selected_electrode
        self._selected_electrode = name

        if previous is not None:
            actor = self.electrode_actors.get(previous)
            if actor is not None:
                actor.SetScale(1.0)
                base = self.electrode_colors.get(previous, (0.8, 0.8, 0.8))
                prop = actor.GetProperty()
                prop.SetColor(*base)
                prop.SetAmbient(_ELECTRODE_AMBIENT)

        actor = self.electrode_actors.get(name) if name else None
        if actor is None:
            self._hide_halo()
            return

        base = self.electrode_colors.get(name, (0.8, 0.8, 0.8))
        prop = actor.GetProperty()
        prop.SetColor(*[min(1.0, 0.55 * c + 0.45) for c in base])
        prop.SetAmbient(0.55)
        self._show_halo(actor.GetPosition(), base)

    def _show_halo(self, position, color) -> None:
        """Show the glowing shell around the selected electrode.

        The shell is only slightly larger than the electrode itself, so that
        the electrode does not appear to be lifted off the scalp.
        """
        if self._halo_actor is None:
            source = vtk.vtkSphereSource()
            source.SetRadius(self.electrode_radius * 1.12)
            source.SetThetaResolution(24)
            source.SetPhiResolution(24)
            mapper = vtk.vtkPolyDataMapper()
            mapper.SetInputConnection(source.GetOutputPort())
            actor = vtk.vtkActor()
            actor.SetMapper(mapper)
            prop = actor.GetProperty()
            prop.SetOpacity(0.32)
            prop.SetSpecular(0.4)
            prop.SetSpecularPower(20)
            actor.SetPickable(False)
            self._halo_actor = actor
            self.renderer.AddActor(actor)
        self._halo_actor.SetPosition(*[float(v) for v in position])
        self._halo_actor.GetProperty().SetColor(*color)
        self._halo_actor.SetVisibility(True)

    def _hide_halo(self) -> None:
        if self._halo_actor is not None:
            self._halo_actor.SetVisibility(False)

    def set_labels_visible(self, visible: bool) -> None:
        self.show_labels = bool(visible)
        for name, label in self.electrode_labels.items():
            actor = self.electrode_actors.get(name)
            label.SetVisibility(bool(visible) and (actor.GetVisibility() if actor else False))

    def remove_electrode(self, name: str) -> None:
        actor = self.electrode_actors.pop(name, None)
        if actor is not None:
            self.renderer.RemoveActor(actor)
        label = self.electrode_labels.pop(name, None)
        if label is not None:
            self.renderer.RemoveActor(label)
        self.electrode_colors.pop(name, None)
        if self._selected_electrode == name:
            self._selected_electrode = None
            self._hide_halo()

    def clear_electrodes(self) -> None:
        for name in list(self.electrode_actors):
            self.remove_electrode(name)
        self._selected_electrode = None
        self._hide_halo()

    # -- landmarks -------------------------------------------------------
    def add_landmark(self, name: str, position, visible: bool = True) -> vtk.vtkActor:
        if name in self.landmark_actors:
            self.landmark_actors[name].SetPosition(*[float(v) for v in position])
            return self.landmark_actors[name]
        actor = create_landmark_actor(position)
        self.landmark_actors[name] = actor
        self.renderer.AddActor(actor)
        actor.SetVisibility(bool(visible))
        return actor

    def clear_landmarks(self) -> None:
        for actor in self.landmark_actors.values():
            self.renderer.RemoveActor(actor)
        self.landmark_actors.clear()

    # -- camera ----------------------------------------------------------
    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """Bounding box of the visible content (millimetres)."""
        if not self.structure_actors:
            return np.zeros(3), np.zeros(3)
        try:
            bounds = self.renderer.ComputeVisiblePropBounds()
        except AttributeError:  # pragma: no cover - depends on the VTK build
            bounds = self.renderer.ComputeVisibleBounds()
        if not bounds or len(bounds) != 6:
            return np.zeros(3), np.zeros(3)
        return np.asarray(bounds[::2], dtype=float), np.asarray(bounds[1::2], dtype=float)

    def reset_camera(self) -> None:
        camera = self.renderer.GetActiveCamera()
        camera.SetViewAngle(30.0)
        self.renderer.ResetCamera()
        self._base_view_angle = float(camera.GetViewAngle()) or 30.0

    def zoom_factor(self) -> float:
        """Current magnification relative to the reset view (1.0 = default)."""
        camera = self.renderer.GetActiveCamera()
        angle = float(camera.GetViewAngle())
        if angle <= 1e-6:
            return 1.0
        return float(self._base_view_angle) / angle

    def set_view(self, preset: str) -> None:
        """Set the camera to one of the anatomical views."""
        if preset not in VIEW_PRESETS:
            raise ValueError(f"unknown view: {preset}")
        lower, upper = self.bounds()
        center = 0.5 * (np.asarray(lower) + np.asarray(upper))
        diagonal = float(np.linalg.norm(np.asarray(upper) - np.asarray(lower))) or 300.0
        distance = diagonal * 1.6

        settings = VIEW_PRESETS[preset]
        direction = np.asarray(settings["position"], dtype=float)
        up = np.asarray(settings["up"], dtype=float)

        camera = self.renderer.GetActiveCamera()
        camera.SetFocalPoint(*center)
        camera.SetPosition(*(center + direction * distance))
        camera.SetViewUp(*up)
        # A preset always shows the model in the default magnification.
        camera.SetViewAngle(self._base_view_angle or 30.0)
        self.renderer.ResetCameraClippingRange()

    def zoom(self, factor: float) -> None:
        """Change the magnification (a factor above one moves closer)."""
        camera = self.renderer.GetActiveCamera()
        camera.Zoom(factor)
        self.renderer.ResetCameraClippingRange()

    # -- picking ---------------------------------------------------------
    def pick(self, x: int, y: int) -> tuple[str, str] | None:
        """Pick an object at the given pixel position.

        The coordinates refer to the offscreen render window and have their
        origin in the lower left corner, exactly like in VTK.

        Returns ``("electrode", name)``, ``("structure", key)`` or ``None``.
        """
        picker = vtk.vtkPropPicker()
        picker.Pick(x, y, 0, self.renderer)
        actor = picker.GetActor()
        if picker.GetViewProp() is self._section:
            return "section", ""
        if actor is None:
            return None
        for name, candidate in self.electrode_actors.items():
            if candidate is actor:
                return "electrode", name
        for key, candidate in self.structure_actors.items():
            if candidate is actor:
                return "structure", key
        return None

    def pick_anatomy(self, x, y, key=None):
        picker = vtk.vtkCellPicker()
        picker.SetTolerance(0.002)
        picker.PickClippingPlanesOff()
        picker.PickFromListOn()
        actor = self.structure_actors.get(key) if key else self._section
        if actor is None:
            return None
        picker.AddPickList(actor)
        if picker.Pick(x, y, 0, self.renderer):
            return np.asarray(picker.GetPickPosition(), dtype=float)
        return None

    def world_position(self, x: int, y: int, z: float = 0.0) -> np.ndarray:
        """Convert a pixel position into world coordinates."""
        renderer = self.renderer
        picker = vtk.vtkCellPicker()
        picker.SetTolerance(0.005)
        picker.Pick(x, y, z, renderer)
        return np.asarray(picker.GetPickPosition(), dtype=float)

    # -- camera manipulation ----------------------------------------------
    def rotate(self, delta_x: float, delta_y: float) -> None:
        """Rotate the camera around the model (degrees)."""
        camera = self.renderer.GetActiveCamera()
        camera.Azimuth(-float(delta_x) * 0.5)
        camera.Elevation(float(delta_y) * 0.5)
        camera.OrthogonalizeViewUp()
        self.renderer.ResetCameraClippingRange()

    def pan(self, delta_x: float, delta_y: float) -> None:
        """Move the camera parallel to the image plane."""
        camera = self.renderer.GetActiveCamera()
        focal = np.asarray(camera.GetFocalPoint(), dtype=float)
        position = np.asarray(camera.GetPosition(), dtype=float)
        view_up = np.asarray(camera.GetViewUp(), dtype=float)

        forward = focal - position
        distance = float(np.linalg.norm(forward))
        if distance < 1e-6:
            return
        forward = forward / distance

        right = np.cross(forward, view_up)
        if float(np.linalg.norm(right)) < 1e-6:
            return
        right = right / float(np.linalg.norm(right))
        up = np.cross(right, forward)

        shift = -(right * float(delta_x) + up * float(delta_y)) * distance * 0.002
        camera.SetFocalPoint(*(focal + shift))
        camera.SetPosition(*(position + shift))
        self.renderer.ResetCameraClippingRange()
