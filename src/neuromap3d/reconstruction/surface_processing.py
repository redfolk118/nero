"""Three dimensional reconstruction: mask -> triangle surface.

The implementation uses VTK for the surface extraction (marching cubes),
the smoothing (windowed sinc filter) and the decimation (quadric
decimation), and performs all coordinate conversions in millimetres in the
internal RAS convention.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import SimpleITK as sitk
import vtk
from vtk.util import numpy_support

__all__ = [
    "Surface",
    "mask_to_surface",
    "project_points_to_surface",
    "smooth_surface",
    "decimate_surface",
    "surface_area",
    "surface_bounds",
]


@dataclass
class Surface:
    """A triangular surface in RAS coordinates (millimetres)."""

    vertices: np.ndarray
    faces: np.ndarray
    color: tuple[float, float, float] = (0.8, 0.8, 0.8)
    opacity: float = 1.0
    name: str = ""
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.vertices = np.asarray(self.vertices, dtype=float).reshape(-1, 3)
        self.faces = np.asarray(self.faces, dtype=np.int64).reshape(-1, 3)

    # -- properties ------------------------------------------------------
    @property
    def n_vertices(self) -> int:
        return int(self.vertices.shape[0])

    @property
    def n_faces(self) -> int:
        return int(self.faces.shape[0])

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        if self.n_vertices == 0:
            zero = np.zeros(3)
            return zero, zero
        return self.vertices.min(axis=0), self.vertices.max(axis=0)

    def area(self) -> float:
        return surface_area(self)

    def vertex_normals(self) -> np.ndarray:
        """Area weighted vertex normals (outward)."""
        if self.n_faces == 0:
            return np.zeros_like(self.vertices)
        v = self.vertices
        a, b, c = v[self.faces[:, 0]], v[self.faces[:, 1]], v[self.faces[:, 2]]
        face_normals = np.cross(b - a, c - a)
        normals = np.zeros_like(v)
        for column in range(3):
            np.add.at(
                normals,
                self.faces[:, column],
                face_normals,
            )
        lengths = np.linalg.norm(normals, axis=1)
        lengths[lengths < 1e-9] = 1.0
        return normals / lengths[:, None]

    def copy(self) -> "Surface":
        return Surface(
            vertices=self.vertices.copy(),
            faces=self.faces.copy(),
            color=self.color,
            opacity=self.opacity,
            name=self.name,
            metadata=dict(self.metadata),
        )

    def transformed(self, matrix: np.ndarray) -> "Surface":
        """Return a copy transformed by a 4x4 affine matrix."""
        pts = np.hstack([self.vertices, np.ones((self.n_vertices, 1))])
        new_vertices = (pts @ np.asarray(matrix, dtype=float).T)[:, :3]
        out = self.copy()
        out.vertices = new_vertices
        return out

    # -- VTK interop -----------------------------------------------------
    def to_vtk(self) -> vtk.vtkPolyData:
        """Convert to a ``vtkPolyData``."""
        points = vtk.vtkPoints()
        points.SetData(numpy_support.numpy_to_vtk(self.vertices, deep=True))
        cells = vtk.vtkCellArray()
        for face in self.faces:
            cells.InsertNextCell(3, [int(i) for i in face])
        poly = vtk.vtkPolyData()
        poly.SetPoints(points)
        poly.SetPolys(cells)

        normals = vtk.vtkPolyDataNormals()
        normals.SetInputData(poly)
        normals.SplittingOff()
        normals.ConsistencyOn()
        normals.AutoOrientNormalsOn()
        normals.Update()
        poly = normals.GetOutput()

        return poly

    @classmethod
    def from_vtk(cls, poly: vtk.vtkPolyData, **kwargs) -> "Surface":
        """Build a surface from a ``vtkPolyData``."""
        points = numpy_support.vtk_to_numpy(poly.GetPoints().GetData())
        faces = []
        cells = poly.GetPolys()
        ids = vtk.vtkIdList()
        for index in range(cells.GetNumberOfCells()):
            cells.GetCellAtId(index, ids)
            if ids.GetNumberOfIds() == 3:
                faces.append([ids.GetId(0), ids.GetId(1), ids.GetId(2)])
        faces_array = np.asarray(faces, dtype=np.int64) if faces else np.zeros((0, 3), dtype=np.int64)
        return cls(vertices=points, faces=faces_array, **kwargs)


def surface_area(surface: Surface) -> float:
    """Total area of the surface in mm²."""
    if surface.n_faces == 0:
        return 0.0
    v = surface.vertices
    a = v[surface.faces[:, 0]]
    b = v[surface.faces[:, 1]]
    c = v[surface.faces[:, 2]]
    return float(np.linalg.norm(np.cross(b - a, c - a), axis=1).sum() / 2.0)


def surface_bounds(surface: Surface) -> tuple[np.ndarray, np.ndarray]:
    return surface.bounds()


def _sitk_to_vtk_image(mask: sitk.Image) -> vtk.vtkImageData:
    """Convert a SimpleITK mask into a ``vtkImageData`` (index space).

    SimpleITK arrays are indexed ``[z, y, x]`` and are stored in C order, so
    ``x`` already varies fastest in memory - which is exactly the layout
    expected by VTK (``vtkImageData`` is indexed ``[x, y, z]``).  The data is
    therefore copied without any transposition.
    """
    array = sitk.GetArrayFromImage(mask).astype(np.uint8)
    z, y, x = array.shape

    image = vtk.vtkImageData()
    image.SetDimensions(x, y, z)
    image.AllocateScalars(vtk.VTK_UNSIGNED_CHAR, 1)
    scalars = image.GetPointData().GetScalars()
    numpy_support.vtk_to_numpy(scalars)[:] = array.ravel()
    return image


def _orient_outward(surface: Surface, mask: sitk.Image) -> Surface:
    """Make sure the face normals point away from the mask interior."""
    if surface.n_faces == 0:
        return surface
    array = sitk.GetArrayFromImage(mask).astype(bool)
    if not array.any():
        return surface
    indices = np.argwhere(array)
    centroid_idx = indices.mean(axis=0)  # (z, y, x)
    spacing = np.asarray(mask.GetSpacing(), dtype=float)
    direction = np.asarray(mask.GetDirection(), dtype=float).reshape(3, 3)
    centroid_ijk = np.array([centroid_idx[2], centroid_idx[1], centroid_idx[0]]) * spacing
    centroid = np.asarray(mask.GetOrigin(), dtype=float) + direction @ centroid_ijk

    v = surface.vertices
    a, b, c = v[surface.faces[:, 0]], v[surface.faces[:, 1]], v[surface.faces[:, 2]]
    normals = np.cross(b - a, c - a)
    lengths = np.linalg.norm(normals, axis=1)
    valid = lengths > 1e-9
    if not valid.any():
        return surface
    normals[valid] /= lengths[valid, None]
    centers = (a + b + c) / 3.0
    outward = centers - centroid
    mean_dot = float(np.mean(np.sum(normals * outward, axis=1)[valid]))
    if mean_dot < 0:
        flipped = surface.faces[:, [0, 2, 1]].copy()
        surface.faces = flipped
    return surface


def mask_to_surface(
    mask: sitk.Image,
    smooth: bool = True,
    smoothing_iterations: int = 20,
    smoothing_relaxation: float = 0.1,
    decimate: float = 0.0,
    color: tuple[float, float, float] = (0.8, 0.8, 0.8),
    opacity: float = 1.0,
    name: str = "",
) -> Surface:
    """Extract an isosurface from a binary mask.

    Parameters
    ----------
    mask:
        Binary SimpleITK image.
    smooth:
        Apply a windowed sinc smoothing filter.
    smoothing_iterations, smoothing_relaxation:
        Parameters of the smoothing filter.
    decimate:
        Target fraction of the original number of triangles to keep
        (0 disables the decimation).
    """
    vtk_image = _sitk_to_vtk_image(mask)

    contour = vtk.vtkMarchingCubes()
    contour.SetInputData(vtk_image)
    contour.SetValue(0, 0.5)
    contour.ComputeNormalsOn()
    contour.ComputeScalarsOff()
    contour.Update()
    polydata = contour.GetOutput()

    if smooth:
        smoother = vtk.vtkWindowedSincPolyDataFilter()
        smoother.SetInputData(polydata)
        smoother.SetNumberOfIterations(int(smoothing_iterations))
        smoother.SetNonManifoldSmoothing(True)
        smoother.SetNormalizeCoordinates(True)
        smoother.SetFeatureAngle(80.0)
        smoother.SetPassBand(0.1)
        smoother.BoundarySmoothingOn()
        if hasattr(smoother, "SetRelaxationFactor"):
            smoother.SetRelaxationFactor(float(smoothing_relaxation))
        smoother.Update()
        polydata = smoother.GetOutput()

    triangles = vtk.vtkTriangleFilter()
    triangles.SetInputData(polydata)
    triangles.Update()
    polydata = triangles.GetOutput()

    if decimate and 0.0 < decimate < 1.0:
        dec = vtk.vtkQuadricDecimation()
        dec.SetInputData(polydata)
        dec.SetTargetReduction(float(1.0 - decimate))
        dec.VolumePreservationOn()
        dec.Update()
        polydata = dec.GetOutput()

    surface = Surface.from_vtk(polydata, color=color, opacity=opacity, name=name)

    # Convert the index space of the image into the RAS world space:
    # world = origin + direction * (spacing * index)
    spacing = np.asarray(mask.GetSpacing(), dtype=float)
    direction = np.asarray(mask.GetDirection(), dtype=float).reshape(3, 3)
    origin = np.asarray(mask.GetOrigin(), dtype=float)
    if surface.n_vertices:
        indices = surface.vertices * spacing
        surface.vertices = (direction @ indices.T).T + origin

    surface = _orient_outward(surface, mask)
    return surface


def smooth_surface(surface: Surface, iterations: int = 20, relaxation: float = 0.1) -> Surface:
    """Smooth an existing surface."""
    polydata = surface.to_vtk()
    smoother = vtk.vtkWindowedSincPolyDataFilter()
    smoother.SetInputData(polydata)
    smoother.SetNumberOfIterations(int(iterations))
    smoother.SetNonManifoldSmoothing(True)
    smoother.SetNormalizeCoordinates(True)
    smoother.SetFeatureAngle(80.0)
    smoother.SetPassBand(0.1)
    smoother.BoundarySmoothingOn()
    if hasattr(smoother, "SetRelaxationFactor"):
        smoother.SetRelaxationFactor(float(relaxation))
    smoother.Update()
    return Surface.from_vtk(
        smoother.GetOutput(), color=surface.color, opacity=surface.opacity, name=surface.name
    )


def decimate_surface(surface: Surface, target: float = 0.5) -> Surface:
    """Reduce the number of triangles of a surface."""
    if not 0.0 < target < 1.0:
        return surface.copy()
    polydata = surface.to_vtk()
    dec = vtk.vtkQuadricDecimation()
    dec.SetInputData(polydata)
    dec.SetTargetReduction(float(1.0 - target))
    dec.VolumePreservationOn()
    dec.Update()
    return Surface.from_vtk(
        dec.GetOutput(), color=surface.color, opacity=surface.opacity, name=surface.name
    )


def project_points_to_surface(
    points: np.ndarray,
    surface: Surface,
    offset_mm: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project points onto a surface.

    The closest point is searched on the triangles that are adjacent to the
    nearest vertex of the surface, which gives the exact geometric
    projection (not just the nearest vertex).

    Returns
    -------
    projected:
        The closest points on the surface (millimetres).
    normals:
        The surface normals at the projected points.
    distances:
        The distance between the input points and the surface (mm).
    """
    from scipy.spatial import cKDTree

    pts = np.asarray(points, dtype=float).reshape(-1, 3)
    if surface.n_vertices == 0:
        return pts.copy(), np.zeros_like(pts), np.zeros(len(pts))

    tree = cKDTree(surface.vertices)
    _, nearest = tree.query(pts)
    nearest = np.atleast_1d(nearest)

    adjacency: dict[int, list[int]] = {}
    for index, face in enumerate(surface.faces):
        for vertex in face:
            adjacency.setdefault(int(vertex), []).append(index)

    vertices = surface.vertices
    normals = surface.vertex_normals()

    projected = np.zeros_like(pts)
    out_normals = np.zeros_like(pts)
    distances = np.zeros(len(pts))

    for index, point in enumerate(pts):
        candidates = adjacency.get(int(nearest[index]), [])
        best_distance = np.inf
        best_point = None
        best_normal = None
        for face_index in candidates:
            a, b, c = vertices[surface.faces[face_index]]
            candidate, distance = _closest_point_on_triangle(point, a, b, c)
            if distance < best_distance:
                best_distance = distance
                best_point = candidate
                face_normal = np.cross(b - a, c - a)
                norm = np.linalg.norm(face_normal)
                if norm > 1e-9:
                    best_normal = face_normal / norm
        if best_point is None:
            best_point = vertices[nearest[index]]
            best_distance = float(np.linalg.norm(best_point - point))
            best_normal = normals[nearest[index]]
        out_normals[index] = best_normal
        distances[index] = best_distance
        projected[index] = best_point + offset_mm * best_normal

    return projected, out_normals, distances


def _closest_point_on_triangle(point, a, b, c):
    """Closest point of a triangle to ``point`` (Ericson, Real-Time Collision Detection)."""
    ab = b - a
    ac = c - a
    ap = point - a
    d1 = float(np.dot(ab, ap))
    d2 = float(np.dot(ac, ap))
    if d1 <= 0 and d2 <= 0:
        return a, float(np.linalg.norm(point - a))

    bp = point - b
    d3 = float(np.dot(ab, bp))
    d4 = float(np.dot(ac, bp))
    if d3 >= 0 and d4 <= d3:
        return b, float(np.linalg.norm(point - b))

    vc = d1 * d4 - d3 * d2
    if vc <= 0 and d1 >= 0 and d3 <= 0:
        denominator = d1 - d3
        v = d1 / denominator if abs(denominator) > 1e-12 else 0.0
        candidate = a + v * ab
        return candidate, float(np.linalg.norm(point - candidate))

    cp = point - c
    d5 = float(np.dot(ab, cp))
    d6 = float(np.dot(ac, cp))
    if d6 >= 0 and d5 <= d6:
        return c, float(np.linalg.norm(point - c))

    vb = d5 * d2 - d1 * d6
    if vb <= 0 and d2 >= 0 and d6 <= 0:
        denominator = d2 - d6
        w = d2 / denominator if abs(denominator) > 1e-12 else 0.0
        candidate = a + w * ac
        return candidate, float(np.linalg.norm(point - candidate))

    va = d3 * d6 - d5 * d4
    if va <= 0 and (d4 - d3) >= 0 and (d5 - d6) >= 0:
        denominator = (d4 - d3) + (d5 - d6)
        w = (d4 - d3) / denominator if abs(denominator) > 1e-12 else 0.0
        candidate = b + w * (c - b)
        return candidate, float(np.linalg.norm(point - candidate))

    denominator = va + vb + vc
    if abs(denominator) < 1e-12:
        candidate = a
        return candidate, float(np.linalg.norm(point - candidate))
    v = vb / denominator
    w = vc / denominator
    candidate = a + ab * v + ac * w
    return candidate, float(np.linalg.norm(point - candidate))
