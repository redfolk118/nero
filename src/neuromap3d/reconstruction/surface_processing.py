"""Three dimensional reconstruction: mask -> triangle surface.

The pipeline is:

1. validation of the binary mask,
2. extraction of the isosurface with VTK marching cubes,
3. cleaning of the mesh,
4. removal of the duplicate points,
5. removal of the degenerate triangles,
6. correction of the normals,
7. smoothing with a windowed sinc filter,
8. decimation,
9. validation of the resulting mesh.

The smoothing is performed in the physical space (millimetres), so that its
strength does not depend on the voxel size, and its effect on the anatomy is
measured: when the displacement of a vertex exceeds the allowed limit, the
filter is applied with fewer iterations or not at all.

Every structure gets its own mesh, so that a defect of one structure can
never affect another one.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import SimpleITK as sitk
import vtk
from vtk.util import numpy_support

__all__ = [
    "Surface",
    "MeshValidation",
    "mask_to_surface",
    "project_points_to_surface",
    "smooth_surface",
    "decimate_surface",
    "surface_area",
    "surface_bounds",
    "validate_surface",
    "signed_volume",
]

#: Maximum displacement of a vertex caused by the smoothing (millimetres).
MAX_SMOOTHING_DISPLACEMENT_MM = 2.0

#: Tolerance of the duplicate point removal (millimetres).
DUPLICATE_TOLERANCE_MM = 1e-6


@dataclass
class MeshValidation:
    """Result of the validation of a reconstructed mesh."""

    n_vertices: int = 0
    n_faces: int = 0
    #: Number of connected components of the mesh.
    n_components: int = 0
    #: Number of edges that belong to only one triangle (open surface).
    open_edges: int = 0
    #: Number of edges that belong to more than two triangles.
    non_manifold_edges: int = 0
    #: Number of triangles with a vanishing area.
    degenerate_faces: int = 0
    #: Number of points that could be removed as duplicates.
    duplicate_points: int = 0
    #: Number of vertices that lie inside the surface (self intersection).
    self_intersections: int = 0
    #: Signed volume of the surface (mm³); positive when the normals point out.
    signed_volume_mm3: float = 0.0
    #: Maximum displacement caused by the smoothing (millimetres).
    max_smoothing_displacement_mm: float = 0.0
    #: True when the surface is closed (no open edges).
    is_closed: bool = True
    #: ``"ok"``, ``"warning"`` or ``"error"``.
    status: str = "ok"
    issues: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.status == "ok"

    def to_dict(self) -> dict:
        return {
            "n_vertices": self.n_vertices,
            "n_faces": self.n_faces,
            "n_components": self.n_components,
            "open_edges": self.open_edges,
            "non_manifold_edges": self.non_manifold_edges,
            "degenerate_faces": self.degenerate_faces,
            "duplicate_points": self.duplicate_points,
            "self_intersections": self.self_intersections,
            "signed_volume_mm3": self.signed_volume_mm3,
            "max_smoothing_displacement_mm": self.max_smoothing_displacement_mm,
            "is_closed": bool(self.is_closed),
            "status": self.status,
            "issues": list(self.issues),
        }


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
        offsets = np.arange(0, 3 * len(self.faces) + 1, 3, dtype=np.int64)
        cells.SetData(
            numpy_support.numpy_to_vtkIdTypeArray(offsets, deep=True),
            numpy_support.numpy_to_vtkIdTypeArray(self.faces.ravel().astype(np.int64), deep=True),
        )
        poly = vtk.vtkPolyData()
        poly.SetPoints(points)
        poly.SetPolys(cells)
        return poly

    @classmethod
    def from_vtk(cls, poly: vtk.vtkPolyData, **kwargs) -> "Surface":
        """Build a surface from a ``vtkPolyData``.

        An empty poly data (for example the result of a marching cubes on an
        empty mask) yields an empty surface instead of an error.
        """
        points_data = poly.GetPoints()
        if points_data is None or points_data.GetData() is None:
            points = np.zeros((0, 3), dtype=float)
        else:
            points = numpy_support.vtk_to_numpy(points_data.GetData())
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


def signed_volume(surface: Surface) -> float:
    """Signed volume of a closed surface (mm³).

    The value is positive when the normals of the triangles point outwards.
    """
    if surface.n_faces == 0:
        return 0.0
    v = surface.vertices
    a = v[surface.faces[:, 0]]
    b = v[surface.faces[:, 1]]
    c = v[surface.faces[:, 2]]
    return float(np.sum(np.einsum("ij,ij->i", a, np.cross(b, c))) / 6.0)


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


# ---------------------------------------------------------------------------
# Cleaning
# ---------------------------------------------------------------------------
def _clean_polydata(poly: vtk.vtkPolyData, tolerance: float) -> vtk.vtkPolyData:
    """Merge the duplicate points and remove the degenerate cells."""
    clean = vtk.vtkCleanPolyData()
    clean.SetInputData(poly)
    clean.SetTolerance(tolerance)
    clean.PointMergingOn()
    clean.ConvertLinesToPointsOn()
    clean.ConvertPolysToLinesOn()
    clean.ConvertStripsToPolysOn()
    clean.Update()
    return clean.GetOutput()


def _remove_degenerate_faces(
    surface: Surface, min_area_mm2: float = 1e-8
) -> Surface:
    """Remove the triangles with a vanishing area."""
    if surface.n_faces == 0:
        return surface
    v = surface.vertices
    a = v[surface.faces[:, 0]]
    b = v[surface.faces[:, 1]]
    c = v[surface.faces[:, 2]]
    areas = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2.0
    keep = areas > min_area_mm2
    if keep.all():
        return surface
    out = surface.copy()
    out.faces = surface.faces[keep]
    return out


def _orient_normals(surface: Surface) -> Surface:
    """Make the normals consistent and pointing away from the interior.

    The orientation is decided by the sign of the enclosed volume, which is
    reliable for every closed surface - in contrast to an orientation that
    uses the centroid of the mask, which fails for ring shaped structures.
    """
    if surface.n_faces == 0:
        return surface

    volume = signed_volume(surface)
    if volume < 0.0:
        surface.faces = surface.faces[:, [0, 2, 1]].copy()

    polydata = surface.to_vtk()
    normals = vtk.vtkPolyDataNormals()
    normals.SetInputData(polydata)
    normals.SplittingOff()
    normals.ConsistencyOn()
    normals.AutoOrientNormalsOff()
    normals.ComputePointNormalsOn()
    normals.Update()
    return Surface.from_vtk(
        normals.GetOutput(),
        color=surface.color,
        opacity=surface.opacity,
        name=surface.name,
    )


def _smoothing_with_limit(
    surface: Surface,
    iterations: int,
    relaxation: float,
    max_displacement_mm: float,
) -> tuple[Surface, float]:
    """Smooth the surface and measure the displacement of the vertices.

    When the smoothing would move a vertex further than ``max_displacement_mm``
    the filter is applied with fewer iterations; if it still exceeds the
    limit, the surface is returned unchanged.
    """
    if iterations <= 0 or surface.n_faces == 0:
        return surface, 0.0

    original = surface.vertices.copy()
    attempt = int(iterations)
    while attempt >= 1:
        polydata = surface.to_vtk()
        smoother = vtk.vtkWindowedSincPolyDataFilter()
        smoother.SetInputData(polydata)
        smoother.SetNumberOfIterations(attempt)
        smoother.SetNonManifoldSmoothing(True)
        smoother.SetNormalizeCoordinates(True)
        smoother.SetFeatureAngle(80.0)
        smoother.SetPassBand(0.1)
        smoother.BoundarySmoothingOn()
        if hasattr(smoother, "SetRelaxationFactor"):
            smoother.SetRelaxationFactor(float(relaxation))
        smoother.Update()

        smoothed = Surface.from_vtk(
            smoother.GetOutput(),
            color=surface.color,
            opacity=surface.opacity,
            name=surface.name,
        )
        if smoothed.n_vertices != original.shape[0]:
            # The filter changed the topology: the result cannot be compared
            # point by point, so it is not used.
            return surface, 0.0

        displacement = np.linalg.norm(smoothed.vertices - original, axis=1)
        maximum = float(displacement.max()) if displacement.size else 0.0
        if maximum <= max_displacement_mm:
            return smoothed, maximum
        attempt //= 2
    return surface, 0.0


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
def validate_surface(
    surface: Surface,
    mask: sitk.Image | None = None,
    expected_components: int | None = None,
) -> MeshValidation:
    """Validate a reconstructed surface.

    The checks cover the defects that the specification forbids: open edges on
    a surface that has to be closed, degenerate triangles, stray islands,
    non-manifold edges, self intersections and inverted normals.
    """
    validation = MeshValidation(
        n_vertices=surface.n_vertices, n_faces=surface.n_faces
    )
    if surface.n_faces == 0:
        validation.status = "error"
        validation.issues.append("Поверхность пуста")
        return validation

    polydata = surface.to_vtk()

    # -- the connected components -----------------------------------------
    connectivity = vtk.vtkPolyDataConnectivityFilter()
    connectivity.SetInputData(polydata)
    connectivity.SetExtractionModeToAllRegions()
    connectivity.Update()
    validation.n_components = int(connectivity.GetNumberOfExtractedRegions())

    # -- the open and the non-manifold edges ------------------------------
    boundary = vtk.vtkFeatureEdges()
    boundary.SetInputData(polydata)
    boundary.BoundaryEdgesOn()
    boundary.NonManifoldEdgesOff()
    boundary.FeatureEdgesOff()
    boundary.ManifoldEdgesOff()
    boundary.Update()
    validation.open_edges = int(boundary.GetOutput().GetNumberOfCells())

    non_manifold = vtk.vtkFeatureEdges()
    non_manifold.SetInputData(polydata)
    non_manifold.BoundaryEdgesOff()
    non_manifold.NonManifoldEdgesOn()
    non_manifold.FeatureEdgesOff()
    non_manifold.ManifoldEdgesOff()
    non_manifold.Update()
    validation.non_manifold_edges = int(non_manifold.GetOutput().GetNumberOfCells())

    # -- the self intersections -------------------------------------------
    # The vertices of the surface lie exactly on it, so they cannot be
    # classified directly.  Every vertex is therefore moved a little towards
    # the interior: on a correct surface all of them end up inside, while a
    # self intersecting surface leaves some of them outside.
    normals = surface.vertex_normals()
    edge_lengths = np.linalg.norm(
        surface.vertices[surface.faces[:, 1]] - surface.vertices[surface.faces[:, 0]],
        axis=1,
    )
    mean_edge = float(edge_lengths.mean()) if edge_lengths.size else 1.0
    probe = surface.vertices - 0.25 * mean_edge * normals

    probe_points = vtk.vtkPoints()
    probe_points.SetData(numpy_support.numpy_to_vtk(probe, deep=True))
    probe_poly = vtk.vtkPolyData()
    probe_poly.SetPoints(probe_points)

    enclosed = vtk.vtkSelectEnclosedPoints()
    enclosed.SetSurfaceData(polydata)
    enclosed.SetInputData(probe_poly)
    enclosed.SetCheckSurface(False)
    enclosed.SetTolerance(1e-6)
    enclosed.Update()
    scalars = enclosed.GetOutput().GetPointData().GetScalars()
    if scalars is not None:
        inside = numpy_support.vtk_to_numpy(scalars).astype(bool)
        # A vertex whose inward probe is outside the surface belongs to a
        # self intersecting region.
        validation.self_intersections = int(np.count_nonzero(~inside))

    # -- the degenerate triangles ------------------------------------------
    v = surface.vertices
    a = v[surface.faces[:, 0]]
    b = v[surface.faces[:, 1]]
    c = v[surface.faces[:, 2]]
    areas = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2.0
    validation.degenerate_faces = int(np.count_nonzero(areas <= 1e-8))

    # -- the volume and the orientation ------------------------------------
    validation.signed_volume_mm3 = signed_volume(surface)
    validation.is_closed = validation.open_edges == 0

    # -- the stray islands --------------------------------------------------
    if expected_components is not None and validation.n_components > expected_components:
        validation.issues.append(
            f"Поверхность содержит {validation.n_components} компонент, "
            f"маска - {expected_components}: обнаружены посторонние островки"
        )

    if validation.open_edges:
        validation.issues.append(
            f"Поверхность не замкнута: {validation.open_edges} открытых рёбер"
        )
    if validation.non_manifold_edges:
        validation.issues.append(
            f"Некорректная топология: {validation.non_manifold_edges} "
            "рёбер принадлежит более чем двум треугольникам"
        )
    if validation.degenerate_faces:
        validation.issues.append(
            f"Вырожденных треугольников: {validation.degenerate_faces}"
        )
    if validation.self_intersections:
        validation.issues.append(
            f"Обнаружены самопересечения поверхности: {validation.self_intersections} вершин "
            "внутри поверхности"
        )
    if validation.signed_volume_mm3 < 0:
        validation.issues.append("Нормали поверхности направлены внутрь")

    critical = (
        validation.open_edges
        or validation.non_manifold_edges
        or validation.self_intersections
        or validation.signed_volume_mm3 < 0
    )
    if critical:
        validation.status = "error"
    elif validation.issues:
        validation.status = "warning"
    else:
        validation.status = "ok"
    return validation


# ---------------------------------------------------------------------------
# The main entry point
# ---------------------------------------------------------------------------
def mask_to_surface(
    mask: sitk.Image,
    smooth: bool = True,
    smoothing_iterations: int = 20,
    smoothing_relaxation: float = 0.1,
    decimate: float = 0.0,
    color: tuple[float, float, float] = (0.8, 0.8, 0.8),
    opacity: float = 1.0,
    name: str = "",
    *,
    validate: bool = True,
    max_smoothing_displacement_mm: float = MAX_SMOOTHING_DISPLACEMENT_MM,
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
    validate:
        Validate the resulting mesh and store the result in
        ``surface.metadata["validation"]``.
    """
    # -- 1. the validation of the binary mask ----------------------------
    array = sitk.GetArrayViewFromImage(mask)
    expected_components = 0
    if array.size == 0 or not np.any(array > 0):
        surface = Surface(
            vertices=np.zeros((0, 3)),
            faces=np.zeros((0, 3), dtype=np.int64),
            color=color,
            opacity=opacity,
            name=name,
        )
        surface.metadata["validation"] = MeshValidation(status="error").to_dict()
        surface.metadata["validation"]["issues"] = ["Маска пуста"]
        return surface

    from ..mri.morphology import label_components

    _labels, expected_components = label_components(mask)

    # -- 2. marching cubes ------------------------------------------------
    vtk_image = _sitk_to_vtk_image(mask)
    contour = vtk.vtkMarchingCubes()
    contour.SetInputData(vtk_image)
    contour.SetValue(0, 0.5)
    contour.ComputeNormalsOff()
    contour.ComputeScalarsOff()
    contour.Update()
    polydata = contour.GetOutput()

    # -- 3. the cleaning of the mesh -------------------------------------
    polydata = _clean_polydata(polydata, DUPLICATE_TOLERANCE_MM)

    triangles = vtk.vtkTriangleFilter()
    triangles.SetInputData(polydata)
    triangles.Update()
    polydata = triangles.GetOutput()

    surface = Surface.from_vtk(polydata, color=color, opacity=opacity, name=name)

    # The isosurface is extracted in the index space; the vertices are
    # transformed into the physical space, where every following step works
    # in millimetres.
    spacing = np.asarray(mask.GetSpacing(), dtype=float)
    direction = np.asarray(mask.GetDirection(), dtype=float).reshape(3, 3)
    origin = np.asarray(mask.GetOrigin(), dtype=float)
    if surface.n_vertices:
        indices = surface.vertices * spacing
        surface.vertices = (direction @ indices.T).T + origin

    # -- 4. the removal of the duplicate points and degenerate triangles --
    surface = _remove_degenerate_faces(surface)

    # -- 5. the correction of the normals ---------------------------------
    surface = _orient_normals(surface)

    # -- 6. the smoothing --------------------------------------------------
    displacement = 0.0
    if smooth:
        surface, displacement = _smoothing_with_limit(
            surface,
            int(smoothing_iterations),
            float(smoothing_relaxation),
            float(max_smoothing_displacement_mm),
        )
        surface = _orient_normals(surface)

    # -- 7. the decimation -------------------------------------------------
    if decimate and 0.0 < decimate < 1.0:
        polydata = surface.to_vtk()
        dec = vtk.vtkQuadricDecimation()
        dec.SetInputData(polydata)
        dec.SetTargetReduction(float(1.0 - decimate))
        dec.VolumePreservationOn()
        dec.Update()
        surface = Surface.from_vtk(
            dec.GetOutput(), color=color, opacity=opacity, name=name
        )
        surface = _remove_degenerate_faces(surface)
        surface = _orient_normals(surface)

    # -- 8. the validation of the mesh ------------------------------------
    if validate:
        result = validate_surface(
            surface, mask=mask, expected_components=expected_components
        )
        result.max_smoothing_displacement_mm = displacement
        surface.metadata["validation"] = result.to_dict()
        if result.status == "error":
            surface.metadata["issues"] = list(result.issues)

    return surface


def smooth_surface(surface: Surface, iterations: int = 20, relaxation: float = 0.1) -> Surface:
    """Smooth an existing surface."""
    smoothed, _displacement = _smoothing_with_limit(
        surface, int(iterations), float(relaxation), MAX_SMOOTHING_DISPLACEMENT_MM
    )
    return _orient_normals(smoothed)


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
    out = Surface.from_vtk(
        dec.GetOutput(), color=surface.color, opacity=surface.opacity, name=surface.name
    )
    return _orient_normals(out)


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
    centre = vertices.mean(axis=0)

    projected = np.zeros_like(pts)
    out_normals = np.zeros_like(pts)
    distances = np.zeros(len(pts))

    for index, point in enumerate(pts):
        candidates = adjacency.get(int(nearest[index]), [])
        best_distance = np.inf
        best_point = None
        best_normal = None
        spare_normal = None
        for face_index in candidates:
            a, b, c = vertices[surface.faces[face_index]]
            candidate, distance = _closest_point_on_triangle(point, a, b, c)
            face_normal = np.cross(b - a, c - a)
            norm = np.linalg.norm(face_normal)
            # Degenerate triangles (for example at the poles of a mesh) have no
            # usable normal; they must not overwrite a valid one.
            unit = face_normal / norm if norm > 1e-9 else None
            if distance < best_distance:
                best_distance = distance
                best_point = candidate
                if unit is not None:
                    best_normal = unit
            elif unit is not None and spare_normal is None:
                spare_normal = unit
        if best_point is None:
            best_point = vertices[nearest[index]]
            best_distance = float(np.linalg.norm(best_point - point))
        if best_normal is None:
            best_normal = spare_normal
        if best_normal is None:
            best_normal = normals[nearest[index]]
        if float(np.linalg.norm(best_normal)) < 1e-9:
            # Isolated vertex without a normal: use the direction away from the
            # centre of the surface, which points outwards for a closed mesh.
            fallback = best_point - centre
            length = float(np.linalg.norm(fallback))
            best_normal = fallback / length if length > 1e-9 else np.array([0.0, 0.0, 1.0])
        else:
            # The offset has to point away from the head, therefore the normal
            # is aligned with the (outward) vertex normal of the surface.
            if float(np.dot(best_normal, normals[nearest[index]])) < 0.0:
                best_normal = -best_normal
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
    if d3 >= 0 and d4 <= d2:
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
        w = (d5 - d6) / denominator if abs(denominator) > 1e-12 else 0.0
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
