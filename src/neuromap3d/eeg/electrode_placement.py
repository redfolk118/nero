"""Placement of the EEG electrodes on the individual head surface.

Two independent methods are implemented.

``landmark_registration`` (default)
    The reference template of the electrode system is registered onto the
    patient using the anatomical landmarks (nasion and the two preauricular
    points) with a rigid transform and an isotropic scale.  The transferred
    positions are then projected onto the patient's own scalp surface.

``proportional_scalp``
    The positions are computed directly on the patient's scalp following the
    proportional rules of the 10-20 system: the midline positions are placed
    at 10/30/50/70/90 % of the nasion-inion path over the crown, the lateral
    positions at 10 % steps of the head circumference along the anterior and
    posterior arcs that connect the midline with the preauricular points.

Comparing both methods is part of the quality control: the deviation
between them is reported to the user.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..core.coordinate_system import HeadCoordinateSystem, Landmark
from ..core.project import Electrode
from ..core.transformations import anisotropic_similarity_fit, rigid_fit
from ..reconstruction.surface_processing import Surface, project_points_to_surface
from .electrode_system import ElectrodeSystem, load_template

__all__ = [
    "PlacementResult",
    "place_electrodes",
    "landmark_registration_positions",
    "proportional_scalp_positions",
    "compare_methods",
    "estimate_head_circumference",
]


@dataclass
class PlacementResult:
    """Result of an electrode placement."""

    electrodes: list[Electrode] = field(default_factory=list)
    method: str = "landmark_registration"
    template_rms_mm: float = 0.0
    scale: float = 1.0
    warnings: list[str] = field(default_factory=list)
    notes: str = ""


def estimate_head_circumference(
    landmarks: dict[str, Landmark], coordinate_system: HeadCoordinateSystem
) -> float:
    """Estimate the head circumference (mm) from the anatomical landmarks."""
    origin = coordinate_system.origin
    nasion = np.asarray(landmarks["nasion"].position, dtype=float)
    inion = np.asarray(landmarks["inion"].position, dtype=float)
    lpa = np.asarray(landmarks["lpa"].position, dtype=float)
    rpa = np.asarray(landmarks["rpa"].position, dtype=float)

    r_anterior = float(np.linalg.norm(nasion - origin))
    r_posterior = float(np.linalg.norm(inion - origin))
    r_lateral = float(np.linalg.norm(rpa - lpa)) / 2.0
    radius = (r_anterior + r_posterior + r_lateral) / 3.0
    return float(2.0 * np.pi * radius)


# ---------------------------------------------------------------------------
# method 1: registration of the reference template
# ---------------------------------------------------------------------------
def landmark_registration_positions(
    system: ElectrodeSystem,
    landmarks: dict[str, Landmark],
    coordinate_system: HeadCoordinateSystem,
) -> tuple[dict[str, np.ndarray], float, float]:
    """Transfer the reference template onto the patient.

    The template is registered with the anatomical landmarks of the
    patient.  When the inion is available, a rotation with independent axis
    scales is fitted to the four landmarks (nasion, inion and the two
    preauricular points); this adapts the template to the height, width and
    length of the individual head.  Otherwise a similarity transform based
    on the nasion and the two preauricular points is used.

    Returns
    -------
    positions:
        Electrode positions in the scanner RAS frame (millimetres).
    rms:
        Residual of the landmark fit (millimetres).
    scale:
        The mean estimated scale factor.
    """
    template = load_template()

    names = ["nasion", "lpa", "rpa"]
    if "inion" in landmarks and "inion" in template.fiducials:
        names.append("inion")

    template_fiducials = np.array(
        [template.fiducials[name] for name in names], dtype=float
    )
    patient_fiducials = np.array(
        [coordinate_system.to_head(np.asarray(landmarks[name].position, dtype=float)) for name in names],
        dtype=float,
    )

    if len(names) == 4:
        matrix, rms, scales = anisotropic_similarity_fit(
            template_fiducials, patient_fiducials, anisotropic=False
        )
        scale = float(np.mean(scales))
    else:
        matrix, rms, scale = rigid_fit(
            template_fiducials, patient_fiducials, with_scale=True
        )

    template_positions = system.template_positions()
    names_out = list(template_positions)
    source = np.array([template_positions[name] for name in names_out], dtype=float)
    homogeneous = np.hstack([source, np.ones((len(names_out), 1))])
    local = (homogeneous @ matrix.T)[:, :3]
    world = coordinate_system.from_head(local)
    return {name: world[i] for i, name in enumerate(names_out)}, rms, scale


# ---------------------------------------------------------------------------
# method 2: proportional placement on the patient's scalp
# ---------------------------------------------------------------------------
def _surface_graph(surface: Surface, vertex_mask: np.ndarray | None = None):
    """Build a sparse graph of the surface with Euclidean edge weights.

    When ``vertex_mask`` is given, only the edges between the selected
    vertices are kept.  This is used to force the path over the crown of the
    head: without the restriction the shortest path between the nasion and
    the inion would run below the head through the chin and the neck.
    """
    from scipy.sparse import coo_matrix

    faces = surface.faces
    if faces.size == 0:
        raise ValueError("the surface has no triangles")
    edges = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    edges = np.vstack([edges, edges[:, ::-1]])
    edges = np.unique(edges, axis=0)
    if vertex_mask is not None:
        mask = np.asarray(vertex_mask, dtype=bool)
        edges = edges[mask[edges[:, 0]] & mask[edges[:, 1]]]
    v = surface.vertices
    lengths = np.linalg.norm(v[edges[:, 0]] - v[edges[:, 1]], axis=1)
    n = v.shape[0]
    rows = np.concatenate([edges[:, 0], edges[:, 1]])
    cols = np.concatenate([edges[:, 1], edges[:, 0]])
    data = np.concatenate([lengths, lengths])
    graph = coo_matrix((data, (rows, cols)), shape=(n, n)).tocsr()
    return graph


def _nearest_vertex(surface: Surface, point: np.ndarray) -> int:
    from scipy.spatial import cKDTree

    tree = cKDTree(surface.vertices)
    return int(tree.query(np.asarray(point, dtype=float))[1])


def _geodesic_distances(graph, source_index: int) -> np.ndarray:
    from scipy.sparse.csgraph import dijkstra

    return dijkstra(graph, directed=False, indices=source_index)


def proportional_scalp_positions(
    landmarks: dict[str, Landmark],
    coordinate_system: HeadCoordinateSystem,
    surface: Surface,
    circumference_mm: float | None = None,
) -> tuple[dict[str, np.ndarray], list[str]]:
    """Compute the 10-20 positions directly on the patient's scalp.

    The computation follows the proportional rules of the 10-20 system:

    * the midline positions are placed at 10/30/50/70/90 % of the path that
      connects the nasion and the inion over the crown,
    * the anterior arc (Fpz -> T7) is divided into five equal parts:
      Fp1 20 %, F7 40 %, F3 60 %, C3 80 %, T7 100 % (the preauricular point),
    * the posterior arc (Oz -> T7) is divided into four equal parts:
      O1 25 %, P7 50 %, P3 75 %, T7 100 %.

    The arcs are measured on the scalp surface with geodesic distances.  All
    fractions refer to the length of the respective arc, which makes the
    result independent of the voxelisation of the surface (a staircase
    surface inflates all distances by the same factor).

    Returns
    -------
    (positions, warnings)
        Positions are given in the scanner RAS frame (millimetres).
    """
    warnings: list[str] = []
    vertices = surface.vertices
    if vertices.shape[0] < 100:
        raise ValueError("the scalp surface is too coarse for a proportional placement")

    graph = _surface_graph(surface)
    head_local = coordinate_system.to_head(vertices)

    nasion_point = np.asarray(landmarks["nasion"].position, dtype=float)
    inion_point = np.asarray(landmarks["inion"].position, dtype=float)
    lpa_point = np.asarray(landmarks["lpa"].position, dtype=float)
    rpa_point = np.asarray(landmarks["rpa"].position, dtype=float)

    nasion_idx = _nearest_vertex(surface, nasion_point)
    inion_idx = _nearest_vertex(surface, inion_point)
    lpa_idx = _nearest_vertex(surface, lpa_point)
    rpa_idx = _nearest_vertex(surface, rpa_point)

    # The path over the crown is computed on a graph that excludes the
    # inferior part of the head, otherwise the shortest path between nasion
    # and inion would run below the head.
    nasion_local = coordinate_system.to_head(nasion_point)
    inion_local = coordinate_system.to_head(inion_point)
    floor = min(float(nasion_local[2]), float(inion_local[2])) - 5.0
    crown_mask = head_local[:, 2] >= floor
    crown_mask[nasion_idx] = True
    crown_mask[inion_idx] = True
    crown_graph = _surface_graph(surface, crown_mask)

    d_nasion = _geodesic_distances(crown_graph, nasion_idx)
    crown_length = float(d_nasion[inion_idx])
    if not np.isfinite(crown_length) or crown_length <= 0:
        raise ValueError("could not compute the geodesic path over the crown")
    warnings.append(
        f"Длина пути от назиона до иниона по поверхности: {crown_length:.1f} мм"
    )

    circumference = circumference_mm or estimate_head_circumference(
        landmarks, coordinate_system
    )
    warnings.append(
        f"Оценка длины окружности головы по ориентирам: {circumference:.1f} мм"
    )

    # -- midline ---------------------------------------------------------
    half_width = float(
        np.linalg.norm(
            np.asarray(landmarks["rpa"].position, dtype=float)
            - np.asarray(landmarks["lpa"].position, dtype=float)
        )
    ) / 2.0
    medial = np.abs(head_local[:, 0]) < 0.30 * max(half_width, 1.0)
    superior = head_local[:, 2] > floor
    midline_candidates = medial & superior
    if not midline_candidates.any():
        midline_candidates = medial
    if not midline_candidates.any():
        midline_candidates = np.ones(vertices.shape[0], dtype=bool)
        warnings.append(
            "Медиальная линия не выделяется на поверхности - midline позиции определены приблизительно"
        )

    positions: dict[str, np.ndarray] = {}
    midline_spec = [("Fpz", 0.10), ("Fz", 0.30), ("Cz", 0.50), ("Pz", 0.70), ("Oz", 0.90)]
    for name, fraction in midline_spec:
        target = fraction * crown_length
        indices = np.where(midline_candidates)[0]
        if indices.size == 0:
            continue
        # The candidate with the smallest deviation from the target arc
        # length wins; the lateral offset breaks the remaining ties.
        deviation = np.abs(d_nasion[indices] - target)
        lateral = np.abs(head_local[indices, 0])
        score = deviation + 0.35 * lateral
        best = indices[int(np.argmin(score))]
        positions[name] = vertices[best]

    # -- anterior and posterior arcs --------------------------------------
    def _arc(source_idx: int, target_idx: int, spec: list[tuple[str, float]]) -> None:
        """Place the electrodes of one arc by their fraction of its length."""
        d_source = _geodesic_distances(graph, source_idx)
        d_target = _geodesic_distances(graph, target_idx)
        length = float(d_source[target_idx])
        if not np.isfinite(length) or length <= 0:
            return
        for name, fraction in spec:
            want_source = fraction * length
            want_target = (1.0 - fraction) * length
            score = np.abs(d_source - want_source) + np.abs(d_target - want_target)
            score[~np.isfinite(score)] = np.inf
            best = int(np.argmin(score))
            if np.isfinite(score[best]):
                positions[name] = vertices[best]

    fpz_idx = _nearest_vertex(surface, positions.get("Fpz", vertices[nasion_idx]))
    oz_idx = _nearest_vertex(surface, positions.get("Oz", vertices[inion_idx]))

    _arc(
        fpz_idx,
        lpa_idx,
        [("Fp1", 0.20), ("F7", 0.40), ("F3", 0.60), ("C3", 0.80)],
    )
    _arc(
        oz_idx,
        lpa_idx,
        [("O1", 0.25), ("P7", 0.50), ("P3", 0.75)],
    )
    # Mirror the left side onto the right one.
    for left, right in (
        ("Fp1", "Fp2"), ("F7", "F8"), ("F3", "F4"), ("C3", "C4"),
        ("O1", "O2"), ("P7", "P8"), ("P3", "P4"),
    ):
        if left in positions and right not in positions:
            positions[right] = _mirror_x(positions[left], coordinate_system)

    # -- preauricular positions ------------------------------------------
    positions["T7"] = vertices[lpa_idx]
    positions["T8"] = vertices[rpa_idx]

    # Reference electrodes at the earlobes and the mastoids, derived from the
    # preauricular points.
    for name, base, direction in (
        ("A1", lpa_point, -0.35),
        ("A2", rpa_point, -0.35),
        ("M1", lpa_point, -0.65),
        ("M2", rpa_point, -0.65),
    ):
        offset = coordinate_system.from_head(
            coordinate_system.to_head(base) + np.array([0.0, -0.05, direction])
        )
        positions[name] = offset

    return positions, warnings


def _mirror_x(point: np.ndarray, coordinate_system: HeadCoordinateSystem) -> np.ndarray:
    """Mirror a point through the sagittal plane of the head frame."""
    local = coordinate_system.to_head(np.asarray(point, dtype=float))
    local = local.copy()
    local[0] = -local[0]
    return coordinate_system.from_head(local)


# ---------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------
def place_electrodes(
    system: ElectrodeSystem,
    landmarks: dict[str, Landmark],
    coordinate_system: HeadCoordinateSystem,
    surface: Surface | None = None,
    method: str = "proportional_scalp",
    surface_offset_mm: float = 1.5,
    project: bool = True,
) -> PlacementResult:
    """Place the electrodes of ``system`` on the head of the patient.

    Parameters
    ----------
    system:
        The electrode system to place.
    landmarks:
        Patient specific anatomical landmarks.
    coordinate_system:
        The patient head frame.
    surface:
        The scalp surface (required for the proportional method and for the
        projection onto the surface).
    method:
        ``proportional_scalp`` (default) computes the positions directly on
        the patient's scalp following the proportional rules of the system;
        ``template_registration`` transfers the reference template onto the
        patient using the anatomical landmarks.
    surface_offset_mm:
        Distance of the electrode above the scalp surface.
    project:
        Project the positions onto the surface (recommended).
    """
    warnings: list[str] = []
    rms = 0.0
    scale = 1.0

    if method == "proportional_scalp":
        if surface is None:
            raise ValueError("the proportional method requires the scalp surface")
        positions, proportional_warnings = proportional_scalp_positions(
            landmarks, coordinate_system, surface
        )
        warnings.extend(proportional_warnings)
        # The proportional method only covers the 10-20 positions; the
        # remaining positions of the 10-10 system are taken from the template.
        template_positions, rms, scale = landmark_registration_positions(
            system, landmarks, coordinate_system
        )
        for name, point in template_positions.items():
            positions.setdefault(name, point)
    elif method == "template_registration":
        positions, rms, scale = landmark_registration_positions(
            system, landmarks, coordinate_system
        )
        if rms > 15.0:
            warnings.append(
                f"Ошибка сопоставления ориентиров довольно велика ({rms:.1f} мм) - "
                "проверьте положение назиона и предушных точек"
            )
    else:
        raise ValueError(f"unknown placement method: {method}")

    names = [n for n in system.all_names() if n in positions]
    raw = np.array([positions[n] for n in names], dtype=float)

    normals = np.zeros_like(raw)
    distances = np.zeros(len(names))
    if project and surface is not None and surface.n_vertices:
        projected, normals, distances = project_points_to_surface(
            raw, surface, offset_mm=surface_offset_mm
        )
    else:
        projected = raw
        warnings.append(
            "Положение электродов не проецировалось на поверхность - координаты являются расчётными"
        )

    electrodes: list[Electrode] = []
    for index, name in enumerate(names):
        electrode = Electrode(
            name=name,
            position=projected[index],
            hemisphere=system.hemisphere_of(name),
            kind=system.kind_of(name),
            system=system.name,
            source="projected" if (project and surface is not None) else "computed",
            normal=normals[index] if np.any(normals[index]) else None,
            distance_to_surface=float(distances[index]) if distances.size else None,
        )
        electrodes.append(electrode)

    return PlacementResult(
        electrodes=electrodes,
        method=method,
        template_rms_mm=float(rms),
        scale=float(scale),
        warnings=warnings,
        notes=(
            "Положение электродов рассчитано по пропорциональным правилам системы "
            "10-20 и спроецировано на поверхность головы пациента."
        ),
    )


def compare_methods(
    landmarks: dict[str, Landmark],
    coordinate_system: HeadCoordinateSystem,
    surface: Surface,
    names: list[str],
) -> dict[str, float]:
    """Compare the registration and the proportional method.

    Returns a mapping ``electrode name -> deviation in mm``.
    """
    registered, _, _ = landmark_registration_positions(
        _system_for_names(names), landmarks, coordinate_system
    )
    proportional, _ = proportional_scalp_positions(
        landmarks, coordinate_system, surface
    )
    deviations: dict[str, float] = {}
    for name in names:
        if name in registered and name in proportional:
            deviations[name] = float(
                np.linalg.norm(np.asarray(registered[name]) - np.asarray(proportional[name]))
            )
    return deviations


def _system_for_names(names: list[str]):
    """Return a system object that exposes the given electrode names."""
    from .system_1020 import System1020

    system = System1020()
    extra = tuple(n for n in names if n not in system.measurement)
    if extra:
        system.measurement = system.measurement + extra
    return system
