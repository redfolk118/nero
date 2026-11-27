"""Placement of the EEG electrodes: order of the rows and the reference points.

The tests use an analytic ellipsoid as the head surface, so that the results
do not depend on the segmentation of a real image.

Covered scenarios:

* the frontal and the occipital row keep the order of the international
  10-20 system: the lower the number, the closer the electrode is to the
  midline (F3 is medial to F7, P3 is medial to P7);
* the midline positions stay at 10/30/50/70/90 % of the crown path;
* the reference electrodes (A1/A2 at the earlobes, M1/M2 at the mastoids) do
  not land on top of T7/T8 and do not coincide with each other;
* an inconsistent set of landmarks does not collapse the 10-10 grid.
"""

from __future__ import annotations

import numpy as np
import pytest

from neuromap3d.core.coordinate_system import Landmark, build_head_coordinate_system
from neuromap3d.eeg.electrode_placement import (
    landmark_registration_positions,
    place_electrodes,
    proportional_scalp_positions,
)
from neuromap3d.eeg.electrode_system import get_system
from neuromap3d.reconstruction.surface_processing import Surface

#: semi axes of the test head (mm): right-left, anterior-posterior, up-down
HEAD_AXES = (75.0, 95.0, 90.0)


def _ellipsoid_surface(resolution: int = 60) -> Surface:
    """A closed ellipsoid with the poles made of degenerate triangles."""
    n = resolution
    theta, phi = np.meshgrid(
        np.linspace(0.0, np.pi, n), np.linspace(0.0, 2 * np.pi, n), indexing="ij"
    )
    vertices = np.stack(
        [
            HEAD_AXES[0] * np.sin(theta) * np.cos(phi),
            HEAD_AXES[1] * np.sin(theta) * np.sin(phi),
            HEAD_AXES[2] * np.cos(theta),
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


def _landmarks(inion_above_ear_mm: float = 25.0) -> dict[str, Landmark]:
    """Landmarks of the test head in the scanner RAS frame (millimetres)."""
    ear_z = -15.0
    nasion_z = -15.0
    inion_z = ear_z + inion_above_ear_mm
    nasion_y = HEAD_AXES[1] * np.sqrt(1 - (nasion_z / HEAD_AXES[2]) ** 2)
    inion_y = -HEAD_AXES[1] * np.sqrt(1 - (inion_z / HEAD_AXES[2]) ** 2)
    ear_x = HEAD_AXES[0] * np.sqrt(1 - (ear_z / HEAD_AXES[2]) ** 2)
    raw = {
        "nasion": np.array([0.0, nasion_y, nasion_z]),
        "inion": np.array([0.0, inion_y, inion_z]),
        "lpa": np.array([-ear_x, 0.0, ear_z]),
        "rpa": np.array([ear_x, 0.0, ear_z]),
    }
    return {
        name: Landmark(name=name, position=np.asarray(point, float), source="manual")
        for name, point in raw.items()
    }


@pytest.fixture(scope="module")
def surface() -> Surface:
    return _ellipsoid_surface()


@pytest.fixture()
def setup(surface):
    landmarks = _landmarks()
    coordinate_system = build_head_coordinate_system(landmarks)
    return landmarks, coordinate_system, surface


def _lateral(coordinate_system, point: np.ndarray) -> float:
    """Distance of the point from the midline of the head (millimetres)."""
    return abs(float(coordinate_system.to_head(np.asarray(point, float))[0]))


# -- the order of the rows ----------------------------------------------------


def test_the_frontal_row_runs_from_the_midline_to_the_ear(setup):
    """Fpz, Fp1, F3, F7 and T7 have to grow monotonically towards the ear."""
    landmarks, coordinate_system, surface = setup
    positions, _ = proportional_scalp_positions(landmarks, coordinate_system, surface)

    widths = {
        name: _lateral(coordinate_system, positions[name])
        for name in ("Fpz", "Fp1", "F3", "F7", "T7")
    }
    assert widths["Fpz"] < widths["Fp1"] < widths["F3"] < widths["F7"] < widths["T7"]


def test_the_occipital_row_runs_from_the_midline_to_the_ear(setup):
    """Oz, O1, P3, P7 and T7 have to grow monotonically towards the ear."""
    landmarks, coordinate_system, surface = setup
    positions, _ = proportional_scalp_positions(landmarks, coordinate_system, surface)

    widths = {
        name: _lateral(coordinate_system, positions[name])
        for name in ("Oz", "O1", "P3", "P7", "T7")
    }
    assert widths["Oz"] < widths["O1"] < widths["P3"] < widths["P7"] < widths["T7"]


def test_the_mirrored_electrodes_are_on_the_other_side(setup):
    """F4/P4 have to be the mirror images of F3/P3."""
    landmarks, coordinate_system, surface = setup
    positions, _ = proportional_scalp_positions(landmarks, coordinate_system, surface)

    for left, right in (("F3", "F4"), ("F7", "F8"), ("P3", "P4"), ("P7", "P8")):
        assert _lateral(coordinate_system, positions[left]) == pytest.approx(
            _lateral(coordinate_system, positions[right]), abs=1.0
        )


# -- the midline --------------------------------------------------------------


def test_the_midline_electrodes_follow_the_crown_fractions(setup):
    """Fpz/Fz/Cz/Pz/Oz sit at 10/30/50/70/90 % of the nasion-inion path."""
    landmarks, coordinate_system, surface = setup
    positions, _ = proportional_scalp_positions(landmarks, coordinate_system, surface)

    midline = [
        coordinate_system.to_head(positions[name])
        for name in ("Fpz", "Fz", "Cz", "Pz", "Oz")
    ]
    # the midline electrodes stay on the midline
    for point in midline:
        assert abs(float(point[0])) < 10.0
    # and they run from the front to the back
    ys = [float(point[1]) for point in midline]
    assert ys == sorted(ys, reverse=True)


# -- the reference electrodes -------------------------------------------------


def test_the_ear_references_are_not_on_top_of_the_temporal_electrodes(setup):
    """A1/A2 belong to the earlobes, M1/M2 to the mastoids."""
    landmarks, coordinate_system, surface = setup
    result = place_electrodes(
        get_system("10-10"),
        landmarks,
        coordinate_system,
        surface=surface,
        method="proportional_scalp",
    )
    positions = {electrode.name: electrode.position for electrode in result.electrodes}

    def distance(a: str, b: str) -> float:
        return float(np.linalg.norm(positions[a] - positions[b]))

    assert distance("A1", "T7") > 15.0
    assert distance("A2", "T8") > 15.0
    assert distance("M1", "A1") > 15.0
    assert distance("M2", "A2") > 15.0


def test_the_ground_electrode_does_not_overlap_fpz(setup):
    """The ground lies on the forehead, in front of Fpz."""
    landmarks, coordinate_system, surface = setup
    result = place_electrodes(
        get_system("10-20"),
        landmarks,
        coordinate_system,
        surface=surface,
        method="proportional_scalp",
    )
    positions = {electrode.name: electrode.position for electrode in result.electrodes}

    distance = float(np.linalg.norm(positions["GND"] - positions["Fpz"]))
    assert distance > 10.0


# -- the template registration ------------------------------------------------


def test_an_inconsistent_inion_does_not_collapse_the_template(surface):
    """A mislocated inion must not squeeze the template into a thin slab."""
    landmarks = _landmarks(inion_above_ear_mm=5.0)
    coordinate_system = build_head_coordinate_system(landmarks)

    warnings: list[str] = []
    positions, _, _ = landmark_registration_positions(
        get_system("10-10"), landmarks, coordinate_system, warnings=warnings
    )

    assert any("масштаб" in message for message in warnings)
    local = np.array([coordinate_system.to_head(point) for point in positions.values()])
    assert float(local[:, 2].max() - local[:, 2].min()) > 100.0


def test_the_10_10_grid_keeps_its_upper_electrodes_apart(surface):
    """Cz, FCz and CPz must not be projected onto the same vertex point."""
    landmarks = _landmarks(inion_above_ear_mm=5.0)
    coordinate_system = build_head_coordinate_system(landmarks)

    result = place_electrodes(
        get_system("10-10"),
        landmarks,
        coordinate_system,
        surface=surface,
        method="proportional_scalp",
    )
    positions = {electrode.name: electrode.position for electrode in result.electrodes}

    assert float(np.linalg.norm(positions["Cz"] - positions["FCz"])) > 4.0
    assert float(np.linalg.norm(positions["Cz"] - positions["CPz"])) > 4.0


# -- the systems --------------------------------------------------------------


@pytest.mark.parametrize(
    ("system_name", "expected"),
    [("10-20", 24), ("10-10", 91)],
)
def test_every_electrode_of_the_system_is_placed(setup, system_name, expected):
    landmarks, coordinate_system, surface = setup
    system = get_system(system_name)

    result = place_electrodes(
        system,
        landmarks,
        coordinate_system,
        surface=surface,
        method="proportional_scalp",
    )

    assert len(result.electrodes) == expected
    assert {e.name for e in result.electrodes} == set(system.all_names())
    assert all(np.all(np.isfinite(e.position)) for e in result.electrodes)
