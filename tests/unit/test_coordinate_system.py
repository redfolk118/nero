"""Tests of the coordinate system and the landmarks."""

from __future__ import annotations

import numpy as np
import pytest

from neuromap3d.core.coordinate_system import (
    HeadCoordinateSystem,
    Landmark,
    build_head_coordinate_system,
)


def _landmarks(positions: dict[str, np.ndarray]) -> dict[str, Landmark]:
    return {name: Landmark(name=name, position=value, source="manual") for name, value in positions.items()}


def test_head_frame_axes_are_orthonormal(phantom_landmark_positions):
    system = build_head_coordinate_system(_landmarks(phantom_landmark_positions))
    axes = system.axes
    assert np.allclose(axes @ axes.T, np.eye(3), atol=1e-9)
    assert np.allclose(np.linalg.det(axes), 1.0)


def test_head_frame_orientation(phantom_landmark_positions):
    system = build_head_coordinate_system(_landmarks(phantom_landmark_positions))
    # +x points to the patient's right
    assert system.x_axis[0] > 0.99
    # +y points anteriorly (towards the nasion)
    assert system.y_axis[1] > 0.9
    # +z points upwards
    assert system.z_axis[2] > 0.9


def test_head_frame_origin_is_interauricular(phantom_landmark_positions):
    system = build_head_coordinate_system(_landmarks(phantom_landmark_positions))
    expected = 0.5 * (phantom_landmark_positions["lpa"] + phantom_landmark_positions["rpa"])
    assert np.allclose(system.origin, expected)


def test_missing_landmark_raises():
    with pytest.raises(ValueError):
        build_head_coordinate_system({})


def test_sagittal_points_share_the_midline(phantom_landmark_positions):
    system = build_head_coordinate_system(_landmarks(phantom_landmark_positions))
    local = system.to_head(
        np.array([phantom_landmark_positions["nasion"], phantom_landmark_positions["inion"]])
    )
    assert abs(local[0, 0]) < 1e-6
    assert abs(local[1, 0]) < 1e-6
    assert local[0, 1] > 0 > local[1, 1]


def test_serialisation_roundtrip(phantom_landmark_positions):
    system = build_head_coordinate_system(_landmarks(phantom_landmark_positions))
    restored = HeadCoordinateSystem.from_dict(system.to_dict())
    assert np.allclose(restored.origin, system.origin)
    assert np.allclose(restored.axes, system.axes)
    assert set(restored.landmarks) == set(system.landmarks)
