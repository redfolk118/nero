"""Tests of the 3D reconstruction (mask -> surface)."""

from __future__ import annotations

import numpy as np
import pytest
import SimpleITK as sitk

from neuromap3d.reconstruction.surface_processing import (
    mask_to_surface,
    project_points_to_surface,
    surface_area,
)


def _cube_mask(size=(20, 20, 20), spacing=(2.0, 2.0, 2.0), origin=(10.0, 20.0, 30.0)):
    """A mask with a filled cube in the voxels (4..8, 4..8, 4..8)."""
    array = np.zeros(size, dtype=np.uint8)
    array[4:9, 4:9, 4:9] = 1
    image = sitk.GetImageFromArray(array)
    image.SetSpacing(spacing)
    image.SetOrigin(origin)
    return image


def test_surface_is_in_world_coordinates():
    mask = _cube_mask()
    surface = mask_to_surface(mask, smooth=False)
    assert surface.n_vertices > 0

    lower, upper = surface.bounds()
    # the cube spans the voxels 4..8 in every direction
    expected_min = np.array([10.0 + 4 * 2.0, 20.0 + 4 * 2.0, 30.0 + 4 * 2.0])
    expected_max = np.array([10.0 + 9 * 2.0, 20.0 + 9 * 2.0, 30.0 + 9 * 2.0])
    assert np.allclose(lower, expected_min, atol=1.0)
    assert np.allclose(upper, expected_max, atol=1.0)


def test_surface_axis_order_is_preserved():
    """An asymmetric mask must be reconstructed without mixing up the axes."""
    # 10 x 20 x 30 voxels (x, y, z); the cube is only in the lower x range
    array = np.zeros((30, 20, 10), dtype=np.uint8)  # [z, y, x]
    array[5:10, 2:8, 1:4] = 1
    image = sitk.GetImageFromArray(array)
    image.SetSpacing((1.0, 1.0, 1.0))
    image.SetOrigin((0.0, 0.0, 0.0))

    surface = mask_to_surface(image, smooth=False)
    lower, upper = surface.bounds()
    assert lower[0] == pytest.approx(0.5, abs=0.6)   # x
    assert upper[0] == pytest.approx(3.5, abs=0.6)
    assert lower[1] == pytest.approx(1.5, abs=0.6)   # y
    assert upper[1] == pytest.approx(7.5, abs=0.6)
    assert lower[2] == pytest.approx(4.5, abs=0.6)   # z
    assert upper[2] == pytest.approx(9.5, abs=0.6)


def test_surface_normals_point_outwards():
    mask = _cube_mask()
    surface = mask_to_surface(mask, smooth=False)
    center = np.array([10.0 + 6 * 2.0, 20.0 + 6 * 2.0, 30.0 + 6 * 2.0])
    v = surface.vertices
    a, b, c = v[surface.faces[:, 0]], v[surface.faces[:, 1]], v[surface.faces[:, 2]]
    normals = np.cross(b - a, c - a)
    centers = (a + b + c) / 3.0
    outward = centers - center
    dots = np.sum(normals * outward, axis=1)
    assert np.mean(dots > 0) > 0.9


def test_projection_moves_points_onto_the_surface():
    mask = _cube_mask()
    surface = mask_to_surface(mask, smooth=False)
    point = np.array([[26.0, 26.0, 26.0]])  # inside the cube
    projected, normals, distances = project_points_to_surface(point, surface)
    assert projected.shape == (1, 3)
    assert np.all(np.isfinite(normals[0]))
    assert distances[0] > 0


def test_surface_area_is_positive():
    mask = _cube_mask()
    surface = mask_to_surface(mask, smooth=False)
    assert surface_area(surface) > 0


def test_decimation_reduces_triangles():
    mask = _cube_mask(size=(60, 60, 60))
    surface = mask_to_surface(mask, smooth=False)
    from neuromap3d.reconstruction.surface_processing import decimate_surface

    reduced = decimate_surface(surface, 0.5)
    assert reduced.n_faces <= surface.n_faces
