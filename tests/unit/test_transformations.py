"""Tests of the geometric transformations."""

from __future__ import annotations

import numpy as np
import pytest

from neuromap3d.core.transformations import (
    Frame,
    apply_affine,
    invert_affine,
    lps_to_ras,
    rigid_fit,
    unit,
)


def test_unit_normalises_vector():
    assert np.allclose(unit([3.0, 4.0, 0.0]), [0.6, 0.8, 0.0])


def test_unit_rejects_zero_vector():
    with pytest.raises(ValueError):
        unit([0.0, 0.0, 0.0])


def test_lps_to_ras_is_an_involution():
    matrix = np.eye(4)
    matrix[:3, :3] = np.diag([2.0, 3.0, 4.0])
    matrix[:3, 3] = [10.0, 20.0, 30.0]
    converted = lps_to_ras(matrix)
    assert np.allclose(lps_to_ras(converted), matrix)
    assert np.allclose(converted[:3, 3], [-10.0, -20.0, 30.0])


def test_apply_affine_translates():
    matrix = np.eye(4)
    matrix[:3, 3] = [1.0, 2.0, 3.0]
    assert np.allclose(apply_affine(matrix, [[0.0, 0.0, 0.0]]), [[1.0, 2.0, 3.0]])


def test_invert_affine_roundtrip():
    matrix = np.array(
        [[0.0, -1.0, 0.0, 5.0], [1.0, 0.0, 0.0, 6.0], [0.0, 0.0, 1.0, 7.0], [0.0, 0.0, 0.0, 1.0]]
    )
    points = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    assert np.allclose(apply_affine(invert_affine(matrix), apply_affine(matrix, points)), points)


def test_rigid_fit_recovers_similarity():
    rng = np.random.default_rng(0)
    source = rng.normal(size=(6, 3))
    angle = 0.4
    rotation = np.array(
        [[np.cos(angle), -np.sin(angle), 0.0], [np.sin(angle), np.cos(angle), 0.0], [0.0, 0.0, 1.0]]
    )
    scale = 1.7
    translation = np.array([3.0, -2.0, 5.0])
    target = (scale * rotation @ source.T).T + translation

    matrix, rms, fitted_scale = rigid_fit(source, target)
    assert rms < 1e-6
    assert fitted_scale == pytest.approx(scale, rel=1e-6)
    assert np.allclose(apply_affine(matrix, source), target, atol=1e-6)


def test_frame_roundtrip():
    frame = Frame(origin=[1.0, 2.0, 3.0], axes=np.eye(3))
    points = np.array([[10.0, 20.0, 30.0]])
    assert np.allclose(frame.to_parent(frame.to_local(points)), points)
