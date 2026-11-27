"""Compatibility of the electrode placement with the reworked segmentation.

The reworked segmentation changed the masks of the skin and of the brain, and
the electrode placement works on the surface of the head.  These tests make
sure that the placement of the system 10-20 still works and that the
electrodes stay on the scalp of the reconstructed head.
"""

from __future__ import annotations

import numpy as np
import pytest

from neuromap3d.core.coordinate_system import Landmark, build_head_coordinate_system
from neuromap3d.eeg.electrode_placement import place_electrodes
from neuromap3d.eeg.electrode_system import get_system
from neuromap3d.mri.preprocessing import compute_head_mask
from neuromap3d.reconstruction.surface_processing import mask_to_surface
from neuromap3d.segmentation.brain import segment_brain

from phantoms import make_phantom_image, make_phantom_image_with_neck, phantom_landmarks


def _head_surface(image):
    """The surface of the head, built from the reworked segmentation."""
    head_mask = compute_head_mask(image)
    brain = segment_brain(image, head_mask)
    return mask_to_surface(head_mask, smooth=True, smoothing_iterations=15), brain


def _landmarks() -> dict[str, Landmark]:
    """Anatomical landmarks of the phantom (scanner RAS)."""
    return {
        name: Landmark(name=name, position=np.asarray(position, dtype=float))
        for name, position in phantom_landmarks().items()
    }


def test_the_10_20_system_is_placed_on_the_reconstructed_head() -> None:
    """Every electrode of the system 10-20 has to be placed."""
    image = make_phantom_image()
    surface, _brain = _head_surface(image)
    system = get_system("10-20")
    landmarks = _landmarks()
    coordinates = build_head_coordinate_system(landmarks)

    result = place_electrodes(system, landmarks, coordinates, surface=surface)

    assert len(result.electrodes) == len(system.all_names())
    assert {e.name for e in result.electrodes} == set(system.all_names())
    assert all(e.position.shape == (3,) for e in result.electrodes)


def test_the_electrodes_stay_on_the_scalp() -> None:
    """Every electrode has to end up on the scalp, at the configured offset."""
    from scipy.spatial import cKDTree

    image = make_phantom_image()
    surface, _brain = _head_surface(image)
    system = get_system("10-20")
    landmarks = _landmarks()
    coordinates = build_head_coordinate_system(landmarks)

    result = place_electrodes(system, landmarks, coordinates, surface=surface)

    positions = np.array([e.position for e in result.electrodes])
    tree = cKDTree(surface.vertices)
    distances, _ = tree.query(positions)

    # The electrodes lie on the surface, raised by the offset of 1.5 mm.
    assert float(distances.min()) > 0.5
    assert float(distances.max()) < 4.0


def test_the_placement_survives_a_study_with_the_neck() -> None:
    """The neck must not disturb the placement of the electrodes."""
    image = make_phantom_image_with_neck()
    surface, _brain = _head_surface(image)
    system = get_system("10-20")
    landmarks = _landmarks()
    coordinates = build_head_coordinate_system(landmarks)

    result = place_electrodes(system, landmarks, coordinates, surface=surface)

    assert len(result.electrodes) == len(system.all_names())
    positions = np.array([e.position for e in result.electrodes])
    assert np.isfinite(positions).all()


def test_the_head_coordinate_system_is_built_from_the_landmarks() -> None:
    """The Head RAS has to stay consistent with the scanner RAS."""
    landmarks = _landmarks()

    coordinates = build_head_coordinate_system(landmarks)

    # The origin is the inter-auricular point, the x axis points to the
    # patient's right and the y axis anteriorly.
    origin = coordinates.origin
    assert np.allclose(origin[:2], 0.0, atol=2.0)
    assert coordinates.axes[0, 0] > 0.99
    assert coordinates.axes[1, 1] > 0.99

    # A round trip through the head frame has to return the original point.
    point = np.array([10.0, -20.0, 30.0])
    assert np.allclose(coordinates.from_head(coordinates.to_head(point)), point, atol=1e-6)


@pytest.mark.parametrize("system_name,expected", [("10-20", 24), ("10-10", 91)])
def test_every_system_is_placed_completely(system_name: str, expected: int) -> None:
    """The systems 10-20 and 10-10 have to be placed completely."""
    image = make_phantom_image()
    surface, _brain = _head_surface(image)
    system = get_system(system_name)
    landmarks = _landmarks()
    coordinates = build_head_coordinate_system(landmarks)

    result = place_electrodes(system, landmarks, coordinates, surface=surface)

    assert len(result.electrodes) == expected
    assert {e.name for e in result.electrodes} == set(system.all_names())
