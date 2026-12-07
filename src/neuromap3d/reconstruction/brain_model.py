"""Models of the brain structures."""

from __future__ import annotations

import SimpleITK as sitk

from .surface_processing import Surface, mask_to_surface

__all__ = [
    "build_brain_surface",
    "build_structure_surface",
    "BRAIN_COLORS",
]

BRAIN_COLORS = {
    "brain": (0.80, 0.62, 0.64),
    "brain_left": (0.80, 0.60, 0.62),
    "brain_right": (0.62, 0.58, 0.80),
    "gray_matter": (0.72, 0.55, 0.55),
    "white_matter": (0.90, 0.85, 0.78),
    "cerebellum": (0.65, 0.75, 0.62),
    "brainstem": (0.80, 0.65, 0.55),
    "ventricles": (0.45, 0.70, 0.90),
    "csf": (0.60, 0.80, 0.90),
    "dura": (0.85, 0.55, 0.55),
    "arachnoid": (0.80, 0.80, 0.95),
    "pia": (0.95, 0.75, 0.85),
    "thalamus": (0.85, 0.55, 0.70),
    "caudate": (0.90, 0.62, 0.45),
    "putamen": (0.88, 0.50, 0.55),
    "pallidum": (0.72, 0.82, 0.55),
    "hippocampus": (0.55, 0.78, 0.90),
    "amygdala": (0.92, 0.70, 0.42),
    "accumbens": (0.78, 0.60, 0.90),
    "ventral_dc": (0.66, 0.70, 0.85),
}


def build_brain_surface(mask: sitk.Image, decimate: float = 0.0) -> Surface:
    """Build the surface of the whole brain."""
    return build_structure_surface(mask, "brain", decimate=decimate)


def build_structure_surface(
    mask: sitk.Image,
    key: str,
    decimate: float = 0.0,
    smoothing_iterations: int = 20,
) -> Surface:
    """Build the surface of an arbitrary segmented structure."""
    return mask_to_surface(
        mask,
        smooth=True,
        smoothing_iterations=smoothing_iterations,
        decimate=decimate,
        color=BRAIN_COLORS.get(key, (0.8, 0.8, 0.8)),
        opacity=1.0,
        name=key,
    )
