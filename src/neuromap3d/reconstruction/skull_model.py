"""Model of the skull."""

from __future__ import annotations

import SimpleITK as sitk

from .surface_processing import Surface, mask_to_surface

__all__ = ["build_skull_surface", "SKULL_COLOR"]

SKULL_COLOR = (0.92, 0.90, 0.80)


def build_skull_surface(
    mask: sitk.Image,
    smooth: bool = True,
    smoothing_iterations: int = 15,
    decimate: float = 0.0,
) -> Surface:
    """Build the skull surface from the skull mask."""
    return mask_to_surface(
        mask,
        smooth=smooth,
        smoothing_iterations=smoothing_iterations,
        decimate=decimate,
        color=SKULL_COLOR,
        opacity=0.35,
        name="skull",
    )
