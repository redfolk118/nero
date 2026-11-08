"""Model of the external head surface (scalp and face)."""

from __future__ import annotations

import SimpleITK as sitk

from .surface_processing import Surface, mask_to_surface

__all__ = ["build_head_surface", "HEAD_COLOR"]

HEAD_COLOR = (0.85, 0.72, 0.62)


def build_head_surface(
    mask: sitk.Image,
    smooth: bool = True,
    smoothing_iterations: int = 20,
    smoothing_relaxation: float = 0.1,
    decimate: float = 0.0,
) -> Surface:
    """Build the external head surface from the head mask.

    The scalp surface is the reference surface for the EEG electrodes, so the
    default settings favour quality over speed.
    """
    return mask_to_surface(
        mask,
        smooth=smooth,
        smoothing_iterations=smoothing_iterations,
        smoothing_relaxation=smoothing_relaxation,
        decimate=decimate,
        color=HEAD_COLOR,
        opacity=0.25,
        name="skin",
    )
