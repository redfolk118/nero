"""Application configuration: processing parameters and user preferences."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

__all__ = ["ProcessingConfig", "AppConfig", "load_config", "save_config"]


@dataclass
class ProcessingConfig:
    """Parameters of the MRI processing pipeline.

    The defaults are conservative and keep the original acquisition
    resolution; every deviation is recorded in the project provenance log.
    """

    # -- preprocessing ---------------------------------------------------
    run_bias_correction: bool = True
    bias_field_iterations: int = 4
    bias_field_shrink_factors: tuple[float, ...] = (4, 2, 1)
    bias_field_smoothing: float = 0.15
    denoise: bool = True
    denoise_method: str = "median"  # median | gaussian | none
    denoise_sigma_mm: float = 0.8
    normalize: bool = True
    normalization_method: str = "robust"  # robust | zscore | none
    normalization_percentiles: tuple[float, float] = (1.0, 99.0)
    resample: bool = False
    target_spacing_mm: tuple[float, float, float] = (1.0, 1.0, 1.0)

    # -- segmentation ----------------------------------------------------
    head_threshold_method: str = "otsu"  # otsu | adaptive | manual
    head_manual_threshold: float = 0.5
    close_radius_mm: float = 6.0
    fill_holes: bool = True
    brain_threshold_method: str = "otsu"
    brain_manual_threshold: float = 0.45
    #: ``"automatic"`` uses the SynthStrip backend, ``"legacy"`` the
    #: classical morphological algorithm of NeuroMap 3D.  The absence of the
    #: backend is never replaced silently by the other algorithm.
    brain_extraction_mode: str = "automatic"
    #: How the brain regions (grey/white matter, cerebellum, brain stem and the
    #: deep structures) are derived from the brain mask: ``"geometric"`` uses
    #: the intensity and geometry heuristics, ``"synthseg"`` the FreeSurfer
    #: SynthSeg atlas-based backend.  SynthSeg is contrast-agnostic and does not
    #: need the brain mask; its absence is reported and never replaced silently.
    brain_regions_mode: str = "geometric"
    skull_mode: str = "automatic"  # automatic | charm | charm_head | freesurfer_charm
    #: Number of CPU threads of the SynthStrip inference.  ``0`` leaves the
    #: choice to the backend (all available cores).  The threads influence the
    #: speed of the inference, not its peak memory.
    synthstrip_threads: int = 0
    #: Memory that the SynthStrip inference may use, in megabytes.  ``0``
    #: derives the budget from the physical memory of the machine.  When the
    #: tensor of the backend does not fit into the budget, the inference runs
    #: on a coarser conform, which reduces the peak memory at the price of
    #: the precision of the boundary.
    synthstrip_memory_budget_mb: int = 0
    #: Resolution of the conform of the SynthStrip backend, in millimetres.
    #: ``0`` lets the program choose the coarsest resolution that fits into
    #: the memory budget; a value above zero forces it.
    synthstrip_conform_mm: float = 0.0
    #: Confidence that is required before the neck is cut automatically.
    neck_confidence_threshold: float = 0.70
    #: Remove the neck from the external surface of the head.
    cut_neck_from_head: bool = True
    freesurfer_classic: bool = False
    use_freesurfer: bool = False
    freesurfer_subjects_dir: str = ""

    # -- reconstruction --------------------------------------------------
    smoothing_iterations: int = 20
    smoothing_relaxation: float = 0.1
    decimation_target: float = 0.6  # keep 60 % of the triangles
    margin_mm: float = 0.0

    # -- electrodes ------------------------------------------------------
    electrode_system: str = "10-20"
    placement_method: str = "proportional_scalp"  # proportional_scalp | template_registration
    project_onto_surface: bool = True
    surface_offset_mm: float = 1.5

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["bias_field_shrink_factors"] = list(self.bias_field_shrink_factors)
        data["normalization_percentiles"] = list(self.normalization_percentiles)
        data["target_spacing_mm"] = list(self.target_spacing_mm)
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "ProcessingConfig":
        known = {f.name for f in fields(cls)}
        payload = {k: v for k, v in (data or {}).items() if k in known}
        if "bias_field_shrink_factors" in payload:
            payload["bias_field_shrink_factors"] = tuple(payload["bias_field_shrink_factors"])
        if "normalization_percentiles" in payload:
            payload["normalization_percentiles"] = tuple(payload["normalization_percentiles"])
        if "target_spacing_mm" in payload:
            payload["target_spacing_mm"] = tuple(payload["target_spacing_mm"])
        return cls(**payload)


@dataclass
class AppConfig:
    """User preferences of the application."""

    processing: ProcessingConfig = field(default_factory=ProcessingConfig)
    electrode_colors: dict[str, str] = field(
        default_factory=lambda: {"left": "#e05c5c", "right": "#4c8fe0", "midline": "#d8c34a"}
    )
    structure_colors: dict[str, str] = field(default_factory=dict)
    recent_projects: list[str] = field(default_factory=list)
    window_geometry: dict[str, int] = field(default_factory=dict)
    last_directory: str = ""
    autosave_minutes: int = 5

    def to_dict(self) -> dict[str, Any]:
        return {
            "processing": self.processing.to_dict(),
            "electrode_colors": dict(self.electrode_colors),
            "structure_colors": dict(self.structure_colors),
            "recent_projects": list(self.recent_projects),
            "window_geometry": dict(self.window_geometry),
            "last_directory": self.last_directory,
            "autosave_minutes": self.autosave_minutes,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "AppConfig":
        data = data or {}
        return cls(
            processing=ProcessingConfig.from_dict(data.get("processing", {})),
            electrode_colors=dict(data.get("electrode_colors", {}))
            or {"left": "#e05c5c", "right": "#4c88e0", "midline": "#d8c34a"},
            structure_colors=dict(data.get("structure_colors", {})),
            recent_projects=list(data.get("recent_projects", [])),
            window_geometry=dict(data.get("window_geometry", {})),
            last_directory=data.get("last_directory", ""),
            autosave_minutes=int(data.get("autosave_minutes", 5)),
        )


def _config_path() -> Path:
    from .project_manager import user_config_dir

    return user_config_dir() / "settings.json"


def load_config() -> AppConfig:
    """Load the user configuration, falling back to the defaults."""
    path = _config_path()
    if not path.exists():
        return AppConfig()
    try:
        return AppConfig.from_dict(json.loads(path.read_text("utf-8")))
    except (json.JSONDecodeError, OSError, TypeError):
        return AppConfig()


def save_config(config: AppConfig) -> Path:
    """Persist the user configuration."""
    path = _config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(config.to_dict(), ensure_ascii=False, indent=2), "utf-8"
    )
    return path
