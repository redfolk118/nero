"""Orchestration of the segmentation stage.

The manager keeps every produced mask in a per-project cache (NIfTI files),
so that re-opening a project does not require re-running the expensive
steps.  The results are registered in the project as
:class:`~neuromap3d.core.project.Structure` entries.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import SimpleITK as sitk

from ..core.configuration import ProcessingConfig
from ..core.project import Project, Structure, StructureKind
from . import brain as brain_module
from . import meninges as meninges_module
from . import skin as skin_module
from . import skull as skull_module

__all__ = ["SegmentationManager", "SegmentationOutcome"]

Progress = Callable[[float, str], None] | None

#: Default appearance of the reconstructed structures.
DEFAULT_APPEARANCE: dict[StructureKind, tuple[tuple[float, float, float], float]] = {
    StructureKind.SKIN: ((0.85, 0.72, 0.62), 0.25),
    StructureKind.SKULL: ((0.92, 0.90, 0.80), 0.35),
    StructureKind.DURA: ((0.85, 0.55, 0.55), 0.45),
    StructureKind.ARACHNOID: ((0.80, 0.80, 0.95), 0.40),
    StructureKind.PIA: ((0.95, 0.75, 0.85), 0.35),
    StructureKind.CEREBRAL_LEFT: ((0.78, 0.60, 0.62), 1.0),
    StructureKind.CEREBRAL_RIGHT: ((0.62, 0.58, 0.80), 1.0),
    StructureKind.GRAY_MATTER: ((0.72, 0.55, 0.55), 1.0),
    StructureKind.WHITE_MATTER: ((0.90, 0.85, 0.78), 1.0),
    StructureKind.CEREBELLUM: ((0.65, 0.75, 0.62), 1.0),
    StructureKind.BRAINSTEM: ((0.80, 0.65, 0.55), 1.0),
    StructureKind.VENTRICLES: ((0.45, 0.70, 0.90), 1.0),
    StructureKind.CSF: ((0.60, 0.80, 0.90), 0.60),
}


@dataclass
class SegmentationOutcome:
    """Summary of a segmentation run."""

    masks: dict[str, sitk.Image]
    confidences: dict[str, float]
    warnings: list[str]


class SegmentationManager:
    """Runs and caches the anatomical segmentation of a project."""

    def __init__(
        self,
        project: Project,
        image: sitk.Image,
        config: ProcessingConfig | None = None,
        cache_dir: str | Path | None = None,
    ) -> None:
        self.project = project
        self.image = image
        self.config = config or ProcessingConfig()
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir is None:
            from ..core.project_manager import project_cache_dir

            self.cache_dir = project_cache_dir(project)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.warnings: list[str] = []
        self.confidences: dict[str, float] = {}

    # -- cache -----------------------------------------------------------
    def _mask_path(self, key: str) -> Path:
        return self.cache_dir / "masks" / f"{key}.nii.gz"

    def load_cached(self, key: str) -> sitk.Image | None:
        """Return a cached mask if it exists."""
        path = self._mask_path(key)
        if not path.exists():
            return None
        try:
            return sitk.ReadImage(str(path))
        except RuntimeError:  # pragma: no cover - corrupted cache
            return None

    def save_mask(self, key: str, mask: sitk.Image) -> Path:
        """Store a mask in the cache and register it in the project."""
        path = self._mask_path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        sitk.WriteImage(mask, str(path), True)
        self.project.register_volume(key, path)
        return path

    # -- individual stages ----------------------------------------------
    def segment_skin(self, force: bool = False) -> sitk.Image:
        """Segment the external head surface."""
        cached = None if force else self.load_cached("skin")
        if cached is not None:
            return cached
        head_mask = self.load_cached("head_mask")
        result = skin_module.segment_skin(
            self.image,
            head_mask=head_mask,
            closing_radius_mm=self.config.close_radius_mm,
        )
        self.warnings.extend(result.warnings)
        self.confidences["skin"] = result.confidence
        self.save_mask("skin", result.head_mask)
        self.save_mask("head_mask", result.head_mask)
        self._register(StructureKind.SKIN, "skin", result.confidence, result.notes)
        return result.head_mask

    def segment_brain(self, force: bool = False) -> brain_module.BrainResult:
        """Segment the brain, its hemispheres and the deep structures."""
        cached = None if force else self.load_cached("brain")
        if cached is not None:
            left = self.load_cached("brain_left")
            right = self.load_cached("brain_right")
            gray = self.load_cached("gray_matter")
            white = self.load_cached("white_matter")
            cerebellum = self.load_cached("cerebellum")
            brainstem = self.load_cached("brainstem")
            return brain_module.BrainResult(
                brain_mask=cached,
                left_mask=left,
                right_mask=right,
                gray_matter=gray,
                white_matter=white,
                cerebellum=cerebellum,
                brainstem=brainstem,
                confidence=self.confidences.get("brain", 0.5),
                method="cached",
            )

        head_mask = self.load_cached("head_mask")
        if head_mask is None:
            head_mask = self.segment_skin()

        method = "morphological"
        if self.config.use_freesurfer:
            try:
                with_mask = brain_module.run_synthstrip(self.image, self.cache_dir / "masks" / "synthstrip.nii.gz")
                stripped = sitk.ReadImage(str(with_mask))
                threshold = brain_module._otsu(stripped)
                candidate = sitk.BinaryThreshold(
                    stripped, lowerThreshold=threshold, upperThreshold=float("inf"),
                    insideValue=1, outsideValue=0,
                )
                fill = sitk.BinaryFillholeImageFilter()
                fill.SetForegroundValue(1)
                result = brain_module.BrainResult(
                    brain_mask=fill.Execute(candidate),
                    confidence=0.9,
                    method="freesurfer",
                )
                method = "freesurfer"
            except (FileNotFoundError, subprocess.CalledProcessError) as exc:  # pragma: no cover
                self.warnings.append(f"FreeSurfer недоступен ({exc}); применён морфологический метод")
                result = brain_module.segment_brain(self.image, head_mask=head_mask)
        else:
            result = brain_module.segment_brain(self.image, head_mask=head_mask)

        self.warnings.extend(result.warnings)
        self.confidences["brain"] = result.confidence
        self.save_mask("brain", result.brain_mask)
        for key, mask in (
            ("brain_left", result.left_mask),
            ("brain_right", result.right_mask),
            ("gray_matter", result.gray_matter),
            ("white_matter", result.white_matter),
            ("cerebellum", result.cerebellum),
            ("brainstem", result.brainstem),
        ):
            if mask is not None:
                self.save_mask(key, mask)

        self._register(StructureKind.CEREBRAL_LEFT, "brain_left", result.confidence)
        self._register(StructureKind.CEREBRAL_RIGHT, "brain_right", result.confidence)
        self._register(StructureKind.GRAY_MATTER, "gray_matter", result.confidence * 0.9)
        self._register(StructureKind.WHITE_MATTER, "white_matter", result.confidence * 0.9)
        self._register(StructureKind.CEREBELLUM, "cerebellum", result.confidence * 0.8)
        self._register(StructureKind.BRAINSTEM, "brainstem", result.confidence * 0.8)
        result.method = method
        return result

    def segment_skull(self, force: bool = False) -> skull_module.SkullResult:
        """Approximate the skull."""
        cached = None if force else self.load_cached("skull")
        if cached is not None:
            return skull_module.SkullResult(
                mask=cached,
                confidence=self.confidences.get("skull", 0.4),
                method="cached",
            )
        head_mask = self.load_cached("head_mask") or self.segment_skin()
        brain = self.load_cached("brain")
        if brain is None:
            brain = self.segment_brain().brain_mask
        method = "dark_band" if "T1" in self.project.study.study_description.upper() else "shell"
        result = skull_module.segment_skull(
            self.image, head_mask, brain, method=method
        )
        self.warnings.extend(result.warnings)
        self.confidences["skull"] = result.confidence
        self.save_mask("skull", result.mask)
        self._register(StructureKind.SKULL, "skull", result.confidence, result.notes)
        return result

    def segment_meninges(self, force: bool = False) -> meninges_module.MeningesResult:
        """Reconstruct the meningeal layers."""
        cached = None if force else self.load_cached("pia")
        if cached is not None:
            return meninges_module.MeningesResult(
                dura=self.load_cached("dura"),
                arachnoid=self.load_cached("arachnoid"),
                pia=cached,
                confidence=self.confidences.get("meninges", 0.3),
                separable=False,
            )
        brain = self.load_cached("brain")
        if brain is None:
            brain = self.segment_brain().brain_mask
        skull = self.load_cached("skull")
        result = meninges_module.segment_meninges(self.image, brain, skull)
        self.warnings.extend(result.warnings)
        self.confidences["meninges"] = result.confidence
        for key, mask in (
            ("dura", result.dura),
            ("arachnoid", result.arachnoid),
            ("pia", result.pia),
        ):
            if mask is not None:
                self.save_mask(key, mask)
        self._register(StructureKind.DURA, "dura", result.confidence)
        self._register(StructureKind.ARACHNOID, "arachnoid", result.confidence)
        self._register(StructureKind.PIA, "pia", result.confidence)
        return result

    # -- orchestration ---------------------------------------------------
    def run_all(self, progress: Progress = None) -> SegmentationOutcome:
        """Run the full segmentation pipeline."""
        def _step(fraction: float, message: str) -> None:
            if progress is not None:
                progress(fraction, message)

        _step(0.05, "Сегментация: кожа и внешняя поверхность головы…")
        self.segment_skin()

        _step(0.35, "Сегментация: головной мозг…")
        brain = self.segment_brain()

        _step(0.65, "Сегментация: череп…")
        self.segment_skull()

        _step(0.85, "Сегментация: мозговые оболочки…")
        self.segment_meninges()

        _step(1.0, "Сегментация завершена")
        masks = {
            key: mask
            for key, mask in (
                ("skin", self.load_cached("skin")),
                ("brain", brain.brain_mask),
                ("skull", self.load_cached("skull")),
            )
            if mask is not None
        }
        self.project.warnings.extend(self.warnings)
        return SegmentationOutcome(
            masks=masks, confidences=dict(self.confidences), warnings=list(self.warnings)
        )

    # -- helpers ---------------------------------------------------------
    def _register(
        self,
        kind: StructureKind,
        key: str,
        confidence: float | None,
        notes: str = "",
    ) -> Structure:
        color, opacity = DEFAULT_APPEARANCE.get(kind, ((0.8, 0.8, 0.8), 1.0))
        structure = Structure(
            key=key,
            kind=kind,
            color=color,
            opacity=opacity,
            mask_key=key,
            confidence=confidence,
            notes=notes,
        )
        self.project.add_structure(structure)
        return structure
