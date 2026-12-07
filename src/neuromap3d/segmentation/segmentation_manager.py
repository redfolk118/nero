"""Orchestration of the segmentation stage.

The manager keeps every produced mask in a per-project cache (NIfTI files),
so that re-opening a project does not require re-running the expensive
steps.  The results are registered in the project as
:class:`~neuromap3d.core.project.Structure` entries.

The three operations that limit a model downwards are independent of each
other and each one has its own analysis:

``Head Neck Cut``
    Removes the neck from the external surface of the head.
``Brain Mask Correction``
    Corrects the inferior boundary of the brain mask.
``Skull Base Cut``
    Limits the reconstruction of the skull to the base of the skull.

None of them shares a mask and none of them inherits a cut plane from
another one.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import SimpleITK as sitk

from ..core.configuration import ProcessingConfig
from ..core.project import Project, Structure, StructureKind, StudyInfo
from . import brain as brain_module
from . import charm
from . import meninges as meninges_module
from . import skin as skin_module
from . import skull as skull_module
from .anatomy import StructureStatus
from .masks import MaskValidation, validate_masks
from .neck import NeckAnalysis, analyze_head_neck, analyze_skull_base, apply_cut
from .qc import SegmentationQCReport, build_qc_report
from .synthstrip import SynthStripUnavailableError, detect_synthstrip


def _mri_contrast(study: StudyInfo) -> str | None:
    """Identify the active contrast from explicit series metadata when possible."""
    series = next(
        (item for item in getattr(study, "series", ()) if item.uid == study.active_series_uid),
        None,
    )
    labels = [study.study_description]
    if series is not None:
        if series.modality and series.modality.upper() not in {"MR", "MRI"}:
            return "other"
        labels[:0] = [
            series.weighting,
            series.description,
            series.sequence,
            Path(series.source_path).name,
        ]
    for label in labels:
        contrasts = re.findall(
            r"(?<![A-Z0-9])(?:T[12](?:W(?:EIGHTED)?)?|FLAIR|MP-?RAGE)(?![A-Z0-9])",
            label.upper(),
        )
        if contrasts:
            return "T1" if all(c.startswith(("T1", "MP")) for c in contrasts) else "other"
    return None


def _skull_method(study: StudyInfo) -> str:
    return "dark_band" if _mri_contrast(study) == "T1" else "shell"

__all__ = ["SegmentationManager", "SegmentationOutcome"]

Progress = Callable[[float, str], None] | None

#: Default appearance of the reconstructed structures.
DEFAULT_APPEARANCE: dict[StructureKind, tuple[tuple[float, float, float], float]] = {
    StructureKind.SKIN: ((0.85, 0.72, 0.62), 0.25),
    StructureKind.SKULL: ((0.92, 0.90, 0.80), 0.35),
    StructureKind.BRAIN: ((0.72, 0.55, 0.62), 0.35),
    StructureKind.DURA: ((0.85, 0.55, 0.55), 0.45),
    StructureKind.ARACHNOID: ((0.80, 0.80, 0.95), 0.40),
    StructureKind.PIA: ((0.95, 0.75, 0.85), 0.35),
    StructureKind.CEREBRAL_LEFT: ((0.78, 0.60, 0.62), 1.0),
    StructureKind.CEREBRAL_RIGHT: ((0.62, 0.58, 0.80), 1.0),
    StructureKind.GRAY_MATTER: ((0.72, 0.55, 0.55), 1.0),
    StructureKind.WHITE_MATTER: ((0.90, 0.85, 0.78), 1.0),
    StructureKind.CEREBELLUM: ((0.65, 0.75, 0.62), 1.0),
    StructureKind.BRAINSTEM: ((0.80, 0.65, 0.55), 1.0),
    StructureKind.SPINAL_CORD: ((0.75, 0.55, 0.45), 1.0),
    StructureKind.VENTRICLES: ((0.45, 0.70, 0.90), 1.0),
    StructureKind.CSF: ((0.60, 0.80, 0.90), 0.60),
    StructureKind.THALAMUS: ((0.85, 0.55, 0.70), 1.0),
    StructureKind.CAUDATE: ((0.90, 0.62, 0.45), 1.0),
    StructureKind.PUTAMEN: ((0.88, 0.50, 0.55), 1.0),
    StructureKind.PALLIDUM: ((0.72, 0.82, 0.55), 1.0),
    StructureKind.HIPPOCAMPUS: ((0.55, 0.78, 0.90), 1.0),
    StructureKind.AMYGDALA: ((0.92, 0.70, 0.42), 1.0),
    StructureKind.ACCUMBENS: ((0.78, 0.60, 0.90), 1.0),
    StructureKind.VENTRAL_DC: ((0.66, 0.70, 0.85), 1.0),
}


@dataclass
class SegmentationOutcome:
    """Summary of a segmentation run."""

    masks: dict[str, sitk.Image]
    confidences: dict[str, float]
    warnings: list[str]
    #: The control report of the segmentation.
    qc: SegmentationQCReport | None = None
    #: The analysis of the neck of the head.
    head_neck: NeckAnalysis | None = None
    #: The analysis of the neck of the brain.
    brain_neck: NeckAnalysis | None = None
    #: The analysis of the base of the skull.
    skull_base: object | None = None
    #: The algorithm that produced the brain mask.
    algorithm: str = ""
    #: The version of the backend that produced the brain mask.
    backend_version: str | None = None
    #: The parameters of the algorithm.
    parameters: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "confidences": dict(self.confidences),
            "warnings": list(self.warnings),
            "algorithm": self.algorithm,
            "backend_version": self.backend_version,
            "parameters": dict(self.parameters),
            "head_neck": self.head_neck.to_dict() if self.head_neck else None,
            "brain_neck": self.brain_neck.to_dict() if self.brain_neck else None,
            "skull_base": self.skull_base.to_dict() if self.skull_base else None,
            "qc": self.qc.to_dict() if self.qc else None,
        }


class SegmentationManager:
    """Runs and caches the anatomical segmentation of a project."""

    def __init__(
        self,
        project: Project,
        image: sitk.Image,
        config: ProcessingConfig | None = None,
        cache_dir: str | Path | None = None,
        *,
        source_path: str | Path | None = None,
    ) -> None:
        self.project = project
        self.image = image
        self.config = config or ProcessingConfig()
        self.source_path = source_path
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir is None:
            from ..core.project_manager import project_cache_dir

            self.cache_dir = project_cache_dir(project)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.warnings: list[str] = []
        self.confidences: dict[str, float] = {}
        self.structure_status: dict[str, str] = {}
        self.head_neck: NeckAnalysis | None = None
        self.brain_neck: NeckAnalysis | None = None
        self.skull_base = None
        self.algorithm = ""
        self.backend_version: str | None = None
        self.parameters: dict = {}
        self.transition = None
        self._brain_transition = None
        self._meninges_result: meninges_module.MeningesResult | None = None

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
        """Segment the external head surface and cut the neck off it."""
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

        # The complete head (with the neck) is kept under its own key: the
        # segmentation of the brain has to run on it, so that its own
        # analysis of the neck stays independent.
        self.save_mask("head_mask", result.head_mask)

        head = result.head_mask

        # -- the Head Neck Cut -------------------------------------------
        # The cut of the neck of the head is an independent operation: it
        # uses the profile of the head surface and never inherits the plane
        # of the cut of the brain.
        if self.config.cut_neck_from_head:
            analysis = analyze_head_neck(
                head,
                self.image,
                confidence_threshold=self.config.neck_confidence_threshold,
            )
            self.head_neck = analysis
            if analysis.cut_level is not None and not analysis.requires_confirmation:
                head, removed = apply_cut(
                    head, self.image, analysis.direction, analysis.cut_position_mm
                )
                analysis.removed_mm3 = removed
                self.warnings.append(
                    "Шейный отдел удалён из внешней модели головы: "
                    f"{removed / 1000:.0f} см³, срез на "
                    f"{analysis.cut_position_mm:.0f} мм"
                )
            elif analysis.cut_level is not None:
                self.warnings.append(
                    "Предполагается наличие шейного отдела во внешней модели головы, "
                    "но граница определена неуверенно - требуется ручное подтверждение"
                )

        self.save_mask("skin", head)
        self._register(
            StructureKind.SKIN,
            "skin",
            result.confidence,
            result.notes,
            status=StructureStatus.ACTUAL.value,
        )
        return head

    def _memory_budget_bytes(self) -> int | None:
        """The memory the SynthStrip inference may use.

        The configured value wins; without it the budget is derived from the
        physical memory of the machine.
        """
        from .synthstrip import default_memory_budget

        configured = self.config.synthstrip_memory_budget_mb
        if configured and configured > 0:
            return int(configured) * 1024 * 1024
        return default_memory_budget()

    def _uses_synthseg(self) -> bool:
        return (
            self.config.brain_extraction_mode == brain_module.MODE_AUTOMATIC
            and self.config.brain_regions_mode == "synthseg"
        )

    def segment_brain(self, force: bool = False) -> brain_module.BrainResult:
        """Segment the brain, its hemispheres and the deep structures.

        Raises
        ------
        SynthStripUnavailableError
            When the automatic mode is selected but the backend is not
            installed.  The error is not caught here: the application has to
            report it and offer the legacy mode.
        """
        needs_synthseg = self._uses_synthseg() and self.algorithm != "synthstrip+synthseg"
        cached = None if force or needs_synthseg else self.load_cached("brain")
        if cached is not None:
            left = self.load_cached("brain_left")
            right = self.load_cached("brain_right")
            gray = self.load_cached("gray_matter")
            white = self.load_cached("white_matter")
            cerebellum = self.load_cached("cerebellum")
            brainstem = self.load_cached("brainstem")
            spinal_cord = self.load_cached("spinal_cord")
            cerebrum = self.load_cached("cerebrum")
            return brain_module.BrainResult(
                brain_mask=cached,
                left_mask=left,
                right_mask=right,
                gray_matter=gray,
                white_matter=white,
                cerebellum=cerebellum,
                brainstem=brainstem,
                spinal_cord=spinal_cord,
                cerebrum=cerebrum,
                confidence=self.confidences.get("brain", 0.5),
                method="cached",
                structure_status=dict(self.structure_status),
            )

        head_mask = self.load_cached("head_mask")
        if head_mask is None:
            head_mask = self.segment_skin()

        mode = self.config.brain_extraction_mode
        if mode == brain_module.MODE_AUTOMATIC:
            # The backend is probed explicitly; a missing installation is
            # reported instead of being replaced by another algorithm.
            info = detect_synthstrip()
            if not info.available:
                raise SynthStripUnavailableError(
                    "SynthStrip недоступен: " + info.message
                )
            result = brain_module.segment_brain(
                self.image,
                head_mask=head_mask,
                mode=brain_module.MODE_AUTOMATIC,
                output_path=self.cache_dir / "masks" / "synthstrip.nii.gz",
                neck_confidence_threshold=self.config.neck_confidence_threshold,
                threads=self.config.synthstrip_threads,
                memory_budget_bytes=self._memory_budget_bytes(),
                conform_voxsize_mm=self.config.synthstrip_conform_mm,
                regions_backend=self.config.brain_regions_mode,
            )
        else:
            result = brain_module.segment_brain(
                self.image,
                head_mask=head_mask,
                mode=brain_module.MODE_LEGACY,
                neck_confidence_threshold=self.config.neck_confidence_threshold,
            )

        self._meninges_result = None
        self.warnings.extend(result.warnings)
        self.confidences["brain"] = result.confidence
        self.algorithm = result.method
        self.backend_version = result.backend_version
        self.parameters = dict(result.parameters)
        self.brain_neck = result.neck_analysis
        self._brain_transition = result.transition
        self.structure_status.update(result.structure_status)

        self.save_mask("brain", result.brain_mask)
        for key, mask in (
            ("brain_left", result.left_mask),
            ("brain_right", result.right_mask),
            ("gray_matter", result.gray_matter),
            ("white_matter", result.white_matter),
            ("cerebrum", result.cerebrum),
            ("cerebellum", result.cerebellum),
            ("brainstem", result.brainstem),
            ("spinal_cord", result.spinal_cord),
        ):
            if mask is not None:
                self.save_mask(key, mask)

        self._register(
            StructureKind.CEREBRAL_LEFT,
            "brain_left",
            result.confidence,
            status=StructureStatus.ACTUAL.value,
        )
        self._register(
            StructureKind.CEREBRAL_RIGHT,
            "brain_right",
            result.confidence,
            status=StructureStatus.ACTUAL.value,
        )
        self._register(
            StructureKind.GRAY_MATTER,
            "gray_matter",
            result.confidence * 0.9,
            status=result.structure_status.get("gray_matter", "actual"),
        )
        self._register(
            StructureKind.WHITE_MATTER,
            "white_matter",
            result.confidence * 0.9,
            status=result.structure_status.get("white_matter", "actual"),
        )
        self._register(
            StructureKind.CEREBELLUM,
            "cerebellum",
            result.confidence * 0.8,
            status=result.structure_status.get("cerebellum", "estimated"),
        )
        self._register(
            StructureKind.BRAINSTEM,
            "brainstem",
            result.confidence * 0.8,
            status=result.structure_status.get("brainstem", "estimated"),
        )
        self._register(
            StructureKind.SPINAL_CORD,
            "spinal_cord",
            result.confidence * 0.6,
            status=result.structure_status.get("spinal_cord", "unavailable"),
        )

        # SynthSeg supplies the fluid, ventricles and deep structures.
        for key, structure in result.structures.items():
            if key == "csf":
                self._save_csf(
                    structure.mask,
                    structure.confidence,
                    structure.status.value,
                    structure.notes,
                )
                if structure.mask is None:
                    self.warnings.append("SynthSeg не выделил спинномозговую жидкость")
                continue
            if structure.mask is None:
                continue
            self.save_mask(key, structure.mask)
            self._register(
                StructureKind(key),
                key,
                structure.confidence,
                status=structure.status.value,
            )
        return result

    def _save_csf(
        self, mask: sitk.Image | None, confidence: float, status: str, notes: str
    ) -> None:
        if mask is None:
            self._mask_path("csf").unlink(missing_ok=True)
            self.project._volume_payloads.pop("csf", None)
        else:
            self.save_mask("csf", mask)
        (self.cache_dir / "meshes" / "csf.npz").unlink(missing_ok=True)
        self.project._mesh_payloads.pop("csf", None)
        self.confidences["csf"] = confidence
        self.structure_status["csf"] = status
        structure = self._register(StructureKind.CSF, "csf", confidence, notes, status)
        if mask is None:
            structure.mask_key = None

    def _run_charm(
        self, progress: Callable[[str], None] | None = None, *, return_labels: bool = False
    ) -> sitk.Image:
        if _mri_contrast(self.project.study) == "other":
            raise charm.CharmError("Для режима CHARM выберите T1-взвешенное МРТ.")
        return charm.run_charm(
            self.source_path, self.image, progress=progress,
            on_warning=self.warnings.append, return_labels=return_labels,
        )

    def _segment_charm_head(self, progress: Callable[[str], None]) -> None:
        labels = self._run_charm(progress, return_labels=True)
        masks = charm.head_masks_from_labels(labels)
        masks[charm.TISSUE_MAP_KEY] = labels
        self.algorithm = "charm"
        self.parameters["skull_method"] = "charm"
        self.warnings.append(
            "Костная ткань CHARM может включать челюсть и шейные позвонки. "
            "Проверьте основание черепа на срезах."
        )
        for key, mask in masks.items():
            self.save_mask(key, mask)
        # Reconstruction scans the cache for masks. Remove residues from a
        # previous segmentation after the replacement masks are available.
        for path in (self.cache_dir / "masks").glob("*.nii.gz"):
            if path.name.removesuffix(".nii.gz") not in masks:
                path.unlink()
        for kind in (
            StructureKind.SKIN, StructureKind.SKULL, StructureKind.BRAIN, StructureKind.GRAY_MATTER,
            StructureKind.WHITE_MATTER, StructureKind.CSF,
        ):
            status = StructureStatus.ESTIMATED if kind == StructureKind.SKULL else StructureStatus.ACTUAL
            self.structure_status[kind.value] = status.value
            structure = self._register(
                kind, kind.value, None, "Маска по карте тканей SimNIBS CHARM", status.value
            )
            if kind == StructureKind.BRAIN:
                structure.visible = False

    def segment_skull(
        self, force: bool = False, *, charm_mask: sitk.Image | None = None
    ) -> skull_module.SkullResult:
        """Approximate the skull.

        The lower boundary of the skull is determined by an own analysis of
        the base of the skull; it never inherits the plane of the cut of the
        neck.
        """
        use_charm = self.config.skull_mode == "charm"
        cached = None if force or use_charm else self.load_cached("skull")
        if cached is not None:
            return skull_module.SkullResult(
                mask=cached,
                confidence=self.confidences.get("skull", 0.4),
                method="cached",
            )
        if use_charm:
            mask = charm_mask if charm_mask is not None else self._run_charm()
            self.skull_base = None
            result = skull_module.SkullResult(
                mask=mask,
                confidence=0.6,
                method="charm",
                notes="Костная ткань по сегментации SimNIBS CHARM",
                warnings=[
                    "Маска кости CHARM может включать челюсть и шейные позвонки. "
                    "Проверьте основание черепа на срезах."
                ],
            )
        else:
            head_mask = self.load_cached("head_mask") or self.segment_skin()
            brain = self.load_cached("brain")
            if brain is None:
                brain = self.segment_brain().brain_mask
            base = analyze_skull_base(brain, self.image)
            self.skull_base = base
            result = skull_module.segment_skull(
                self.image, head_mask, brain, method=_skull_method(self.project.study),
                skull_base=base,
            )
        self.parameters["skull_method"] = result.method
        self.warnings.extend(result.warnings)
        self.confidences["skull"] = result.confidence
        self.structure_status["skull"] = StructureStatus.ESTIMATED.value
        self.save_mask("skull", result.mask)
        self._register(
            StructureKind.SKULL,
            "skull",
            result.confidence,
            result.notes,
            status=StructureStatus.ESTIMATED.value,
        )
        return result

    def segment_meninges(self, force: bool = False) -> meninges_module.MeningesResult:
        """Reconstruct the cerebrospinal fluid and the meningeal layers."""
        uses_synthseg = self._uses_synthseg()
        if uses_synthseg != (self.algorithm == "synthstrip+synthseg"):
            brain = self.segment_brain(force=True).brain_mask
        else:
            brain = self.load_cached("brain")
        if not force and self._meninges_result is not None:
            return self._meninges_result
        if brain is None:
            brain = self.segment_brain().brain_mask
        skull = self.load_cached("skull")
        result = meninges_module.segment_meninges(
            self.image,
            brain,
            skull,
            head_mask=self.load_cached("head_mask"),
            include_csf=not uses_synthseg,
        )
        self.warnings.extend(result.warnings)
        self.confidences["meninges"] = result.confidence
        self.structure_status.update(result.layer_status)
        for key, mask in (
            ("dura", result.dura),
            ("arachnoid", result.arachnoid),
            ("pia", result.pia),
        ):
            if mask is not None:
                self.save_mask(key, mask)
        self._register(
            StructureKind.DURA,
            "dura",
            result.layer_confidence.get("dura", 0.3),
            notes="Расчётный анатомический слой",
            status=result.layer_status.get("dura", "estimated"),
        )
        self._register(
            StructureKind.ARACHNOID,
            "arachnoid",
            result.layer_confidence.get("arachnoid", 0.25),
            notes="Расчётный анатомический слой",
            status=result.layer_status.get("arachnoid", "estimated"),
        )
        self._register(
            StructureKind.PIA,
            "pia",
            result.layer_confidence.get("pia", 0.35),
            notes="Расчётный анатомический слой",
            status=result.layer_status.get("pia", "estimated"),
        )
        if uses_synthseg:
            result.csf = self.load_cached("csf")
            result.layer_status["csf"] = self.structure_status["csf"]
            result.layer_confidence["csf"] = self.confidences["csf"]
        else:
            self._save_csf(
                result.csf,
                result.layer_confidence.get("csf", 0.0),
                result.layer_status.get("csf", StructureStatus.UNAVAILABLE.value),
                result.notes,
            )
        self._meninges_result = result
        return result

    # -- the control of the masks ---------------------------------------
    def validate(self) -> tuple[list[MaskValidation], SegmentationQCReport]:
        """Check every mask and build the control report."""
        keys = [
            "skin",
            "skull",
            "brain",
            "cerebrum",
            "gray_matter",
            "white_matter",
            "cerebellum",
            "brainstem",
            "spinal_cord",
            "csf",
            "dura",
            "arachnoid",
            "pia",
        ]
        masks: dict[str, sitk.Image | None] = {}
        if self.algorithm == "charm":
            keys = ["skin", "skull", "brain", "gray_matter", "white_matter", "csf"]
        for key in keys:
            masks[key] = self.load_cached(key)

        neck_cut_mm = None
        if self.brain_neck is not None and self.brain_neck.cut_position_mm is not None:
            neck_cut_mm = self.brain_neck.cut_position_mm

        lower_boundaries: dict[str, float] = {}
        if self.skull_base is not None and self.skull_base.cut_position_mm is not None:
            lower_boundaries["skull"] = float(self.skull_base.cut_position_mm)

        validations = validate_masks(
            masks,
            self.image,
            confidences=self.confidences,
            structure_status=self.structure_status,
            lower_boundaries=lower_boundaries,
            neck_cut_mm=neck_cut_mm,
        )
        report = build_qc_report(
            validations,
            algorithm=self.algorithm,
            backend_version=self.backend_version,
            warnings=self.warnings,
        )
        return validations, report

    # -- orchestration ---------------------------------------------------
    def run_all(self, progress: Progress = None) -> SegmentationOutcome:
        """Run the full segmentation pipeline."""
        def _step(fraction: float, message: str) -> None:
            if progress is not None:
                progress(fraction, message)

        if self.config.skull_mode == charm.WHOLE_HEAD_MODE:
            _step(0.02, "Запуск SimNIBS CHARM…")
            self._segment_charm_head(lambda message: _step(0.02, message))
        else:
            self._segment_standard_head(_step)

        _step(0.95, "Контроль качества масок…")
        _validations, report = self.validate()

        self.transition = self._brain_transition
        self._store_metadata()

        _step(1.0, "Сегментация завершена")
        masks = {
            key: mask
            for key in ("skin", "brain", "skull")
            if (mask := self.load_cached(key)) is not None
        }
        self.project.warnings.extend(self.warnings)
        return SegmentationOutcome(
            masks=masks,
            confidences=dict(self.confidences),
            warnings=list(self.warnings),
            qc=report,
            head_neck=self.head_neck,
            brain_neck=self.brain_neck,
            skull_base=self.skull_base,
            algorithm=self.algorithm,
            backend_version=self.backend_version,
            parameters=dict(self.parameters),
        )

    def _segment_standard_head(self, progress: Callable[[float, str], None]) -> None:
        charm_mask = None
        if self.config.skull_mode == "charm":
            progress(0.02, "Запуск SimNIBS CHARM…")
            charm_mask = self._run_charm(lambda message: progress(0.02, message))

        progress(0.05, "Сегментация: кожа и внешняя поверхность головы…")
        previous_charm = self._mask_path(charm.TISSUE_MAP_KEY).exists()
        self.segment_skin(force=previous_charm)
        progress(0.35, "Сегментация: головной мозг…")
        self.segment_brain(force=True)
        progress(0.65, "Сегментация: череп…")
        self.segment_skull(force=True, charm_mask=charm_mask)
        progress(0.85, "Сегментация: мозговые оболочки…")
        self.segment_meninges()
        if previous_charm:
            self._mask_path(charm.TISSUE_MAP_KEY).unlink(missing_ok=True)
            self._mask_path("scalp").unlink(missing_ok=True)

    # -- the report ------------------------------------------------------
    def _cut_report(self, analysis, mask, image) -> dict | None:
        """The description of a cut plane for the report."""
        if analysis is None or analysis.cut_position_mm is None:
            return None
        from .neck import cut_position_to_ras

        direction = np.asarray(analysis.direction, dtype=float)
        try:
            point = cut_position_to_ras(
                mask if mask is not None else image,
                image,
                direction,
                float(analysis.cut_position_mm),
            )
        except Exception:  # pragma: no cover - defensive
            point = np.zeros(3)
        data = analysis.to_dict()
        data["scanner_ras_mm"] = [float(v) for v in point]
        return data

    def build_analyses(self) -> dict:
        """The analyses of the three independent operations."""
        brain = self.load_cached("brain")
        skin = self.load_cached("skin")
        skull = self.load_cached("skull")
        return {
            "head_neck": self._cut_report(self.head_neck, skin, self.image),
            "brain_neck": self._cut_report(self.brain_neck, brain, self.image),
            "skull_base": self._cut_report(self.skull_base, skull, self.image),
            "transition": (
                self.transition.to_dict() if self.transition is not None else None
            ),
        }

    def _store_metadata(self) -> None:
        """Store the metadata of the segmentation in the project."""
        from .synthstrip import detect_synthstrip

        whole_charm = self.algorithm == "charm"
        self.project.settings["segmentation"] = {
            "algorithm": self.algorithm,
            "backend_version": self.backend_version,
            "backend": {"name": "SimNIBS CHARM"} if whole_charm else detect_synthstrip().to_dict(),
            "parameters": dict(self.parameters),
            "extraction_mode": charm.WHOLE_HEAD_MODE if whole_charm else self.config.brain_extraction_mode,
            "confidence": self.confidences.get("brain", 0.0),
            "confidences": dict(self.confidences),
            "structure_status": dict(self.structure_status),
            "analyses": self.build_analyses(),
        }

    # -- helpers ---------------------------------------------------------
    def _register(
        self,
        kind: StructureKind,
        key: str,
        confidence: float | None,
        notes: str = "",
        status: str = "actual",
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
            status=status,
        )
        self.project.add_structure(structure)
        return structure
