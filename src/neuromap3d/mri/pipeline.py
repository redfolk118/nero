"""Processing pipeline executed outside of the GUI process.

Every stage communicates through files in the project cache: the input
volume is read from a NIfTI file and the results (masks, meshes) are written
to disk.  This keeps the stages picklable, so they can run in a separate
process without blocking the interface.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from ..core.configuration import ProcessingConfig
from ..core.project import SeriesInfo, StudyInfo
from ..segmentation.segmentation_manager import SegmentationManager
from ..reconstruction.brain_model import build_structure_surface
from ..reconstruction.head_model import build_head_surface
from ..reconstruction.skull_model import build_skull_surface

__all__ = [
    "run_import",
    "run_preprocessing",
    "run_segmentation",
    "run_reconstruction",
    "load_surface_npz",
]


def run_import(
    source_path: str,
    output_dir: str,
    series_uid: str | None = None,
    progress=None,
) -> dict:
    """Load a DICOM study or a NIfTI file and store it as NIfTI.

    Returns the metadata of the loaded series and the path of the written
    volume.
    """
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    source = Path(source_path)

    if source.is_dir() or source.suffix.lower() in {".dcm", ".dicom"}:
        from .dicom_loader import load_dicom_series

        image, info = load_dicom_series(
            source, series_uid=series_uid, progress=_progress_adapter(progress)
        )
    else:
        from .nifti_loader import load_nifti

        image, info = load_nifti(source, progress=_progress_adapter(progress))

    target = output / "source.nii.gz"
    sitk.WriteImage(image, str(target), True)
    return {
        "volume": str(target),
        "series": info.to_dict(),
        "spacing": list(image.GetSpacing()),
        "size": list(image.GetSize()),
        "origin": list(image.GetOrigin()),
        "direction": list(image.GetDirection()),
    }


def _progress_adapter(progress):
    if progress is None:
        return None

    def _report(fraction: float, message: str = "") -> None:
        progress(float(fraction), str(message))

    return _report


def run_preprocessing(
    input_path: str,
    output_dir: str,
    config: dict | None = None,
    progress=None,
) -> dict:
    """Preprocess a volume and store the result in ``output_dir``."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    settings = ProcessingConfig.from_dict(config or {})

    image = sitk.ReadImage(str(input_path))
    from .preprocessing import preprocess

    result = preprocess(image, settings, progress=_progress_adapter(progress))

    target = output / "preprocessed.nii.gz"
    sitk.WriteImage(result.image, str(target), True)

    mask_target = output / "head_mask.nii.gz"
    if result.head_mask is not None:
        sitk.WriteImage(result.head_mask, str(mask_target), True)

    from .quality_control import run_quality_checks

    series = SeriesInfo(
        uid="preprocessed",
        spacing=tuple(float(v) for v in result.image.GetSpacing()),
        slice_count=int(result.image.GetSize()[2]),
    )
    report = run_quality_checks(result.image, series, progress=_progress_adapter(progress))

    records = [record.to_dict() for record in result.records]
    (output / "preprocessing_log.json").write_text(
        json.dumps(
            {
                "records": records,
                "warnings": result.warnings,
                "quality": report.to_dict(),
            },
            ensure_ascii=False,
        ),
        "utf-8",
    )
    return {
        "volume": str(target),
        "head_mask": str(mask_target) if result.head_mask is not None else None,
        "records": records,
        "warnings": result.warnings,
        "quality": report.to_dict(),
    }


def run_segmentation(
    input_path: str,
    output_dir: str,
    config: dict | None = None,
    progress=None,
    *,
    study: StudyInfo | None = None,
    source_path: str | None = None,
) -> dict:
    """Segment the anatomical structures of a preprocessed volume.

    When the automatic brain extraction is selected but the SynthStrip
    backend is not installed, the function does **not** fall back to another
    algorithm: it reports the missing backend and the modes that are
    available, so that the user can choose explicitly.
    """
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    settings = ProcessingConfig.from_dict(config or {})

    from ..segmentation.combined import COMBINED_MODE, run_combined
    if settings.skull_mode == COMBINED_MODE:
        from ..segmentation.charm import CharmError
        from ..segmentation.freesurfer import FreeSurferError
        from ..segmentation.segmentation_manager import _mri_contrast

        try:
            if study is not None and _mri_contrast(study) == "other":
                raise CharmError("Для FreeSurfer + CHARM выберите T1-взвешенное МРТ.")
            return run_combined(Path(source_path or input_path).resolve(), output, settings, progress)
        except (CharmError, FreeSurferError) as exc:
            return {"error": str(exc), "algorithm": COMBINED_MODE}

    image = sitk.ReadImage(str(input_path))

    class _Project:
        """Minimal project stub so that the manager can be used stand-alone."""

        def __init__(self):
            self.structures = []
            self.warnings = []
            self.settings = {}
            self.study = study if study is not None else StudyInfo()
            self._volume_payloads = {}
            self._mesh_payloads = {}

        def add_structure(self, structure):
            self.structures.append(structure)

        def register_volume(self, key, path):
            self._volume_payloads[key] = str(path)

        def register_mesh(self, key, path):
            self._mesh_payloads[key] = str(path)

    project = _Project()
    manager = SegmentationManager(
        project, image, settings, cache_dir=output, source_path=source_path
    )

    from ..segmentation.charm import CharmError
    from ..segmentation.synthstrip import (
        SynthStripError,
        SynthStripUnavailableError,
        detect_synthstrip,
    )
    from ..segmentation.synthseg import (
        SynthSegError,
        SynthSegUnavailableError,
        detect_synthseg,
    )

    try:
        outcome = manager.run_all(progress=_progress_adapter(progress))
    except CharmError as exc:
        message = str(exc)
        return {
            "error": message,
            "available_skull_modes": ["automatic"],
            "confidences": {},
            "warnings": [message],
            "structures": [],
            "masks": {},
        }
    except SynthStripUnavailableError as exc:
        message = str(exc)
        info = detect_synthstrip()
        report = _progress_adapter(progress)
        if report is not None:
            report(1.0, message)
        (output / "segmentation.json").write_text(
            json.dumps(
                {
                    "error": message,
                    "requires_mode_selection": True,
                    "available_modes": ["legacy"],
                    "backend": info.to_dict(),
                    "structures": [],
                },
                ensure_ascii=False,
            ),
            "utf-8",
        )
        return {
            "error": message,
            "requires_mode_selection": True,
            "available_modes": ["legacy"],
            "backend": info.to_dict(),
            "confidences": {},
            "warnings": [message],
            "structures": [],
            "masks": {},
        }
    except SynthStripError as exc:
        # The backend is installed, but it failed.  The reason is reported
        # as it is - a failed run must not look like a successful one.
        message = str(exc)
        report = _progress_adapter(progress)
        if report is not None:
            report(1.0, message)
        (output / "segmentation.json").write_text(
            json.dumps(
                {
                    "error": message,
                    "requires_mode_selection": False,
                    "backend": detect_synthstrip().to_dict(),
                    "structures": [],
                },
                ensure_ascii=False,
            ),
            "utf-8",
        )
        return {
            "error": message,
            "requires_mode_selection": False,
            "confidences": {},
            "warnings": [message],
            "structures": [],
            "masks": {},
        }
    except SynthSegUnavailableError as exc:
        # SynthSeg is selected for the brain regions but is not installed.
        # The absence is reported and the geometric fallback is offered; it is
        # never substituted silently.
        message = str(exc)
        report = _progress_adapter(progress)
        if report is not None:
            report(1.0, message)
        (output / "segmentation.json").write_text(
            json.dumps(
                {
                    "error": message,
                    "requires_mode_selection": True,
                    "available_regions_modes": ["geometric"],
                    "backend": detect_synthseg().to_dict(),
                    "structures": [],
                },
                ensure_ascii=False,
            ),
            "utf-8",
        )
        return {
            "error": message,
            "requires_mode_selection": True,
            "available_regions_modes": ["geometric"],
            "backend": detect_synthseg().to_dict(),
            "confidences": {},
            "warnings": [message],
            "structures": [],
            "masks": {},
        }
    except SynthSegError as exc:
        message = str(exc)
        report = _progress_adapter(progress)
        if report is not None:
            report(1.0, message)
        (output / "segmentation.json").write_text(
            json.dumps(
                {
                    "error": message,
                    "requires_mode_selection": False,
                    "backend": detect_synthseg().to_dict(),
                    "structures": [],
                },
                ensure_ascii=False,
            ),
            "utf-8",
        )
        return {
            "error": message,
            "requires_mode_selection": False,
            "confidences": {},
            "warnings": [message],
            "structures": [],
            "masks": {},
        }

    confidences = outcome.confidences
    (output / "segmentation.json").write_text(
        json.dumps(
            {
                "confidences": confidences,
                "warnings": outcome.warnings,
                "structures": [s.to_dict() for s in project.structures],
                "algorithm": outcome.algorithm,
                "backend_version": outcome.backend_version,
                "parameters": outcome.parameters,
                "head_neck": outcome.head_neck.to_dict() if outcome.head_neck else None,
                "brain_neck": outcome.brain_neck.to_dict() if outcome.brain_neck else None,
                "skull_base": outcome.skull_base.to_dict() if outcome.skull_base else None,
                "qc": outcome.qc.to_dict() if outcome.qc else None,
                "segmentation": project.settings.get("segmentation", {}),
            },
            ensure_ascii=False,
        ),
        "utf-8",
    )
    return {
        "confidences": confidences,
        "warnings": outcome.warnings,
        "structures": [s.to_dict() for s in project.structures],
        "masks": {key: str(path) for key, path in project._volume_payloads.items()},
        "segmentation": project.settings.get("segmentation", {}),
        "algorithm": outcome.algorithm,
        "backend_version": outcome.backend_version,
        "parameters": outcome.parameters,
        "qc": outcome.qc.to_dict() if outcome.qc else None,
        "head_neck": outcome.head_neck.to_dict() if outcome.head_neck else None,
        "brain_neck": outcome.brain_neck.to_dict() if outcome.brain_neck else None,
        "skull_base": outcome.skull_base.to_dict() if outcome.skull_base else None,
    }


def _save_surface(path: Path, surface) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        vertices=surface.vertices,
        faces=surface.faces,
        color=np.asarray(surface.color, dtype=float),
        opacity=np.float64(surface.opacity),
        name=np.asarray(surface.name),
    )


def load_surface_npz(path: str | Path):
    """Load a surface stored by the reconstruction stage."""
    from ..reconstruction.surface_processing import Surface

    data = np.load(str(path), allow_pickle=False)
    return Surface(
        vertices=data["vertices"],
        faces=data["faces"],
        color=tuple(float(c) for c in data["color"]),
        opacity=float(data["opacity"]),
        name=str(data["name"]) if "name" in data else "",
    )


def run_reconstruction(
    input_path: str,
    output_dir: str,
    config: dict | None = None,
    progress=None,
) -> dict:
    """Build the three dimensional surfaces from the segmentation masks."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    settings = ProcessingConfig.from_dict(config or {})

    mask_dir = output / "masks"
    meshes_dir = output / "meshes"
    meshes_dir.mkdir(parents=True, exist_ok=True)

    written: dict[str, str] = {}
    structures = [
        ("skin", "head"),
        ("skull", "skull"),
        ("brain", "brain"),
        ("brain_left", "structure"),
        ("brain_right", "structure"),
        ("cerebrum", "structure"),
        ("gray_matter", "structure"),
        ("white_matter", "structure"),
        ("cerebellum", "structure"),
        ("brainstem", "structure"),
        ("spinal_cord", "structure"),
        ("csf", "structure"),
        ("dura", "structure"),
        ("arachnoid", "structure"),
        ("pia", "structure"),
        ("ventricles", "structure"),
        ("thalamus", "structure"),
        ("caudate", "structure"),
        ("putamen", "structure"),
        ("pallidum", "structure"),
        ("hippocampus", "structure"),
        ("amygdala", "structure"),
        ("accumbens", "structure"),
        ("ventral_dc", "structure"),
    ]

    total = len(structures)
    warnings: list[str] = []
    for index, (key, kind) in enumerate(structures):
        report = _progress_adapter(progress)
        if report is not None:
            report(0.9 * index / total, f"Реконструкция поверхности: {key}…")
        mask_path = mask_dir / f"{key}.nii.gz"
        if not mask_path.exists():
            continue
        mask = sitk.ReadImage(str(mask_path))
        try:
            if kind == "head":
                surface = build_head_surface(
                    mask,
                    smoothing_iterations=settings.smoothing_iterations,
                    smoothing_relaxation=settings.smoothing_relaxation,
                    decimate=settings.decimation_target,
                )
            elif kind == "skull":
                surface = build_skull_surface(
                    mask, smoothing_iterations=settings.smoothing_iterations,
                    decimate=settings.decimation_target,
                )
            else:
                surface = build_structure_surface(
                    mask, key, decimate=settings.decimation_target,
                    smoothing_iterations=settings.smoothing_iterations,
                )
        except RuntimeError:  # pragma: no cover - depends on the data
            warnings.append(f"Не удалось построить поверхность {key}")
            continue
        if surface.n_vertices == 0:
            # An empty mask (for example a meningeal layer that could not be
            # separated) has no surface; it must not stop the reconstruction.
            warnings.append(f"Структура {key} пуста - поверхность не построена")
            continue
        target = meshes_dir / f"{key}.npz"
        _save_surface(target, surface)
        written[key] = str(target)

    report = _progress_adapter(progress)
    if report is not None:
        report(1.0, "Реконструкция завершена")
    return {"meshes": written, "warnings": warnings}
