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
from ..core.project import SeriesInfo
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
) -> dict:
    """Segment the anatomical structures of a preprocessed volume."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    settings = ProcessingConfig.from_dict(config or {})

    image = sitk.ReadImage(str(input_path))

    class _Project:
        """Minimal project stub so that the manager can be used stand-alone."""

        def __init__(self):
            self.structures = []
            self.warnings = []
            self.study = type("Study", (), {"study_description": ""})()
            self._volume_payloads = {}
            self._mesh_payloads = {}

        def add_structure(self, structure):
            self.structures.append(structure)

        def register_volume(self, key, path):
            self._volume_payloads[key] = str(path)

        def register_mesh(self, key, path):
            self._mesh_payloads[key] = str(path)

    project = _Project()
    manager = SegmentationManager(project, image, settings, cache_dir=output)
    outcome = manager.run_all(progress=_progress_adapter(progress))

    confidences = outcome.confidences
    (output / "segmentation.json").write_text(
        json.dumps(
            {
                "confidences": confidences,
                "warnings": outcome.warnings,
                "structures": [s.to_dict() for s in project.structures],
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
        ("gray_matter", "structure"),
        ("white_matter", "structure"),
        ("cerebellum", "structure"),
        ("brainstem", "structure"),
        ("dura", "structure"),
        ("arachnoid", "structure"),
        ("pia", "structure"),
    ]

    total = len(structures)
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
            continue
        target = meshes_dir / f"{key}.npz"
        _save_surface(target, surface)
        written[key] = str(target)

    report = _progress_adapter(progress)
    if report is not None:
        report(1.0, "Реконструкция завершена")
    return {"meshes": written}
