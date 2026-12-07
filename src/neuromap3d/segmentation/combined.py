"""Full T1 anatomy, CHARM tissues and FEM in the NeuroMap3D worker."""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np
import SimpleITK as sitk
from scipy import ndimage

from ..core.project import Structure, StructureKind
from ..reconstruction.brain_model import build_structure_surface
from ..reconstruction.surface_processing import Surface
from . import charm
from .charm_mesh import inspect_mesh
from .freesurfer import run_freesurfer
from .freesurfer_results import load_anatomy, region_mask
from .spatial_alignment import RAS_TO_LPS, compare_tissues, reference_affine

COMBINED_MODE = "freesurfer_charm"
FULL_HEAD_MODES = {COMBINED_MODE, charm.WHOLE_HEAD_MODE}
REFERENCE_KEY = "source.nii.gz"


def _write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _files_under(root: Path, base: Path) -> dict[str, str]:
    return {path.relative_to(base).as_posix(): str(path)
            for path in root.rglob("*")
            if path.is_file() and path.resolve().is_relative_to(root.resolve())}


def _structure_meshes(anatomy, work, settings, progress):
    from ..mri.pipeline import _save_surface

    meshes = {}
    structures = []

    def store(structure, surface):
        path = work / "meshes" / f"{structure.key}.npz"
        _save_surface(path, surface)
        meshes[structure.key] = str(path)
        structures.append(structure)

    for name, (vertices, faces) in anatomy.surfaces.items():
        key = f"fs_{name}"
        structure = Structure(key, StructureKind.CORTICAL_SURFACE, visible=False,
                              display_name=f"FreeSurfer {name}", mesh_key=key)
        store(structure, Surface(vertices, faces, name=name))

    locations = {
        key: ndimage.find_objects(sitk.GetArrayViewFromImage(image))
        for key, image in anatomy.volumes.items()
    }
    for i, region in enumerate(anatomy.regions):
        label = region["value"]
        atlas = region["map"]
        key = f"fs_label_{label}"
        structure = Structure(
            key, StructureKind.ANATOMICAL_REGION, color=region["color"], opacity=0.65,
            visible=False, mask_key=atlas, label_value=label, display_name=region["name"],
        )
        bounds = locations[atlas][label - 1]
        # Include background on either side of the label for marching cubes.
        image = anatomy.volumes[atlas]
        size = image.GetSize()
        roi = tuple(slice(max(0, b.start - 1), min(n, b.stop + 1))
                    for b, n in zip(reversed(bounds), size))
        mask = region_mask(image[roi], label)
        surface = build_structure_surface(mask, key, decimate=settings.decimation_target,
                                          smoothing_iterations=settings.smoothing_iterations)
        if surface.n_faces:
            structure.mesh_key = key
            store(structure, surface)
        else:
            structures.append(structure)
        if i % 10 == 0:
            progress(0.90 + 0.09 * i / len(anatomy.regions),
                     f"Поверхности FreeSurfer: {i + 1}/{len(anatomy.regions)}")
    return structures, meshes


def run_combined(source: Path, output: Path, settings, progress) -> dict:
    from ..mri.pipeline import run_reconstruction
    from .segmentation_manager import DEFAULT_APPEARANCE

    def report(value, message):
        if progress is not None:
            progress(value, message)

    base = output.resolve() / "anatomy"
    runs = base / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="model-", dir=runs))
    original = work / REFERENCE_KEY
    # Keep one immutable geometry and input for both tools and for reopening.
    if source.name.endswith(".nii.gz"):
        shutil.copyfile(source, original)
    else:
        sitk.WriteImage(sitk.ReadImage(str(source)), str(original), True)
    header = nib.load(original)
    qform, qcode = header.get_qform(coded=True)
    sform = header.get_sform()
    if len(header.shape) != 3 or not qcode or not np.allclose(qform, sform, rtol=1e-5, atol=1e-6):
        raise charm.CharmError(
            "CHARM требует трёхмерный T1 с согласованными qform и sform. Проверьте заголовок МРТ."
        )
    reference = sitk.ReadImage(str(original))
    report(0.01, "Проверка поддержки FreeSurfer в SimNIBS CHARM")
    executable, charm_version = charm.require_freesurfer_support()
    recon_mode = "recon-all -no-v8" if settings.freesurfer_classic else "recon-all"
    report(0.03, f"FreeSurfer: запуск {recon_mode}")
    fs = run_freesurfer(
        original, base / "freesurfer", lambda line: report(0.15, f"FreeSurfer · {line}"),
        classic=settings.freesurfer_classic,
    )
    anatomy = load_anatomy(fs, reference)
    report(0.50, "CHARM: ткани головы, поверхности и FEM-сетка")
    warnings = []
    charm_dir = work / "charm"
    tissues = charm.run_charm(
        original, reference, fs_dir=fs / "subject", work_dir=charm_dir,
        executable=executable, return_labels=True, on_warning=warnings.append,
        progress=lambda line: report(0.65, f"CHARM · {line}"),
    )
    native_tissues, fem = charm.full_result_paths(charm_dir)
    report(0.77, "Проверка пространственного соответствия и FEM-сетки")
    spatial = compare_tissues(anatomy.volumes["fs_aparc_aseg"], tissues)
    spatial["fem"] = inspect_mesh(fem, reference)
    bad_surfaces = [name for name, data in anatomy.transforms.items()
                    if data.get("vertices_in_t1_fraction", 1) < 0.95]
    if spatial["cortex_in_charm_brain_or_csf_fraction"] < 0.85:
        warnings.append("Менее 85% кортикальных вокселей FreeSurfer совпадают с мозгом и ликвором CHARM.")
    if bad_surfaces:
        warnings.append("У кортикальных поверхностей есть выход за поле T1: " + ", ".join(bad_surfaces))
    if spatial["fem"]["vertices_in_t1_fraction"] < 0.95:
        warnings.append("Более 5% узлов FEM-сетки находятся за полем T1.")
    if spatial["fem"]["negative_orientation_tetrahedra"]:
        warnings.append("FEM-сетка содержит тетраэдры с отрицательной ориентацией.")
    for name, data in anatomy.transforms.items():
        if labels := data.get("labels_absent_on_t1_grid"):
            warnings.append(f"{name}: на сетке T1 отсутствуют метки {labels}.")

    mask_dir = work / "masks"
    mask_dir.mkdir()
    masks = {}
    volumes = {**charm.head_masks_from_labels(tissues), charm.TISSUE_MAP_KEY: tissues,
               **anatomy.volumes}
    for key, image in volumes.items():
        target = mask_dir / f"{key}.nii.gz"
        sitk.WriteImage(image, str(target), True)
        masks[key] = str(target)

    reconstruction = run_reconstruction(
        str(original), str(work), settings.to_dict(),
        progress=lambda value, message: report(0.78 + 0.11 * value, message),
    )
    structures = []
    meshes = reconstruction["meshes"]
    for key in ("skin", "skull", "brain", "gray_matter", "white_matter", "csf", "scalp"):
        kind = StructureKind.SKIN if key == "scalp" else StructureKind(key)
        color, opacity = DEFAULT_APPEARANCE[kind]
        structures.append(Structure(
            key, kind, color=color, opacity=opacity, visible=key in {"skull", "gray_matter"},
            mask_key=key, mesh_key=key if key in meshes else None,
            display_name="Мягкие ткани головы (CHARM)" if key == "scalp" else None,
            notes="Карта тканей CHARM",
        ))
    fs_structures, fs_meshes = _structure_meshes(anatomy, work, settings, report)
    structures.extend(fs_structures)
    meshes.update(fs_meshes)
    warnings.extend(reconstruction["warnings"])

    _write_json(work / "transforms.json", {
        "source_shape": list(reference.GetSize()),
        "source_voxel_to_scanner_ras": reference_affine(reference).tolist(),
        "scanner_ras_to_scene_lps": RAS_TO_LPS.tolist(),
        "charm_tissue_voxel_to_scanner_ras": nib.load(native_tissues).affine.tolist(),
        "freesurfer": anatomy.transforms,
    })
    for hemi, (ids, table, names) in anatomy.annotations.items():
        np.savez_compressed(work / f"{hemi}.aparc.npz", labels=ids, color_table=table, names=names)
    parameters = {
        "processing": settings.to_dict(), "charm_version": charm_version,
        "freesurfer": json.loads((fs / "run.json").read_text(encoding="utf-8")),
    }
    _write_json(work / "processing.json", {"parameters": parameters, "alignment": spatial,
                                          "warnings": warnings})
    artifacts = _files_under(fs, base) | _files_under(charm_dir, base)
    for name in (REFERENCE_KEY, "transforms.json", "processing.json", "lh.aparc.npz", "rh.aparc.npz"):
        path = work / name
        artifacts[path.relative_to(base).as_posix()] = str(path)
    report(1.0, "FreeSurfer + CHARM: анатомическая модель готова")
    return {
        "confidences": {}, "warnings": warnings, "structures": [s.to_dict() for s in structures],
        "masks": masks, "meshes": meshes, "anatomy_payloads": artifacts,
        "segmentation": {
            "algorithm": COMBINED_MODE, "parameters": parameters, "alignment": spatial,
            "source": original.relative_to(base).as_posix(),
        },
        "algorithm": COMBINED_MODE,
    }
