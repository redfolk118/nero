"""Read the native FreeSurfer atlas, geometries and cortical annotations."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np
import SimpleITK as sitk

from .freesurfer import HEMISPHERES, LUT, SURFACES, FreeSurferError, validate_subject
from .spatial_alignment import RAS_TO_LPS, align_labels, bounds_fraction, surface_to_ras

MAPS = {"fs_aseg": "aseg", "fs_aparc_aseg": "aparc+aseg"}


@dataclass
class Anatomy:
    volumes: dict
    regions: list[dict]
    surfaces: dict
    annotations: dict
    transforms: dict


def read_lut(path: Path) -> dict:
    colors = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        fields = line.split("#", 1)[0].split()
        if len(fields) >= 6 and fields[0].lstrip("-").isdigit():
            index, name, red, green, blue, *_ = fields
            colors[int(index)] = (name, tuple(int(value) / 255 for value in (red, green, blue)))
    return colors


def region_mask(labels: sitk.Image, label: int) -> sitk.Image:
    """Return the full-grid binary mask of one atlas label."""
    return labels == label


def load_anatomy(root: Path, reference: sitk.Image) -> Anatomy:
    subject = root / "subject"
    validate_subject(subject)
    try:
        return _load(root, subject, reference)
    except (OSError, ValueError, nib.filebasedimages.ImageFileError) as exc:
        raise FreeSurferError(f"Не удалось загрузить анатомию FreeSurfer из {subject}: {exc}") from exc


def _load(root: Path, subject: Path, reference: sitk.Image) -> Anatomy:
    lut = read_lut(root / LUT)
    orig = nib.load(subject / "mri/orig.mgz")
    result = Anatomy({}, [], {}, {}, {
        "mri/orig.mgz": {"voxel_to_scanner_ras": orig.affine.tolist(),
                        "voxel_to_tkregister_ras": orig.header.get_vox2ras_tkr().tolist()},
    })
    seen = set()
    for key in ("fs_aparc_aseg", "fs_aseg"):
        filename = f"mri/{MAPS[key]}.mgz"
        image = nib.load(subject / filename)
        labels = align_labels(image, reference)
        result.volumes[key] = labels
        native_ids = np.unique(np.asarray(image.dataobj))
        aligned_ids = np.unique(sitk.GetArrayViewFromImage(labels))
        result.transforms[filename] = {
            "voxel_to_scanner_ras": image.affine.tolist(),
            "labels_absent_on_t1_grid": np.setdiff1d(native_ids, aligned_ids).astype(int).tolist(),
        }
        for value in aligned_ids:
            index = int(value)
            if index <= 0 or index in seen:
                continue
            seen.add(index)
            name, color = lut.get(index, (f"FreeSurfer {index}", (0.8, 0.8, 0.8)))
            result.regions.append({"name": name, "color": color, "map": key, "value": index})

    native_aseg = nib.load(subject / "mri/aseg.mgz")
    if not np.any(np.asarray(native_aseg.dataobj) > 0):
        raise ValueError("aseg.mgz не содержит внутренних структур.")
    for hemi in HEMISPHERES:
        ids, table, names = nib.freesurfer.read_annot(subject / f"label/{hemi}.aparc.annot")
        if not len(names) or not np.any(ids >= 0):
            raise ValueError(f"{hemi}.aparc.annot не содержит парцелляции.")
        result.annotations[hemi] = (ids, table, [name.decode("utf-8") for name in names])
        for kind in SURFACES:
            name = f"{hemi}.{kind}"
            vertices, faces, info = nib.freesurfer.read_geometry(
                subject / f"surf/{name}", read_metadata=True
            )
            if len(ids) != len(vertices) or not len(faces) or not np.isfinite(vertices).all():
                raise ValueError(f"Некорректная геометрия или аннотация {name}.")
            affine = surface_to_ras(info, orig)
            scanner = nib.affines.apply_affine(affine, vertices)
            result.transforms[f"surf/{name}"] = {
                "tkregister_to_scanner_ras": affine.tolist(),
                "vertices_in_t1_fraction": bounds_fraction(scanner, reference),
            }
            result.surfaces[name] = (nib.affines.apply_affine(RAS_TO_LPS, scanner), faces)
    return result
