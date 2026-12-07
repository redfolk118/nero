"""Presentation metadata and on-demand geometry for anatomical structures."""

from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np
import SimpleITK as sitk

from ..core.project import Structure, StructureKind as Kind
from ..mri.pipeline import load_surface_npz
from ..reconstruction.surface_processing import mask_to_surface
from ..segmentation.charm import TISSUE_MAP_KEY
from ..segmentation.freesurfer_results import MAPS
from .slice_overlay import CHARM_LABELS
from .slicing import prepare_slices

_HEAD = {Kind.SKIN, Kind.SKULL, Kind.DURA, Kind.ARACHNOID, Kind.PIA, Kind.CSF}
_CHARM_SOFT_TISSUES = {
    6: ("Глазные яблоки", (255, 240, 0)),
    9: ("Кровь", (0, 65, 142)),
    10: ("Мышцы", (194, 112, 112)),
    11: ("Хрящ", (85, 170, 0)),
    12: ("Жировая ткань", (193, 161, 161)),
}
_DEEP = {Kind.THALAMUS, Kind.CAUDATE, Kind.PUTAMEN, Kind.PALLIDUM, Kind.HIPPOCAMPUS,
         Kind.AMYGDALA, Kind.ACCUMBENS, Kind.VENTRAL_DC}


def hemisphere(structure):
    name = structure.label.casefold()
    if name.startswith(("left-", "ctx-lh-")) or structure.key.startswith("fs_lh.") or (
        structure.kind == Kind.CEREBRAL_LEFT or structure.key.endswith("_left")
    ):
        return "Левое полушарие"
    if name.startswith(("right-", "ctx-rh-")) or structure.key.startswith("fs_rh.") or (
        structure.kind == Kind.CEREBRAL_RIGHT or structure.key.endswith("_right")
    ):
        return "Правое полушарие"
    return None


def source_name(structure, algorithm):
    if (structure.mask_key in MAPS or structure.key.startswith("fs_")
            or structure.kind == Kind.CORTICAL_SURFACE):
        return "FreeSurfer"
    if structure.mask_key == TISSUE_MAP_KEY or "charm" in structure.notes.casefold() or (
        algorithm in {"charm", "freesurfer_charm"} and structure.key in CHARM_LABELS
    ):
        return "CHARM"
    if structure.is_estimated:
        return "Геометрическая оценка"
    if "synthseg" in algorithm and structure.kind not in _HEAD:
        return "SynthSeg" if structure.kind != Kind.BRAIN else "SynthStrip"
    if "synthstrip" in algorithm and structure.kind == Kind.BRAIN:
        return "SynthStrip"
    return "Маска проекта"


def group_path(structure, source):
    kind = structure.kind
    name = structure.label.casefold()
    label = structure.label_value or 0
    if kind in _HEAD or source == "CHARM":
        return ("Ткани головы — CHARM" if source == "CHARM" else "Ткани головы",)
    if kind == Kind.VENTRICLES or "ventricle" in name or "choroid-plexus" in name:
        return ("Желудочковая система",)
    if kind == Kind.CEREBELLUM or "cerebell" in name:
        return ("Мозжечок",)
    if kind in {Kind.BRAINSTEM, Kind.SPINAL_CORD} or "brain-stem" in name:
        return ("Ствол мозга" if kind != Kind.SPINAL_CORD else "Спинной мозг",)
    if kind == Kind.CORTICAL_SURFACE or name.startswith(("ctx-lh-", "ctx-rh-")) or (
        source == "FreeSurfer" and (1000 <= label < 3000 or label in {3, 42})
    ):
        return ("Кора головного мозга — FreeSurfer", hemisphere(structure) or "Общие области")
    if kind in _DEEP or (kind == Kind.ANATOMICAL_REGION and label not in {2, 41}):
        return ("Глубокие структуры мозга",)
    return ("Головной мозг",)


def add_charm_tissues(project, labels):
    """Expose additional tissue classes already present in the CHARM map."""
    added = False
    for value, (name, rgb) in _CHARM_SOFT_TISSUES.items():
        key = f"charm_label_{value}"
        if value in labels and project.structure(key) is None:
            project.add_structure(Structure(
                key, Kind.ANATOMICAL_REGION, visible=False, mask_key=TISSUE_MAP_KEY,
                label_value=value, display_name=name, color=tuple(c / 255 for c in rgb),
                notes="Карта тканей CHARM",
            ))
            added = True
    return added


def volume_paths(project, cache):
    paths = dict(project._volume_payloads)
    if TISSUE_MAP_KEY not in paths:
        for structure in project.structures:
            key = structure.mask_key
            candidate = cache / "masks" / f"{key}.nii.gz"
            if key and key not in paths and candidate.is_file():
                paths[key] = str(candidate)
    return paths


def prepare_mri(candidates, paths, structures):
    for path in candidates:
        try:
            image = sitk.ReadImage(str(path))
        except RuntimeError:
            continue
        if image.GetDimension() == 3 and image.GetNumberOfComponentsPerPixel() == 1:
            return image, prepare_slices(image, paths, structures)
    # An older archive can contain labels without the original scan. Use
    # their physical grid for the cut and display a blank MRI background.
    for path in dict.fromkeys(p for p in paths.values() if Path(p).is_file()):
        try:
            labels = sitk.ReadImage(path)
        except RuntimeError:
            continue
        if labels.GetDimension() != 3 or labels.GetNumberOfComponentsPerPixel() != 1:
            continue
        reference = sitk.Image(labels.GetSize(), sitk.sitkUInt8)
        reference.CopyInformation(labels)
        overlay = prepare_slices(reference, paths, structures)
        if overlay.maps:
            overlay.has_mri = False
            return None, overlay
    raise ValueError("Исходный том МРТ недоступен")


def load_surface(mesh_path, mask_path, label, key):
    if mesh_path:
        return load_surface_npz(mesh_path)
    image = sitk.ReadImage(mask_path)
    mask = image == label if label is not None else image != 0
    # Crop atlas labels before contouring. Padding also closes masks that
    # touch the edge of the acquisition field of view.
    array = sitk.GetArrayViewFromImage(mask)
    bounds = []
    for axis in range(3):
        occupied = np.flatnonzero(array.any(axis=tuple(a for a in range(3) if a != axis)))
        if not len(occupied):
            return None
        bounds.append(slice(int(occupied[0]), int(occupied[-1]) + 1))
    roi = sitk.ConstantPad(mask[tuple(reversed(bounds))], [1] * 3, [1] * 3)
    return mask_to_surface(roi, smooth=False, decimate=0.5, validate=False, name=key)


def structure_label_values(structure, source):
    if structure.label_value is not None:
        return (structure.label_value,)
    return CHARM_LABELS.get(structure.key, ()) if source == "CHARM" else ()


def native_volume_source(structure, paths, anatomy_payloads):
    key = structure.mask_key
    if key in MAPS:
        suffix = f"/mri/{MAPS[key]}.mgz"
        for name, path in anatomy_payloads.items():
            if name.endswith(suffix) and Path(path).is_file():
                return path, (structure.label_value,), True
    charm_labels = ((structure.label_value,) if key == TISSUE_MAP_KEY
                    else CHARM_LABELS.get(structure.key))
    if charm_labels and TISSUE_MAP_KEY in paths:
        for name, path in anatomy_payloads.items():
            if name.endswith("/label_prep/tissue_labeling_upsampled.nii.gz") and Path(path).is_file():
                return path, charm_labels, True
        return paths[TISSUE_MAP_KEY], charm_labels, False
    if key in paths:
        labels = (structure.label_value,) if structure.label_value is not None else ()
        return paths[key], labels, key not in MAPS
    return None


def measure_volume(path, labels, native):
    if native and labels:
        image = nib.load(path)
        array = np.asanyarray(image.dataobj)
        voxel_volume = abs(np.linalg.det(image.affine[:3, :3]))
    else:
        image = sitk.ReadImage(path)
        array = sitk.GetArrayViewFromImage(image)
        direction = np.asarray(image.GetDirection()).reshape(3, 3)
        voxel_volume = abs(np.linalg.det(direction)) * np.prod(image.GetSpacing())
    count = np.count_nonzero(np.isin(array, labels)) if labels else np.count_nonzero(array)
    return float(count * voxel_volume)
