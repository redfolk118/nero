"""Map native segmentation coordinates to the original MRI and scene."""

from __future__ import annotations

import nibabel as nib
import numpy as np
import SimpleITK as sitk
from nibabel.processing import resample_from_to

RAS_TO_LPS = np.diag([-1.0, -1.0, 1.0, 1.0])


def reference_affine(reference: sitk.Image) -> np.ndarray:
    """Return original MRI voxel indices to scanner RAS millimetres."""
    affine = np.eye(4)
    affine[:3, :3] = np.asarray(reference.GetDirection()).reshape(3, 3) @ np.diag(
        reference.GetSpacing()
    )
    affine[:3, 3] = reference.GetOrigin()
    return RAS_TO_LPS @ affine


def align_labels(image, reference: sitk.Image) -> sitk.Image:
    """Create a nearest-neighbour label map on the original T1 grid."""
    if len(image.shape) != 3 or not np.isfinite(image.affine).all():
        raise ValueError("Ожидалась трёхмерная карта меток с корректной геометрией.")
    target = (reference.GetSize(), reference_affine(reference))
    aligned = resample_from_to(image, target, order=0)
    labels = sitk.GetImageFromArray(np.asarray(aligned.dataobj, dtype=np.int32).T)
    labels.CopyInformation(reference)
    return labels


def surface_to_ras(info: dict, orig) -> np.ndarray:
    """Use the surface footer geometry, falling back to the subject's orig.mgz."""
    if info and str(info.get("valid", "")).startswith("1"):
        header = nib.freesurfer.mghformat.MGHHeader()
        header.set_data_shape(tuple(info["volume"]))
        header.set_zooms(tuple(info["voxelsize"]))
        header["Mdc"] = np.asarray([info["xras"], info["yras"], info["zras"]])
        header["Pxyz_c"] = info["cras"]
        scanner, tkr = header.get_vox2ras(), header.get_vox2ras_tkr()
    else:
        scanner, tkr = orig.affine, orig.header.get_vox2ras_tkr()
    return np.asarray(scanner, dtype=float) @ np.linalg.inv(np.asarray(tkr, dtype=float))


def bounds_fraction(points_ras: np.ndarray, reference: sitk.Image) -> float:
    indices = nib.affines.apply_affine(np.linalg.inv(reference_affine(reference)), points_ras)
    size = np.asarray(reference.GetSize())
    return float(np.mean(np.all((indices >= -0.5) & (indices <= size - 0.5), axis=1)))


def compare_tissues(anatomy: sitk.Image, tissues: sitk.Image) -> dict:
    """Report anatomical coverage without editing either label map."""
    fs = sitk.GetArrayViewFromImage(anatomy)
    charm = sitk.GetArrayViewFromImage(tissues)
    cortex = ((fs >= 1000) & (fs < 2000)) | ((fs >= 2000) & (fs < 3000))
    total = int(np.count_nonzero(cortex))
    covered = int(np.count_nonzero((charm <= 3) & (charm > 0) & cortex))
    coverage = covered / total if total else 0.0
    return {"cortical_voxels": total, "cortex_in_charm_brain_or_csf_fraction": coverage}
