"""Exercise the combined worker with native-format fixtures and CLI stand-ins."""

from __future__ import annotations

import shlex
import struct
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import SimpleITK as sitk
import vtk

from neuromap3d.core import project_manager
from neuromap3d.core.project import Project, Structure
from neuromap3d.mri.pipeline import load_surface_npz, run_segmentation
from neuromap3d.segmentation.combined import COMBINED_MODE
from neuromap3d.segmentation.freesurfer import HEMISPHERES, LUT, REQUIRED, run_freesurfer
from neuromap3d.segmentation.spatial_alignment import reference_affine
from neuromap3d.visualization.slicing import SliceController


def _write_mesh(path):
    with path.open("wb") as stream:
        stream.write(b"$MeshFormat\n2.2 1 8\n" + struct.pack("<i", 1))
        stream.write(b"\n$EndMeshFormat\n$Nodes\n4\n")
        for index, point in enumerate([(0, 0, 0), (-1, 0, 0), (0, -1, 0), (0, 0, 1)], 1):
            stream.write(struct.pack("<i3d", index, *point))
        stream.write(b"$EndNodes\n$Elements\n1\n")
        stream.write(struct.pack("<10i", 4, 1, 2, 1, 2, 2, 1, 2, 3, 4))
        stream.write(b"$EndElements\n")


def _make_subject(path, reference, atlas):
    for name in REQUIRED:
        (path / name).parent.mkdir(parents=True, exist_ok=True)
    affine = reference_affine(reference)
    orig = nib.MGHImage(np.zeros(atlas.shape, dtype=np.int16), affine)
    nib.save(orig, path / "mri/orig.mgz")
    nib.save(nib.MGHImage(atlas, affine), path / "mri/aparc+aseg.mgz")
    aseg = np.where(atlas == 1001, 3, atlas).astype(np.int16)
    nib.save(nib.MGHImage(aseg, affine), path / "mri/aseg.mgz")
    voxels = np.array([[6, 6, 6], [7, 6, 6], [6, 7, 6], [6, 6, 7]])
    vertices = nib.affines.apply_affine(orig.header.get_vox2ras_tkr(), voxels)
    triangles = np.array([[0, 1, 2], [1, 2, 3], [3, 0, 1], [3, 2, 0]])
    volume_info = {
        "head": np.array([2, 0, 20]), "valid": "1", "filename": "orig.mgz",
        "volume": np.array(atlas.shape), "voxelsize": np.ones(3),
        "xras": affine[:3, 0], "yras": affine[:3, 1], "zras": affine[:3, 2],
        "cras": nib.affines.apply_affine(affine, np.array(atlas.shape) / 2),
    }
    for hemi in HEMISPHERES:
        for name in ("white", "pial", "sphere", "sphere.reg"):
            nib.freesurfer.write_geometry(path / f"surf/{hemi}.{name}", vertices, triangles, volume_info=volume_info)
        nib.freesurfer.write_annot(path / f"label/{hemi}.aparc.annot", np.zeros(4, dtype=int),
                                  np.array([[230, 15, 20, 0, 0]]), [b"test"])
    return voxels


def _script(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\nset -eu\n" + content, encoding="utf-8")
    path.chmod(0o755)


@pytest.mark.parametrize("classic", [False, True])
def test_combined_worker_preserves_native_results_and_reopens(tmp_path, monkeypatch, classic):
    original = tmp_path / "T1.nii.gz"
    reference = sitk.Image([16] * 3, sitk.sitkFloat32)
    reference.SetDirection((0., -1., 0., 1., 0., 0., 0., 0., 1.))
    reference.SetOrigin((15., 0., 0.))
    sitk.WriteImage(reference, str(original))
    atlas = np.zeros(reference.GetSize(), dtype=np.int16)
    atlas[6:9, 6:9, 6:9] = 1001
    atlas[10:12, 6:9, 6:9] = 17
    fixture = tmp_path / "native"
    voxels = _make_subject(fixture, reference, atlas)
    home = tmp_path / "FreeSurfer"
    _script(home / "bin/recon-all", f'cp -R {shlex.quote(str(fixture))} "$2/subject"\n')
    (home / LUT).write_text("1001 ctx-test 230 15 20 0\n17 Hippocampus 10 200 30 0\n")
    (home / "license.txt").touch()
    monkeypatch.setenv("FREESURFER_HOME", str(home))
    monkeypatch.setenv("FS_LICENSE", str(home / "license.txt"))

    tissues = np.zeros(reference.GetSize(), dtype=np.int16)
    for margin, value in [(1, 5), (2, 4), (3, 3), (4, 1), (5, 2)]:
        tissues[margin:-margin, margin:-margin, margin:-margin] = value
    labels = tmp_path / "tissues.nii.gz"
    nib.save(nib.Nifti1Image(tissues, reference_affine(reference)), labels)
    msh = tmp_path / "head.msh"
    _write_mesh(msh)
    cli = tmp_path / "charm"
    _script(cli,
            'case "$1" in --help) echo --fs-dir; exit;; --version) echo 4.6.0; exit;; esac\n'
            'test "$3 $4 $5 $6 $7" = "--initatlas --segment --surfaces --mesh --fs-dir"\n'
            'test -s "$8/surf/lh.sphere.reg"\n'
            'mkdir -p m2m_skull/label_prep\n'
            f'cp {shlex.quote(str(labels))} m2m_skull/label_prep/tissue_labeling_upsampled.nii.gz\n'
            f'cp {shlex.quote(str(msh))} m2m_skull/skull.msh\n')
    monkeypatch.setenv("CHARM_BIN", str(cli))

    work = tmp_path / "work with spaces"
    result = run_segmentation(
        str(original), str(work), {"skull_mode": COMBINED_MODE, "freesurfer_classic": classic},
    )
    assert "error" not in result, result
    command = result["segmentation"]["parameters"]["freesurfer"]["command"]
    assert ("-no-v8" in command) == classic
    assert result["segmentation"]["alignment"]["fem"]["tetrahedra"] == 1
    assert result["segmentation"]["alignment"]["cortex_in_charm_brain_or_csf_fraction"] == 1
    surface = load_surface_npz(result["meshes"]["fs_lh.white"])
    np.testing.assert_allclose(surface.vertices, [(15-y, x, z) for x, y, z in voxels])
    assert result["masks"]["charm_tissues"] != result["masks"]["fs_aparc_aseg"]

    project = Project("combined")
    project.settings["segmentation"] = result["segmentation"]
    project.structures = [Structure.from_dict(item) for item in result["structures"]]
    project.anatomy_payloads.update(result["anatomy_payloads"])
    for key, path in result["masks"].items():
        project.register_volume(key, path)
    for key, path in result["meshes"].items():
        project.register_mesh(key, path)
    saved = project.save(tmp_path / "project.nm3d")
    cache = tmp_path / "reopened"
    monkeypatch.setattr(project_manager, "project_cache_dir", lambda _: cache)
    restored = Project.load(saved)
    for key, path in project.anatomy_payloads.items():
        assert Path(restored.anatomy_payloads[key]).read_bytes() == Path(path).read_bytes()
    restored.structure("fs_label_1001").visible = True
    renderer = vtk.vtkRenderer()
    slices = SliceController(renderer)
    slices.set_volume(reference, restored._volume_payloads, restored.structures)
    for plane in ("axial", "coronal", "sagittal"):
        slices.set_plane(plane)
        slices.set_position(plane, 7)
        assert slices.is_visible(plane)
    axial = slices._overlays["axial"].GetInput()
    assert axial.GetScalarComponentAsDouble(7, 7, 0, 0) > axial.GetScalarComponentAsDouble(7, 7, 0, 1)
    slices.set_plane("axial", False)
    assert not slices.is_visible("axial")
    (home / "bin/recon-all").unlink()
    fs_cache = cache / "anatomy/freesurfer"
    cached = run_freesurfer(original, fs_cache, classic=classic)
    assert cached.is_dir()
    assert cached.name.endswith("-classic") == classic
