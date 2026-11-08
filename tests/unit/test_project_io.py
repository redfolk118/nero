"""Tests of the project storage."""

from __future__ import annotations

import numpy as np

from neuromap3d.core.project import Electrode, Project, Structure, StructureKind
from neuromap3d.core.project_manager import open_project, save_project


def test_project_roundtrip(tmp_path):
    project = Project(name="Тестовый проект")
    project.electrodes.append(
        Electrode(name="Cz", position=np.array([1.0, 2.0, 3.0]), hemisphere="midline")
    )
    project.add_structure(
        Structure(key="skin", kind=StructureKind.SKIN, confidence=0.8)
    )
    project.log("preprocessing", "Предобработка", parameters={"sigma": 1.0})

    target = tmp_path / "test.nm3d"
    save_project(project, target)
    assert target.exists()

    restored = open_project(target)
    assert restored.name == project.name
    assert len(restored.electrodes) == 1
    assert np.allclose(restored.electrodes[0].position, [1.0, 2.0, 3.0])
    assert restored.structure("skin") is not None
    assert restored.structure("skin").kind == StructureKind.SKIN
    assert len(restored.processing_log) == 1
    assert restored.processing_log[0].name == "Предобработка"


def test_project_keeps_payloads(tmp_path):
    project = Project(name="С мешами")
    npz = tmp_path / "mesh.npz"
    np.savez_compressed(npz, vertices=np.zeros((3, 3)), faces=np.zeros((1, 3), dtype=int))
    project.register_mesh("skin", npz)
    save_project(project, tmp_path / "p.nm3d")

    restored = open_project(tmp_path / "p.nm3d")
    assert "skin" in getattr(restored, "_mesh_payloads", {})
