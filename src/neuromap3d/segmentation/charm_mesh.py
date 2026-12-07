"""Validate the binary Gmsh 2.2 volume mesh written by SimNIBS CHARM."""

from pathlib import Path

import numpy as np

from .charm import CharmError
from .spatial_alignment import bounds_fraction

_NODE_COUNTS = {1: 2, 2: 3, 4: 4, 15: 1}


def inspect_mesh(path: Path, reference) -> dict:
    try:
        return _inspect(path, reference)
    except (OSError, ValueError, IndexError) as exc:
        raise CharmError(f"Некорректная FEM-сетка CHARM {path}: {exc}") from exc


def _expect(stream, expected):
    if stream.readline().strip() != expected:
        raise ValueError(f"Ожидалась секция {expected.decode()}")


def _inspect(path, reference):
    with path.open("rb") as stream:
        _expect(stream, b"$MeshFormat")
        _expect(stream, b"2.2 1 8")
        byte_order = stream.read(4)
        endian = {b"\x01\x00\x00\x00": "<", b"\x00\x00\x00\x01": ">"}.get(byte_order)
        if endian is None:
            raise ValueError("Неверный порядок байтов")
        _expect(stream, b"")
        _expect(stream, b"$EndMeshFormat")
        _expect(stream, b"$Nodes")
        count = int(stream.readline())
        node_type = np.dtype([("id", endian + "i4"), ("point", endian + "f8", (3,))])
        if count <= 0 or count * node_type.itemsize > path.stat().st_size:
            raise ValueError("Неверное число узлов")
        nodes = np.fromfile(stream, dtype=node_type, count=count)
        points = nodes["point"]
        if len(points) != count or not np.isfinite(points).all():
            raise ValueError("Повреждены координаты узлов")
        if not np.array_equal(nodes["id"], np.arange(1, count + 1)):
            raise ValueError("Неожиданные номера узлов в сетке SimNIBS")
        line = stream.readline().strip() or stream.readline().strip()
        if line != b"$EndNodes":
            raise ValueError("Повреждена секция узлов")
        _expect(stream, b"$Elements")
        remaining = int(stream.readline())
        tetrahedra = inverted = 0
        tissue_ids = set()
        while remaining > 0:
            kind, length, tags = map(int, np.fromfile(stream, dtype=endian + "i4", count=3))
            if kind not in _NODE_COUNTS or not 0 < length <= remaining or tags != 2:
                raise ValueError("Некорректный блок элементов SimNIBS")
            arity = _NODE_COUNTS[kind]
            width = 1 + tags + arity
            if int(length) * width * 4 > path.stat().st_size - stream.tell():
                raise ValueError("Неполный блок элементов")
            for offset in range(0, length, 65536):
                block = min(length - offset, 65536)
                elements = np.fromfile(stream, dtype=endian + "i4", count=block * width)
                if elements.size != block * width:
                    raise ValueError("Неполный блок элементов")
                elements = elements.reshape(block, width)
                indices = elements[:, -arity:] - 1
                if indices.min() < 0 or indices.max() >= count:
                    raise ValueError("Элемент ссылается на отсутствующий узел")
                if kind == 4:
                    coords = points[indices]
                    determinants = np.linalg.det(coords[:, 1:] - coords[:, :1])
                    if np.any(np.abs(determinants) < 1e-12):
                        raise ValueError("Вырожденные тетраэдры")
                    inverted += int(np.count_nonzero(determinants < 0))
                    tetrahedra += block
                    tissue_ids.update(int(value) for value in np.unique(elements[:, 1]))
            remaining -= length
        end = stream.readline().strip() or stream.readline().strip()
        if end != b"$EndElements" or not tetrahedra or min(tissue_ids) <= 0:
            raise ValueError("Отсутствуют размеченные тетраэдры")
    return {
        "format": "Gmsh 2.2 binary",
        "coordinate_system": "scanner RAS (mm)",
        "nodes": count,
        "tetrahedra": tetrahedra,
        "negative_orientation_tetrahedra": inverted,
        "tissue_ids": sorted(tissue_ids),
        "vertices_in_t1_fraction": bounds_fraction(points, reference),
    }
