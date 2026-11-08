"""Export of the reconstructed surfaces (STL, OBJ, PLY)."""

from __future__ import annotations

from pathlib import Path

import vtk

from ..reconstruction.surface_processing import Surface

__all__ = ["export_stl", "export_obj", "export_ply", "export_surface"]


def _polydata(surface: Surface) -> vtk.vtkPolyData:
    return surface.to_vtk()


def export_stl(surface: Surface, path: str | Path, binary: bool = True) -> Path:
    """Write a surface as STL (millimetres)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = vtk.vtkSTLWriter()
    writer.SetFileName(str(path))
    writer.SetInputData(_polydata(surface))
    if binary:
        writer.SetFileTypeToBinary()
    else:
        writer.SetFileTypeToASCII()
    writer.Write()
    return path


def export_obj(surface: Surface, path: str | Path) -> Path:
    """Write a surface as Wavefront OBJ (millimetres)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = vtk.vtkOBJWriter()
    writer.SetFileName(str(path))
    writer.SetInputData(_polydata(surface))
    writer.Write()
    return path


def export_ply(surface: Surface, path: str | Path, binary: bool = False) -> Path:
    """Write a surface as PLY with vertex colours."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    polydata = _polydata(surface)

    colors = vtk.vtkUnsignedCharArray()
    colors.SetNumberOfComponents(3)
    colors.SetName("Colors")
    r, g, b = [int(round(255 * c)) for c in surface.color[:3]]
    for _ in range(polydata.GetNumberOfPoints()):
        colors.InsertNextTuple3(r, g, b)
    polydata.GetPointData().SetScalars(colors)

    writer = vtk.vtkPLYWriter()
    writer.SetFileName(str(path))
    writer.SetInputData(polydata)
    if binary:
        writer.SetFileTypeToBinary()
    else:
        writer.SetFileTypeToASCII()
    writer.Write()
    return path


def export_surface(surface: Surface, path: str | Path) -> Path:
    """Write a surface, choosing the format from the file extension."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".stl":
        return export_stl(surface, path)
    if suffix == ".obj":
        return export_obj(surface, path)
    if suffix == ".ply":
        return export_ply(surface, path)
    raise ValueError(f"unsupported mesh format: {suffix}")
