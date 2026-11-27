"""How expensive is the offscreen rendering with a realistic head model?"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import numpy as np  # noqa: E402


def main() -> int:
    import vtk

    from neuromap3d.mri.pipeline import run_reconstruction, run_segmentation
    work = Path("/tmp/neuromap_perf")
    work.mkdir(parents=True, exist_ok=True)

    import sys as _sys

    _sys.path.insert(0, str(Path(__file__).resolve().parent))
    from harness import make_phantom

    import SimpleITK as sitk

    phantom = work / "phantom.nii.gz"
    if not phantom.exists():
        sitk.WriteImage(make_phantom(2.0), str(phantom), True)

    if not (work / "preprocessed.nii.gz").exists():
        from neuromap3d.mri.pipeline import run_preprocessing

        run_preprocessing(str(phantom), str(work), {"denoise": False, "bias_field_iterations": 2, "brain_extraction_mode": "legacy"})
    if not (work / "meshes" / "skin.npz").exists():
        run_segmentation(str(work / "preprocessed.nii.gz"), str(work), {"denoise": False, "brain_extraction_mode": "legacy"})
        run_reconstruction(str(work / "preprocessed.nii.gz"), str(work), {"denoise": False, "brain_extraction_mode": "legacy"})

    from neuromap3d.mri.pipeline import load_surface_npz

    surface = load_surface_npz(work / "meshes" / "skin.npz")
    print(f"skin surface: {surface.n_vertices} vertices, {surface.n_faces} faces")

    renderer = vtk.vtkRenderer()
    renderer.SetBackground(0.13, 0.14, 0.17)
    renderer.SetUseDepthPeeling(True)

    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputData(surface.to_vtk())
    mapper.ScalarVisibilityOff()
    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    actor.GetProperty().SetColor(0.82, 0.70, 0.62)
    actor.GetProperty().SetOpacity(0.5)
    renderer.AddActor(actor)
    renderer.ResetCamera()

    window = vtk.vtkRenderWindow()
    window.SetOffScreenRendering(1)
    window.AddRenderer(renderer)

    for width, height in ((320, 240), (640, 480), (900, 700), (1440, 900)):
        window.SetSize(width, height)
        window.Render()  # warm up
        times = []
        for _ in range(5):
            t0 = time.monotonic()
            window.Render()
            times.append((time.monotonic() - t0) * 1000)
        print(f"{width}x{height}: {np.mean(times):6.1f} ms  (min {min(times):.1f}, max {max(times):.1f})")

    # pixel read back
    from vtkmodules.util.numpy_support import vtk_to_numpy

    grabber = vtk.vtkWindowToImageFilter()
    grabber.SetInput(window)
    grabber.SetInputBufferTypeToRGBA()
    grabber.ReadFrontBufferOff()
    grabber.Update()
    image = grabber.GetOutput()
    arr = vtk_to_numpy(image.GetPointData().GetScalars())
    print(f"image dims={image.GetDimensions()} nonzero={int((arr != 0).sum())}")

    t0 = time.monotonic()
    grabber.Update()
    print(f"grab+convert: {(time.monotonic() - t0) * 1000:.1f} ms")
    return 0


if __name__ == "__main__":
    sys.exit(main())
