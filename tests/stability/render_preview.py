"""Render the reconstructed head with the electrodes and save the image.

The image is taken from the offscreen renderer, so it shows exactly what the
user sees in the 3D view.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))



def main() -> int:
    from PySide6.QtWidgets import QApplication

    from neuromap3d.app.widgets.viewer import ViewerWidget
    from neuromap3d.core.coordinate_system import Landmark, build_head_coordinate_system
    from neuromap3d.eeg.electrode_placement import place_electrodes
    from neuromap3d.eeg.electrode_system import get_system
    from neuromap3d.mri.pipeline import (
        load_surface_npz,
        run_preprocessing,
        run_reconstruction,
        run_segmentation,
    )

    from harness import make_phantom

    import SimpleITK as sitk

    QApplication([])
    work = Path("/tmp/neuromap_shot")
    work.mkdir(parents=True, exist_ok=True)

    phantom = work / "phantom.nii.gz"
    if not phantom.exists():
        sitk.WriteImage(make_phantom(2.0), str(phantom), True)
    if not (work / "preprocessed.nii.gz").exists():
        run_preprocessing(str(phantom), str(work), {"denoise": False, "bias_field_iterations": 2, "brain_extraction_mode": "legacy"})
    if not (work / "meshes" / "skin.npz").exists():
        run_segmentation(str(work / "preprocessed.nii.gz"), str(work), {"denoise": False, "brain_extraction_mode": "legacy"})
        run_reconstruction(str(work / "preprocessed.nii.gz"), str(work), {"denoise": False, "brain_extraction_mode": "legacy"})

    viewer = ViewerWidget()
    viewer.resize(900, 750)

    for key, color, opacity in (
        ("skin", (0.85, 0.72, 0.63), 0.22),
        ("skull", (0.90, 0.88, 0.82), 0.45),
        ("brain", (0.85, 0.55, 0.55), 0.85),
    ):
        path = work / "meshes" / f"{key}.npz"
        if path.exists():
            surface = load_surface_npz(path)
            viewer.add_surface(key, surface, color=color, opacity=opacity)

    surface = load_surface_npz(work / "meshes" / "skin.npz")
    landmarks = {
        name: Landmark(name=name, position=pos, source="manual")
        for name, pos in {
            "nasion": (0.0, 86.0, -12.0),
            "inion": (0.0, -86.0, -12.0),
            "lpa": (-69.0, 0.0, -12.0),
            "rpa": (69.0, 0.0, -12.0),
        }.items()
    }
    system = build_head_coordinate_system(landmarks)
    result = place_electrodes(
        get_system("10-20"), landmarks, system, surface=surface, surface_offset_mm=1.5
    )
    colors = {"left": (1.0, 0.25, 0.25), "right": (0.25, 0.45, 1.0), "midline": (1.0, 0.85, 0.2)}
    for electrode in result.electrodes:
        viewer.scene.add_electrode(
            electrode.name, electrode.position, color=colors.get(electrode.hemisphere)
        )

    target_dir = Path(__file__).resolve().parents[2] / "docs" / "images"
    target_dir.mkdir(parents=True, exist_ok=True)

    for preset, name in (("front", "front"), ("left", "left"), ("top", "top")):
        viewer.set_view(preset)
        viewer.scene.reset_camera()
        viewer.scene.set_view(preset)
        viewer._do_render()
        image = viewer._image
        if image is None:
            print(f"[FAIL] no image for {preset}")
            continue
        target = target_dir / f"preview_{name}.png"
        image.save(str(target))
        print(f"[ok] {preset}: {target} ({target.stat().st_size} bytes, {image.width()}x{image.height()})")

    return 0


if __name__ == "__main__":
    sys.exit(main())
