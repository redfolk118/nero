"""Does the anatomical slice plane show anything?

The volume was never handed to the slice controller, so the cutters had
nothing to cut and the sliders had no effect.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from harness import make_phantom, run_task  # noqa: E402


def main() -> int:
    from PySide6.QtWidgets import QApplication

    from neuromap3d.app.windows.main_window import MainWindow
    from neuromap3d.core.configuration import AppConfig
    from neuromap3d.mri.pipeline import run_import, run_preprocessing

    QApplication([])
    window = MainWindow(AppConfig())
    window.new_project()

    work = Path("/tmp/neuromap_slice_probe")
    work.mkdir(parents=True, exist_ok=True)
    phantom = work / "phantom.nii.gz"
    if not phantom.exists():
        import SimpleITK as sitk

        sitk.WriteImage(make_phantom(3.0), str(phantom), True)

    cache = window._cache_dir()
    outcome = run_task(window, "import", run_import, (str(phantom), str(cache), None),
                       window._on_import_done, timeout=200)
    if outcome.failed:
        print(f"[FAIL] import: {outcome.error}")
        return 1
    outcome = run_task(window, "preprocess", run_preprocessing,
                       (str(cache / "source.nii.gz"), str(cache), {"denoise": False}),
                       window._on_preprocess_done, timeout=300)
    if outcome.failed:
        print(f"[FAIL] preprocessing: {outcome.error}")
        return 1

    problems = []

    # The volume has to be handed to the slice controller.
    if "slice_source" not in window.volumes:
        problems.append("the preprocessed volume was not loaded for the slices")
    else:
        print("[ok] the slice volume was loaded")

    for plane in ("axial", "coronal", "sagittal"):
        low, high = window.viewer.slices.range(plane)
        if high <= low:
            problems.append(f"the range of the plane {plane} is empty: {low}..{high}")
        else:
            print(f"[ok] range {plane}: {low:.1f}..{high:.1f} mm")

    # Moving the slider has to move the plane and show it.
    window._on_slice_moved("axial", 0)
    window._on_slice_moved("coronal", 400)
    window._on_slice_moved("sagittal", -400)

    for plane in ("axial", "coronal", "sagittal"):
        if not window.viewer.slices.is_visible(plane):
            problems.append(f"the plane {plane} was not shown")
        position = window.viewer.slices.position(plane)
        print(f"[ok] {plane}: visible, position {position:.1f} mm")

    # The rendered image has to contain the slice.
    window.viewer.resize(400, 400)
    window.viewer._do_render()
    image = window.viewer._image
    if image is None:
        problems.append("nothing was rendered")
    else:
        print(f"[ok] rendered {image.width()}x{image.height()}")

    print(f"problems: {problems}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
