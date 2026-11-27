"""Manual driver: walks the full GUI workflow through the real worker thread."""

from __future__ import annotations

import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from harness import StableApp, make_phantom, run_task  # noqa: E402


def main() -> int:
    app = StableApp()
    window = app.make_window()
    print("[ok] main window created", flush=True)

    work = Path("/tmp/neuromap_stability_run")
    work.mkdir(parents=True, exist_ok=True)
    phantom = work / "phantom.nii.gz"
    if not phantom.exists():
        import SimpleITK as sitk

        sitk.WriteImage(make_phantom(3.0), str(phantom), True)
    print(f"[ok] phantom at {phantom}", flush=True)

    from neuromap3d.mri.pipeline import (
        run_import,
        run_preprocessing,
        run_reconstruction,
        run_segmentation,
    )

    cache = window._cache_dir()
    print(f"[..] cache dir = {cache}", flush=True)

    stages = [
        ("import", run_import, (str(phantom), str(cache), None), window._on_import_done),
        ("preprocess", run_preprocessing, (str(cache / "source.nii.gz"), str(cache), {"denoise": False, "bias_field_iterations": 2, "brain_extraction_mode": "legacy"}), window._on_preprocess_done),
        ("segment", run_segmentation, (str(cache / "preprocessed.nii.gz"), str(cache), {"denoise": False, "brain_extraction_mode": "legacy"}), window._on_segmentation_done),
        ("reconstruct", run_reconstruction, (str(cache / "preprocessed.nii.gz"), str(cache), {"denoise": False, "brain_extraction_mode": "legacy"}), window._on_reconstruction_done),
    ]

    failures = 0
    for name, func, args, on_done in stages:
        t0 = time.monotonic()
        outcome = run_task(window, name, func, args, on_done, timeout=300)
        dt = time.monotonic() - t0
        if outcome.failed:
            failures += 1
            print(f"[FAIL] {name}: {outcome.error}", flush=True)
        else:
            print(f"[ok] {name} in {dt:.1f}s (progress ticks={outcome.progress_updates})", flush=True)

    print(f"[..] surfaces = {list(window.surfaces)}", flush=True)

    # Landmarks + electrodes
    try:
        window._auto_detect_landmarks()
        print(f"[ok] landmarks: {list(window.project.landmarks)}", flush=True)
    except Exception:
        failures += 1
        print("[FAIL] landmark detection", flush=True)
        traceback.print_exc()

    try:
        window.place_electrodes()
        print(f"[ok] electrodes = {len(window.project.electrodes)}", flush=True)
    except Exception:
        failures += 1
        print("[FAIL] place electrodes", flush=True)
        traceback.print_exc()

    # Save / reopen
    try:
        from neuromap3d.core.project_manager import save_project

        target = work / "project.nm3d"
        save_project(window.project, target)
        print(f"[ok] saved {target} ({target.stat().st_size} bytes)", flush=True)
        window.load_project(target)
        print(f"[ok] reopened: electrodes={len(window.project.electrode_objects()) if hasattr(window.project, 'electrode_objects') else len(window.project.electrodes)}", flush=True)
    except Exception:
        failures += 1
        print("[FAIL] save/reopen", flush=True)
        traceback.print_exc()

    app.close()
    print(f"[done] failures={failures}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
