"""Probe: does the cache directory survive saving the project?"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness import StableApp, make_phantom, run_task  # noqa: E402


def main() -> int:
    app = StableApp()
    window = app.make_window()
    window.new_project()

    work = Path("/tmp/neuromap_cache_probe")
    work.mkdir(parents=True, exist_ok=True)
    phantom = work / "phantom.nii.gz"
    if not phantom.exists():
        import SimpleITK as sitk

        sitk.WriteImage(make_phantom(4.0), str(phantom), True)

    from neuromap3d.mri.pipeline import run_import

    cache_before = window._cache_dir()
    print(f"cache before import : {cache_before}")

    outcome = run_task(window, "import", run_import, (str(phantom), str(cache_before), None),
                       window._on_import_done, timeout=120)
    print(f"import ok={not outcome.failed} err={outcome.error}")
    print(f"source exists in cache: {(cache_before / 'source.nii.gz').exists()}")

    # Now the user saves the project (documented workflow step 9 happens after import)
    from neuromap3d.core.project_manager import save_project

    target = work / "MyProject.nm3d"
    save_project(window.project, target)
    cache_after = window._cache_dir()
    print(f"cache after save   : {cache_after}")
    print(f"same cache? {cache_before == cache_after}")

    # The user now presses "Предобработка"
    source = cache_after / "source.nii.gz"
    print(f"preprocessing source present? {source.exists()}")
    if not source.exists():
        print("[BUG] after saving, the imported volume is no longer found "
              "-> the pipeline cannot continue")
        return 1

    app.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
