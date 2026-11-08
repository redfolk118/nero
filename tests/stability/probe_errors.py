"""Probe: how does the application react to broken inputs?"""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness import StableApp, run_task  # noqa: E402


def main() -> int:
    app = StableApp()
    window = app.make_window()
    window.new_project()
    work = Path("/tmp/neuromap_error_probe")
    work.mkdir(parents=True, exist_ok=True)

    from neuromap3d.mri.pipeline import run_import, run_preprocessing

    problems = []

    cases = {
        "empty file": lambda p: p.write_bytes(b""),
        "garbage bytes": lambda p: p.write_bytes(os_urandom(4096)),
        "text file": lambda p: p.write_text("this is not an image at all\n" * 10),
        "truncated gzip": lambda p: p.write_bytes(b"\x1f\x8b\x08\x00" + b"\x00" * 200),
    }
    for label, maker in cases.items():
        target = work / f"{label.replace(' ', '_')}.nii.gz"
        maker(target)
        cache = window._cache_dir()
        outcome = run_task(window, label, run_import, (str(target), str(cache), None),
                           window._on_import_done, timeout=60)
        status = "handled" if outcome.failed else "ok"
        print(f"[{status}] import {label!r}: failed={outcome.failed} error={outcome.error!r}")
        if not outcome.failed:
            problems.append(f"import of {label} silently succeeded")

    # A directory that contains no DICOM files at all
    empty_dir = work / "empty_dicom"
    empty_dir.mkdir(exist_ok=True)
    (empty_dir / "readme.txt").write_text("not dicom")
    outcome = run_task(window, "empty dir", run_import, (str(empty_dir), str(window._cache_dir()), None),
                       window._on_import_done, timeout=60)
    print(f"[{'handled' if outcome.failed else 'ok'}] import empty dir: failed={outcome.failed} error={outcome.error!r}")
    if not outcome.failed:
        problems.append("import of a non-DICOM directory silently succeeded")

    # Preprocessing of a file that is not a volume
    broken = work / "broken.nii.gz"
    broken.write_bytes(b"not a nifti")
    outcome = run_task(window, "preprocess broken",
                       run_preprocessing, (str(broken), str(window._cache_dir()), {}),
                       window._on_preprocess_done, timeout=60)
    print(f"[{'handled' if outcome.failed else 'ok'}] preprocess broken: failed={outcome.failed} error={outcome.error!r}")
    if not outcome.failed:
        problems.append("preprocessing of a broken file silently succeeded")

    # Opening a corrupted project archive
    corrupt = work / "corrupt.nm3d"
    corrupt.write_bytes(b"PK\x03\x04 garbage that is not a zip")
    from neuromap3d.core.project_manager import open_project

    try:
        open_project(corrupt)
        problems.append("opening a corrupted archive did not raise")
        print("[FAIL] corrupted archive did not raise")
    except Exception as exc:
        print(f"[ok] corrupted archive raises {type(exc).__name__}: {exc}")

    # Opening a zip without project.json
    empty_zip = work / "empty.nm3d"
    with zipfile.ZipFile(empty_zip, "w") as z:
        z.writestr("hello.txt", "hi")
    try:
        open_project(empty_zip)
        problems.append("opening an archive without project.json did not raise")
        print("[FAIL] archive without project.json did not raise")
    except Exception as exc:
        print(f"[ok] archive without project.json raises {type(exc).__name__}: {exc}")

    # A project.json with invalid JSON inside a valid zip
    bad_json = work / "badjson.nm3d"
    with zipfile.ZipFile(bad_json, "w") as z:
        z.writestr("project.json", "{not valid json")
    try:
        open_project(bad_json)
        problems.append("opening an archive with invalid JSON did not raise")
        print("[FAIL] invalid JSON did not raise")
    except Exception as exc:
        print(f"[ok] invalid JSON raises {type(exc).__name__}: {exc}")

    app.close()
    print(f"\nproblems: {problems}")
    return 1 if problems else 0


def os_urandom(n: int) -> bytes:
    import os

    return os.urandom(n)


if __name__ == "__main__":
    sys.exit(main())
