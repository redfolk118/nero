"""Soak test: repeated use must not leak memory, processes or threads."""

from __future__ import annotations

import gc
import os
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness import StableApp, make_phantom, run_task  # noqa: E402

import psutil  # noqa: E402


def rss_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)


def child_processes() -> list[str]:
    """The worker processes that are still alive.

    The multiprocessing resource tracker is a helper of the standard library
    that lives as long as the parent process and is not a leak.
    """
    out = []
    for proc in psutil.Process(os.getpid()).children(recursive=True):
        try:
            cmdline = " ".join(proc.cmdline())
        except psutil.Error:
            continue
        if "resource_tracker" in cmdline:
            continue
        out.append(f"{proc.name()} {proc.status()}")
    return out


def main() -> int:
    app = StableApp()
    problems = []

    # -- 1. repeated window creation ---------------------------------
    print("== repeated window creation ==", flush=True)
    # Warm up: the first window loads VTK, SimpleITK and friends, which costs
    # a few hundred megabytes once and is not a leak.
    warm = app.make_window()
    warm.close()
    del warm
    gc.collect()
    app.pump(0.2)

    baseline_threads = threading.active_count()
    baseline_rss = rss_mb()
    for i in range(12):
        window = app.make_window()
        window.new_project()
        app.pump(0.05)
        window.close()
        app.pump(0.05)
        del window
        gc.collect()
    app.pump(0.3)
    gc.collect()
    threads_after = threading.active_count()
    rss_after = rss_mb()
    print(f"threads {baseline_threads} -> {threads_after}", flush=True)
    print(f"rss {baseline_rss:.1f} MB -> {rss_after:.1f} MB", flush=True)
    if threads_after > baseline_threads + 2:
        problems.append(f"threads leaked: {baseline_threads} -> {threads_after}")
    if rss_after > baseline_rss + 150:
        problems.append(f"memory grew by {rss_after - baseline_rss:.0f} MB")

    # -- 2. repeated pipeline runs -----------------------------------
    print("\n== repeated pipeline runs ==", flush=True)
    work = Path("/tmp/neuromap_soak")
    work.mkdir(parents=True, exist_ok=True)
    phantom = work / "phantom.nii.gz"
    if not phantom.exists():
        import SimpleITK as sitk

        sitk.WriteImage(make_phantom(4.0), str(phantom), True)

    from neuromap3d.mri.pipeline import run_import, run_reconstruction, run_segmentation

    window = app.make_window()
    window.new_project()
    cache = window._cache_dir()
    baseline_rss = rss_mb()
    baseline_threads = threading.active_count()

    for i in range(5):
        outcome = run_task(window, "import", run_import, (str(phantom), str(cache), None),
                           window._on_import_done, timeout=120)
        if outcome.failed:
            problems.append(f"import #{i} failed: {outcome.error}")
            break
        outcome = run_task(window, "segment", run_segmentation,
                           (str(cache / "source.nii.gz"), str(cache), {"denoise": False, "brain_extraction_mode": "legacy"}),
                           window._on_segmentation_done, timeout=180)
        if outcome.failed:
            problems.append(f"segmentation #{i} failed: {outcome.error}")
            break
        outcome = run_task(window, "reconstruct", run_reconstruction,
                           (str(cache / "source.nii.gz"), str(cache), {"denoise": False, "brain_extraction_mode": "legacy"}),
                           window._on_reconstruction_done, timeout=180)
        if outcome.failed:
            problems.append(f"reconstruction #{i} failed: {outcome.error}")
            break
        print(f"  round {i + 1}: surfaces={len(window.surfaces)}", flush=True)

    time.sleep(1.0)
    gc.collect()
    app.pump(0.5)
    rss_after = rss_mb()
    threads_after = threading.active_count()
    leftover = child_processes()
    print(f"rss {baseline_rss:.1f} MB -> {rss_after:.1f} MB", flush=True)
    print(f"threads {baseline_threads} -> {threads_after}", flush=True)
    print(f"leftover child processes: {leftover}", flush=True)
    if leftover:
        problems.append(f"child processes were left behind: {leftover}")
    if threads_after > baseline_threads + 2:
        problems.append(f"threads leaked during the pipeline: {baseline_threads} -> {threads_after}")
    if rss_after > baseline_rss + 400:
        problems.append(f"memory grew by {rss_after - baseline_rss:.0f} MB during the pipeline")

    window.close()
    app.close()
    print(f"\nproblems: {problems}", flush=True)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
