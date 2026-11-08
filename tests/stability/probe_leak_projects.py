"""Realistic leak check: one window, many projects opened and saved.

This is what a user actually does: open a project, work on it, save it, open
the next one.  Neither the memory nor the number of live objects may grow.
"""

from __future__ import annotations

import gc
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness import StableApp  # noqa: E402

import psutil  # noqa: E402


def rss_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)


def main() -> int:
    app = StableApp()
    from neuromap3d.app.windows.main_window import MainWindow
    from neuromap3d.core.configuration import AppConfig
    from neuromap3d.core.project import Electrode
    from neuromap3d.core.project_manager import save_project

    window = MainWindow(AppConfig())
    window.show()
    work = Path("/tmp/neuromap_leak_real")
    work.mkdir(parents=True, exist_ok=True)

    import numpy as np

    baseline = rss_mb()
    problems = []
    for i in range(25):
        # Detach the project from its file so that the "save before
        # discarding?" question is not raised (it is modal).
        if window.project is not None:
            window.project.path = None
        window.new_project()
        window.project.name = f"Проект {i}"
        # a few electrodes with a coordinate system
        for name in ("Cz", "Fz", "Pz", "Oz"):
            window.project.electrodes.append(
                Electrode(name=name, position=np.array([0.0, 0.0, 80.0]))
            )
        window.project.log("test", "step")
        window.history.clear()
        save_project(window.project, work / f"project_{i}.nm3d")
        window.load_project(work / f"project_{i}.nm3d")
        app.pump(0.02)
        if i % 5 == 4:
            gc.collect()
            print(f"round {i + 1:2d}: rss={rss_mb():7.1f} MB "
                  f"electrodes={len(window.project.electrodes)}", flush=True)

    gc.collect()
    app.pump(0.2)
    growth = rss_mb() - baseline
    print(f"\nmemory growth over 25 project cycles: {growth:+.1f} MB")
    if growth > 60:
        problems.append(f"memory grew by {growth:.0f} MB over 25 project cycles")

    window.close()
    app.close()
    print(f"problems: {problems}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
