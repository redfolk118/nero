"""Is the growth a retained-object leak or just allocator behaviour?"""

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


def count(cls) -> int:
    return sum(1 for o in gc.get_objects() if type(o) is cls)


def main() -> int:
    app = StableApp()
    from neuromap3d.app.windows.main_window import MainWindow
    from neuromap3d.core.configuration import AppConfig
    from neuromap3d.editing.history import History

    def snapshot(tag):
        gc.collect()
        print(
            f"{tag:<24} MainWindow={count(MainWindow):3d} History={count(History):3d} "
            f"rss={rss_mb():7.1f} MB",
            flush=True,
        )

    snapshot("start")
    for i in range(10):
        window = MainWindow(AppConfig())
        window.show()
        app.pump(0.02)
        window.close()
        del window
        gc.collect()
        app.pump(0.02)
        if (i + 1) % 3 == 0:
            snapshot(f"after {i + 1} windows")

    print("\n-- with explicit C++ deletion --", flush=True)
    for i in range(6):
        window = MainWindow(AppConfig())
        window.show()
        app.pump(0.02)
        window.close()
        window.deleteLater()
        del window
        gc.collect()
        app.processEvents()
        app.pump(0.02)
        if (i + 1) % 3 == 0:
            snapshot(f"after {i + 1} windows")

    app.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
