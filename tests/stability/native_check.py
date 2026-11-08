"""Start the application with the native Qt platform and report the result.

The script runs the real application (``NeuroMapApplication``), shows the main
window, processes the event loop for a few seconds and prints whether the
application responded.

It is executed in a separate process by ``test_vtk_view.py`` because the
native platform cannot be combined with the offscreen platform of the other
tests.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.pop("QT_QPA_PLATFORM", None)

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from PySide6.QtCore import QTimer  # noqa: E402


def main() -> int:
    from neuromap3d.app.application import NeuroMapApplication

    app = NeuroMapApplication([])
    window = app.main_window
    window.show()

    print(f"platform: {app.platformName()}", flush=True)
    print(f"3D view available: {window.viewer.available}", flush=True)
    if not window.viewer.available:
        print(f"3D view error: {window.viewer._render_error}", flush=True)
        print("RESULT: no 3d view")
        return 1

    ticks = {"count": 0}

    def _tick():
        ticks["count"] += 1
        app.processEvents()

    timer = QTimer()
    timer.timeout.connect(_tick)
    timer.start(100)

    QTimer.singleShot(3000, app.quit)
    app.exec()

    print(f"event loop ticks: {ticks['count']}", flush=True)
    if ticks["count"] < 5:
        print("RESULT: the event loop was blocked")
        return 1

    print("RESULT: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
