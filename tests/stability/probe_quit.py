"""Probe: what happens when the application quits while a task is running?

``QApplication.quit()`` (the macOS Cmd+Q path) leaves the event loop without
closing the windows, so ``MainWindow.closeEvent`` never runs.  The worker
QThread is then destroyed while it is still running, which aborts the process.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def slow_task(seconds: float, progress=None):
    import time as _time

    for i in range(int(seconds * 10)):
        if progress is not None:
            progress(i / (seconds * 10), f"шаг {i}")
        _time.sleep(0.1)
    return "готово"


def main() -> int:
    from PySide6.QtCore import QTimer

    from neuromap3d.app.application import NeuroMapApplication

    app = NeuroMapApplication([])
    window = app.main_window
    window.show()
    window._run_task("slow", slow_task, (30.0,), lambda r: None)
    worker = window._worker

    def _quit_soon():
        print(f"worker running at quit time: {worker.isRunning()}", flush=True)
        app.quit()

    # Quit while the task is running, exactly like Cmd+Q does.
    QTimer.singleShot(1500, _quit_soon)
    rc = app.exec()
    print(f"event loop finished with rc={rc}", flush=True)
    # Deliberately skip window.close() so closeEvent does not run: the
    # application must still shut down cleanly through aboutToQuit.
    print("returning from main()", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
