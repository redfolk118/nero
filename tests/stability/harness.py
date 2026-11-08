"""Helpers for the stability test-suite.

The helpers drive the *real* GUI code path (QThread + ``ProcessTask``) instead
of calling the pipeline functions directly, because the subprocess boundary is
the most failure-prone part of the application.
"""

from __future__ import annotations

import os
import sys
import time
import traceback
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QElapsedTimer, QTimer  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

__all__ = [
    "TaskOutcome",
    "StableApp",
    "ModalDialogGuard",
    "run_task",
    "make_phantom",
    "isolate_user_data",
]


def isolate_user_data(root: str | Path) -> Path:
    """Redirect the user data of the application into ``root``.

    The scripts in this directory use it so that they never touch the
    configuration of a real installation.  The pytest fixtures do the same
    thing, but only after the modules have been imported.
    """
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    os.environ["HOME"] = str(root)
    os.environ["XDG_DATA_HOME"] = str(root / "data")
    os.environ["XDG_CONFIG_HOME"] = str(root / "config")
    os.environ["APPDATA"] = str(root / "appdata")
    return root


class TaskOutcome:
    """Result of a GUI task executed through the real worker thread."""

    def __init__(self) -> None:
        self.finished = False
        self.failed = False
        self.error = ""
        self.result = None
        self.progress_updates = 0
        self.messages: list[str] = []

    def __repr__(self) -> str:  # pragma: no cover - debugging helper
        return (
            f"TaskOutcome(finished={self.finished}, failed={self.failed}, "
            f"error={self.error!r}, progress_updates={self.progress_updates})"
        )


def run_task(window, title: str, func, args, on_done, timeout: float = 600.0) -> TaskOutcome:
    """Run ``func`` through the main window's worker thread and wait for it.

    The Qt event loop is kept spinning while the worker runs, exactly like the
    real application does.  A timeout is enforced so a hang is reported instead
    of blocking the suite forever.
    """
    outcome = TaskOutcome()
    app = QApplication.instance()

    def _on_done(result):
        outcome.result = result
        outcome.finished = True

    def _on_failed(message):
        outcome.failed = True
        outcome.error = str(message)
        outcome.finished = True

    def _on_progress(value, message):
        outcome.progress_updates += 1
        outcome.messages.append(str(message))

    window._run_task(title, func, args, on_done)
    worker = window._worker
    worker.completed.connect(_on_done)
    worker.failed.connect(_on_failed)
    worker.progress.connect(_on_progress)

    timer = QElapsedTimer()
    timer.start()
    while not outcome.finished and timer.elapsed() < timeout * 1000:
        app.processEvents()
        if worker.isRunning() is False and not outcome.finished:
            # The worker thread ended; give the queued signals a chance to
            # be delivered before declaring a failure.
            for _ in range(50):
                app.processEvents()
                time.sleep(0.01)
                if outcome.finished:
                    break
            if not outcome.finished:
                outcome.failed = True
                outcome.error = "worker finished without emitting a result"
                break
        time.sleep(0.01)

    if not outcome.finished:
        outcome.failed = True
        outcome.error = f"timeout after {timeout}s"
        worker.cancel()
        worker.wait(5000)

    # Let the queued signals settle.
    for _ in range(20):
        app.processEvents()
        time.sleep(0.01)
    return outcome


class ModalDialogGuard:
    """Records modal dialogs and closes them automatically.

    A modal dialog blocks the event loop until it is answered.  In a
    headless test nobody can answer it, so the guard closes every dialog that
    appears and remembers its content.  It also proves whether a dialog was
    shown at all, which is what the error paths are judged by.
    """

    def __init__(self) -> None:
        self.dialogs: list[tuple[str, str]] = []
        self._timer = None

    def start(self) -> "ModalDialogGuard":
        self._timer = QTimer()
        self._timer.setInterval(50)
        self._timer.timeout.connect(self._dismiss)
        self._timer.start()
        return self

    def _dismiss(self) -> None:
        app = QApplication.instance()
        if app is None:
            return
        widget = app.activeModalWidget()
        if widget is None:
            return
        title = widget.windowTitle()
        texts = []
        try:
            from PySide6.QtWidgets import QLabel

            texts = [l.text() for l in widget.findChildren(QLabel)]
        except Exception:  # noqa: BLE001
            texts = []
        self.dialogs.append((title, " | ".join(t for t in texts if t)))
        widget.close()

    def stop(self) -> None:
        if self._timer is not None:
            self._timer.stop()
            self._timer = None

    def titles(self) -> list[str]:
        return [t for t, _ in self.dialogs]


class StableApp:
    """Creates the Qt application and the main window once."""

    def __init__(self) -> None:
        self.app = QApplication.instance() or QApplication([])
        self.window = None
        self.exceptions: list[str] = []
        self.guard = ModalDialogGuard().start()

    def make_window(self):
        from neuromap3d.app.windows.main_window import MainWindow
        from neuromap3d.core.configuration import AppConfig

        self.window = MainWindow(AppConfig())
        return self.window

    def pump(self, seconds: float = 0.2) -> None:
        """Spin the event loop for a while."""
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(0.005)

    def processEvents(self) -> None:
        """Process pending Qt events once."""
        self.app.processEvents()

    def close(self) -> None:
        if self.window is not None:
            try:
                self.window.close()
            except Exception:  # noqa: BLE001
                self.exceptions.append(traceback.format_exc())
            self.window = None
        self.guard.stop()
        self.app.processEvents()


def make_phantom(spacing: float = 3.0):
    """Create a small synthetic head volume (smaller = faster tests)."""
    import numpy as np
    import SimpleITK as sitk

    bounds = (110.0, 120.0, 115.0)
    axes = [
        np.arange(-bounds[0], bounds[0] + spacing / 2, spacing),
        np.arange(-bounds[1], bounds[1] + spacing / 2, spacing),
        np.arange(-bounds[2], bounds[2] + spacing / 2, spacing),
    ]
    grid = np.meshgrid(*axes, indexing="ij")
    head_axes = (75.0, 95.0, 90.0)
    brain_axes = (58.0, 72.0, 60.0)

    def ell(axes_):
        x, y, z = grid
        return (x / axes_[0]) ** 2 + (y / axes_[1]) ** 2 + (z / axes_[2]) ** 2

    head = ell(head_axes)
    brain = ell(brain_axes)

    volume = np.full(head.shape, 0.04, dtype=np.float32)
    volume[head <= 1.0] = 0.55
    volume[(head > 0.88) & (head <= 0.97) & (brain > 1.0)] = 0.12
    volume[brain <= 1.0] = 0.78
    volume[ell(tuple(a * 0.75 for a in brain_axes)) <= 1.0] = 0.88
    rng = np.random.default_rng(42)
    volume += rng.normal(0.0, 0.012, volume.shape).astype(np.float32)

    array = np.transpose(volume, (2, 1, 0)).astype(np.float32)
    image = sitk.GetImageFromArray(array)
    image.SetSpacing((spacing, spacing, spacing))
    image.SetDirection((1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))
    image.SetOrigin((-bounds[0], -bounds[1], -bounds[2]))
    return image


if __name__ == "__main__":  # pragma: no cover
    print("harness module; run the stability tests instead", file=sys.stderr)
