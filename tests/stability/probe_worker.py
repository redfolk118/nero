"""Probe: worker lifecycle — cancel, double start, close during a running task."""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness import StableApp  # noqa: E402

WORK = Path("/tmp/neuromap_worker_probe")


def slow_task(seconds: float, progress=None):
    """A picklable module level function that runs for a while."""
    import time as _time

    for i in range(int(seconds * 10)):
        if progress is not None:
            progress(i / (seconds * 10), f"шаг {i}")
        _time.sleep(0.1)
    return "готово"


def main() -> int:
    app = StableApp()
    window = app.make_window()
    problems = []

    # -- 1. cancel a running task ------------------------------------
    print("== cancel ==", flush=True)
    window._run_task("slow", slow_task, (5.0,), lambda r: None)
    worker = window._worker
    time.sleep(1.0)
    worker.cancel()
    deadline = time.monotonic() + 20
    while worker.isRunning() and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.05)
    app.pump(0.5)
    print(f"worker running after cancel: {worker.isRunning()}", flush=True)
    print(f"dialogs shown: {app.guard.dialogs}", flush=True)
    if app.guard.dialogs:
        problems.append(
            f"cancelling a task opened a dialog: {app.guard.titles()}"
        )

    # after a cancel the app must still accept new tasks
    app.pump(0.2)
    window._run_task("quick", slow_task, (0.2,), lambda r: None)
    deadline = time.monotonic() + 30
    while window._worker.isRunning() and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.05)
    app.pump(0.3)
    print("new task after cancel: ok", flush=True)

    # -- 2. starting a second task while one runs --------------------
    print("== concurrent start ==", flush=True)
    window._run_task("slow2", slow_task, (4.0,), lambda r: None)
    worker2 = window._worker
    before = len(app.guard.dialogs)
    window._run_task("should be refused", slow_task, (1.0,), lambda r: None)
    app.pump(0.5)
    new_dialogs = app.guard.dialogs[before:]
    print(f"dialogs for the refused task: {new_dialogs}", flush=True)
    if not new_dialogs:
        problems.append("a second task was started while another one was running")
    if window._worker is not worker2:
        problems.append("the running worker was replaced by the refused task")

    # cancel and clean up
    worker2.cancel()
    deadline = time.monotonic() + 20
    while worker2.isRunning() and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.05)
    app.pump(0.3)

    # -- 3. closing the window while a task runs ---------------------
    print("== close during a task ==", flush=True)
    window._run_task("slow3", slow_task, (6.0,), lambda r: None)
    worker3 = window._worker
    time.sleep(0.8)
    t0 = time.monotonic()
    window.close()
    app.pump(0.5)
    print(f"close took {time.monotonic() - t0:.2f}s, worker running={worker3.isRunning()}", flush=True)
    if worker3.isRunning():
        problems.append("closing the window left the worker thread running")

    app.close()
    print(f"\nproblems: {problems}", flush=True)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
