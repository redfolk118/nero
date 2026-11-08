"""Stability of the background worker: cancelling, failures and crashes."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]


# -- module level helpers (they have to be picklable) ----------------------
def slow_function(seconds: float, progress=None):
    """Run for a while and report the progress."""
    for index in range(int(seconds * 10)):
        if progress is not None:
            progress(index / (seconds * 10), f"шаг {index}")
        time.sleep(0.1)
    return "готово"


def failing_function():
    """Always fail."""
    raise ValueError("ожидаемая ошибка")


def crashing_function():
    """Terminate the worker process without any message."""
    os._exit(7)


# ---------------------------------------------------------------------------
def test_failing_task_is_reported_as_an_error():
    from neuromap3d.core.task_runner import ProcessTask

    task = ProcessTask(failing_function).start()
    state = task.wait(timeout=60)
    task.join(2.0)

    assert state.status == "error"
    assert "ожидаемая ошибка" in state.error
    assert state.traceback


def test_crashed_worker_is_not_reported_as_a_cancellation():
    """A worker that dies without a message must be an error, not a cancel."""
    from neuromap3d.core.task_runner import ProcessTask

    task = ProcessTask(crashing_function).start()
    state = task.wait(timeout=60)
    task.join(2.0)

    assert state.status == "error", state.status
    assert "неожиданно" in state.error


def test_cancelled_task_keeps_the_cancellation_status():
    from neuromap3d.core.task_runner import ProcessTask

    task = ProcessTask(slow_function, 30.0).start()
    time.sleep(1.0)
    task.cancel()
    state = task.wait(timeout=30)
    task.join(2.0)

    assert state.status == "cancelled"
    assert "Отменено" in state.message


def test_finished_worker_process_is_reaped():
    """A finished worker must not stay in the process table as a zombie."""
    import multiprocessing

    from neuromap3d.core.task_runner import ProcessTask

    task = ProcessTask(slow_function, 0.2).start()
    state = task.wait(timeout=60)
    task.join(2.0)
    assert state.status == "done"

    for _ in range(50):
        if not [p for p in multiprocessing.active_children() if p.is_alive()]:
            break
        time.sleep(0.1)
    alive = [p for p in multiprocessing.active_children() if p.is_alive()]
    assert alive == [], f"worker processes are still alive: {alive}"


# ---------------------------------------------------------------------------
def test_cancelling_a_task_does_not_open_an_error_dialog(window, qt_app, dialog_guard):
    """A cancellation is not an error and must not be reported as one."""
    window._run_task("долгая", slow_function, (30.0,), lambda result: None)
    worker = window._worker
    time.sleep(1.0)
    worker.cancel()

    deadline = time.monotonic() + 30
    while worker.isRunning() and time.monotonic() < deadline:
        qt_app.processEvents()
        time.sleep(0.05)

    for _ in range(50):
        qt_app.processEvents()
        time.sleep(0.01)

    assert dialog_guard.dialogs == [], f"unexpected dialogs: {dialog_guard.dialogs}"


def test_a_second_task_is_refused_while_one_is_running(window, qt_app, dialog_guard):
    window._run_task("первая", slow_function, (10.0,), lambda result: None)
    first = window._worker
    time.sleep(0.5)
    window._run_task("вторая", slow_function, (1.0,), lambda result: None)
    for _ in range(50):
        qt_app.processEvents()
        time.sleep(0.01)
    assert window._worker is first

    first.cancel()
    first.wait(5000)

    messages = " ".join(text for _, text in dialog_guard.dialogs)
    assert "Дождитесь" in messages, f"unexpected dialogs: {dialog_guard.dialogs}"


def test_the_cancel_button_stops_the_task(window, qt_app, dialog_guard):
    """The user has to be able to stop a running task."""
    assert not window.study_panel.cancel_button.isEnabled()

    window._run_task("долгая", slow_function, (30.0,), lambda result: None)
    worker = window._worker
    qt_app.processEvents()

    assert window.study_panel.cancel_button.isEnabled(), (
        "the cancel button is not available while a task runs"
    )
    # The other buttons have to be blocked while the task runs.
    assert not window.study_panel.preprocess_button.isEnabled()

    window.study_panel.cancel_button.click()

    deadline = time.monotonic() + 30
    while worker.isRunning() and time.monotonic() < deadline:
        qt_app.processEvents()
        time.sleep(0.05)
    for _ in range(50):
        qt_app.processEvents()
        time.sleep(0.01)

    assert not worker.isRunning()
    assert dialog_guard.dialogs == [], f"unexpected dialogs: {dialog_guard.dialogs}"
    assert not window.study_panel.cancel_button.isEnabled()


def test_closing_the_window_stops_the_worker(window):
    window._run_task("долгая", slow_function, (30.0,), lambda result: None)
    worker = window._worker
    time.sleep(0.8)

    window.close()

    assert not worker.isRunning()


def test_quitting_during_a_task_does_not_abort_the_process(tmp_path):
    """Cmd+Q while a task runs must not abort the process.

    The check runs in a separate process because the failure mode is an
    abort (SIGABRT) of the whole application.
    """
    script = tmp_path / "quit_during_task.py"
    script.write_text(
        "\n".join(
            [
                "import os, sys",
                f"sys.path.insert(0, {str(_ROOT / 'src')!r})",
                "os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')",
                "from PySide6.QtCore import QTimer",
                "from neuromap3d.app.application import NeuroMapApplication",
                "from neuromap3d.app.windows.main_window import _Worker",
                "import time",
                "",
                "def slow(seconds, progress=None):",
                "    for i in range(int(seconds * 10)):",
                "        time.sleep(0.1)",
                "    return 'done'",
                "",
                "app = NeuroMapApplication([])",
                "window = app.main_window",
                "window.show()",
                "window._run_task('slow', slow, (30.0,), lambda r: None)",
                "QTimer.singleShot(1500, app.quit)",
                "app.exec()",
                "print('clean exit')",
            ]
        ),
        encoding="utf-8",
    )

    env = dict(os.environ)
    env["PYTHONPATH"] = str(_ROOT / "src")
    completed = subprocess.run(
        [sys.executable, str(script)],
        capture_output=True,
        text=True,
        env=env,
        timeout=180,
    )

    assert completed.returncode == 0, (
        f"the application aborted with code {completed.returncode}\n"
        f"{completed.stdout}\n{completed.stderr}"
    )
    assert "clean exit" in completed.stdout
