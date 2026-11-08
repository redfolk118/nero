"""Tests of the background task runner (processing in a separate process)."""

from __future__ import annotations

import time

from neuromap3d.core.task_runner import ProcessTask, run_process_task


def _simple(value: int) -> int:
    """Multiply the value by two (module level, so it can be pickled)."""
    return value * 2


def _with_progress(value: int, progress=None) -> int:
    if progress is not None:
        progress(0.5, "половина")
    return value + 1


def _failing() -> None:
    raise RuntimeError("искусственная ошибка")


def _sleepy(progress=None) -> bool:
    """Sleep long enough to be cancelled."""
    time.sleep(30)
    return True


def test_task_returns_result():
    task = ProcessTask(_simple, 21).start()
    state = task.wait(timeout=60)
    task.join(2)
    assert state.status == "done"
    assert state.result == 42


def test_progress_messages_are_delivered():
    task = ProcessTask(_with_progress, 1).start()
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        state = task.poll()
        if state.status in {"done", "error", "cancelled"}:
            break
        time.sleep(0.05)
    task.join(2)
    assert any(message == "половина" for _, message in task.messages)


def test_errors_are_reported():
    task = ProcessTask(_failing).start()
    state = task.wait(timeout=60)
    task.join(2)
    assert state.status == "error"
    assert "искусственная ошибка" in state.error


def test_run_process_task_helper():
    assert run_process_task(_simple, 5) == 10


def test_can_be_cancelled():
    task = ProcessTask(_sleepy).start()
    time.sleep(0.5)
    task.cancel()
    state = task.wait(timeout=30)
    assert state.status in {"cancelled", "error"}
