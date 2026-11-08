"""Execution of heavy processing steps outside of the GUI thread.

The specification requires that long running MRI processing never blocks the
interface and that the user can cancel it.  This module runs a picklable
function in a separate *process*, streams progress messages back to the
parent and supports cooperative cancellation.

Usage::

    task = ProcessTask(my_module_level_function, args)
    task.start()
    task.poll()            # -> (progress, message, status)
    task.cancel()
    task.result            # available once status == "done"
"""

from __future__ import annotations

import multiprocessing as mp
import traceback
from dataclasses import dataclass
from typing import Any, Callable

__all__ = ["ProcessTask", "TaskResult", "run_process_task"]

@dataclass
class TaskResult:
    """Outcome of a background task."""

    status: str = "pending"  # pending | running | done | error | cancelled
    progress: float = 0.0
    message: str = ""
    result: Any = None
    error: str = ""
    traceback: str = ""


def _process_entry(func, args, kwargs, conn) -> None:  # pragma: no cover - subprocess
    """Child process entry point."""
    try:
        def progress(value: float, message: str = "") -> None:
            conn.send(("progress", float(value), str(message)))

        kwargs = dict(kwargs)
        if _accepts_progress(func):
            kwargs["progress"] = progress
        result = func(*args, **kwargs)
        conn.send(("result", result))
    except _Cancelled:
        conn.send(("cancelled", None))
    except Exception as exc:  # noqa: BLE001 - report any failure to the parent
        conn.send(("error", f"{exc}", traceback.format_exc()))
    finally:
        conn.close()


def _accepts_progress(func) -> bool:
    """True when the function can receive the ``progress`` callback."""
    import inspect

    try:
        parameters = inspect.signature(func).parameters
    except (TypeError, ValueError):  # pragma: no cover - builtins
        return False
    if "progress" in parameters:
        return True
    return any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values())


class _Cancelled(Exception):
    """Raised inside the worker when the task is cancelled."""


class ProcessTask:
    """A function executed in a separate process."""

    def __init__(self, func: Callable[..., Any], *args, **kwargs) -> None:
        self.func = func
        self.args = args
        self.kwargs = kwargs
        self.state = TaskResult()
        self.messages: list[tuple[float, str]] = []
        self._process: mp.process.BaseProcess | None = None
        self._conn = None

    # -- lifecycle ------------------------------------------------------
    def start(self) -> "ProcessTask":
        ctx = mp.get_context(_start_method())
        recv_conn, send_conn = ctx.Pipe(duplex=False)
        self._conn = recv_conn
        self._process = ctx.Process(
            target=_process_entry,
            args=(self.func, self.args, self.kwargs, send_conn),
            daemon=True,
        )
        self._process.start()
        # The parent keeps only the reading end; closing the writing end
        # signals the end of the messages when the child finishes.
        send_conn.close()
        self.state.status = "running"
        self.state.message = "Запуск обработки…"
        return self

    def cancel(self) -> None:
        """Request cancellation of the running task.

        The worker process is asked to stop with SIGTERM and, if it does not
        react, killed.  The process is reaped afterwards so that no zombie is
        left behind.
        """
        # The status is set *before* the process is stopped: the polling loop
        # runs in another thread and would otherwise notice the dead process
        # and report a cancellation as an error.
        self.state.status = "cancelled"
        self.state.message = "Отменено"
        process = self._process
        if process is None or not process.is_alive():
            return
        process.terminate()
        process.join(3.0)
        if process.is_alive():
            # The worker ignores SIGTERM: kill it, otherwise the parent would
            # wait forever.
            process.kill()
            process.join(3.0)

    def poll(self) -> TaskResult:
        """Read pending progress/result messages (non blocking)."""
        if self._conn is None:
            return self.state
        while self._conn.poll():
            try:
                message = self._conn.recv()
            except (EOFError, OSError):
                break
            kind = message[0]
            if kind == "progress":
                if self.state.status != "cancelled":
                    # A cancelled task keeps its own message.
                    self.state.progress = message[1]
                    self.state.message = message[2]
                self.messages.append((message[1], message[2]))
            elif kind == "result":
                self.state.status = "done"
                self.state.progress = 1.0
                self.state.result = message[1]
                self.state.message = "Готово"
            elif kind == "error":
                self.state.status = "error"
                self.state.error = message[1]
                self.state.traceback = message[2]
                self.state.message = f"Ошибка: {message[1]}"
            elif kind == "cancelled":
                self.state.status = "cancelled"
                self.state.message = "Отменено"
        if self.state.status == "running" and self._process is not None:
            if not self._process.is_alive():
                # The worker ended without sending a result.  This is a crash
                # (segfault, out of memory, ...) and must not be reported as a
                # regular cancellation, otherwise the failure stays invisible.
                exitcode = self._process.exitcode
                self.state.status = "error"
                self.state.error = (
                    f"Процесс обработки завершился неожиданно (код {exitcode})"
                )
                self.state.message = f"Ошибка: {self.state.error}"
        if self.state.status in {"done", "error", "cancelled"}:
            self._reap()
        return self.state

    def _reap(self) -> None:
        """Collect the finished worker process.

        Without this the process stays in the process table of the operating
        system as a zombie until the parent process terminates.
        """
        process = self._process
        if process is None:
            return
        try:
            process.join(1.0)
        except (AssertionError, ValueError):  # pragma: no cover - not started
            pass

    def wait(self, timeout: float | None = None) -> TaskResult:
        """Block until the task finished (mainly used in tests/CLI)."""
        import time

        start = time.monotonic()
        while True:
            state = self.poll()
            if state.status in {"done", "error", "cancelled"}:
                return state
            if timeout is not None and time.monotonic() - start > timeout:
                raise TimeoutError("task did not finish in time")
            time.sleep(0.05)

    def join(self, timeout: float | None = None) -> None:
        if self._process is not None:
            self._process.join(timeout)


def run_process_task(func: Callable[..., Any], *args, **kwargs) -> Any:
    """Run ``func`` in a worker process and return its result.

    The function must accept a ``progress`` keyword argument.
    """
    task = ProcessTask(func, *args, **kwargs).start()
    state = task.wait()
    task.join(1.0)
    if state.status == "error":
        raise RuntimeError(state.error)
    if state.status == "cancelled":
        raise RuntimeError("task cancelled")
    return state.result


def _start_method() -> str:
    """Choose the start method for the worker processes.

    ``spawn`` is used because it is the only safe method for a graphical
    application: the child never inherits the state of the parent process
    (no duplicated windows or OpenGL contexts) and the ``__main__`` module is
    imported under the name ``__mp_main__``, so the usual
    ``if __name__ == "__main__"`` guard prevents the application from being
    started a second time.
    """
    import multiprocessing as mp

    available = mp.get_all_start_methods()
    return "spawn" if "spawn" in available else ("fork" if "fork" in available else "spawn")
