"""Run a segmentation executable and stream its output from a persistent log."""

from __future__ import annotations

import os
import signal
import subprocess
import threading
import time


def run_logged(command, work, log_path, environment, timeout_s, progress=None):
    grouped = os.name == "posix"
    handle_term = grouped and threading.current_thread() is threading.main_thread()

    def cancel(_signum, _frame):
        raise SystemExit(1)

    previous = signal.signal(signal.SIGTERM, cancel) if handle_term else None
    try:
        with log_path.open("wb") as writer, log_path.open("rb") as reader, subprocess.Popen(
            command, cwd=work, env=environment, stdin=subprocess.DEVNULL,
            stdout=writer, stderr=subprocess.STDOUT, start_new_session=grouped,
        ) as process:
            start = time.monotonic()

            def report_output():
                if progress:
                    for line in reader.read().decode("utf-8", errors="replace").splitlines():
                        if line.strip():
                            progress(line.strip())

            try:
                while process.poll() is None:
                    report_output()
                    if time.monotonic() - start >= timeout_s:
                        raise subprocess.TimeoutExpired(command, timeout_s)
                    time.sleep(0.25)
                report_output()
                return process.returncode
            finally:
                if process.poll() is None:
                    if grouped:
                        try:
                            os.killpg(process.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                    else:
                        process.kill()
    finally:
        if handle_term:
            signal.signal(signal.SIGTERM, previous)


def log_tail(path, size=2400):
    with path.open("rb") as log:
        log.seek(max(0, path.stat().st_size - size))
        return log.read().decode("utf-8", errors="replace").strip()
