"""Launch the real application entry point and observe its process behaviour."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PY = str(ROOT / ".venv" / "bin" / "python")


def children(pid: int) -> list[int]:
    out = subprocess.run(
        ["ps", "-o", "pid=,ppid=,command=", "-ax"],
        capture_output=True, text=True,
    ).stdout
    result = []
    for line in out.splitlines():
        parts = line.split(None, 2)
        if len(parts) < 3:
            continue
        try:
            ppid = int(parts[1])
        except ValueError:
            continue
        if ppid == pid:
            result.append(int(parts[0]))
    return result


def main() -> int:
    env = dict(os.environ)
    env["QT_QPA_PLATFORM"] = "offscreen"
    env["HOME"] = str(ROOT / ".stability_home")
    env["XDG_DATA_HOME"] = str(ROOT / ".stability_home" / "data")
    env["XDG_CONFIG_HOME"] = str(ROOT / ".stability_home" / "config")

    for label, cmd in (
        ("python -m neuromap3d.app.main", [PY, "-m", "neuromap3d.app.main"]),
        ("console script neuromap3d", [str(ROOT / ".venv" / "bin" / "neuromap3d")]),
    ):
        print(f"\n=== {label} ===", flush=True)
        proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True)
        time.sleep(6.0)
        alive = proc.poll() is None
        kids = children(proc.pid)
        print(f"alive after 6s: {alive}  pid={proc.pid}  children={kids}", flush=True)
        if not alive:
            out = proc.stdout.read()
            print(f"EXITED early rc={proc.returncode}\n{out}", flush=True)
            print("[FAIL] application terminated unexpectedly", flush=True)
            return 1
        if len(kids) > 0:
            print(f"[FAIL] unexpected child processes: {kids}", flush=True)

        # Graceful shutdown via SIGTERM
        proc.terminate()
        try:
            proc.wait(timeout=10)
            print(f"[ok] terminated cleanly rc={proc.returncode}", flush=True)
        except subprocess.TimeoutExpired:
            print("[FAIL] did not exit after SIGTERM", flush=True)
            proc.kill()
            proc.wait()
            return 1
    print("\n[ok] entry points behave", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
