"""Find the referrer that keeps a closed MainWindow alive."""

from __future__ import annotations

import gc
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness import StableApp  # noqa: E402


def describe(obj) -> str:
    t = type(obj)
    name = getattr(obj, "__qualname__", None) or getattr(obj, "__name__", None)
    text = f"{t.__module__}.{t.__name__}"
    if name and name not in text:
        text += f" ({name})"
    return text


def main() -> int:
    app = StableApp()
    from neuromap3d.app.windows.main_window import MainWindow
    from neuromap3d.core.configuration import AppConfig

    window = MainWindow(AppConfig())
    window.show()
    app.pump(0.05)
    window.close()
    del window
    gc.collect()

    leaked = [o for o in gc.get_objects() if type(o).__name__ == "MainWindow"]
    print(f"leaked MainWindow objects: {len(leaked)}")
    if not leaked:
        print("[ok] nothing leaked")
        app.close()
        return 0

    target = leaked[0]
    print(f"\nreferrers of the leaked window ({len(gc.get_referrers(target))}):")
    for ref in gc.get_referrers(target):
        if ref is leaked or isinstance(ref, list) and ref is leaked:
            continue
        if isinstance(ref, list):
            desc = f"list[{len(ref)}] containing: {[describe(x) for x in ref[:4]]}"
        elif isinstance(ref, dict):
            keys = [k for k, v in ref.items() if v is target]
            desc = f"dict (keys pointing at target: {keys[:3]})"
        else:
            desc = describe(ref)
        # skip the frame of this very function
        if "probe_leak_referrer" in desc:
            continue
        print(f"  - {desc}")

    app.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
