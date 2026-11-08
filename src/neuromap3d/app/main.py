"""Entry point of the NeuroMap 3D application.

Run with::

    python -m neuromap3d.app.main
"""

from __future__ import annotations

import sys


def main(argv: list[str] | None = None) -> int:
    """Start the application."""
    from .application import NeuroMapApplication

    app = NeuroMapApplication(argv if argv is not None else sys.argv)
    app.main_window.show()
    try:
        return app.exec()
    finally:
        # The worker thread must not be running when the objects are
        # destroyed, otherwise Qt aborts the process.
        app.main_window.shutdown()
        app.save_config()


if __name__ == "__main__":
    sys.exit(main())
