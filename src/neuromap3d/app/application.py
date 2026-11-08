"""Application object: holds the configuration and creates the main window."""

from __future__ import annotations

from PySide6.QtWidgets import QApplication

from ..core.configuration import AppConfig, load_config, save_config
from .windows.main_window import MainWindow

__all__ = ["NeuroMapApplication"]


class NeuroMapApplication(QApplication):
    """The Qt application of NeuroMap 3D."""

    def __init__(self, argv: list[str] | None = None) -> None:
        super().__init__(argv)
        self.setApplicationName("NeuroMap 3D")
        self.setOrganizationName("NeuroMap")
        self.setApplicationVersion("1.0.0")

        self.config: AppConfig = load_config()
        self.main_window = MainWindow(self.config)
        # ``QApplication.quit()`` (the Cmd+Q path on macOS) leaves the event
        # loop without closing the windows, so ``closeEvent`` is never called.
        # The background worker has to be stopped explicitly, otherwise Qt
        # aborts the process because a running thread is destroyed.
        self.aboutToQuit.connect(self._shutdown)

    def _shutdown(self) -> None:
        """Stop the background worker before the application terminates."""
        try:
            self.main_window.shutdown()
        except Exception:  # noqa: BLE001 - the application is going down anyway
            pass

    def save_config(self) -> None:
        """Persist the user configuration."""
        try:
            save_config(self.config)
        except OSError:
            pass
