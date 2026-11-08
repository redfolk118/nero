"""Shared fixtures of the stability test-suite.

The stability tests drive the real user interface: they create the main
window, run the processing pipeline in the background worker and inspect the
result.  They therefore need the offscreen Qt platform and an isolated user
directory, so that the tests never touch the configuration of a real
installation.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))


@pytest.fixture(scope="session", autouse=True)
def isolated_user_data(tmp_path_factory):
    """Redirect the user data of the application into a temporary directory."""
    home = tmp_path_factory.mktemp("neuromap-home")
    previous = {
        key: os.environ.get(key)
        for key in ("HOME", "XDG_DATA_HOME", "XDG_CONFIG_HOME", "APPDATA")
    }
    os.environ["HOME"] = str(home)
    os.environ["XDG_DATA_HOME"] = str(home / "data")
    os.environ["XDG_CONFIG_HOME"] = str(home / "config")
    os.environ["APPDATA"] = str(home / "appdata")
    yield home
    for key, value in previous.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value


@pytest.fixture(scope="session")
def qt_app():
    """The shared QApplication of the stability tests."""
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    yield app


@pytest.fixture
def dialog_guard():
    """A guard that closes modal dialogs and records their content.

    A modal dialog blocks the event loop until it is answered, so every test
    that can trigger one needs the guard.
    """
    from harness import ModalDialogGuard

    guard = ModalDialogGuard().start()
    yield guard
    guard.stop()


@pytest.fixture(scope="module")
def window_factory(qt_app, isolated_user_data):
    """Creates additional main windows that the test closes itself.

    The fixture is module scoped so that a whole pipeline can be executed
    once and inspected by several tests.
    """
    from harness import ModalDialogGuard

    from neuromap3d.app.windows.main_window import MainWindow
    from neuromap3d.core.configuration import AppConfig

    guard = ModalDialogGuard().start()
    created = []

    def _factory():
        win = MainWindow(AppConfig())
        created.append(win)
        return win

    yield _factory

    for win in created:
        try:
            win.close()
            win.shutdown()
        except Exception:  # noqa: BLE001
            pass
    guard.stop()
    qt_app.processEvents()


@pytest.fixture
def window(qt_app, isolated_user_data, dialog_guard):
    """A fresh main window with the modal dialogs under control."""
    from neuromap3d.app.windows.main_window import MainWindow
    from neuromap3d.core.configuration import AppConfig

    win = MainWindow(AppConfig())
    yield win
    try:
        win.close()
    finally:
        win.shutdown()
    qt_app.processEvents()
