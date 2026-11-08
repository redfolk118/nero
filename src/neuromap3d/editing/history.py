"""Undo/redo history for the manual editing operations.

The history is snapshot based: the state that has to be restored is captured
before and after every modification.  This keeps the implementation simple
and makes it impossible to end up in an inconsistent project state after an
undo.
"""

from __future__ import annotations

import inspect
import weakref
from dataclasses import dataclass
from typing import Any, Callable

__all__ = ["History", "HistoryEntry"]


@dataclass
class HistoryEntry:
    """One reversible modification."""

    label: str
    before: Any
    after: Any
    timestamp: str = ""


class _Callback:
    """A callback that does not keep its owner alive.

    Bound methods are stored weakly: the owner of a bound method (the main
    window) would otherwise be kept alive by the history through a reference
    cycle that the garbage collector cannot break, because the window is a
    Qt object.  Plain functions and lambdas are stored strongly, because they
    usually have no owner whose lifetime is managed elsewhere.
    """

    def __init__(self, func: Callable) -> None:
        self._strong: Callable | None = None
        self._weak = None
        if inspect.ismethod(func):
            try:
                self._weak = weakref.WeakMethod(func)
            except TypeError:  # pragma: no cover - built-in methods
                self._strong = func
        else:
            self._strong = func

    def __call__(self, *args, **kwargs):
        target = self._strong
        if target is None and self._weak is not None:
            target = self._weak()
        if target is None:
            raise RuntimeError("the history callback is no longer available")
        return target(*args, **kwargs)

    @property
    def alive(self) -> bool:
        if self._strong is not None:
            return True
        return self._weak is not None and self._weak() is not None


class History:
    """A bounded undo/redo stack."""

    def __init__(
        self,
        capture: Callable[[], Any],
        restore: Callable[[Any], None],
        limit: int = 200,
    ) -> None:
        self._capture = _Callback(capture)
        self._restore = _Callback(restore)
        self._limit = limit
        self._undo: list[HistoryEntry] = []
        self._redo: list[HistoryEntry] = []
        self._on_change: _Callback | None = None

    # -- state -----------------------------------------------------------
    @property
    def on_change(self) -> Callable[[], None] | None:
        """Callback invoked whenever the history changes."""
        return self._on_change

    @on_change.setter
    def on_change(self, func: Callable[[], None] | None) -> None:
        self._on_change = _Callback(func) if func is not None else None

    @property
    def can_undo(self) -> bool:
        return bool(self._undo)

    @property
    def can_redo(self) -> bool:
        return bool(self._redo)

    @property
    def undo_label(self) -> str:
        return self._undo[-1].label if self._undo else ""

    @property
    def redo_label(self) -> str:
        return self._redo[-1].label if self._redo else ""

    def entries(self) -> list[HistoryEntry]:
        return list(self._undo)

    # -- modification ----------------------------------------------------
    def capture(self) -> Any:
        """Capture the current state (to be called before a modification)."""
        return self._capture()

    def commit(self, label: str, before: Any) -> None:
        """Store a modification: ``before`` is the state prior to the change."""
        after = self._capture()
        self._undo.append(HistoryEntry(label=label, before=before, after=after))
        if len(self._undo) > self._limit:
            self._undo.pop(0)
        self._redo.clear()
        self._notify()

    def _notify(self) -> None:
        if self._on_change is not None and self._on_change.alive:
            self._on_change()

    # -- navigation ------------------------------------------------------
    def undo(self) -> str | None:
        """Undo the last modification and return its label."""
        if not self._undo:
            return None
        entry = self._undo.pop()
        self._restore(entry.before)
        self._redo.append(entry)
        self._notify()
        return entry.label

    def redo(self) -> str | None:
        """Redo the last undone modification and return its label."""
        if not self._redo:
            return None
        entry = self._redo.pop()
        self._restore(entry.after)
        self._undo.append(entry)
        self._notify()
        return entry.label

    def clear(self) -> None:
        self._undo.clear()
        self._redo.clear()
        self._notify()
