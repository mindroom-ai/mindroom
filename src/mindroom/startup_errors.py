"""Shared startup error types."""

from __future__ import annotations

__all__ = ["EventJournalLostError", "MatrixSessionPoisonedError", "PermanentStartupError"]


class PermanentStartupError(ValueError):
    """Raised for startup failures that should not be retried."""


class EventJournalLostError(RuntimeError):
    """Raised after a runtime lost its event journal's lock session or a journal connection; a supervisor restarts it."""


class MatrixSessionPoisonedError(RuntimeError):
    """Raised after a bot's durable Matrix sync session became poisoned; a supervisor restarts the runtime."""
