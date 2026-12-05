"""Knowledge availability states shared by read paths and refresh scheduling."""

from __future__ import annotations

from enum import Enum

__all__ = ["KnowledgeAvailability"]


class KnowledgeAvailability(Enum):
    """Availability state for one knowledge base on the request path."""

    READY = "ready"
    INITIALIZING = "initializing"
    STALE = "stale"
    REFRESH_FAILED = "refresh_failed"
    CONFIG_MISMATCH = "config_mismatch"
