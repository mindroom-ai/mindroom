"""Bound what can cross from execution into the activity queue or SQLite."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from mindroom.redaction import redact_sensitive_data, redact_sensitive_text

if TYPE_CHECKING:
    from collections.abc import Callable


__all__ = ["arguments_preview", "metadata_preview", "preview", "text"]


def text(value: str, limit: int) -> str:
    """Redact before slicing; replace text a SQLite connection cannot encode."""
    return redact_sensitive_text(value, max_length=limit)[:limit].encode("utf-8", "replace").decode()


def preview(value: object, limit: int = 2048) -> str | None:
    """Return a bounded display preview rather than storing a raw value or blob."""
    if value is None:
        return None
    if isinstance(value, str):
        return text(value, limit)
    if isinstance(value, bytes | bytearray | memoryview):
        return "[binary data omitted]"
    safe = redact_sensitive_data(value, max_string_length=limit, max_collection_items=8, max_depth=3)
    return text(json.dumps(safe, ensure_ascii=False), limit)


def arguments_preview(
    arguments: dict[str, Any],
    render: Callable[[dict[str, object]], str],
) -> str:
    """Bound the tree before handing it to the existing chat preview renderer."""
    safe = redact_sensitive_data(arguments, max_string_length=512, max_collection_items=12, max_depth=3)
    return text(render(dict(safe)), 512) if isinstance(safe, dict) else "[redaction failed]"


def metadata_preview(raw_status: str | None) -> dict[str, str]:
    """Keep only allowlisted status metadata, never arbitrary source payloads."""
    if raw_status in {"pending_approval", "expired", "denied", "cancelled", "interrupted", "suppressed", "skipped"}:
        assert raw_status is not None
        return {"raw_status": raw_status}
    return {}
