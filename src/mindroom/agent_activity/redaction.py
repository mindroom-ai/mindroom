"""Bound what can cross from execution into the activity queue or SQLite."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from mindroom.redaction import REDACTION_FAILED, redact_sensitive_data, redact_sensitive_text

if TYPE_CHECKING:
    from collections.abc import Callable


__all__ = ["format_arguments_preview", "metadata_preview", "text"]


def text(value: str, limit: int) -> str:
    """Redact before slicing; replace text a SQLite connection cannot encode."""
    return redact_sensitive_text(value, max_length=limit).encode("utf-8", "replace").decode()


def format_arguments_preview(
    arguments: dict[str, Any],
    render: Callable[[dict[str, object]], str],
) -> str:
    """Bound the tree before handing it to the existing chat preview renderer."""
    safe = redact_sensitive_data(arguments, max_string_length=512, max_collection_items=12, max_depth=3)
    return text(render(dict(safe)), 512) if isinstance(safe, dict) else REDACTION_FAILED


def metadata_preview(raw_status: str | None) -> dict[str, str]:
    """Keep only allowlisted status metadata, never arbitrary source payloads."""
    if raw_status in {"pending_approval", "expired", "denied", "cancelled", "interrupted", "suppressed", "skipped"}:
        assert raw_status is not None
        return {"raw_status": raw_status}
    return {}
