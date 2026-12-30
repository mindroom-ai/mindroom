"""Bound what can cross from execution into the activity queue or SQLite."""

from mindroom.redaction import redact_sensitive_text

__all__ = ["metadata_preview", "text"]


def text(value: str, limit: int) -> str:
    """Redact before slicing; replace text a SQLite connection cannot encode."""
    return redact_sensitive_text(value, max_length=limit).encode("utf-8", "replace").decode()


def metadata_preview(raw_status: str | None) -> dict[str, str]:
    """Keep only allowlisted status metadata, never arbitrary source payloads."""
    if raw_status in {
        "pending_approval",
        "expired",
        "denied",
        "cancelled",
        "interrupted",
        "suppressed",
        "skipped",
        "refused",
        "partial",
        "unknown",
        "not_sent",
    }:
        assert raw_status is not None
        return {"raw_status": raw_status}
    return {}
