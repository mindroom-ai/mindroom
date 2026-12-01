"""Normalize authored HTTP options without importing provider SDKs."""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Collection

__all__ = [
    "canonicalize_headers",
    "extract_header",
    "merge_body_layers",
    "merge_headers",
    "non_secret_routing_headers",
    "non_secret_routing_query",
    "split_comma_header",
]

_CANONICAL_HEADER_NAMES = MappingProxyType(
    {
        "openai-organization": "OpenAI-Organization",
        "openai-project": "OpenAI-Project",
        "anthropic-beta": "anthropic-beta",
        "anthropic-version": "anthropic-version",
        "chatgpt-account-id": "ChatGPT-Account-ID",
    },
)
_EXCLUDED_ROUTING_HEADERS = frozenset(
    {
        "authorization",
        "x-api-key",
        "api-key",
        "x-goog-api-key",
        "proxy-authorization",
        "cookie",
        "x-request-id",
        "x-correlation-id",
        "traceparent",
        "tracestate",
        "user-agent",
        "accept",
        "content-type",
    },
)
_DYNAMIC_ROUTING_HEADERS = frozenset(
    {
        *_CANONICAL_HEADER_NAMES,
        "session_id",
        "x-codex-window-id",
    },
)
_CREDENTIAL_QUERY_KEYS = frozenset({"key", "api_key", "token", "access_token", "auth", "secret"})


def _header_items(headers: Mapping[str, Any] | None) -> dict[str, tuple[str, Any]]:
    return (
        {name.lower(): (name, value) for name, value in headers.items() if value is not None}
        if isinstance(headers, Mapping)
        else {}
    )


def canonicalize_headers(
    headers: Mapping[str, Any] | None,
    *,
    canonical_names: Mapping[str, str] = _CANONICAL_HEADER_NAMES,
) -> dict[str, str]:
    """Deduplicate case-insensitively, using the last value and its casing unless the name is canonical.

    Nulls are absent. Leave actual values untouched: some SDKs accept bytes and/or a header-omission sentinel.
    """
    return merge_headers(headers, canonical_names=canonical_names)


def merge_headers(
    *maps: Mapping[str, Any] | None,
    canonical_names: Mapping[str, str] = _CANONICAL_HEADER_NAMES,
) -> dict[str, str]:
    """Overlay header maps in order, giving later maps precedence regardless of spelling."""
    merged: dict[str, tuple[str, Any]] = {}
    for headers in maps:
        merged.update(_header_items(headers))
    return {canonical_names.get(lower, name): value for lower, (name, value) in merged.items()}


def extract_header(headers: Mapping[str, Any] | None, name: str) -> str | None:
    """Return the last string value for this header, ignoring the header's spelling."""
    value = _header_items(headers).get(name.lower(), (name, None))[1]
    return value if isinstance(value, str) else None


def split_comma_header(headers: Mapping[str, Any] | None, name: str) -> tuple[dict[str, str], list[str]]:
    """Remove a header case-insensitively and return its non-empty comma-delimited tokens in order."""
    items = _header_items(headers)
    value = items.pop(name.lower(), (name, None))[1]
    remaining = {_CANONICAL_HEADER_NAMES.get(lower, key): item for lower, (key, item) in items.items()}
    return remaining, [token for part in value.split(",") if (token := part.strip())] if isinstance(value, str) else []


def merge_body_layers(*layers: Mapping[str, Any] | None) -> dict[str, Any]:
    """Overlay mapping layers (not nested values); ignore unset or malformed layers."""
    merged: dict[str, Any] = {}
    for layer in layers:
        if isinstance(layer, Mapping):
            merged.update(layer)
    return merged


def non_secret_routing_headers(
    headers: Mapping[str, Any] | None,
    *,
    dynamic: bool = False,
    tracked: Collection[str] = (),
) -> dict[str, str]:
    """Keep route-scoping data, watching only known or configured names in dynamic headers."""
    allowed = _DYNAMIC_ROUTING_HEADERS.union(name.lower() for name in tracked) if dynamic else None
    return {
        name: value
        for name, (_, value) in _header_items(headers).items()
        if isinstance(value, str)
        and name not in _EXCLUDED_ROUTING_HEADERS
        and not name.startswith("x-stainless-")
        and (allowed is None or name in allowed)
    }


def non_secret_routing_query(query: Mapping[str, Any] | None) -> dict[str, Any]:
    """Keep non-credential query fields without changing their spelling or values."""
    return {key: value for key, value in (query or {}).items() if key.lower() not in _CREDENTIAL_QUERY_KEYS}
