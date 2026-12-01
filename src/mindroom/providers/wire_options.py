"""Normalize authored HTTP options without importing provider SDKs."""

from __future__ import annotations

import os
from collections.abc import Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Collection

__all__ = [
    "merge_body_layers",
    "merge_headers",
    "non_secret_routing_headers",
    "non_secret_routing_query",
    "parse_custom_headers_env",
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
        "x-run",
        "x-run-id",
        "x-trace",
        "x-portkey-trace-id",
        "traceparent",
        "tracestate",
        "x-title",
        "x-openrouter-title",
        "http-referer",
        "user-agent",
        "accept",
        "content-type",
    },
)
_DYNAMIC_ROUTING_HEADERS = frozenset(
    {
        *_CANONICAL_HEADER_NAMES,
        "anthropic-workspace-id",
        "session_id",
        "x-codex-window-id",
        "x-portkey-config",
        "x-portkey-provider",
        "x-portkey-virtual-key",
    },
)
_CREDENTIAL_QUERY_KEYS = frozenset({"key", "api_key", "token", "access_token", "auth", "secret"})


def _header_items(headers: Mapping[str, Any] | None) -> dict[str, tuple[str, Any]]:
    return (
        {name.lower(): (name, value) for name, value in headers.items() if value is not None}
        if isinstance(headers, Mapping)
        else {}
    )


def parse_custom_headers_env(var_name: str) -> dict[str, str]:
    """Parse the newline-delimited header syntax used by the OpenAI and Anthropic SDKs."""
    headers = {}
    for line in os.getenv(var_name, "").split("\n"):
        colon = line.find(":")
        if colon != -1:
            headers[line[:colon].strip()] = line[colon + 1 :].strip()
    return headers


def merge_headers(*maps: Mapping[str, Any] | None) -> dict[str, str]:
    """Overlay header maps case-insensitively, skipping nulls and keeping SDK omission sentinels."""
    merged: dict[str, tuple[str, Any]] = {}
    for headers in maps:
        merged.update(_header_items(headers))
    return {_CANONICAL_HEADER_NAMES.get(lower, name): value for lower, (name, value) in merged.items()}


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


def non_secret_routing_query(*layers: Mapping[str, Any] | None) -> dict[str, Any]:
    """Merge non-credential query fields without changing their spelling or values."""
    return {
        key: value for key, value in merge_body_layers(*layers).items() if key.lower() not in _CREDENTIAL_QUERY_KEYS
    }
