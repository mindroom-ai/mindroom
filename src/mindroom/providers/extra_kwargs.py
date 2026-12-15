"""Parse a model's ``extra_kwargs`` into the settings dataclass of its provider adapter, and report its parameters.

``sdk_request_body`` is the body an OpenAI or Anthropic SDK call sends for the arguments an adapter passes it.

Settings fields keep the Agno model field names that authored configs already use.
Keys an adapter does not accept fail with the accepted list instead of being passed through, at config load and
again when the model is built.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import fields
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, cast
from urllib.parse import urlsplit

from pydantic import BaseModel

from mindroom.config.legacy_fields import retired_model_setting
from mindroom.redaction import redact_sensitive_data

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable

    from _typeshed import DataclassInstance

_METADATA_KEY = "secret"
_GEMINI_HTTP_TRANSPORT = frozenset({"headers", "client_args", "clientArgs", "async_client_args", "asyncClientArgs"})
# Field metadata marking a setting that holds a credential, a client, or headers or a query string that can
# carry one, rather than a request parameter; model params never record it.
SECRET = MappingProxyType({_METADATA_KEY: True})


def _copied(value: Any) -> Any:  # noqa: ANN401 - arbitrary authored value
    """Copy authored dicts and lists so request building never writes into the config; other values pass through.

    Credentials, sessions, and transports authored programmatically are not copyable and are not mutated.
    """
    if isinstance(value, Mapping):
        return {key: _copied(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_copied(item) for item in value]
    return value


def settings_keys(settings_type: type[DataclassInstance], accepted: Iterable[str] | None = None) -> frozenset[str]:
    """Return constructor keys, narrowed to ``accepted`` for a type that several routes share."""
    declared = frozenset(field.name for field in fields(settings_type) if field.init)
    return declared if accepted is None else declared & frozenset(accepted)


def reject_unsupported_extra_kwargs(
    extra_kwargs: Mapping[str, Any] | None,
    allowed: Collection[str],
    *,
    provider: str,
) -> None:
    """Raise ``ValueError`` naming the ``extra_kwargs`` keys outside ``allowed`` and listing the accepted ones.

    A retired setting gets the reason it went instead of the accepted list.
    """
    unknown = sorted((extra_kwargs or {}).keys() - set(allowed))
    if (retired := retired_model_setting(unknown)) is not None:
        key, guidance = retired
        msg = f"Unsupported extra_kwargs for provider {provider!r}: {key} was removed; {guidance}."
        raise ValueError(msg)
    if unknown:
        msg = (
            f"Unsupported extra_kwargs for provider {provider!r}: {', '.join(unknown)}; remove or correct them. "
            f"Accepted keys: {', '.join(sorted(allowed))}"
        )
        raise ValueError(msg)


def settings_from_extra_kwargs[T: DataclassInstance](
    settings_type: type[T],
    extra_kwargs: Mapping[str, Any] | None,
    *,
    provider: str,
    accepted: Iterable[str] | None = None,
) -> T:
    """Build ``settings_type`` from ``extra_kwargs``, rejecting keys it does not declare.

    ``accepted`` narrows the declared fields to the subset one route takes, for settings types that several
    routes share.
    """
    values = dict(extra_kwargs or {})
    reject_unsupported_extra_kwargs(values, settings_keys(settings_type, accepted), provider=provider)
    return settings_type(**{key: _copied(value) for key, value in values.items()})


def _origin_only(url: str) -> str | None:
    try:
        parts = urlsplit(url)
    except ValueError:
        return None
    return f"{parts.scheme}://{parts.netloc.rsplit('@', 1)[-1]}" if parts.netloc else ""


def _without_mcp_credentials(server: object) -> object:
    if isinstance(server, BaseModel):
        server = server.model_dump(exclude_none=True)
    if not isinstance(server, Mapping):
        return server
    safe = {
        key: _without_mcp_credentials(value)
        if key in {"streamable_http_transport", "streamableHttpTransport"}
        else value
        for key, value in server.items()
        if key not in {"headers", "authorization"}
    }
    for key in ("url", "server_url"):
        if isinstance(value := safe.get(key), str):
            safe[key] = _origin_only(value)
            if safe[key] is None:
                del safe[key]
    return safe


def _safe_tool(tool: object) -> object:
    if isinstance(tool, BaseModel):
        tool = tool.model_dump(exclude_none=True)
    if not isinstance(tool, Mapping):
        return tool
    if tool.get("type") == "mcp":
        return _without_mcp_credentials(tool)
    safe = dict(tool)
    for key in ("mcp_servers", "mcpServers"):
        if isinstance(servers := safe.get(key), list | tuple):
            safe[key] = [_without_mcp_credentials(server) for server in servers]
    return safe


def strip_sensitive_tool_maps(body: Mapping[str, Any]) -> dict[str, Any]:
    """Copy the body without hosted MCP credentials, including tools in SDK configs and body overrides."""
    safe = dict(body)
    if isinstance(tools := safe.get("tools"), list | tuple):
        safe["tools"] = [_safe_tool(tool) for tool in tools]
    for key in ("mcp_servers", "mcpServers"):
        if isinstance(servers := safe.get(key), list | tuple):
            safe[key] = [_without_mcp_credentials(server) for server in servers]
    if isinstance(items := safe.get("input"), list | tuple):
        safe["input"] = cleaned = []
        for item in items:
            row = item.model_dump(exclude_none=True) if isinstance(item, BaseModel) else item
            cleaned.append(strip_sensitive_tool_maps(row) if isinstance(row, Mapping) and "tools" in row else item)
    for key in ("extra_body", "extraBody", "config"):
        if isinstance(nested := safe.get(key), Mapping):
            safe[key] = strip_sensitive_tool_maps(nested)
    return safe


def _without_transport(name: str, value: Mapping[str, Any]) -> dict[str, Any]:
    """Copy the request settings while dropping maps that can carry arbitrarily named credentials."""
    if name == "request_params":
        return strip_sensitive_tool_maps(
            {key: item for key, item in value.items() if key not in {"extra_headers", "extra_query"}},
        )
    kept: dict[str, Any] = {}
    for key, options in value.items():
        if key not in {"http_options", "httpOptions"}:
            kept[key] = options
        elif isinstance(options, Mapping):
            safe = {option: item for option, item in options.items() if option not in _GEMINI_HTTP_TRANSPORT}
            for option in ("base_url", "baseUrl"):
                if isinstance(url := safe.get(option), str):
                    safe[option] = _origin_only(url)
            kept[key] = strip_sensitive_tool_maps(safe)
        # Opaque or iterable SDK options can contain credentials, too. Do not include them in the report.
    return strip_sensitive_tool_maps(kept)


def settings_params(settings: DataclassInstance) -> dict[str, Any]:
    """Return a route's JSON-safe, non-secret settings, as the request log records them.

    Fields marked ``SECRET`` are skipped before their values are read, so credentials and SDK clients are never
    copied. Strip nested transport maps before redacting the remaining request parameters as the request log does.
    """
    params: dict[str, Any] = {}
    for field in fields(settings):
        if field.metadata.get(_METADATA_KEY):
            continue
        value = getattr(settings, field.name)
        if value is None:
            continue
        if field.name in {"request_params", "generation_config", "generative_model_kwargs"}:
            if not isinstance(value, Mapping):
                continue
            value = _without_transport(field.name, value)
        elif field.name == "extra_body" and isinstance(value, Mapping):
            value = strip_sensitive_tool_maps(value)
        try:
            json.dumps(value)
        except TypeError:
            continue
        params[field.name] = value
    return cast("dict[str, Any]", redact_sensitive_data(params))


def sdk_request_body(kwargs: Mapping[str, Any], option_keys: Collection[str]) -> dict[str, Any]:
    """Return the JSON body an OpenAI or Anthropic SDK call sends for ``kwargs``.

    Both SDKs take request options, named by ``option_keys`` (such as headers, query parameters, and the timeout),
    beside the body fields, and merge ``extra_body`` over those fields.
    """
    body = {key: value for key, value in kwargs.items() if key not in option_keys}
    return {**body, **(kwargs.get("extra_body") or {})}


def force_prewarm_kwargs(kwargs: dict[str, Any]) -> None:
    """Force a non-streaming, zero-output request, including over SDK extra-body overrides."""
    extra_body = dict(kwargs.get("extra_body") or {})
    for key in ("max_tokens", "max_completion_tokens", "stream", "stream_options"):
        extra_body.pop(key, None)
        kwargs.pop(key, None)
    if extra_body:
        kwargs["extra_body"] = extra_body
    else:
        kwargs.pop("extra_body", None)
    kwargs.update(max_tokens=0, stream=False)


__all__ = [
    "SECRET",
    "force_prewarm_kwargs",
    "reject_unsupported_extra_kwargs",
    "sdk_request_body",
    "settings_from_extra_kwargs",
    "settings_keys",
    "settings_params",
    "strip_sensitive_tool_maps",
]
