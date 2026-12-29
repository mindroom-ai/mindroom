"""Shared SDK clients, request overrides, and tokenizer routing for the OpenAI adapters."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, cast
from urllib.parse import urlsplit

from pydantic import TypeAdapter, ValidationError

from mindroom.llm.errors import ToolFreeRequestUnsupported
from mindroom.model_defaults import OPENAI_BASE_URL_DEFAULT
from mindroom.providers.tool_policy import disables_tools
from mindroom.providers.wire_options import merge_headers, non_secret_routing_headers

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Collection

    from openai import AsyncOpenAI

    from mindroom.llm.provider import Capabilities, RequestOverrides, ToolChoice
    from mindroom.providers.openai.settings import ChatSettings, ResponsesSettings

__all__ = [
    "SDKClients",
    "dynamic_routing_headers",
    "is_openrouter_endpoint",
    "native_tool_kind",
    "raw_stream",
    "reject_native_tools",
    "request_settings",
    "stream_int",
    "uses_openai_local_tokenizer",
    "with_large_fields_untyped",
]


# Groq Compound runs hosted tools on its own, which a decision that must not run tools cannot allow.
_GROQ_COMPOUND_MODELS = frozenset({"groq/compound", "groq/compound-mini", "compound-beta", "compound-beta-mini"})
_STREAM_INT = TypeAdapter(int)


def is_openrouter_endpoint(route: str, endpoint: str | None) -> bool:
    """Recognize either the named route or an OpenRouter host behind an OpenAI-compatible route."""
    return route == "openrouter" or (urlsplit(endpoint or "").hostname or "").rstrip(".") == "openrouter.ai"


def native_tool_kind(
    params: Mapping[str, Any],
    model_id: str,
    *,
    chat_completions: bool = False,
    openrouter: bool = False,
) -> str | None:
    """Name hosted tools a Chat or OpenRouter Responses request can run regardless of ``tool_choice``."""
    extra_body = params.get("extra_body")
    sources = [params, extra_body] if isinstance(extra_body, Mapping) else [params]
    model_ids = [model_id, *(str(source.get("model", "")) for source in sources)]
    if chat_completions and (
        any(candidate.casefold() in _GROQ_COMPOUND_MODELS for candidate in model_ids)
        or any(source.get("compound_custom") is not None for source in sources)
    ):
        return "Groq Compound tools"
    model_ids.extend(str(candidate) for source in sources for candidate in source.get("models") or [])
    if any(source.get("web_search_options") is not None for source in sources) or (
        chat_completions
        and any(
            marker in candidate.casefold() for candidate in model_ids for marker in ("-search-api", "-search-preview")
        )
    ):
        return "Chat Completions search" if chat_completions else "OpenRouter search"
    if openrouter:
        if any(source.get("preset") for source in sources) or any(
            "@preset/" in model.casefold() for model in model_ids
        ):
            return "OpenRouter presets"
        # Disabling the web plugin doesn't disable search performed by the Sonar model itself.
        if any(model.casefold().startswith("perplexity/sonar") for model in model_ids):
            return "OpenRouter Sonar search"
    plugins = (
        extra_body.get("plugins", params.get("plugins")) if isinstance(extra_body, Mapping) else params.get("plugins")
    )
    if any("online" in candidate.casefold().split(":")[1:] for candidate in model_ids) or any(
        isinstance(plugin, Mapping) and plugin.get("id") == "web" and plugin.get("enabled") is not False
        for plugin in plugins or []
    ):
        return "OpenRouter search"
    return None


def reject_native_tools(tool_choice: ToolChoice | None, native: str | None, *, provider: str) -> None:
    """Refuse at dispatch, not during history sizing, so the configured fallback chain can take over."""
    if disables_tools(tool_choice) and native is not None:
        msg = f"This model cannot run with tools disabled (native {native}). Configure a tool-free model or fallback."
        raise ToolFreeRequestUnsupported(msg, provider=provider)


def dynamic_routing_headers(
    kwargs: dict[str, Any],
    injected: Mapping[str, str],
    *,
    tracked: Collection[str],
) -> dict[str, str]:
    """Return the injected routing headers and overlay them case-insensitively on the request."""
    dynamic = non_secret_routing_headers(injected, dynamic=True, tracked=tracked)
    if dynamic:
        kwargs["extra_headers"] = merge_headers(kwargs["extra_headers"], dynamic)
    return dynamic


def with_large_fields_untyped(kwargs: Mapping[str, Any], large: Collection[str]) -> dict[str, Any]:
    """Return SDK call arguments that send the ``large`` body fields through ``extra_body``, which the SDK sends as is.

    The SDK walks each typed body field against its TypedDict annotations on the event loop, which for a long history
    and many tools blocks the loop for tens of milliseconds and changes nothing in the plain JSON MindRoom builds.
    Each typed field stays as an empty placeholder that ``extra_body`` replaces in place, so the body is unchanged.
    """
    moved = {key: kwargs[key] for key in large if key in kwargs}
    return {**kwargs, **dict.fromkeys(moved, ()), "extra_body": {**moved, **(kwargs.get("extra_body") or {})}}


def raw_stream(stream: Any) -> AsyncIterator[object]:  # noqa: ANN401 - heterogeneous SDK streams
    """Use the SDK's raw JSON fast path for this stream, without changing SSE decoding or the client."""
    from openai import AsyncStream  # noqa: PLC0415 - keep the SDK out of module import time

    if isinstance(stream, AsyncStream):
        # The SDK reads this once on first iteration; ``object`` bypasses model construction.
        stream._cast_to = object
    return cast("AsyncIterator[object]", stream)


def stream_int(value: object) -> int | None:
    """Keep the SDK's lax integer coercion for a raw SSE field without constructing its model."""
    if type(value) is int or value is None:
        return value
    try:
        return _STREAM_INT.validate_python(value)
    except ValidationError:
        return None


@dataclass(frozen=True, slots=True)
class SDKClients:
    """Build a route's SDK client once, or once per request when its login token can expire in between."""

    factory: Callable[[], AsyncOpenAI]
    per_request: bool = False
    _cache: list[AsyncOpenAI] = field(default_factory=list, repr=False, compare=False)

    async def client(self) -> AsyncOpenAI:
        """Return the client for one request."""
        if self.per_request:
            # Borrowing a CLI login token may refresh it under a file lock, so it stays off the event loop.
            client = await asyncio.to_thread(self.factory)
        elif self._cache:
            client = self._cache[0]
        else:
            client = self.factory()
            self._cache.append(client)
        return client


def request_settings[S: (ChatSettings, ResponsesSettings)](
    settings: S,
    overrides: RequestOverrides,
    capabilities: Capabilities,
) -> S:
    """Return the settings one request is built from: its temperature override replaces the model's temperature.

    The route's own rules then apply to the override, such as Codex dropping every temperature; a model that leaves
    sampling to the provider (``provider_default_sampling``) ignores it.
    """
    if capabilities.provider_default_sampling or overrides.temperature is None:
        return settings
    return replace(settings, temperature=overrides.temperature)


def uses_openai_local_tokenizer(
    route: str,
    model_id: str,
    endpoint: str | None | Callable[[], str],
    *,
    chat: bool,
) -> bool:
    """Check whether the route serves OpenAI tokenization, resolving its endpoint only if needed."""
    if route in {"azure", "codex"} or (
        chat and route in {"openrouter", "trustedrouter"} and model_id.startswith("openai/")
    ):
        return True
    return (endpoint() if callable(endpoint) else endpoint) == OPENAI_BASE_URL_DEFAULT
