"""Authored settings of one Claude route, parsed from ``ModelConfig.extra_kwargs``.

The accepted keys keep the names existing configs use; a key the route does not accept fails with the accepted
list at config load and again when the model is built.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from mindroom.providers.extra_kwargs import SECRET, reject_unsupported_extra_kwargs, settings_from_extra_kwargs
from mindroom.providers.wire_options import (
    merge_headers,
    non_secret_routing_headers,
    non_secret_routing_query,
    parse_custom_headers_env,
)

if TYPE_CHECKING:
    from collections.abc import Collection, Sequence

    from boto3.session import Session

type ClaudeRouteKind = Literal["anthropic", "vertexai_claude", "bedrock_claude"]

# The runtime env variable that sets a route's endpoint when its config sets none.
ENDPOINT_VARIABLES: dict[ClaudeRouteKind, str] = {
    "anthropic": "ANTHROPIC_BASE_URL",
    "vertexai_claude": "ANTHROPIC_VERTEX_BASE_URL",
}

# The output cap of a reply whose model config sets no ``max_tokens``. The direct API counts only the output a reply
# produces against its rate limit (https://platform.claude.com/docs/en/api/rate-limits), so a model there may write
# its maximum. Bedrock deducts the input plus ``max_tokens`` from its quota when a request starts
# (https://docs.aws.amazon.com/bedrock/latest/userguide/quotas-token-burndown.html), and Vertex AI estimates each
# request's tokens and refunds the unused ones after it
# (https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/partner-models/claude/quotas), so a large cap
# there throttles requests; those routes, and a model the direct route does not list, keep this cap.
_RESERVED_QUOTA_MAX_TOKENS = 8192
# Each Claude model's maximum output on the synchronous Messages API, by the start of its direct API id, from
# https://platform.claude.com/docs/en/about-claude/models/overview and each listed model's page (checked 2026-10-29).
_MAX_OUTPUT_TOKENS: dict[str, int] = {
    "claude-fable-5": 128_000,
    "claude-mythos-5": 128_000,
    "claude-opus-5": 128_000,
    "claude-sonnet-5": 128_000,
    "claude-haiku-5": 128_000,
    "claude-opus-4-8": 128_000,
    "claude-opus-4-7": 128_000,
    "claude-opus-4-6": 128_000,
    "claude-sonnet-4-6": 128_000,
    "claude-opus-4-5": 64_000,
    "claude-haiku-4-5": 64_000,
}

_DEFAULT_API_VERSION = "2026-10-21"
# Bedrock serves 2026-10-21 for Claude 4.7 and later only
# (https://platform.claude.com/docs/en/api/migration-2026-10-21#upgrade), so an older model there keeps 2023-06-01,
# which takes sampling controls. A model id's first one or two short numbers after ``claude-`` are its version.
_BEDROCK_LEGACY_API_VERSION = "2023-06-01"
_FIRST_API_2026_BEDROCK_VERSION = (4, 7)
_CLAUDE_VERSION_NUMBERS = re.compile(r"(?<![0-9])[0-9]{1,2}(?![0-9])")

_UNSET = object()


def _header_betas(value: str | None) -> list[str]:
    return [beta for part in (value or "").split(",") if (beta := part.strip())]


_COMMON_KEYS = frozenset(
    {
        "api_key",
        "betas",
        "cache_system_prompt",
        "client_params",
        "context_management",
        "default_headers",
        "extended_cache_time",
        "max_tokens",
        "output_config",
        "request_params",
        "stop_sequences",
        "temperature",
        "thinking",
        "timeout",
        "top_k",
        "top_p",
    },
)
# The ``extra_kwargs`` keys each route's config may set. Bedrock's ``aws_profile`` names the AWS profile its boto3
# ``session`` resolves, so it is no setting of its own.
ACCEPTED_KEYS: dict[ClaudeRouteKind, frozenset[str]] = {
    "anthropic": _COMMON_KEYS | {"auth_token", "base_url"},
    "vertexai_claude": _COMMON_KEYS | {"base_url", "project_id", "region"},
    "bedrock_claude": _COMMON_KEYS
    | {"aws_access_key", "aws_profile", "aws_region", "aws_secret_key", "aws_session_token", "session"},
}


@dataclass(frozen=True, slots=True, kw_only=True)
class ClaudeSettings:
    """What one Claude model's config authored, with MindRoom's defaults where it authored nothing.

    ``request_params`` are raw request overrides merged last, so a ``thinking`` or ``context_management``
    value there (or inside its ``extra_body``) wins over the top-level field.
    """

    # ``parse_claude_settings`` fills the route's default (``_default_max_tokens``) unless the config sets one.
    max_tokens: int | None
    thinking: Mapping[str, Any] | None = None
    output_config: Mapping[str, Any] | None = None
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    stop_sequences: Sequence[str] | None = None
    cache_system_prompt: bool = True
    extended_cache_time: bool = True
    betas: Sequence[str] | None = None
    context_management: Mapping[str, Any] | None = None
    request_params: Mapping[str, Any] | None = None
    timeout: float | None = None
    default_headers: Mapping[str, str] | None = field(default=None, metadata=SECRET)
    client_params: Mapping[str, Any] | None = field(default=None, metadata=SECRET)
    # Direct API credentials; Vertex and Bedrock authenticate with Google and AWS credentials and ignore a key.
    api_key: str | None = field(default=None, metadata=SECRET)
    auth_token: str | None = field(default=None, metadata=SECRET)
    # Vertex AI; ``base_url`` is also the direct API's endpoint root, which the SDK appends ``/v1`` to.
    project_id: str | None = None
    region: str | None = None
    base_url: str | None = None
    # Bedrock; ``session`` resolves rotating credentials before every request.
    aws_access_key: str | None = field(default=None, metadata=SECRET)
    aws_secret_key: str | None = field(default=None, metadata=SECRET)
    aws_session_token: str | None = field(default=None, metadata=SECRET)
    aws_region: str | None = None
    session: Session | None = field(default=None, metadata=SECRET)

    def authored_default_headers(self, route: ClaudeRouteKind, *, legacy_version: bool = False) -> dict[str, str]:
        """Resolve client headers; only direct API defaults include environment headers."""
        return merge_headers(
            {"anthropic-version": _BEDROCK_LEGACY_API_VERSION} if legacy_version else None,
            parse_custom_headers_env("ANTHROPIC_CUSTOM_HEADERS") if route == "anthropic" else None,
            self.default_headers
            if self.default_headers is not None
            else (self.client_params or {}).get("default_headers"),
        )

    def authored_beta_options(self, defaults: Mapping[str, str]) -> tuple[dict[str, str], list[str]]:
        """Return the request headers without their beta header and all effective authored betas.

        The SDK sends ``betas`` as one ``anthropic-beta`` header, which ``extra_headers`` can replace and which
        replaces the client's default one, so both authored headers join ``betas`` instead.
        """
        headers = merge_headers((self.request_params or {}).get("extra_headers"))
        authored = _header_betas(headers.pop("anthropic-beta", None))
        return headers, [*self._configured_betas(), *authored, *_header_betas(defaults.get("anthropic-beta"))]

    def _configured_betas(self) -> list[str]:
        return [*((self.request_params or {}).get("betas") or ()), *(self.betas or ())]

    def dispatch_headers(
        self,
        route: ClaudeRouteKind,
        static: dict[str, Any],
        injected: Mapping[str, str],
    ) -> tuple[dict[str, Any], set[str] | None]:
        """Overlay callback headers, replacing header-authored betas but keeping configured and required flags."""
        headers, authored = self.authored_beta_options(self.authored_default_headers(route))
        required = static.get("betas") or ()
        bound = merge_headers(injected)
        value = bound.pop("anthropic-beta", None)
        kwargs = {**static, "extra_headers": merge_headers(headers, bound)}
        if value is None:
            if authored or required:
                kwargs["betas"] = list(dict.fromkeys([*authored, *required]))
            return kwargs, None
        betas = list(dict.fromkeys([*self._configured_betas(), *required, *_header_betas(value)]))
        # An empty replacement clears any beta header still on the SDK client.
        kwargs["betas"] = betas
        # Ignore request-local requirements that were never part of the static route key.
        return kwargs, set(betas) - (set(required) - set(authored))

    def routing_parts(
        self,
        route: ClaudeRouteKind,
        model_id: str,
        endpoint: str | None,
        injected: Mapping[str, str] | None,
        dispatched_betas: Collection[str] | None,
    ) -> tuple[object, ...]:
        """Return the effective route and cache settings of the Messages request."""
        client = self.client_params or {}
        legacy = self.keeps_legacy_api_version(route, model_id)
        defaults = self.authored_default_headers(route, legacy_version=legacy)
        config = client.get("config")
        scope = config.get("workspace_id") if isinstance(config, Mapping) else getattr(config, "workspace_id", None)
        if isinstance(scope, str):
            defaults = merge_headers({"anthropic-workspace-id": scope}, defaults)
        extra_headers, authored_betas = self.authored_beta_options(defaults)
        # The SDK keeps client defaults for Omit; extra_body only patches the JSON body.
        workspace_id = (self.request_params or {}).get("workspace_id")
        workspace = {"anthropic-workspace-id": workspace_id} if isinstance(workspace_id, str) else None
        headers = non_secret_routing_headers(
            merge_headers({"anthropic-version": _DEFAULT_API_VERSION}, defaults, workspace, extra_headers),
        )
        if injected:
            headers |= non_secret_routing_headers(injected, dynamic=True, tracked=headers)
        headers.pop("anthropic-beta", None)  # Betas are fingerprinted as flags, not a raw header.
        query = non_secret_routing_query(client.get("default_query"), (self.request_params or {}).get("extra_query"))
        region = None
        if route == "bedrock_claude":
            region = client["aws_region"] if "aws_region" in client else self.bedrock_region()
            # Bedrock has no native-history endpoint identity, but the SDK can send to a configured gateway.
            if (base_url := client.get("base_url")) is not None:
                endpoint = str(base_url).rstrip("/")
        return (
            endpoint,
            route,
            self.sent_model_id(model_id),
            region,
            self.cache_system_prompt,
            self.effective_cache_ttl(),
            self.effective_cache_control(),
            legacy,
            headers,
            sorted(set(authored_betas if dispatched_betas is None else dispatched_betas)),
            query,
            # OpenRouter can change the upstream behind the same Messages URL based on these fields.
            tuple(self.effective_body_field(name) for name in ("provider", "models", "fallbacks")),
        )

    def bedrock_region(self) -> str | None:
        """Return the region the Bedrock client gets before any client-parameter override."""
        return self.aws_region if self.session is None else self.aws_region or self.session.region_name

    def keeps_legacy_api_version(self, route: ClaudeRouteKind, model_id: str) -> bool:
        """Return whether the request goes to an older Bedrock model that needs API version 2023-06-01."""
        return route == "bedrock_claude" and predates_bedrock_api_2026(self.sent_model_id(model_id))

    def effective_body_field(self, name: str, authored: Any = None) -> Any:  # noqa: ANN401 - raw request body values
        """Return one body field as the SDK merges the body: ``extra_body`` over ``request_params`` over the field."""
        params = self.request_params if isinstance(self.request_params, Mapping) else {}
        extra_body = params.get("extra_body")
        value = params.get(name, authored)
        return extra_body.get(name, value) if isinstance(extra_body, Mapping) else value

    def has_body_overrides(self, names: Collection[str]) -> bool:
        """Return whether an effective request body field is explicitly set, including null."""
        return any(self.effective_body_field(name, _UNSET) is not _UNSET for name in names)

    def sent_model_id(self, model_id: str) -> str:
        """Return the model named by the body overrides, or the configured id if none is given."""
        sent_id = self.effective_body_field("model")
        return str(sent_id) if sent_id is not None else model_id

    def effective_cache_control(self) -> Mapping[str, Any] | None:
        """Return the top-level cache control after the raw request overrides."""
        cache_control = self.effective_body_field("cache_control")
        return cache_control if isinstance(cache_control, Mapping) else None

    def effective_cache_ttl(self) -> Literal["1h", "5m"] | None:
        """Use an explicit top-level TTL for both the automatic marker and the cache policy."""
        control = self.effective_cache_control() or {}
        match control.get("ttl"):
            case "1h":
                return "1h"
            case "5m":
                return "5m"
            case None if control.get("type") == "ephemeral":
                return "5m"
        if not self.cache_system_prompt:
            return None
        return "1h" if self.extended_cache_time else "5m"

    def effective_thinking(self) -> Mapping[str, Any] | None:
        """Return the thinking setting after the raw request overrides."""
        return self.effective_body_field("thinking", self.thinking)

    def authors_thinking(self) -> bool:
        """Return whether the settings send a thinking setting other than ``disabled``, which rules out prefill.

        A model that thinks by default with no setting sent, such as every Claude 5 model, gets False here; none of
        those accepts prefill either.
        """
        thinking = self.effective_thinking()
        return isinstance(thinking, dict) and thinking.get("type") != "disabled"

    def effective_context_management(self) -> Mapping[str, Any] | None:
        """Return the context-management setting after the raw request overrides."""
        return self.effective_body_field("context_management", self.context_management)

    def effective_output_config(self) -> Mapping[str, Any] | None:
        """Return the output configuration after the raw request overrides."""
        return self.effective_body_field("output_config", self.output_config)


def predates_bedrock_api_2026(model_id: str) -> bool:
    """Return whether a Claude model id names a model older than 4.7, which Bedrock serves on API version 2023-06-01.

    The version is the first one or two short numbers after ``claude-``, as in ``anthropic.claude-haiku-4-5`` or
    ``claude-3-5-sonnet-20240620``; a date, an ARN, or an id without a version counts as current.
    """
    _, found, name = model_id.casefold().partition("claude-")
    numbers = [int(number) for number in _CLAUDE_VERSION_NUMBERS.findall(name.split(":")[0])[:2]] if found else []
    return bool(numbers) and (numbers[0], numbers[1] if len(numbers) > 1 else 0) < _FIRST_API_2026_BEDROCK_VERSION


def _default_max_tokens(route: ClaudeRouteKind, model_id: str) -> int:
    """Return the output cap of a reply whose model config sets no ``max_tokens``."""
    if route == "anthropic":
        for prefix, max_tokens in _MAX_OUTPUT_TOKENS.items():
            if model_id.startswith(prefix):
                return max_tokens
    return _RESERVED_QUOTA_MAX_TOKENS


def parse_claude_settings(
    route: ClaudeRouteKind,
    model_id: str,
    extra_kwargs: Mapping[str, Any] | None,
) -> ClaudeSettings:
    """Parse one route's resolved ``extra_kwargs``, rejecting keys the route does not accept.

    Bedrock resolves ``aws_profile`` into ``session`` first, so the profile reaches no settings field. An authored
    ``max_tokens`` replaces the route's default for ``model_id``.
    """
    reject_unsupported_extra_kwargs(extra_kwargs, ACCEPTED_KEYS[route], provider=route)
    authored = {"max_tokens": _default_max_tokens(route, model_id), **(extra_kwargs or {})}
    return settings_from_extra_kwargs(ClaudeSettings, authored, provider=route)


__all__ = [
    "ACCEPTED_KEYS",
    "ENDPOINT_VARIABLES",
    "ClaudeRouteKind",
    "ClaudeSettings",
    "parse_claude_settings",
    "predates_bedrock_api_2026",
]
