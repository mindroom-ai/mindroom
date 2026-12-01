"""Authored settings of one Claude route, parsed from ``ModelConfig.extra_kwargs``.

The accepted keys keep the names existing configs use; a key the route does not accept fails with the accepted
list at config load and again when the model is built.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from mindroom.providers.extra_kwargs import SECRET, reject_unsupported_extra_kwargs, settings_from_extra_kwargs
from mindroom.providers.wire_options import split_comma_header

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

_UNSET = object()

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

    def authored_default_headers(self) -> Mapping[str, str] | None:
        """Return the client's authored default headers: ``default_headers``, else the ones in ``client_params``."""
        if self.default_headers is not None:
            return self.default_headers
        return (self.client_params or {}).get("default_headers")

    def authored_beta_options(self) -> tuple[dict[str, str], list[str]]:
        """Return the request headers without their beta header and all effective authored betas.

        The SDK sends ``betas`` as one ``anthropic-beta`` header, which ``extra_headers`` can replace and which
        replaces the client's default one, so both authored headers join ``betas`` instead.
        """
        params = self.request_params or {}
        headers, header_betas = split_comma_header(params.get("extra_headers"), "anthropic-beta")
        return headers, [
            *(params.get("betas") or ()),
            *(self.betas or ()),
            *header_betas,
            *split_comma_header(self.authored_default_headers(), "anthropic-beta")[1],
        ]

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
]
