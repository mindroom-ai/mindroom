"""The ``extra_kwargs`` a Gemini model accepts, in a module that loads no Google SDK, so config load can check them."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

from mindroom.providers.extra_kwargs import SECRET
from mindroom.providers.wire_options import canonicalize_headers

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

# google-genai defaults the Gemini API to v1, which lacks the -latest aliases, preview models, and caches.
_GEMINI_API_VERSION = "v1beta"
# These SDK-generated headers are looked up by exact spelling before they reach the HTTP client.
_SDK_HEADER_CASING = {
    "authorization": "Authorization",
    "content-type": "Content-Type",
    "x-server-timeout": "X-Server-Timeout",
}


@dataclass(frozen=True, slots=True)
class _GeminiClientOptions:
    """One resolved Google client configuration, before SDK-only defaults such as application credentials."""

    kwargs: dict[str, Any] = field(repr=False)

    @property
    def vertexai(self) -> bool:
        """Whether the client sends to Vertex AI rather than the Gemini API."""
        return self.kwargs["vertexai"]

    @property
    def project(self) -> str | None:
        """The explicit Vertex AI project, if any."""
        return self.kwargs.get("project")

    @property
    def location(self) -> str | None:
        """The explicit Vertex AI location, if any."""
        return self.kwargs.get("location")

    @property
    def http_options(self) -> dict[str, Any]:
        """The SDK client HTTP options with MindRoom's version and retry policy applied."""
        return self.kwargs["http_options"]

    @property
    def api_version(self) -> str | None:
        """The API version sent to the SDK, or None for the SDK's Vertex AI default."""
        return self.http_options.get("api_version")

    @property
    def base_url(self) -> str | None:
        """The client-level base URL override."""
        return self.http_options.get("base_url")

    @property
    def headers(self) -> dict[str, str]:
        """The canonical client headers sent to the SDK."""
        return self.http_options.get("headers") or {}

    @property
    def extra_body(self) -> Mapping[str, Any]:
        """The client-level body overrides."""
        return self.http_options.get("extra_body") or {}


@dataclass(frozen=True, slots=True, kw_only=True)
class GeminiSettings:
    """The ``extra_kwargs`` a Gemini model accepts."""

    api_key: str | None = field(default=None, metadata=SECRET)
    # The model builder records here the route ``gemini_uses_vertexai`` (``providers/credentials.py``) resolved.
    vertexai: bool = False
    project_id: str | None = None
    location: str | None = None
    client_params: Mapping[str, Any] | None = field(default=None, metadata=SECRET)
    timeout: float | None = None
    generation_config: Mapping[str, Any] | None = None
    generative_model_kwargs: Mapping[str, Any] | None = None
    safety_settings: Sequence[Any] | None = None
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    max_output_tokens: int | None = None
    stop_sequences: Sequence[str] | None = None
    logprobs: bool | None = None
    presence_penalty: float | None = None
    frequency_penalty: float | None = None
    seed: int | None = None
    cached_content: str | None = None
    cache_system_prompt: bool = True
    thinking_budget: int | None = None
    include_thoughts: bool | None = None
    thinking_level: str | None = None
    # Google Search grounding, beside the function tools for a Gemini 3 or later model name on the Gemini API and in
    # place of them for every other model and on Vertex AI.
    search: bool = False

    def resolved_client_options(self) -> _GeminiClientOptions:
        """Resolve client routing and normalize HTTP options without loading the SDK or credentials."""
        authored = dict(self.client_params or {})
        # Match the route builder's precedence, sending the SDK just one explicit flag.
        flags = (authored.pop("enterprise", None), authored.pop("vertexai", None))
        vertexai = next((bool(flag) for flag in flags if flag is not None), self.vertexai)
        defaults = {"project": self.project_id, "location": self.location} if vertexai else {"api_key": self.api_key}
        params: dict[str, Any] = {key: value for key, value in defaults.items() if value is not None}
        if self.timeout is not None:
            params["http_options"] = {"timeout": int(self.timeout * 1000)}
        params.update(authored)
        http_options = _normalized_http_options(params.get("http_options"))
        if not vertexai:
            http_options.setdefault("api_version", _GEMINI_API_VERSION)
        return _GeminiClientOptions({**params, "vertexai": vertexai, "http_options": http_options})

    def resolved_generation_config(self) -> dict[str, Any]:
        """Resolve the two authored generation layers; the last HTTP options object replaces the first wholesale."""
        config: dict[str, Any] = {}
        for layer in (self.generation_config, self.generative_model_kwargs):
            if not isinstance(layer, Mapping):
                continue
            authored = dict(layer)
            if "httpOptions" in authored:
                authored.setdefault("http_options", authored.pop("httpOptions"))
            config.update(authored)
        config["http_options"] = _normalized_http_options(config.get("http_options"))
        return config

    def effective_http_extra_body(self) -> Mapping[str, Any]:
        """Return the body patch the SDK applies to REST fields; an empty request patch clears the client patch."""
        request_body = self.resolved_generation_config()["http_options"].get("extra_body")
        if request_body is not None:
            return request_body
        return self.resolved_client_options().extra_body


def _normalized_http_options(value: Mapping[str, Any] | Iterable[tuple[str, Any]] | None) -> dict[str, Any]:
    # SDK HttpOptions is iterable over raw field values, so this also preserves custom SDK transports by identity.
    pairs = value.items() if isinstance(value, Mapping) else value or ()
    options = dict(cast("Iterable[tuple[str, Any]]", pairs))
    if isinstance(headers := options.get("headers"), Mapping):
        # Use the same spelling for both layers: the SDK patches client defaults with a case-sensitive dict merge.
        options["headers"] = {
            _SDK_HEADER_CASING.get(key.lower(), key.lower()): item
            for key, item in canonicalize_headers(headers).items()
        }
    for name, alias in (("api_version", "apiVersion"), ("base_url", "baseUrl"), ("extra_body", "extraBody")):
        aliased = options.pop(alias, None)
        canonical = options.pop(name, None)
        if canonical is not None or aliased is not None:
            options[name] = aliased if canonical is None else canonical
    # The request pipeline retries failures, including generation and Files API calls. The upload transfer itself
    # has its own fixed retries that neither spelling of the SDK option can turn off.
    options.pop("retryOptions", None)
    options["retry_options"] = {"attempts": 1}
    return options


__all__ = ["GeminiSettings"]
