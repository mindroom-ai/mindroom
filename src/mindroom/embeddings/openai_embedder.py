"""OpenAI-compatible embedder used for semantic indexes.

Lives apart from the light helpers in ``mindroom.embeddings.signatures`` because
it imports the openai SDK; the embedding factory imports this module only when
the openai provider is configured (#1436).

Every request validates a complete non-empty response and applies MindRoom's
classified failure and health policy: a silent ``[]`` turns an auth failure
into fake-empty search results and unpublished indexes (ISSUE-237). Failures
raise ``EmbedderRequestError`` carrying only the classified detail (never the
raw provider exception, whose text can echo the rejected key), and each request
records process-wide embedder health so recovery is visible the moment a real
request succeeds again.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING, Any

import httpx2
from openai import AsyncOpenAI, OpenAI
from pydantic import BaseModel, ConfigDict, ValidationError

from mindroom.embeddings.errors import (
    EMBEDDER_EMPTY_VECTOR_DETAIL,
    EMBEDDER_INVALID_INDICES_DETAIL,
    EmbedderRequestError,
    openai_embedder_error,
)
from mindroom.embeddings.retry import EmbeddingRetryPolicy, run_with_embedding_retry
from mindroom.model_defaults import OPENAI_EMBEDDING_DIMENSIONS
from mindroom.providers.errors import retry_after_seconds
from mindroom.providers.model_http_client import MODEL_HTTP_CLIENT

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence

    from openai.types import CreateEmbeddingResponse, Embedding

    from mindroom.embeddings.base import EmbeddingPurpose
    from mindroom.embeddings.health_state import EmbedderHealthRecorder

__all__ = ["OpenAIEmbedder"]

#: The most texts one request carries; longer lists go in further requests.
_MAX_TEXTS_PER_REQUEST = 100
_MEMORY_BATCH_RETRY = EmbeddingRetryPolicy(max_attempts=3)
# Allow float JSON overhead without letting an upstream response allocate unbounded memory.
_MAX_PINNED_RESPONSE_BYTES = 2 * 1024 * 1024


class _IndexedVector(BaseModel):
    model_config = ConfigDict(strict=True, allow_inf_nan=False)

    index: int
    embedding: list[float]


class _PinnedResponse(BaseModel):
    model_config = ConfigDict(strict=True)

    data: list[_IndexedVector]


def _ordered_embeddings(rows: Sequence[Embedding | _IndexedVector]) -> list[list[float]]:
    # The SDK yields None for a missing index and retains non-integers, including booleans.
    if all(type(row.index) is int for row in rows):
        ordered = sorted(rows, key=lambda row: row.index)
        if all(row.index == i for i, row in enumerate(ordered)):
            return [row.embedding for row in ordered]
    raise EmbedderRequestError(EMBEDDER_INVALID_INDICES_DETAIL)


async def _read_pinned_response(response: httpx2.Response, count: int) -> list[list[float]]:
    if not response.is_success:
        detail = f"embedder request failed (HTTP {response.status_code})"
        raise EmbedderRequestError(
            detail,
            kind="rate_limit" if response.status_code == 429 else "other",
            retry_after_seconds=retry_after_seconds(response.headers),
        )
    if response.headers.get("content-encoding", "identity").lower() != "identity":
        detail = "embedder did not return an uncompressed response"
        raise EmbedderRequestError(detail)
    body = bytearray()
    async for chunk in response.aiter_bytes():
        if len(body) + len(chunk) > _MAX_PINNED_RESPONSE_BYTES:
            detail = "embedder response is too large"
            raise EmbedderRequestError(detail)
        body.extend(chunk)
    try:
        rows = _PinnedResponse.model_validate_json(body).data
    except ValidationError:
        detail = "embedder returned an invalid response"
        raise EmbedderRequestError(detail) from None
    if len(rows) != count:
        raise EmbedderRequestError(EMBEDDER_INVALID_INDICES_DETAIL, kind="cardinality")
    return _ordered_embeddings(rows)


def _classified_request_error(exc: Exception, health_recorder: EmbedderHealthRecorder) -> EmbedderRequestError:
    """Record and return the classified failure for one provider exception."""
    error = openai_embedder_error(exc)
    health_recorder.record(str(error))
    return error


def _validated_embeddings(
    response: CreateEmbeddingResponse,
    expected_count: int,
    health_recorder: EmbedderHealthRecorder,
) -> list[list[float]]:
    """Validate one non-empty vector per requested input and record health.

    OpenAI-compatible servers can return HTTP 200 with empty ``data``, empty
    vectors, or fewer items than inputs; accepting those silently recreates
    the fake-empty results this module exists to kill.
    """
    rows = response.data
    if len(rows) != expected_count:
        detail = f"embedder returned {len(rows)} embeddings for {expected_count} inputs"
        health_recorder.record(detail)
        raise EmbedderRequestError(detail, kind="cardinality")
    if any(not row.embedding for row in rows):
        health_recorder.record(EMBEDDER_EMPTY_VECTOR_DETAIL)
        raise EmbedderRequestError(EMBEDDER_EMPTY_VECTOR_DETAIL)
    try:
        embeddings = _ordered_embeddings(rows)
    except EmbedderRequestError as exc:
        health_recorder.record(str(exc))
        raise
    health_recorder.record(None)
    return embeddings


@dataclass
class OpenAIEmbedder:
    """Embed through an OpenAI-compatible ``/embeddings`` endpoint without forcing OpenAI defaults onto other hosts.

    A request carrying one text sends it as a bare string, and one carrying several sends a list of at most
    ``_MAX_TEXTS_PER_REQUEST`` texts, exactly as the vectors in existing indexes were requested.
    """

    model: str
    #: The recorder this embedder's request outcomes feed; the factory captures it, so every embedder built for one
    #: config generation reports into that generation.
    health_recorder: EmbedderHealthRecorder = field(repr=False)
    api_key: str | None = field(default=None, repr=False)
    base_url: str | None = None
    #: Explicitly configured width; OpenAI's own models fall back to ``OPENAI_EMBEDDING_DIMENSIONS``.
    dimensions: int | None = None
    query_prefix: str | None = None
    document_prefix: str | None = None
    #: SDK client limits; health probes shorten them so a stalled endpoint fails fast.
    timeout: float | None = None
    max_retries: int | None = None
    client: OpenAI | None = field(default=None, repr=False)
    async_client: AsyncOpenAI | None = field(default=None, repr=False)
    pinned_destination: bool = False
    before_memory_request: Callable[[], None] | None = field(default=None, repr=False)

    @property
    def sends_batches(self) -> bool:
        """Return true: one request carries every text of a batch."""
        return True

    def _client_kwargs(self) -> dict[str, Any]:
        settings = {
            "api_key": self.api_key,
            "base_url": self.base_url,
            "timeout": self.timeout,
            "max_retries": self.max_retries,
        }
        return {name: value for name, value in settings.items() if value is not None}

    def _sdk_client(self) -> OpenAI:
        """Return the sync SDK client, building it on first use."""
        if self.client is None:
            self.client = OpenAI(**self._client_kwargs())
        return self.client

    def _async_sdk_client(self) -> AsyncOpenAI:
        """Return the async SDK client, building it on first use."""
        if self.async_client is None:
            # The shared model HTTP client keeps one connection pool for every async provider call.
            self.async_client = AsyncOpenAI(http_client=MODEL_HTTP_CLIENT, **self._client_kwargs())
        return self.async_client

    def _request_text(self, text: str, *, purpose: EmbeddingPurpose) -> str:
        prefix = self.query_prefix if purpose == "query" else self.document_prefix
        text = f"{prefix}{text}" if prefix else text
        # LiteLLM reserves files/... for Gemini file references; MindRoom inputs are text.
        return f" {text}" if text.startswith("files/") else text

    def _request_parameters(self, texts: Sequence[str], *, purpose: EmbeddingPurpose) -> dict[str, Any]:
        """Build one text-only request with the configured prefix and dimensions."""
        inputs = [self._request_text(text, purpose=purpose) for text in texts]
        request: dict[str, Any] = {
            "input": inputs[0] if len(inputs) == 1 else inputs,
            "model": self.model,
            "encoding_format": "float",
        }
        dimensions = self.dimensions if self.dimensions is not None else OPENAI_EMBEDDING_DIMENSIONS.get(self.model)
        if dimensions is not None:
            request["dimensions"] = dimensions
        return request

    def _batches(self, texts: Sequence[str]) -> Iterator[Sequence[str]]:
        for start in range(0, len(texts), _MAX_TEXTS_PER_REQUEST):
            yield texts[start : start + _MAX_TEXTS_PER_REQUEST]

    def embed(self, texts: Sequence[str], *, purpose: EmbeddingPurpose) -> list[list[float]]:
        """Return one vector per text; raise a classified error on failure."""
        if self.pinned_destination:
            detail = "pinned embeddings require asynchronous requests"
            raise EmbedderRequestError(detail)
        vectors: list[list[float]] = []
        for batch in self._batches(texts):
            try:
                response = self._sdk_client().embeddings.create(**self._request_parameters(batch, purpose=purpose))
            except Exception as exc:
                raise _classified_request_error(exc, self.health_recorder) from None
            vectors.extend(_validated_embeddings(response, len(batch), self.health_recorder))
        return vectors

    async def aembed(self, texts: Sequence[str], *, purpose: EmbeddingPurpose) -> list[list[float]]:
        """Return one vector per text asynchronously; raise a classified error on failure.

        Vector memory retries only the transiently failed batch, rechecking admission each time.
        """
        if self.pinned_destination:
            return await self._aembed_pinned(texts, purpose=purpose)
        vectors: list[list[float]] = []
        for batch in self._batches(texts):
            send = partial(self._send_batch, self._request_parameters(batch, purpose=purpose))
            response = (
                await run_with_embedding_retry(send, policy=_MEMORY_BATCH_RETRY)
                if self.before_memory_request is not None
                else await send()
            )
            vectors.extend(_validated_embeddings(response, len(batch), self.health_recorder))
        return vectors

    async def _send_batch(self, parameters: dict[str, Any]) -> CreateEmbeddingResponse:
        if self.before_memory_request is not None:
            self.before_memory_request()
        try:
            return await self._async_sdk_client().embeddings.create(**parameters)
        except Exception as exc:
            raise _classified_request_error(exc, self.health_recorder) from None

    async def _aembed_pinned(self, texts: Sequence[str], *, purpose: EmbeddingPurpose) -> list[list[float]]:
        # Reuse the adapter's wire parameters, but not SDK-selected credentials, headers, routing or retries.
        # A fresh client also prevents provider cookies from being reused across requests or config changes.
        if not self.base_url:
            detail = "embedder has no pinned endpoint"
            raise EmbedderRequestError(detail)
        headers = {"Accept-Encoding": "identity"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        base = self.base_url if self.base_url.endswith("/") else f"{self.base_url}/"
        try:
            async with (
                httpx2.AsyncClient(
                    # Honor the runtime's CA options without adopting any environment proxy routes.
                    verify=httpx2.create_ssl_context(trust_env=True),
                    trust_env=False,
                    follow_redirects=False,
                    timeout=25.0,
                ) as client,
                client.stream(
                    "POST",
                    f"{base}embeddings",
                    headers=headers,
                    json=self._request_parameters(texts, purpose=purpose),
                ) as response,
            ):
                return await _read_pinned_response(response, len(texts))
        except (httpx2.HTTPError, OSError, ValueError):
            detail = "embedder endpoint unavailable"
            raise EmbedderRequestError(detail) from None
