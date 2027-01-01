"""Embedder for a local or remote Ollama server.

Imported only when the ollama provider is configured, so the ollama SDK stays out of every other import.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from ollama import AsyncClient, Client, ResponseError

from mindroom.ai_policy import AIPolicyError
from mindroom.embeddings.errors import EMBEDDER_EMPTY_VECTOR_DETAIL, EmbedderRequestError, embedder_request_error
from mindroom.providers.ollama.errors import provider_error
from mindroom.providers.ollama.settings import ollama_client_options

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence

    from ollama import EmbedResponse

    from mindroom.embeddings.base import EmbeddingPurpose

__all__ = ["OllamaEmbedder"]

_PROVIDER = "ollama"
_NOT_FOUND = 404


def _vectors(response: EmbedResponse, inputs: str | list[str]) -> list[list[float]]:
    """Keep scalar responses unchanged and require one ordered vector per batched input."""
    vectors = response.embeddings
    if isinstance(inputs, str):
        vectors = vectors[:1]
    elif len(vectors) != len(inputs):
        detail = f"embedder returned {len(vectors)} embeddings for {len(inputs)} inputs"
        raise EmbedderRequestError(detail, kind="cardinality")
    if not vectors or any(not vector for vector in vectors):
        raise EmbedderRequestError(EMBEDDER_EMPTY_VECTOR_DETAIL)
    return [[float(value) for value in vector] for vector in vectors]


@dataclass
class OllamaEmbedder:
    """Embed queries and documents alike through ``/api/embed``."""

    model: str
    host: str
    api_key: str | None = field(default=None, repr=False)
    client: Client | None = field(default=None, repr=False)
    async_client: AsyncClient | None = field(default=None, repr=False)
    before_memory_request: Callable[[], None] | None = field(default=None, repr=False)
    #: Native memory batches extracted facts; other indexes keep one text per request.
    sends_batches: bool = False

    def _request_inputs(self, texts: Sequence[str]) -> Iterator[str | list[str]]:
        if self.sends_batches and len(texts) > 1:
            yield list(texts)
        else:
            yield from texts

    def _sync_client(self) -> Client:
        if self.client is None:
            self.client = Client(**ollama_client_options(self.host, self.api_key))
        return self.client

    def _async_client(self) -> AsyncClient:
        if self.async_client is None:
            self.async_client = AsyncClient(**ollama_client_options(self.host, self.api_key))
        return self.async_client

    async def aclose(self) -> None:
        """Release the transport of a short-lived async embedder."""
        if self.async_client is not None:
            await self.async_client._client.aclose()

    def embed(self, texts: Sequence[str], *, purpose: EmbeddingPurpose) -> list[list[float]]:
        """Return one vector per text; raise a classified error on failure."""
        del purpose
        vectors: list[list[float]] = []
        for inputs in self._request_inputs(texts):
            try:
                response = self._sync_client().embed(model=self.model, input=inputs)
            except Exception as exc:
                raise embedder_request_error(exc, provider_error(exc, provider=_PROVIDER)) from exc
            vectors.extend(_vectors(response, inputs))
        return vectors

    async def _embed_async(self, inputs: str | list[str]) -> EmbedResponse:
        client = self._async_client()
        check = self.before_memory_request
        if check is not None:
            check()
        try:
            return await client.embed(model=self.model, input=inputs)
        except ResponseError as exc:
            # Preserve the embedded backend's first-use model download, not a retry on service or auth errors.
            if check is None or exc.status_code != _NOT_FOUND or "model" not in str(exc.error).lower():
                raise
        check()
        await client.pull(self.model)
        check()
        return await client.embed(model=self.model, input=inputs)

    async def aembed(self, texts: Sequence[str], *, purpose: EmbeddingPurpose) -> list[list[float]]:
        """Return one vector per text asynchronously; raise a classified error on failure."""
        del purpose
        vectors: list[list[float]] = []
        for inputs in self._request_inputs(texts):
            try:
                response = await self._embed_async(inputs)
            except AIPolicyError:
                raise
            except Exception as exc:
                raise embedder_request_error(exc, provider_error(exc, provider=_PROVIDER)) from exc
            vectors.extend(_vectors(response, inputs))
        return vectors
