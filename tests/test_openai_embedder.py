"""Tests for the raising OpenAI-compatible embedder."""

from __future__ import annotations

import json
import ssl
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock, Mock

import httpx
import httpx2
import pytest
from openai import AsyncOpenAI, AuthenticationError, OpenAI
from openai.types import Embedding

from mindroom.config.main import Config
from mindroom.embeddings.errors import (
    EMBEDDER_EMPTY_VECTOR_DETAIL,
    EmbedderRequestError,
    extract_classified_embedder_detail,
)
from mindroom.embeddings.factory import create_configured_embedder
from mindroom.embeddings.health_state import (
    INERT_EMBEDDER_HEALTH_RECORDER,
    capture_embedder_health_recorder,
    get_embedder_failure,
)
from mindroom.embeddings.openai_embedder import _MAX_TEXTS_PER_REQUEST, OpenAIEmbedder
from mindroom.memory.contracts import MemoryPolicyError
from tests.runtime_fixture_helpers import test_runtime_paths
from tests.test_helpers import make_test_ca_pem

if TYPE_CHECKING:
    from pathlib import Path

SECRET = "sk-rotted-litellm-key"  # noqa: S105
EMBEDDER_AUTH_FAILED_DETAIL = "embedder authentication failed (HTTP 401)"


def _auth_error() -> AuthenticationError:
    request = httpx.Request("POST", "http://embeddings.local/v1/embeddings")
    response = httpx.Response(
        401,
        request=request,
        json={"error": {"message": f"Incorrect API key provided: {SECRET}"}},
    )
    return AuthenticationError(f"Incorrect API key provided: {SECRET}", response=response, body=None)


def _success_response(*, count: int = 1) -> SimpleNamespace:
    return SimpleNamespace(data=[Embedding(index=i, embedding=[1.0, 2.0], object="embedding") for i in range(count)])


def _sync_embedder(client: OpenAI | MagicMock) -> OpenAIEmbedder:
    return OpenAIEmbedder(
        model="gemini-embedding-2",
        api_key=SECRET,
        client=client,
        health_recorder=capture_embedder_health_recorder(),
    )


def _sync_embedder_returning(response: SimpleNamespace) -> OpenAIEmbedder:
    client = MagicMock()
    client.embeddings.create.return_value = response
    return _sync_embedder(client)


def _failing_sync_embedder() -> OpenAIEmbedder:
    client = MagicMock()
    client.embeddings.create.side_effect = _auth_error()
    return _sync_embedder(client)


def _async_embedder(async_client: AsyncOpenAI | MagicMock) -> OpenAIEmbedder:
    return OpenAIEmbedder(
        model="gemini-embedding-2",
        api_key=SECRET,
        async_client=async_client,
        health_recorder=capture_embedder_health_recorder(),
    )


def _failing_async_embedder() -> OpenAIEmbedder:
    async_client = MagicMock()
    async_client.embeddings.create = AsyncMock(side_effect=_auth_error())
    return _async_embedder(async_client)


@pytest.mark.parametrize("purpose", ["query", "document"])
def test_embed_raises_and_records_failure(purpose: str) -> None:
    """A sync request raises the classified error and records the auth failure."""
    embedder = _failing_sync_embedder()

    with pytest.raises(EmbedderRequestError) as excinfo:
        embedder.embed(["hello"], purpose=purpose)

    assert str(excinfo.value) == EMBEDDER_AUTH_FAILED_DETAIL
    assert get_embedder_failure() == EMBEDDER_AUTH_FAILED_DETAIL


@pytest.mark.asyncio
@pytest.mark.parametrize("purpose", ["query", "document"])
async def test_aembed_raises_instead_of_empty_list(purpose: str) -> None:
    """An async request raises instead of returning []."""
    embedder = _failing_async_embedder()

    with pytest.raises(EmbedderRequestError):
        await embedder.aembed(["hello"], purpose=purpose)

    assert get_embedder_failure() == EMBEDDER_AUTH_FAILED_DETAIL


@pytest.mark.asyncio
async def test_async_batch_raises_without_per_item_retry() -> None:
    """A failing batch raises once without per-item retries."""
    async_client = MagicMock()
    async_client.embeddings.create = AsyncMock(side_effect=_auth_error())
    embedder = _async_embedder(async_client)

    with pytest.raises(EmbedderRequestError):
        await embedder.aembed(["hello", "world"], purpose="document")

    # One batch request only: no per-item retries against the same rejected key.
    assert async_client.embeddings.create.await_count == 1
    assert get_embedder_failure() == EMBEDDER_AUTH_FAILED_DETAIL


@pytest.mark.asyncio
async def test_aembed_rechecks_before_sending_next_batch(tmp_path: Path) -> None:
    """A refusal between chunks is not classified as a failed provider request."""
    async_client = MagicMock()
    async_client.embeddings.create = AsyncMock(
        return_value=_success_response(count=_MAX_TEXTS_PER_REQUEST),
    )
    config = Config(memory={"embedder": {"provider": "openai", "config": {"api_key": SECRET}}})
    paths = test_runtime_paths(tmp_path)
    embedder = create_configured_embedder(
        config,
        paths,
        health_recorder=INERT_EMBEDDER_HEALTH_RECORDER,
        check_attempt=Mock(side_effect=[None, MemoryPolicyError()]),
    )
    assert isinstance(embedder, OpenAIEmbedder)
    assert embedder.max_retries == 0
    embedder.async_client = async_client

    with pytest.raises(MemoryPolicyError):
        await embedder.aembed(["hello"] * (_MAX_TEXTS_PER_REQUEST + 1), purpose="document")

    async_client.embeddings.create.assert_awaited_once()
    assert get_embedder_failure() is None


def test_raised_error_never_carries_the_key() -> None:
    """Neither the raised error, its cause chain, nor recorded health carries the key."""
    embedder = _failing_sync_embedder()

    with pytest.raises(EmbedderRequestError) as excinfo:
        embedder.embed(["hello"], purpose="query")

    assert SECRET not in str(excinfo.value)
    # The raw provider exception (whose body echoes the key) must not chain
    # into rendered tracebacks.
    assert excinfo.value.__cause__ is None
    assert excinfo.value.__suppress_context__ is True
    failure = get_embedder_failure()
    assert failure is not None
    assert SECRET not in failure


def test_empty_data_raises_and_records_cardinality_failure() -> None:
    """An HTTP 200 with empty data raises instead of an unclassified IndexError."""
    embedder = _sync_embedder_returning(SimpleNamespace(data=[]))

    with pytest.raises(EmbedderRequestError) as excinfo:
        embedder.embed(["hello"], purpose="query")

    assert str(excinfo.value) == "embedder returned 0 embeddings for 1 inputs"
    assert get_embedder_failure() == "embedder returned 0 embeddings for 1 inputs"


@pytest.mark.parametrize("purpose", ["query", "document"])
def test_empty_vector_raises_and_records_failure(purpose: str) -> None:
    """An HTTP 200 with an empty vector raises instead of returning []."""
    embedder = _sync_embedder_returning(SimpleNamespace(data=[Embedding(index=0, embedding=[], object="embedding")]))

    with pytest.raises(EmbedderRequestError) as excinfo:
        embedder.embed(["hello"], purpose=purpose)

    assert str(excinfo.value) == EMBEDDER_EMPTY_VECTOR_DETAIL
    assert get_embedder_failure() == EMBEDDER_EMPTY_VECTOR_DETAIL


@pytest.mark.asyncio
async def test_async_empty_data_raises() -> None:
    """The async path rejects an empty data array."""
    async_client = MagicMock()
    async_client.embeddings.create = AsyncMock(return_value=SimpleNamespace(data=[]))
    embedder = _async_embedder(async_client)

    with pytest.raises(EmbedderRequestError):
        await embedder.aembed(["hello"], purpose="query")

    assert get_embedder_failure() == "embedder returned 0 embeddings for 1 inputs"


@pytest.mark.asyncio
async def test_async_batch_short_response_raises() -> None:
    """A batch response with fewer vectors than inputs raises loudly."""
    async_client = MagicMock()
    async_client.embeddings.create = AsyncMock(return_value=_success_response())
    embedder = _async_embedder(async_client)

    with pytest.raises(EmbedderRequestError) as excinfo:
        await embedder.aembed(["hello", "world"], purpose="document")

    assert str(excinfo.value) == "embedder returned 1 embeddings for 2 inputs"
    assert excinfo.value.kind == "cardinality"
    assert get_embedder_failure() == "embedder returned 1 embeddings for 2 inputs"


@pytest.mark.asyncio
async def test_async_batch_empty_vector_raises() -> None:
    """A batch response containing an empty vector raises loudly."""
    async_client = MagicMock()
    response = _success_response(count=2)
    response.data[1].embedding = []
    async_client.embeddings.create = AsyncMock(return_value=response)
    embedder = _async_embedder(async_client)

    with pytest.raises(EmbedderRequestError):
        await embedder.aembed(["hello", "world"], purpose="document")

    assert get_embedder_failure() == EMBEDDER_EMPTY_VECTOR_DETAIL


def test_file_reference_like_inputs_are_sent_as_literal_text() -> None:
    """Text beginning with LiteLLM's files/ sentinel cannot become a file reference."""
    text = "files/bootsel.service#L9> If the embedded daemons do not start"
    client = MagicMock()
    client.embeddings.create.side_effect = [_success_response(), _success_response(count=2)]
    embedder = OpenAIEmbedder(
        model="gemini-embedding-2",
        api_key=SECRET,
        client=client,
        health_recorder=capture_embedder_health_recorder(),
    )

    assert embedder.embed([text], purpose="query") == [[1.0, 2.0]]
    assert embedder.embed(["ordinary text", text], purpose="document") == [[1.0, 2.0], [1.0, 2.0]]

    first_request, second_request = client.embeddings.create.call_args_list
    assert first_request.kwargs["input"] == f" {text}"
    assert second_request.kwargs["input"] == ["ordinary text", f" {text}"]


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
async def test_shuffled_vectors_are_ordered_in_each_request(*, use_async: bool) -> None:
    """The SDK can return rows out of order, with indices starting over in each batch."""
    texts = [str(index) for index in range(201)]
    inputs: list[str | list[str]] = []

    def reply(request: httpx2.Request) -> httpx2.Response:
        batch = json.loads(request.content)["input"]
        inputs.append(batch)
        items = [batch] if isinstance(batch, str) else batch
        data = [{"index": i, "embedding": [float(items[i])]} for i in reversed(range(len(items)))]
        return httpx2.Response(200, json={"data": data})

    transport = httpx2.MockTransport(reply)
    if use_async:
        async with AsyncOpenAI(api_key=SECRET, http_client=httpx2.AsyncClient(transport=transport)) as async_client:
            vectors = await _async_embedder(async_client).aembed(texts, purpose="document")
    else:
        with OpenAI(api_key=SECRET, http_client=httpx2.Client(transport=transport)) as client:
            vectors = _sync_embedder(client).embed(texts, purpose="document")

    assert inputs == [texts[:100], texts[100:200], texts[200]]
    assert vectors == [[float(text)] for text in texts]


@pytest.mark.parametrize("index", [{}, {"index": False}, {"index": "0"}, {"index": 0.0}, {"index": 1}, {"index": -1}])
def test_invalid_indices_fail_closed_and_health_recovers(index: dict[str, object]) -> None:
    """A malformed same-count SDK response is not evidence that batching is unsupported."""
    rows = [{**index, "embedding": [1.0]}, {"index": 1, "embedding": [2.0]}]
    transport = httpx2.MockTransport(lambda _: httpx2.Response(200, json={"data": rows}))
    with OpenAI(api_key=SECRET, http_client=httpx2.Client(transport=transport)) as client:
        embedder = _sync_embedder(client)
        with pytest.raises(EmbedderRequestError, match=r"^embedder returned invalid input indices$") as excinfo:
            embedder.embed(["one", "two"], purpose="document")
        assert excinfo.value.kind == "other"
        assert get_embedder_failure() == str(excinfo.value)
        assert extract_classified_embedder_detail(f"Last error: {excinfo.value}") == str(excinfo.value)

        rows[0]["index"] = 0
        assert embedder.embed(["one", "two"], purpose="document") == [[1.0], [2.0]]
        assert get_embedder_failure() is None


@pytest.mark.asyncio
async def test_async_success_clears_recorded_failure() -> None:
    """An async success clears an earlier recorded failure."""
    capture_embedder_health_recorder().record(EMBEDDER_AUTH_FAILED_DETAIL)
    async_client = MagicMock()
    async_client.embeddings.create = AsyncMock(return_value=_success_response())
    embedder = _async_embedder(async_client)

    assert await embedder.aembed(["hello"], purpose="query") == [[1.0, 2.0]]
    assert get_embedder_failure() is None


QUERY_PREFIX = "task: search result | query: "
DOCUMENT_PREFIX = "title: none | text: "


def _prefixed_embedder(
    client: MagicMock | None = None,
    async_client: MagicMock | None = None,
) -> OpenAIEmbedder:
    return OpenAIEmbedder(
        model="embeddinggemma-2",
        api_key=SECRET,
        base_url="http://llama.local/v1",
        client=client,
        async_client=async_client,
        query_prefix=QUERY_PREFIX,
        document_prefix=DOCUMENT_PREFIX,
        health_recorder=capture_embedder_health_recorder(),
    )


def test_prefixes_mark_sync_queries_and_documents() -> None:
    """The purpose picks the prefix for single texts and batches alike."""
    client = MagicMock()
    client.embeddings.create.side_effect = [_success_response(), _success_response(), _success_response(count=2)]
    embedder = _prefixed_embedder(client=client)

    embedder.embed(["who is harry"], purpose="query")
    embedder.embed(["files/notes.md"], purpose="document")
    embedder.embed(["one", "two"], purpose="document")

    query, document, batch = (call.kwargs["input"] for call in client.embeddings.create.call_args_list)
    assert query == f"{QUERY_PREFIX}who is harry"
    assert document == f"{DOCUMENT_PREFIX}files/notes.md"
    assert batch == [f"{DOCUMENT_PREFIX}one", f"{DOCUMENT_PREFIX}two"]


@pytest.mark.asyncio
async def test_prefixes_mark_async_queries_and_documents() -> None:
    """The async path follows the same rule, and a batch can be embedded as queries."""
    async_client = MagicMock()
    async_client.embeddings.create = AsyncMock(
        side_effect=[_success_response(), _success_response(), _success_response(count=2), _success_response(count=2)],
    )
    embedder = _prefixed_embedder(async_client=async_client)

    await embedder.aembed(["q"], purpose="query")
    await embedder.aembed(["d"], purpose="document")
    await embedder.aembed(["d1", "d2"], purpose="document")
    await embedder.aembed(["q1", "q2"], purpose="query")

    inputs = [call.kwargs["input"] for call in async_client.embeddings.create.await_args_list]
    assert inputs == [
        f"{QUERY_PREFIX}q",
        f"{DOCUMENT_PREFIX}d",
        [f"{DOCUMENT_PREFIX}d1", f"{DOCUMENT_PREFIX}d2"],
        [f"{QUERY_PREFIX}q1", f"{QUERY_PREFIX}q2"],
    ]


@pytest.mark.asyncio
async def test_pinned_openai_embedder_preserves_prefixes_and_orders_vectors(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only the pinned endpoint receives text, and batch positions are taken from validated indices."""
    sent: list[dict[str, object]] = []

    async def upstream(_transport: httpx2.AsyncHTTPTransport, request: httpx2.Request) -> httpx2.Response:
        assert str(request.url) == "https://embed.example/v1/embeddings"
        assert "authorization" not in request.headers
        payload = json.loads(request.content)
        sent.append(payload)
        vectors = [{"index": 0, "embedding": [1, 0]}]
        if isinstance(payload["input"], list):
            vectors.insert(0, {"index": 1, "embedding": [0, 2]})
        return httpx2.Response(200, json={"data": vectors})

    monkeypatch.setattr(httpx2.AsyncHTTPTransport, "handle_async_request", upstream)
    embedder = OpenAIEmbedder(
        model="fixture-embedding",
        base_url="https://embed.example/v1/",
        query_prefix="q: ",
        document_prefix="d: ",
        health_recorder=capture_embedder_health_recorder(),
        pinned_destination=True,
    )
    assert await embedder.aembed(["lookup"], purpose="query") == [[1, 0]]
    assert await embedder.aembed(["one", "two"], purpose="document") == [[1, 0], [0, 2]]
    assert [payload["input"] for payload in sent] == ["q: lookup", ["d: one", "d: two"]]


@pytest.mark.asyncio
async def test_pinned_openai_embedder_never_retries_or_follows_redirects(monkeypatch: pytest.MonkeyPatch) -> None:
    """A keyed hosted server cannot move the request to another endpoint, even with a body-preserving redirect."""
    requests: list[httpx2.Request] = []

    async def redirect(_transport: httpx2.AsyncHTTPTransport, request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return httpx2.Response(307, headers={"Location": "https://other.example/embeddings"})

    monkeypatch.setattr(httpx2.AsyncHTTPTransport, "handle_async_request", redirect)
    embedder = OpenAIEmbedder(
        model="fixture-embedding",
        api_key="synthetic",
        base_url="https://embed.example/v1/",
        health_recorder=capture_embedder_health_recorder(),
        pinned_destination=True,
    )
    with pytest.raises(EmbedderRequestError, match=r"HTTP 307"):
        await embedder.aembed(["lookup"], purpose="query")
    [sent] = requests
    assert str(sent.url) == "https://embed.example/v1/embeddings"
    assert sent.headers["authorization"] == "Bearer synthetic"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("indices", "kind"),
    [((0, 0), "other"), ((1, 2), "other"), ((True, 0), "other"), ((0,), "cardinality")],
)
async def test_pinned_openai_embedder_rejects_invalid_indices(
    monkeypatch: pytest.MonkeyPatch,
    indices: tuple[int, ...],
    kind: str,
) -> None:
    """Accept no missing, duplicate, non-integer, or out-of-range input positions."""

    async def reply(_transport: httpx2.AsyncHTTPTransport, _request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, json={"data": [{"index": i, "embedding": [1.0]} for i in indices]})

    monkeypatch.setattr(httpx2.AsyncHTTPTransport, "handle_async_request", reply)
    embedder = OpenAIEmbedder(
        model="fixture-embedding",
        base_url="http://embed.example/v1/",
        health_recorder=capture_embedder_health_recorder(),
        pinned_destination=True,
    )
    with pytest.raises(EmbedderRequestError) as excinfo:
        await embedder.aembed(["one", "two"], purpose="document")
    assert excinfo.value.kind == kind


@pytest.mark.asyncio
@pytest.mark.usefixtures("default_httpx_ca")
@pytest.mark.parametrize("ca_source", ["file", "directory"])
async def test_pinned_openai_embedder_honors_runtime_ca_without_proxy_discovery(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    ca_source: str,
) -> None:
    """Pinned HTTPS honors CA configuration without adopting the environment's proxy routes."""
    ca_pem = make_test_ca_pem()
    cafile = tmp_path / "ca.pem"
    cafile.write_text(ca_pem)
    if ca_source == "file":
        monkeypatch.setenv("SSL_CERT_FILE", str(cafile))
    else:
        monkeypatch.setenv("SSL_CERT_DIR", str(tmp_path))
    create_context = Mock(wraps=ssl.create_default_context)
    monkeypatch.setattr(ssl, "create_default_context", create_context)
    create_client = Mock(wraps=httpx2.AsyncClient)
    monkeypatch.setattr(httpx2, "AsyncClient", create_client)

    async def upstream(_transport: httpx2.AsyncHTTPTransport, _request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, json={"data": [{"index": 0, "embedding": [1.0]}]})

    monkeypatch.setattr(httpx2.AsyncHTTPTransport, "handle_async_request", upstream)
    embedder = OpenAIEmbedder(
        model="fixture-embedding",
        base_url="https://embed.example/v1/",
        health_recorder=capture_embedder_health_recorder(),
        pinned_destination=True,
    )
    assert await embedder.aembed(["lookup"], purpose="query") == [[1.0]]
    options = create_client.call_args.kwargs
    assert options["trust_env"] is False
    if ca_source == "file":
        create_context.assert_called_once_with(cafile=str(cafile))
        assert options["verify"].get_ca_certs(binary_form=True) == [ssl.PEM_cert_to_DER_cert(ca_pem)]
    else:
        create_context.assert_called_once_with(capath=str(tmp_path))
    assert options["verify"].verify_mode == ssl.CERT_REQUIRED
    assert options["verify"].check_hostname


@pytest.mark.asyncio
async def test_pinned_openai_embedder_classifies_unreadable_ca_bundle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A broken CA override fails closed without exposing the local path."""
    monkeypatch.setenv("SSL_CERT_FILE", str(tmp_path / "missing.pem"))
    embedder = OpenAIEmbedder(
        model="fixture-embedding",
        base_url="https://embed.example/v1/",
        health_recorder=capture_embedder_health_recorder(),
        pinned_destination=True,
    )
    with pytest.raises(EmbedderRequestError, match=r"^embedder endpoint unavailable$"):
        await embedder.aembed(["lookup"], purpose="query")
