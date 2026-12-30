"""OpenAI-family SDK request encoding and per-stream raw response decoding."""

from __future__ import annotations

import json
from contextlib import aclosing
from datetime import UTC, datetime
from typing import TYPE_CHECKING
from unittest.mock import Mock

import httpx2
import openai
import pytest
from openai._models import FinalRequestOptions
from openai._utils._json import openapi_dumps
from openai.types import Model
from openai.types.chat import ChatCompletion, ChatCompletionChunk
from openai.types.responses import CompactedResponse, Response

from mindroom.config.models import ModelConfig
from mindroom.constants import resolve_runtime_paths
from mindroom.llm.errors import ProviderUnavailable
from mindroom.llm.messages import Message
from mindroom.llm.provider import ModelRequest, TextDelta
from mindroom.providers.openai.adapter_common import raw_stream, with_large_fields_untyped
from mindroom.providers.openai.build import build_provider
from mindroom.providers.openai.sdk_client import AsyncOpenAI, _encoded_body
from tests.providers.bare_adapter import completed
from tests.providers.openai_family_support import provider_runtime, write_cli_logins

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path
    from typing import Literal


def test_an_encoded_body_is_the_one_the_sdk_encodes() -> None:
    """Encoding each member and list item alone gives the bytes of encoding the body in one call."""
    body = {
        "model": "gpt-test",
        "messages": [
            {"role": "user", "content": "What should I pack? Café ☕"},
            {"role": "user", "content": [{"type": "text", "text": "sent"}], "at": datetime(2026, 1, 1, tzinfo=UTC)},
        ],
        "tools": (),
        "stop": ["\n\n"],
        "empty": [],
        "temperature": 0.5,
        "stream": True,
        "metadata": {"note": None},
        1: "a key that is not a string",
    }

    assert _encoded_body(body) == openapi_dumps(body)
    assert _encoded_body({}) == openapi_dumps({})


def _client(
    sent: list[httpx2.Request],
    client_class: type[openai.AsyncOpenAI] = AsyncOpenAI,
    **options: object,
) -> openai.AsyncOpenAI:
    """Return a client built with ``options``, answering each request it sends with a listing or an uploaded file."""

    def respond(request: httpx2.Request) -> httpx2.Response:
        sent.append(request)
        if request.method == "GET":
            return httpx2.Response(200, json={"object": "list", "data": []})
        file = {
            "id": "file_1",
            "object": "file",
            "bytes": 5,
            "created_at": 1,
            "filename": "notes.txt",
            "purpose": "assistants",
            "status": "processed",
        }
        return httpx2.Response(200, json=file)

    return client_class(
        api_key="test-key",
        base_url="https://api.example.test/v1",
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(respond)),
        max_retries=0,
        **options,
    )


@pytest.mark.asyncio
async def test_requests_with_files_a_form_or_no_body_send_what_the_sdk_builds() -> None:
    """Requests with files, a multipart content type, no body, or content beside a body reach the SDK unchanged."""
    sent: list[httpx2.Request] = []
    client = _client(sent)

    await client.files.create(file=("notes.txt", b"hello"), purpose="assistants")
    multipart = {"headers": {"Content-Type": "multipart/form-data"}}
    await client.post("/uploads", cast_to=httpx2.Response, body={"purpose": "assistants"}, options=multipart)
    await client.post("/uploads", cast_to=httpx2.Response, body={"purpose": "assistants"}, files=[("file", b"hi")])
    await client.models.list()
    configured = _client(sent, default_headers={"Content-Type": "multipart/form-data"})
    await configured.post("/uploads", cast_to=httpx2.Response, body={"purpose": "assistants"})

    both = FinalRequestOptions.construct(method="post", url="/uploads", json_data={"purpose": "x"}, content=b"raw")
    with pytest.raises(TypeError, match="Passing both `content` and `json_data` is not supported"):
        await client.request(httpx2.Response, both)

    upload, form, files, listing, configured_form = sent
    sent_to = [(request.method, request.url.path) for request in sent]
    assert sent_to == [
        ("POST", "/v1/files"),
        *[("POST", "/v1/uploads")] * 2,
        ("GET", "/v1/models"),
        ("POST", "/v1/uploads"),
    ]
    assert upload.headers["content-type"].startswith("multipart/form-data; boundary=")
    assert b'name="purpose"\r\n\r\nassistants' in upload.content
    assert b'filename="notes.txt"' in upload.content
    assert b"\r\n\r\nhello\r\n" in upload.content
    assert form.headers["content-type"].startswith("multipart/form-data; boundary=")
    assert b'name="purpose"\r\n\r\nassistants' in form.content
    assert b'name="file"; filename="upload"\r\nContent-Type: application/octet-stream\r\n\r\nhi\r\n' in files.content
    assert listing.content == b""
    assert configured_form.headers["content-type"].startswith("multipart/form-data; boundary=")
    assert b'name="purpose"\r\n\r\nassistants' in configured_form.content


@pytest.mark.parametrize("api", ["chat-grouped", "chat-split", "responses"])
@pytest.mark.asyncio
async def test_a_request_is_the_one_the_sdks_own_client_sends(api: str) -> None:
    """The method, URL, headers (the User-Agent included) and body bytes are the SDK's own client's for the same call."""
    history = [{"role": "user", "content": f"Message {index}: Café ☕"} for index in range(3)]
    function = {"name": "lookup", "description": "Look it up.", "parameters": {"type": "object"}}
    messages = history
    if api.startswith("chat-"):
        image_parts = [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image}"}}
            for image in ("aW1hZ2UtMQ==", "aW1hZ2UtMg==")
        ]
        contents = [image_parts] if api == "chat-grouped" else [[part] for part in image_parts]
        messages = [*history, *({"role": "user", "content": content} for content in contents)]
        large = ("messages", "tools")
        kwargs = {"model": "gpt-test", "messages": messages, "tools": [{"type": "function", "function": function}]}
    else:
        large = ("input", "tools")
        kwargs = {"model": "gpt-test", "input": history, "tools": [{"type": "function", **function}]}
    kwargs = with_large_fields_untyped({**kwargs, "temperature": 0.5, "extra_body": {"seed": 7}}, large)
    sent: list[httpx2.Request] = []

    for client_class in (openai.AsyncOpenAI, AsyncOpenAI):
        client = _client(sent, client_class)
        resource = client.responses if api == "responses" else client.chat.completions
        await resource.create(**kwargs)

    sdk, ours = sent
    assert (ours.method, ours.url, ours.headers.raw, ours.content) == (
        sdk.method,
        sdk.url,
        sdk.headers.raw,
        sdk.content,
    )
    assert b"Message 2" in ours.content
    if api.startswith("chat-"):
        assert json.loads(ours.content)["messages"] == messages


_CHAT_CHUNK = {
    "id": "chatcmpl_1",
    "created": 1,
    "model": "gpt-test",
    "object": "chat.completion.chunk",
    "choices": [{"index": 0, "delta": {"content": "pong"}}],
}


def _sse(*frames: object) -> bytes:
    return b"".join(f"data: {json.dumps(frame)}\n\n".encode() for frame in frames)


class _SSEBody(httpx2.AsyncByteStream):
    """A single-pass body whose remaining bytes can be drained by a new iterator."""

    def __init__(self, *chunks: bytes) -> None:
        self._chunks = iter(chunks)
        self.drained = False
        self.closed = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self._chunks:
            yield chunk
        self.drained = True

    async def aclose(self) -> None:
        self.closed = True


@pytest.mark.parametrize(
    ("provider", "api", "path", "ending"),
    [
        ("openai", "chat_completions", "/v1/chat/completions", "done"),
        ("openai", "responses", "/v1/responses", "done"),
        ("azure", "chat_completions", "/openai/deployments/gpt-test/chat/completions", "done"),
        ("codex", "responses", "/backend-api/codex/responses", "done"),
        ("openai", "chat_completions", "/v1/chat/completions", "error"),
        ("openai", "responses", "/v1/responses", "early-close"),
    ],
)
@pytest.mark.asyncio
async def test_adapters_bypass_stream_model_construction_and_preserve_sdk_lifecycle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    provider: str,
    api: Literal["chat_completions", "responses"],
    path: str,
    ending: str,
) -> None:
    """Streaming still honors [DONE], drains HTTP/1.1, propagates SDK errors, and closes the response."""
    if provider == "azure":
        options = {"azure_endpoint": "https://azure.example.test"}
    elif provider == "codex":
        options = {"codex_home": write_cli_logins(tmp_path)["<codex_home>"]}
    else:
        options = {"base_url": "https://api.example.test/v1"}
    if api == "chat_completions":
        frames = [_CHAT_CHUNK]
    else:
        frames = [
            {"type": "response.output_text.delta", "delta": "pong"},
            {"type": "response.completed", "response": {"status": "completed", "output": []}},
        ]
    end = (
        _sse({"error": {"message": "backend stopped", "code": "server_error"}})
        if ending == "error"
        else b"data: [DONE]\n\n"
    )
    # The null and list frames are heartbeats. The SDK must drain, not decode, the bytes after [DONE].
    body = _SSEBody(_sse(None, [], *frames), end, b"data: not JSON\n\n")
    response = httpx2.Response(200, headers={"content-type": "text/event-stream"}, stream=body)

    def respond(request: httpx2.Request) -> httpx2.Response:
        assert request.url.path == path
        return response

    monkeypatch.setattr(
        openai._base_client,
        "construct_type",
        Mock(side_effect=AssertionError("constructed an SSE model")),
    )
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(respond)) as http:
        runtime = provider_runtime(
            resolve_runtime_paths(config_path=tmp_path / "config.yaml", process_env={}),
            http_client=http,
        )
        config = ModelConfig(
            provider=provider,
            api=api if provider == "openai" else None,
            id="gpt-test",
            api_key="test-key",
            extra_kwargs=options,
        )
        adapter = build_provider(config, runtime)
        request = ModelRequest(messages=[Message(role="user", content="ping")])
        async with aclosing(adapter.stream(request)) as stream:
            assert await anext(stream) == TextDelta("pong")
            if ending == "error":
                with pytest.raises(ProviderUnavailable, match="backend stopped") as failure:
                    await anext(stream)
                assert isinstance(failure.value.__cause__, openai.APIError)
            elif ending == "done":
                assert completed([event async for event in stream]).message.content == "pong"
        assert response.is_closed
        assert body.closed
        assert body.drained is (ending == "done")


@pytest.mark.asyncio
async def test_raw_stream_leaves_other_sdk_returns_typed() -> None:
    """Only the opted-in stream yields raw frames, even on the same client used for typed calls."""

    def respond(request: httpx2.Request) -> httpx2.Response:
        if request.method == "GET":
            return httpx2.Response(200, json={"object": "list", "data": [{"id": "gpt-test", "object": "model"}]})
        if json.loads(request.content).get("stream"):
            return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=_sse(_CHAT_CHUNK))
        return httpx2.Response(200, json={"id": "reply_1", "output": [], "choices": []})

    http = httpx2.AsyncClient(transport=httpx2.MockTransport(respond))
    async with AsyncOpenAI(api_key="test-key", base_url="https://api.example.test/v1", http_client=http) as client:
        chat = client.chat.completions
        async with await chat.create(model="gpt-test", messages=[], stream=True) as sdk_stream:
            assert [frame async for frame in raw_stream(sdk_stream)] == [_CHAT_CHUNK]
        async with await chat.create(model="gpt-test", messages=[], stream=True) as sdk_stream:
            [chunk] = [frame async for frame in sdk_stream]
            assert isinstance(chunk, ChatCompletionChunk)
        assert isinstance(await chat.create(model="gpt-test", messages=[], stream=False), ChatCompletion)
        assert isinstance(await client.responses.create(model="gpt-test", input="ping", stream=False), Response)
        assert isinstance((await client.models.list()).data[0], Model)
        assert isinstance(await client.responses.compact(model="gpt-test", input=[]), CompactedResponse)
