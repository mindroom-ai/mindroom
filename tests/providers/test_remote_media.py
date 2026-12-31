"""Media URLs: the pipeline downloads every URL a route does not send, with one size cap and one failure rule.

Each family's bare adapter runs inside the production pipeline over a mock wire, and the media servers answer
through a mock transport, so what these tests prove is what the registry runs.
"""

from __future__ import annotations

import base64
import json
import ssl
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import httpcore
import httpx
import pytest
from cryptography.hazmat.primitives.serialization import Encoding
from httpcore2 import _ssl as model_tls
from httpx2 import _utils as model_proxy
from structlog.testing import capture_logs

from mindroom.llm.media import Audio, File, Image, Video
from mindroom.llm.messages import Message
from mindroom.llm.provider import ModelRequest, ToolSpec, complete
from mindroom.prompts import INLINE_MEDIA_FALLBACK_PROMPT
from mindroom.providers import model_http_client
from mindroom.providers.pipeline import remote_media
from mindroom.providers.pipeline import retry as retry_stage
from mindroom.providers.pipeline.media import _FALLBACK_MARKER
from tests.providers.family_support import CLAUDE_DEPRECATION_FILTER, FAMILIES
from tests.providers.golden_support import (
    Wire,
    hide_provider_environment,
    pipeline_provider,
    sse_response,
)
from tests.providers.openai_family_support import openai_family_adapter
from tests.public_fetch_helpers import public_dns, serve_routes
from tests.test_helpers import make_test_ca

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.llm.provider import ModelProvider

pytestmark = pytest.mark.filterwarnings(CLAUDE_DEPRECATION_FILTER)

_PNG = bytes.fromhex(
    "89504e470d0a1a0a0000000d4948445200000001000000010806000000"
    "1f15c4890000000d49444154789c636001000000050001a5f645400000000049454e44ae426082",
)
_PDF = b"%PDF-1.4\n%%EOF\n"
_NOTE = f"{_FALLBACK_MARKER}\n{INLINE_MEDIA_FALLBACK_PROMPT}"


@pytest.fixture(autouse=True)
def _isolated(monkeypatch: pytest.MonkeyPatch) -> None:
    hide_provider_environment(monkeypatch)
    monkeypatch.setattr(retry_stage, "_retry_delay_seconds", lambda _attempt: 0.0)
    # Even if media regresses to the model client, these tests must not dial real destinations.
    monkeypatch.setattr(model_http_client, "_loop_client", lambda: pytest.fail("Unexpected use of the model client"))


def _media_server(monkeypatch: pytest.MonkeyPatch, responses: dict[str, httpx.Response]) -> list[httpx.Request]:
    """Answer downloads after the guarded transport has checked each URL."""
    public_dns(monkeypatch)
    monkeypatch.setattr(model_proxy, "get_environment_proxies", dict)
    return serve_routes(monkeypatch, responses)


def _provider(family: str, root: Path, wire: Wire) -> ModelProvider:
    return pipeline_provider(FAMILIES[family].adapter(root, wire))


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


@pytest.mark.asyncio
async def test_claude_receives_downloaded_images_and_documents_inline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Claude gets every user turn's URL images and documents as bytes, a PDF too, beside media already inline."""
    downloaded = _media_server(
        monkeypatch,
        {
            "https://media.example/photo": httpx.Response(200, content=_PNG, headers={"content-type": "image/png"}),
            "https://media.example/notes": httpx.Response(
                200,
                content=b"# Notes\n",
                headers={"content-type": "text/markdown"},
            ),
            "https://media.example/report.pdf": httpx.Response(200, content=_PDF),
        },
    )
    wire = Wire(FAMILIES["anthropic"].reply())
    inline = Image(content=_PNG, mime_type="image/png")
    first = Message(role="user", content="Look.", images=[inline, Image(url="https://media.example/photo")])
    second = Message(
        role="user",
        content="Read.",
        files=[File(url="https://media.example/notes"), File(url="https://media.example/report.pdf")],
    )
    messages = [first, Message(role="assistant", content="Seen."), second]

    await complete(_provider("anthropic", tmp_path, wire), ModelRequest(messages=messages))

    png = {"type": "base64", "media_type": "image/png", "data": _b64(_PNG)}
    sent_first, _, sent_second = wire.body()["messages"]
    assert [block.get("source") for block in sent_first["content"]] == [None, png, png]
    assert [block.get("source") for block in sent_second["content"]] == [
        None,
        {"type": "text", "media_type": "text/plain", "data": "# Notes\n"},
        {"type": "base64", "media_type": "application/pdf", "data": _b64(_PDF)},
    ]
    assert [str(request.url) for request in downloaded] == [
        "https://media.example/photo",
        "https://media.example/notes",
        "https://media.example/report.pdf",
    ]
    assert first.images is not None
    assert first.images[1].url is not None, "the request's downloaded copies leave the input alone"


@pytest.mark.asyncio
async def test_cerebras_images_use_the_protected_download_stage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cerebras gets inline data even when a generic OpenAI model names its endpoint."""
    url = "https://media.example/generated.png"
    downloaded = _media_server(monkeypatch, {url: httpx.Response(200, content=_PNG)})
    wire = Wire(FAMILIES["cerebras"].reply())
    config = {
        "provider": "openai",
        "api": "chat_completions",
        "id": "test-model",
        "api_key": "test-key",
        "extra_kwargs": {"base_url": "https://api.cerebras.ai/v1/"},
    }
    message = Message(role="user", content="Look.", images=[Image(id="att_generated", url=url)])

    await complete(
        pipeline_provider(openai_family_adapter(config, tmp_path, wire.respond)),
        ModelRequest(messages=[message]),
    )

    assert [str(request.url) for request in downloaded] == [url]
    assert wire.body()["messages"][0]["content"][1] == {
        "type": "image_url",
        "image_url": {"url": f"data:image/png;base64,{_b64(_PNG)}"},
    }


@pytest.mark.asyncio
async def test_gemini_receives_downloaded_images_and_audio_and_fetches_files_and_videos(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Gemini fetches file and video URLs itself; image and audio URLs are downloaded and inlined."""
    downloaded = _media_server(
        monkeypatch,
        {
            "https://media.test/generated": httpx.Response(200, content=_PNG),
            "https://media.test/speech": httpx.Response(200, content=b"RIFF-speech"),
        },
    )
    wire = Wire(FAMILIES["gemini"].reply())
    message = Message(
        role="user",
        content="Use these",
        images=[Image(url="https://media.test/generated")],
        audio=[Audio(url="https://media.test/speech", format="wav")],
        files=[File(url="https://media.test/report.pdf", mime_type="application/pdf")],
        videos=[Video(url="https://media.test/clip.mp4")],
    )

    await complete(_provider("gemini", tmp_path, wire), ModelRequest(messages=[message]))

    parts = wire.body()["contents"][0]["parts"]
    inline = [
        (part["inlineData"]["mime_type"], base64.urlsafe_b64decode(part["inlineData"]["data"]))
        for part in parts
        if "inlineData" in part
    ]
    assert inline == [("image/png", _PNG), ("audio/wav", b"RIFF-speech")]
    assert [part["fileData"] for part in parts if "fileData" in part] == [
        {"file_uri": "https://media.test/clip.mp4", "mime_type": "video/mp4"},
        {"file_uri": "https://media.test/report.pdf", "mime_type": "application/pdf"},
    ]
    assert [str(request.url) for request in downloaded] == ["https://media.test/generated", "https://media.test/speech"]


@pytest.mark.asyncio
@pytest.mark.parametrize("cdn_url", [None, "https://cdn.test/generated.png"], ids=["direct", "cdn-redirect"])
async def test_ollama_receives_downloaded_images(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cdn_url: str | None,
) -> None:
    """Ollama gets the image bytes whether the URL serves them directly or redirects to a CDN."""
    url = "https://media.test/generated"
    responses = {cdn_url or url: httpx.Response(200, content=_PNG)}
    if cdn_url is not None:
        responses[url] = httpx.Response(302, headers={"location": cdn_url})
    downloaded = _media_server(monkeypatch, responses)
    wire = Wire(FAMILIES["ollama"].reply())
    message = Message(role="user", content="Look", images=[Image(url=url)])

    await complete(_provider("ollama", tmp_path, wire), ModelRequest(messages=[message]))

    assert [str(request.url) for request in downloaded] == ([url, cdn_url] if cdn_url else [url])
    assert wire.body()["messages"][-1]["images"] == [_b64(_PNG)]


@pytest.mark.asyncio
@pytest.mark.parametrize("proxy_scheme", [None, "http", "https"], ids=["direct", "http-proxy", "https-proxy"])
async def test_remote_media_trusts_a_system_ca_not_in_certifi(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    proxy_scheme: str | None,
) -> None:
    """The OS trust store applies to the media server and the HTTPS proxy, not just model API requests."""
    ca, _ = make_test_ca("Remote media test CA")
    cafile = tmp_path / "system-ca.pem"
    cafile.write_bytes(ca.public_bytes(Encoding.PEM))
    ca_der = ca.public_bytes(Encoding.DER)
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.delenv("SSL_CERT_DIR", raising=False)
    # Simulate an OS bundle containing a private CA without modifying the host trust store.
    paths = ssl.get_default_verify_paths()._replace(openssl_cafile=str(cafile), openssl_capath=str(tmp_path / "certs"))
    monkeypatch.setattr(ssl, "get_default_verify_paths", lambda: paths)
    monkeypatch.setattr(model_tls, "platform", SimpleNamespace(system=lambda: "Linux"))
    assert ca_der not in httpx.create_ssl_context().get_ca_certs(binary_form=True)

    public_dns(monkeypatch)
    proxies = {"https://": f"{proxy_scheme}://proxy.test:8443"} if proxy_scheme else {}
    monkeypatch.setattr(model_proxy, "get_environment_proxies", lambda: proxies)
    tls_hosts: list[str | None] = []

    class CACheckingStream(httpcore.AsyncMockStream):
        async def start_tls(
            self,
            ssl_context: ssl.SSLContext,
            server_hostname: str | None = None,
            timeout: float | None = None,  # noqa: ASYNC109 - Matches the httpcore interface.
        ) -> httpcore.AsyncNetworkStream:
            del timeout
            tls_hosts.append(server_hostname)
            assert ssl_context.verify_mode == ssl.CERT_REQUIRED
            assert ssl_context.check_hostname
            assert ca_der in ssl_context.get_ca_certs(binary_form=True)
            return self

    async def connect(_backend: httpcore.AnyIOBackend, *_args: object, **_kwargs: object) -> CACheckingStream:
        responses = [b"HTTP/1.1 200 Connection established\r\n\r\n"] if proxy_scheme else []
        responses.append(f"HTTP/1.1 200 OK\r\nContent-Length: {len(_PNG)}\r\n\r\n".encode() + _PNG)
        return CACheckingStream(responses)

    monkeypatch.setattr(httpcore.AnyIOBackend, "connect_tcp", connect)
    wire = Wire(FAMILIES["ollama"].reply())
    message = Message(role="user", content="Look", images=[Image(url="https://media.test/photo.png")])

    await complete(_provider("ollama", tmp_path, wire), ModelRequest(messages=[message]))

    assert tls_hosts == (["proxy.test", "media.test"] if proxy_scheme == "https" else ["media.test"])
    assert wire.body()["messages"][-1]["images"] == [_b64(_PNG)]


@pytest.mark.asyncio
async def test_chat_fetches_image_urls_and_receives_downloaded_files_and_audio(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Chat Completions sends an image URL for the provider to fetch; file and audio URLs are downloaded.

    A downloaded file is typed as its server declared, else by its URL's name, which also names a file without one.
    """
    downloaded = _media_server(
        monkeypatch,
        {
            "https://media.test/notes": httpx.Response(200, content=b"notes", headers={"content-type": "text/plain"}),
            "https://media.test/table.csv": httpx.Response(200, content=b"a,b"),
            "https://media.test/speech": httpx.Response(200, content=b"RIFF-speech"),
        },
    )
    wire = Wire(FAMILIES["openai_chat"].reply())
    message = Message(
        role="user",
        content="Use these",
        images=[Image(url="https://media.test/photo.png")],
        audio=[Audio(url="https://media.test/speech", format="wav")],
        files=[File(url="https://media.test/notes", filename="notes.txt"), File(url="https://media.test/table.csv")],
    )

    await complete(_provider("openai_chat", tmp_path, wire), ModelRequest(messages=[message]))

    assert wire.body()["messages"][-1]["content"] == [
        {"type": "text", "text": "Use these"},
        {"type": "image_url", "image_url": {"url": "https://media.test/photo.png"}},
        {"type": "input_audio", "input_audio": {"data": _b64(b"RIFF-speech"), "format": "wav"}},
        {"type": "file", "file": {"filename": "notes.txt", "file_data": f"data:text/plain;base64,{_b64(b'notes')}"}},
        {"type": "file", "file": {"filename": "table.csv", "file_data": f"data:text/csv;base64,{_b64(b'a,b')}"}},
    ]
    assert [str(request.url) for request in downloaded] == [
        "https://media.test/speech",
        "https://media.test/notes",
        "https://media.test/table.csv",
    ]


@pytest.mark.asyncio
async def test_responses_fetches_image_and_file_urls_itself(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Responses sends image and file URLs for the provider to fetch, so nothing is downloaded."""
    downloaded = _media_server(monkeypatch, {})
    wire = Wire(FAMILIES["openai_responses"].reply())
    message = Message(
        role="user",
        content="Use these",
        images=[Image(url="https://media.test/photo.png")],
        files=[File(url="https://media.test/report.pdf")],
    )

    await complete(_provider("openai_responses", tmp_path, wire), ModelRequest(messages=[message]))

    assert wire.body()["input"][-1]["content"] == [
        {"type": "input_text", "text": "Use these"},
        {"type": "input_image", "image_url": "https://media.test/photo.png"},
        {"type": "input_file", "file_url": "https://media.test/report.pdf"},
    ]
    assert downloaded == []


@pytest.mark.asyncio
async def test_openrouter_downloads_remote_video_inline_and_falls_back_when_unreachable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OpenRouter downloads remote video URLs as inline data URLs and falls back cleanly if unreachable."""
    clip = httpx.Response(200, content=b"webm-video", headers={"content-type": "video/webm"})
    downloaded = _media_server(monkeypatch, {"https://media.test/clip.webm": clip})
    spec = replace(
        FAMILIES["openai_chat"],
        config={"provider": "openrouter", "id": "google/gemini-4-neon", "api_key": "test-key"},
    )
    wire = Wire(spec.reply(), spec.reply())
    provider = pipeline_provider(spec.adapter(tmp_path, wire))
    ok_msg = Message(role="user", content="Watch", videos=[Video(url="https://media.test/clip.webm")])
    missing_msg = Message(role="user", content="Watch", videos=[Video(url="https://media.test/missing.mp4")])

    await complete(provider, ModelRequest(messages=[ok_msg]))
    await complete(provider, ModelRequest(messages=[missing_msg]))

    assert wire.body(0)["messages"][-1]["content"] == [
        {"type": "text", "text": "Watch"},
        {"type": "video_url", "video_url": {"url": f"data:video/webm;base64,{_b64(b'webm-video')}"}},
    ]
    assert [str(request.url) for request in downloaded] == [
        "https://media.test/clip.webm",
        "https://media.test/missing.mp4",
    ]
    assert spec.user_text(wire.body(1)) == f"Watch\n\n{_NOTE}"


def _url_media(kind: str, url: str) -> dict[str, Any]:
    media = {
        "image": Image(url=url),
        "file": File(url=url, mime_type="text/plain"),
        "audio": Audio(url=url, format="wav"),
    }
    return {{"image": "images", "file": "files", "audio": "audio"}[kind]: [media[kind]]}


# Each family with a media kind it neither sends by URL nor omits, so the pipeline downloads it.
_DOWNLOADED = [
    ("anthropic", "image"),
    ("anthropic", "file"),
    ("gemini", "image"),
    ("gemini", "audio"),
    ("gemini_vertexai", "image"),
    ("ollama", "image"),
    ("openai_chat", "file"),
    ("openai_chat", "audio"),
]


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["unreachable", "oversized", "empty"])
@pytest.mark.parametrize(("family", "kind"), _DOWNLOADED)
async def test_media_a_url_cannot_supply_reaches_every_family_as_the_media_note(
    family: str,
    kind: str,
    source: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A URL that fails, is empty, or exceeds the download cap sends the media fallback's note on every family.

    The media is never dropped silently.
    """
    monkeypatch.setattr(remote_media, "_DOWNLOAD_LIMIT_BYTES", 128)
    url = f"https://media.test/{source}"
    _media_server(
        monkeypatch,
        {
            "https://media.test/oversized": httpx.Response(200, content=b"0" * 256),
            "https://media.test/empty": httpx.Response(200, content=b""),
        },
    )
    spec = FAMILIES[family]
    wire = Wire(spec.reply())
    message = Message(role="user", content="Look", **_url_media(kind, url))

    turn = await complete(_provider(family, tmp_path, wire), ModelRequest(messages=[message]))

    assert (turn.content, len(wire.requests)) == ("ok", 1)
    assert spec.user_text(wire.body()) == f"Look\n\n{_NOTE}"


# Media of each kind that needs no download, beside a URL that cannot supply one, and the text that marks it sent.
_KEPT_BESIDE = {
    "image": (Image(id="kept", content=_PNG, mime_type="image/png"), _b64(_PNG)),
    "file": (File(id="kept", content=_PDF, filename="kept.pdf", mime_type="application/pdf"), _b64(_PDF)),
    "audio": (Audio(id="kept", content=b"RIFF-kept", format="wav"), _b64(b"RIFF-kept")),
}


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["unreachable", "empty"])
@pytest.mark.parametrize(("family", "kind"), _DOWNLOADED)
async def test_a_url_that_cannot_be_downloaded_leaves_the_rest_of_the_media_in_the_request(
    family: str,
    kind: str,
    source: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The failed or empty download names its own item, so only that item is left out and the note names it."""
    _media_server(monkeypatch, {"https://media.test/empty": httpx.Response(200, content=b"")})
    spec = FAMILIES[family]
    wire = Wire(spec.reply())
    field = {"image": "images", "file": "files", "audio": "audio"}[kind]
    [unreachable] = _url_media(kind, f"https://media.test/{source}")[field]
    kept, kept_marker = _KEPT_BESIDE[kind]
    message = Message(role="user", content="Look", **{field: [replace(unreachable, id="att_gone"), kept]})

    turn = await complete(_provider(family, tmp_path, wire), ModelRequest(messages=[message]))

    assert (turn.content, len(wire.requests)) == ("ok", 1)
    sent = json.dumps(wire.body())
    assert f"Look\\n\\n{_FALLBACK_MARKER}\\nNot sent: {kind} (att_gone)." in sent
    assert kept_marker in sent or kept_marker.replace("+", "-").replace("/", "_") in sent


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("url", "redirect"),
    [
        ("http://127.0.0.1:8188/view", False),
        ("http://[::1]:9000/view", False),
        ("http://10.0.0.1/view", False),
        ("http://169.254.1.2/view", False),
        ("http://169.254.169.254/view", False),
        ("https://reader:fixture-pass@media.test/view", False),
        ("//media.test/view", False),
        ("http://127.0.0.1:8188/view", True),
    ],
    ids=["loopback", "ipv6", "private", "link-local", "metadata", "userinfo", "scheme-relative", "redirect"],
)
async def test_refused_media_destinations_fall_back_without_sending_to_the_target(
    url: str,
    redirect: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Refusal on any hop drops only the affected image and keeps credentials out of the log."""
    signed_url = f"{url}?signature=fixture-sig#fixture-fragment"
    start = "https://media.test/redirect?signature=fixture-sig#fixture-fragment"
    routes = {start: httpx.Response(302, headers={"Location": signed_url})} if redirect else {}
    downloaded = _media_server(monkeypatch, routes)
    if redirect:
        monkeypatch.setattr(model_proxy, "get_environment_proxies", lambda: {"all://": "http://proxy.test:8080"})
    wire = Wire(FAMILIES["ollama"].reply())
    kept, _ = _KEPT_BESIDE["image"]
    image = Image(id="att_gone", url=start if redirect else signed_url)
    message = Message(role="user", content="Look", images=[image, kept])

    with capture_logs() as logs:
        await complete(_provider("ollama", tmp_path, wire), ModelRequest(messages=[message]))

    assert [str(request.url) for request in downloaded] == ([start] if redirect else [])
    sent = wire.body()["messages"][-1]
    assert sent["content"].startswith(f"Look\n\n{_FALLBACK_MARKER}\nNot sent: image (att_gone).")
    assert sent["images"] == [_b64(_PNG)]
    [unavailable] = [log for log in logs if log["event"] == "remote_media_unavailable"]
    assert "not allowed for a public fetch" in unavailable["error"]
    logged_url = start.partition("?")[0] if redirect else url.replace("reader:fixture-pass", "***")
    if url.startswith("//"):
        logged_url = None
    assert unavailable["url"] == logged_url
    recorded = json.dumps(logs, default=str)
    assert not any(secret in recorded for secret in ("fixture-pass", "fixture-sig", "fixture-fragment"))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "body", "reason"),
    [(403, b"", {"status_code": 403}), (200, b"0" * 256, {"error": "The response exceeds the 128-byte limit."})],
    ids=["forbidden", "oversized"],
)
async def test_a_url_that_cannot_be_downloaded_logs_only_its_scheme_host_and_path(
    status: int,
    body: bytes,
    reason: dict[str, object],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """HTTP and size failures are logged with their reason but without the query and fragment."""
    monkeypatch.setattr(remote_media, "_DOWNLOAD_LIMIT_BYTES", 128)
    url = "https://media.test/signed/cat.png?signature=fixture-sig#fixture-fragment"
    downloaded = _media_server(monkeypatch, {url: httpx.Response(status, content=body)})
    wire = Wire(FAMILIES["ollama"].reply())
    message = Message(role="user", content="Look", images=[Image(url=url)])

    with capture_logs() as logs:
        await complete(_provider("ollama", tmp_path, wire), ModelRequest(messages=[message]))

    assert [str(request.url) for request in downloaded] == [url]
    assert [log for log in logs if log["event"] == "remote_media_unavailable"] == [
        {
            "event": "remote_media_unavailable",
            "log_level": "warning",
            "kind": "image",
            "url": url.partition("?")[0],
            **reason,
        },
    ]


@pytest.mark.asyncio
async def test_a_guidance_retry_resends_the_downloaded_media_without_downloading_again(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The malformed-call guidance retry sends the bytes the first attempt downloaded."""
    downloaded = _media_server(monkeypatch, {"https://media.test/generated": httpx.Response(200, content=_PNG)})
    malformed = {"candidates": [{"content": {"role": "model", "parts": []}, "finishReason": "MALFORMED_FUNCTION_CALL"}]}
    wire = Wire(sse_response([malformed]), FAMILIES["gemini"].reply())
    tool = ToolSpec(name="get_weather", description="Weather.", parameters={"type": "object"}, strict=None)
    message = Message(role="user", content="Look", images=[Image(url="https://media.test/generated")])

    await complete(_provider("gemini", tmp_path, wire), ModelRequest(messages=[message], tools=[tool]))

    assert len(wire.requests) == 2
    assert all("inlineData" in json.dumps(wire.body(index)) for index in range(2))
    assert [str(request.url) for request in downloaded] == ["https://media.test/generated"]


@pytest.mark.asyncio
@pytest.mark.parametrize("url", ["https://media.test/expired.png", "file:///srv/photo.png"])
async def test_a_url_the_provider_cannot_fetch_reaches_the_model_as_the_media_note(
    url: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A URL the route sends goes to the provider whatever it names, and the provider's rejection sends the note."""
    downloaded = _media_server(monkeypatch, {})
    rejected = httpx.Response(400, json={"error": {"message": "Invalid image URL", "type": "invalid_request_error"}})
    spec = FAMILIES["openai_chat"]
    wire = Wire(rejected, spec.reply())
    message = Message(role="user", content="Look", images=[Image(url=url)])

    turn = await complete(_provider("openai_chat", tmp_path, wire), ModelRequest(messages=[message]))

    assert turn.content == "ok"
    assert wire.body(0)["messages"][-1]["content"][1] == {"type": "image_url", "image_url": {"url": url}}
    assert spec.user_text(wire.body()) == f"Look\n\n{_NOTE}"
    assert downloaded == []


@pytest.mark.asyncio
async def test_downloaded_audio_without_a_format_keeps_the_type_its_server_or_url_names(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Audio a tool returns as a bare URL, such as an MP3, is sent as the format its server or URL name says.

    A declared type that names no audio leaves the URL's name to decide, and an explicit format stands whatever the
    server declares.
    """
    _media_server(
        monkeypatch,
        {
            "https://media.test/speech": httpx.Response(200, content=b"ID3-a", headers={"content-type": "audio/mpeg"}),
            "https://media.test/song.mp3": httpx.Response(200, content=b"ID3-b"),
            "https://media.test/track.mp3": httpx.Response(
                200,
                content=b"ID3-d",
                headers={"content-type": "application/octet-stream"},
            ),
            "https://media.test/clip": httpx.Response(200, content=b"RIFF-c", headers={"content-type": "audio/mpeg"}),
        },
    )
    audio = [
        Audio(url="https://media.test/speech"),
        Audio(url="https://media.test/song.mp3"),
        Audio(url="https://media.test/track.mp3"),
        Audio(url="https://media.test/clip", format="wav"),
    ]
    chat_wire, gemini_wire = Wire(FAMILIES["openai_chat"].reply()), Wire(FAMILIES["gemini"].reply())
    request = ModelRequest(messages=[Message(role="user", content="Listen", audio=audio)])

    await complete(_provider("openai_chat", tmp_path, chat_wire), request)
    await complete(_provider("gemini", tmp_path, gemini_wire), request)

    chat_parts = chat_wire.body()["messages"][-1]["content"][1:]
    assert [part["input_audio"]["format"] for part in chat_parts] == ["mp3", "mp3", "mp3", "wav"]
    gemini_parts = gemini_wire.body()["contents"][0]["parts"][1:]
    assert [part["inlineData"]["mime_type"] for part in gemini_parts] == [
        "audio/mpeg",
        "audio/mp3",
        "audio/mp3",
        "audio/wav",
    ]


@pytest.mark.asyncio
async def test_a_downloaded_file_the_server_calls_octet_stream_is_typed_and_named_by_its_url(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``application/octet-stream`` names no type, so a file's URL name types and names it, as worker media does."""
    untyped = {"content-type": "application/octet-stream"}
    _media_server(
        monkeypatch,
        {"https://media.test/files/report.pdf": httpx.Response(200, content=_PDF, headers=untyped)},
    )
    wire = Wire(FAMILIES["openai_chat"].reply())
    message = Message(role="user", content="Read", files=[File(url="https://media.test/files/report.pdf")])

    await complete(_provider("openai_chat", tmp_path, wire), ModelRequest(messages=[message]))

    assert wire.body()["messages"][-1]["content"][1] == {
        "type": "file",
        "file": {"filename": "report.pdf", "file_data": f"data:application/pdf;base64,{_b64(_PDF)}"},
    }
