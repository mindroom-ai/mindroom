"""Runtime payload logging policy exercised through the real adapter and request pipeline."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING
from unittest.mock import Mock

import httpx
import pytest
from structlog.testing import capture_logs

from mindroom.config.models import DebugConfig, ModelConfig
from mindroom.constants import resolve_runtime_paths
from mindroom.llm.errors import ProviderError
from mindroom.llm.media import File
from mindroom.llm.messages import Message
from mindroom.llm.provider import ModelRequest, ProviderCallSink, complete
from mindroom.llm.request_context import bind_llm_request_log_context
from mindroom.providers.openai.build import build_provider
from mindroom.providers.pipeline import remote_media
from mindroom.providers.pipeline import request_log as request_log_stage
from mindroom.providers.pipeline import retry as retry_stage
from mindroom.providers.pipeline.compose import wrap_provider
from mindroom.providers.pipeline.fallback import ChainModel, fallback_stream
from mindroom.providers.pipeline.request_log import RequestLog
from mindroom.providers.pipeline.wrapped import WrappedProvider
from tests.providers.golden_support import Wire, sse_response
from tests.providers.openai_family_support import provider_runtime

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from mindroom.llm.provider import ModelProvider
    from mindroom.llm.usage import ProviderCall

_SOURCE = "source-payload-canary-8251"
_OUTPUT = "output-payload-canary-6294"


def _reply() -> httpx.Response:
    return sse_response(
        [
            {"opaque": _OUTPUT, "choices": [{"index": 0, "delta": {"content": _OUTPUT}, "finish_reason": None}]},
            {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
            {"choices": [], "usage": {"prompt_tokens": 12, "completion_tokens": 5, "total_tokens": 17}},
            "[DONE]",
        ],
    )


def _provider(root: Path, wire: Wire, *, debug: bool = True) -> ModelProvider:
    paths = resolve_runtime_paths(config_path=root / "config.yaml", storage_path=root, process_env={})
    adapter = build_provider(
        ModelConfig(provider="openai", id="test-model", api="chat_completions", extra_kwargs={"api_key": "test-key"}),
        provider_runtime(paths, http_client=wire.client),
    )
    return wrap_provider(
        adapter,
        idle_timeout_seconds=None,
        media_fallback_prompt="Media unavailable.",
        request_log=RequestLog(
            model_name="default",
            configured_provider="openai",
            debug=DebugConfig(log_llm_requests=debug, llm_request_log_dir=str(root / "logs")),
            storage_root=root,
        ),
    )


def _persisted(root: Path) -> str:
    return "".join(path.read_text() for path in root.rglob("*.jsonl"))


@pytest.mark.asyncio
@pytest.mark.parametrize("debug", [False, True])
@pytest.mark.parametrize("opt_out", [False, True])
async def test_payload_policy_preserves_configured_defaults(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    debug: bool,
    opt_out: bool,
) -> None:
    """Opt-out suppresses both records, even with debug on; omitted policy preserves configured logging."""
    wire = Wire(_reply())
    # Observe the file-log boundary while retaining its real serialization and writes for ordinary requests.
    record_writer = Mock(wraps=request_log_stage._write_request_record)
    monkeypatch.setattr(request_log_stage, "_write_request_record", record_writer)
    provider = _provider(tmp_path, wire, debug=debug)
    calls: list[ProviderCall] = []
    request = ModelRequest(
        messages=[Message(role="user", content=_SOURCE)],
        provider_call_sink=ProviderCallSink(record=calls.append),
    )
    if opt_out:
        request = replace(request, log_payloads=False)
    with capture_logs() as logs, bind_llm_request_log_context(full_prompt=_SOURCE):
        turn = await complete(provider, request)
        # Response content and provider data are also input on a continuation.
        assert turn.message.provider_data["model_extra"]["opaque"] == _OUTPUT
        await complete(provider, replace(request, messages=(*request.messages, turn.message)))

    assert turn.content == _OUTPUT
    assert len(wire.requests) == len(calls) == 2
    assert all(call.outcome == "completed" and call.tokens is not None for call in calls)
    assert _SOURCE in wire.requests[0].content.decode()
    assert _OUTPUT in wire.requests[1].content.decode()
    assert all("log_payloads" not in wire.body(index) for index in range(2))
    persisted = _persisted(tmp_path)
    assert record_writer.call_count == (2 if debug and not opt_out else 0)
    if debug and not opt_out:
        records = [json.loads(line) for line in persisted.splitlines()]
        assert [record.get("record", "request") for record in records] == ["request", "response"] * 2
        assert _SOURCE in persisted
        assert _OUTPUT in persisted
    else:
        assert persisted == ""
    assert _SOURCE not in str(logs)
    assert _OUTPUT not in str(logs)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["retry", "fallback", "error", "media", "guidance"])
async def test_opt_out_failure_diagnostics_never_echo_payloads(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    """A provider error may echo either body; retries and fallback keep only content-free diagnostics."""
    monkeypatch.setattr(retry_stage, "_retry_delay_seconds", lambda _attempt: 0.0)
    error = httpx.Response(
        400 if mode in {"error", "media"} else 503,
        json={"error": {"message": f"Unsupported file type: {_SOURCE} {_OUTPUT}"}},
    )
    if mode == "guidance":
        error = sse_response(
            [
                {
                    "choices": [
                        {
                            "index": 0,
                            "delta": {},
                            "finish_reason": "stop",
                            "native_finish_reason": "MALFORMED_FUNCTION_CALL",
                        },
                    ],
                },
                "[DONE]",
            ],
        )
    wire = Wire(error, _reply()) if mode in {"retry", "media", "guidance"} else Wire(error)
    provider = _provider(tmp_path, wire)
    calls: list[ProviderCall] = []
    request = ModelRequest(
        messages=[Message(role="user", content=_SOURCE)],
        log_payloads=False,
        provider_call_sink=ProviderCallSink(record=calls.append),
    )
    fallback_wire = Wire(_reply())
    if mode == "media":
        request = replace(
            request,
            messages=[
                Message(
                    role="user",
                    content=_SOURCE,
                    files=[
                        File(
                            id="file-canary",
                            content=_SOURCE.encode(),
                            filename="example.txt",
                            mime_type="text/plain",
                        ),
                    ],
                ),
            ],
        )
    if mode == "fallback":
        request = replace(request, overrides=replace(request.overrides, transient_retries="fallback"))
        secondary = _provider(tmp_path / "secondary", fallback_wire)

        provider = WrappedProvider(
            provider,
            partial(
                fallback_stream,
                model_name="primary",
                cooldown_key=str(tmp_path),
                chain=[
                    ChainModel(
                        "secondary",
                        None,
                        lambda: secondary,
                        str(tmp_path / "secondary"),
                    ),
                ],
            ),
        )
    with capture_logs() as logs:
        if mode == "error":
            with pytest.raises(ProviderError):
                await complete(provider, request)
        else:
            assert (await complete(provider, request)).content == _OUTPUT
    assert _persisted(tmp_path) == ""
    assert _SOURCE not in str(logs)
    assert _OUTPUT not in str(logs)
    assert len(calls) == (1 if mode == "error" else 2)
    if mode == "retry":
        assert any(entry["event"] == "provider_request_retried" for entry in logs)
    if mode == "fallback":
        assert len(fallback_wire.requests) == 1
        assert any(entry["event"] == "model_fallback_used" for entry in logs)
    if mode == "media":
        assert "file" in str(wire.body(0))
        assert "file_data" not in str(wire.body(1))
    if mode == "guidance":
        assert "previous function call was malformed" in str(wire.body(1))


@pytest.mark.asyncio
async def test_opt_out_cancellation_keeps_attempt_metrics_without_payloads(tmp_path: Path) -> None:
    """Cancellation after partial output closes the real stream and records an interrupted attempt."""
    waiting = asyncio.Event()

    class WaitingBody(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield f'data: {{"choices":[{{"index":0,"delta":{{"content":"{_OUTPUT}"}},"finish_reason":null}}]}}\n\n'.encode()
            waiting.set()
            await asyncio.Event().wait()

    wire = Wire(httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=WaitingBody()))
    calls: list[ProviderCall] = []
    provider = _provider(tmp_path, wire)
    request = ModelRequest(
        messages=[Message(role="user", content=_SOURCE)],
        log_payloads=False,
        provider_call_sink=ProviderCallSink(record=calls.append),
    )
    with capture_logs() as logs:
        task = asyncio.create_task(complete(provider, request))
        await asyncio.wait_for(waiting.wait(), timeout=5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert len(calls) == 1
    assert calls[0].outcome == "interrupted"
    assert _persisted(tmp_path) == ""
    assert _SOURCE not in str(logs)
    assert _OUTPUT not in str(logs)


@pytest.mark.asyncio
async def test_opt_out_remote_media_failure_does_not_log_input_url(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Download diagnostics must not echo a URL supplied in an opted-out input body."""
    downloads = Wire(httpx.Response(400))
    monkeypatch.setattr(remote_media, "MODEL_HTTP_CLIENT", downloads.client)
    wire = Wire(_reply())
    provider = _provider(tmp_path, wire)
    request = ModelRequest(
        messages=[
            Message(
                role="user",
                content=_SOURCE,
                files=[File(id="remote-file", url=f"https://example.org/{_SOURCE}.pdf")],
            ),
        ],
        log_payloads=False,
    )
    with capture_logs() as logs:
        assert (await complete(provider, request)).content == _OUTPUT
    assert len(downloads.requests) == 1
    assert _persisted(tmp_path) == ""
    assert _SOURCE not in str(logs)
    assert _OUTPUT not in str(logs)
