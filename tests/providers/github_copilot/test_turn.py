"""Validate external tool handoffs against the installed SDK's parsed events."""
# ruff: noqa: D103

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import TYPE_CHECKING
from uuid import uuid4

import pytest
from copilot.session_events import SessionErrorData, SessionEvent

from mindroom.error_handling import describe_reply_error
from mindroom.llm.errors import (
    QUOTA_EXHAUSTED,
    SAFEGUARD_REFUSAL,
    AuthenticationFailed,
    ContextWindowExceeded,
    InvalidRequest,
    ModelSafeguardRefusal,
    ProviderError,
    ProviderUnavailable,
    RateLimited,
    fails_over,
)
from mindroom.llm.provider import ModelIdentity, ToolCallReady, TurnCompleted
from mindroom.providers.assistant_turn import TurnTimer
from mindroom.providers.github_copilot.turn import read_step
from tests.providers.bare_adapter import completed, patch_turn_clock

if TYPE_CHECKING:
    from mindroom.llm.provider import StreamEvent

_IDENTITY = ModelIdentity(provider="GitHub Copilot", id="test-model")


def _event(kind: str, **data: object) -> SessionEvent:
    return SessionEvent.from_dict({"type": kind, "id": str(uuid4()), "timestamp": "2026-01-01T00:00:00Z", "data": data})


def _assistant(*calls: dict[str, object]) -> SessionEvent:
    return _event("assistant.message", messageId="message", content="", toolRequests=list(calls))


def _call(name: str) -> dict[str, object]:
    return {"name": name, "toolCallId": "call-1", "arguments": {"a": 1, "b": 2}}


def _external(name: str, arguments: object) -> SessionEvent:
    return _event(
        "external_tool.requested",
        requestId="request-1",
        sessionId="session",
        toolCallId="call-1",
        toolName=name,
        arguments=arguments,
    )


async def _handoff(*events: SessionEvent) -> list[StreamEvent]:
    queue: asyncio.Queue[SessionEvent | Exception] = asyncio.Queue()
    for event in events:
        queue.put_nowait(event)
    session = SimpleNamespace(queue=queue, names={"search": "search"}, provider=_IDENTITY.provider)
    async with asyncio.timeout(1):
        return [event async for event in read_step(session, _IDENTITY, TurnTimer())]


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["snapshot", "second-message", "second-usage"])
async def test_unstreamed_or_multi_message_copilot_output_does_not_publish_decode(
    monkeypatch: pytest.MonkeyPatch,
    source: str,
) -> None:
    patch_turn_clock(monkeypatch, 0, 0.25, 1)
    first = _event("assistant.message_delta", messageId="one", deltaContent="Hello")
    last_id = "two" if source == "second-message" else "one"
    last = (
        _event("assistant.message", messageId="one", content="Hello there.")
        if source == "snapshot"
        else _event("assistant.message_delta", messageId=last_id, deltaContent=" there.")
    )
    usage = _event("assistant.usage", model="test-model", outputTokens=20, finishReason="stop")
    reports = [usage, usage] if source == "second-usage" else [usage]

    events = await _handoff(first, last, *reports, _event("session.idle"))

    metrics = completed(events).message.metrics
    assert metrics.tokens.output_tokens == 20 * len(reports)
    assert (metrics.decode_duration, metrics.decode_output_tokens) == (None, 0)


@pytest.mark.asyncio
async def test_external_request_accepts_different_json_spelling() -> None:
    events = await _handoff(_external("search", '{"b":2,"a":1}'), _assistant(_call("search")))

    [queued] = [event.call for event in events if isinstance(event, ToolCallReady)]
    assert queued["function"]["name"] == "search"
    assert isinstance(events[-1], TurnCompleted)
    assert events[-1].stop_reason == "tool_use"


@pytest.mark.asyncio
async def test_external_request_cannot_replace_announced_arguments() -> None:
    with pytest.raises(ProviderError, match="did not match"):
        await _handoff(_assistant(_call("search")), _external("search", {"a": 2, "b": 2}))


@pytest.mark.asyncio
async def test_repeated_unoffered_batches_fail_without_waiting_for_idle() -> None:
    with pytest.raises(ProviderError, match="did not offer"):
        await _handoff(*[_assistant(_call("unknown")) for _ in range(3)])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("code", "public_code"),
    [
        ("misalignment_policy_violation", "misalignment_policy_violation"),
        ("MODERATION_BLOCKED", "MODERATION_BLOCKED"),
        ("prohibited_content", "prohibited_content"),
        ("content_filter:/private/path", None),
    ],
)
async def test_runtime_policy_code_is_not_masked_by_upstream_code(code: str, public_code: str | None) -> None:
    event = _event(
        "session.error",
        errorType="query",
        errorCode=code,
        providerErrorCode="invalid_request",
        statusCode=403,
        message="Rejected by the runtime.",
    )

    with pytest.raises(ModelSafeguardRefusal, match="under its policy") as raised:
        await _handoff(event)

    assert raised.value.code == SAFEGUARD_REFUSAL
    assert raised.value.provider_code == public_code
    assert fails_over(raised.value)


@pytest.mark.asyncio
async def test_policy_refusal_preserves_uppercase_upstream_error_type() -> None:
    event = _event(
        "session.error",
        errorType="query",
        providerErrorType="CONTENT_FILTER",
        statusCode=400,
        message="Rejected upstream.",
    )

    with pytest.raises(ModelSafeguardRefusal, match="under its policy") as raised:
        await _handoff(event)

    assert raised.value.provider_code == "CONTENT_FILTER"


@pytest.mark.asyncio
@pytest.mark.parametrize(("error_type", "message"), [("policy", "Rejected"), ("query", "Violates our usage policy")])
async def test_policy_refusal_drops_unrecognized_runtime_codes(error_type: str, message: str) -> None:
    event = _event(
        "session.error",
        errorType=error_type,
        errorCode="runtime_internal_diagnostic",
        providerErrorCode="upstream_internal_diagnostic",
        statusCode=400,
        message=message,
    )

    with pytest.raises(ModelSafeguardRefusal, match="under its policy") as raised:
        await _handoff(event)

    assert raised.value.provider_code is None


@pytest.mark.asyncio
async def test_sanitized_stream_error_remains_an_explicit_rejection() -> None:
    event = _event("session.error", errorType="runtime", providerErrorCode="server_error", message="private diagnostic")
    with pytest.raises(ProviderUnavailable, match="could not complete the request") as raised:
        await _handoff(event)

    assert raised.value.explicit_rejection
    assert raised.value.provider_code is None
    assert "private diagnostic" not in str(raised.value)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("fields", "diagnostic", "kind", "reply_kind", "hint"),
    [
        ({"statusCode": 403}, "", AuthenticationFailed, "authentication_failed", "sign-in and model access"),
        (
            {"errorType": "authorization", "errorCode": "org_policy", "statusCode": 403},
            "Copilot policy denied model access",
            AuthenticationFailed,
            "authentication_failed",
            "sign-in and model access",
        ),
        (
            {"errorType": "authentication", "statusCode": 403},
            "",
            AuthenticationFailed,
            "authentication_failed",
            "sign-in",
        ),
        ({"errorType": "AuthenticationFailed"}, "", AuthenticationFailed, "authentication_failed", "sign-in"),
        ({"statusCode": 429}, "account quota exhausted", ProviderError, "quota_exhausted", "quota is exhausted"),
        ({"providerErrorCode": "rate_limit_error"}, "", RateLimited, "rate_limited", "rate limited"),
        (
            {"dlpBlock": "inline_restricted", "statusCode": 403},
            "",
            ProviderError,
            "runtime_error",
            "data loss prevention",
        ),
        (
            {"providerErrorCode": "context_length_exceeded"},
            "",
            ContextWindowExceeded,
            "context_window",
            "context window",
        ),
        ({"statusCode": 400}, "", InvalidRequest, "runtime_error", "invalid request"),
        ({}, "unrecognized failure", ProviderError, "runtime_error", "could not complete the request"),
    ],
)
async def test_session_error_classifies_diagnostics_without_showing_them_in_replies(
    fields: dict[str, object],
    diagnostic: str,
    kind: type[ProviderError],
    reply_kind: str,
    hint: str,
) -> None:
    host_path = "/private/copilot/credential-cache"
    credential_diagnostic = "invented-token-diagnostic"
    data = {"errorType": "runtime", "message": f"{diagnostic}: {host_path} {credential_diagnostic}"}
    event = _event("session.error", **(data | fields))
    assert isinstance(event.data, SessionErrorData)

    with pytest.raises(kind) as raised:
        await _handoff(event)

    error = raised.value
    assert type(error) is kind
    reply = describe_reply_error(error)
    assert reply.kind == reply_kind
    if kind is AuthenticationFailed:
        assert fails_over(error) is True
    if reply_kind == "quota_exhausted":
        assert error.code == QUOTA_EXHAUSTED
    assert all(
        text not in str(error) and text not in str(reply.to_wire()) for text in (host_path, credential_diagnostic)
    )
    assert hint in str(error)
