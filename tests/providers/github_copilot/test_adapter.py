"""User turns and MindRoom tool continuations through a real SDK session."""
# ruff: noqa: D103

from __future__ import annotations

import asyncio
import base64
import traceback
from dataclasses import replace
from functools import partial
from threading import Event
from typing import TYPE_CHECKING

import pytest
from structlog.testing import capture_logs

from mindroom.agent_loop.tools import media_follow_up
from mindroom.budgets.pricing import PricedModel
from mindroom.config.models import ModelPricing, ModelPricingTier
from mindroom.error_handling import describe_reply_error
from mindroom.llm.errors import (
    DLP_BLOCKED,
    QUOTA_EXHAUSTED,
    SAFEGUARD_REFUSAL,
    AuthenticationFailed,
    ContextWindowExceeded,
    InvalidRequest,
    ModelSafeguardRefusal,
    ModelStageError,
    ProviderError,
    ProviderUnavailable,
    RateLimited,
    fails_over,
)
from mindroom.llm.media import File, Image
from mindroom.llm.message_meta import ModelProvenance
from mindroom.llm.messages import Message
from mindroom.llm.provider import (
    ModelRequest,
    ProviderCallSink,
    ReasoningDelta,
    RequestOverrides,
    TextDelta,
    ToolCallReady,
    ToolSpec,
    TurnCompleted,
    UsageReported,
    complete,
)
from mindroom.llm.usage import RunMetrics, TokenCounts
from mindroom.providers.github_copilot import session as session_module
from mindroom.providers.github_copilot.session import SESSIONS, LiveSession
from mindroom.providers.pipeline.fallback import ChainModel, fallback_stream
from mindroom.providers.pipeline.media import media_fallback_stream
from mindroom.providers.pipeline.wrapped import WrappedProvider
from mindroom.tool_system.context_bound_streams import closing_async_stream
from mindroom.tool_system.worker_routing import ToolExecutionIdentity
from mindroom.usage.settlement import price_run_usage
from tests.fakes.scripted_model import ScriptedModel, answer, tool_call
from tests.providers.bare_adapter import completed, drain, drain_into, patch_turn_clock
from tests.providers.github_copilot.fake_copilot import MODEL_ID, auto_metadata
from tests.providers.github_copilot.support import fake_cli
from tests.providers.golden_support import pipeline_provider

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.llm.provider import StreamEvent
    from mindroom.llm.usage import ProviderCall

pytestmark = pytest.mark.asyncio

_SYSTEM = Message(role="system", content="You are the test agent. Keep the answer concise.")
_PNG = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
_PDF = "application/pdf"
_DOCX = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
_LOOKUP = ToolSpec(
    name="lookup",
    description="Look up a marker by key.",
    parameters={"type": "object", "properties": {"key": {"type": "string"}}, "required": ["key"]},
    strict=None,
)
_CONVERSATION = ToolExecutionIdentity(
    channel="matrix",
    agent_name="test-agent",
    requester_id="@alice:invented.example",
    room_id="!room:invented.example",
    thread_id="$thread",
    resolved_thread_id="$thread",
    session_id="conversation-1",
)


def _user(text: str) -> Message:
    return Message(role="user", content=text)


def _result(call_id: str, text: str, *, error: bool = False) -> Message:
    return Message(role="tool", content=text, tool_call_id=call_id, tool_name="lookup", tool_call_error=error)


async def test_closing_a_partial_stream_releases_its_slot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(SESSIONS, "max_processes", 1)
    provider = fake_cli(tmp_path, {"text": ["Hello."]}, {"text": ["Hello again."]}).provider()
    request = ModelRequest(messages=[_user("Say hello.")])
    events = provider.stream(request)

    async with closing_async_stream(events):
        async for event in events:
            if isinstance(event, TextDelta):
                break

    assert isinstance(event, TextDelta)
    assert SESSIONS._slots == 0
    assert (await complete(provider, request)).content == "Hello again."


@pytest.mark.parametrize("outcome", ["handoff", "preflight", "signed-out"])
async def test_scratch_cleanup_timeout_preserves_startup_outcome(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    outcome: str,
) -> None:
    monkeypatch.setattr(SESSIONS, "max_processes", 1)
    cli = fake_cli(
        tmp_path,
        {"text": ["Hello."]},
        {"text": ["Hello again."]},
        auth={"isAuthenticated": outcome != "signed-out"},
    )
    provider = cli.provider(execution_identity=_CONVERSATION)
    request = ModelRequest(messages=[_user("Say hello.")])
    if outcome == "handoff":
        await complete(provider, request)

    release = Event()
    remove_scratch = session_module._remove_scratch

    def stall_cleanup(scratch: Path) -> None:
        release.wait(timeout=10)
        remove_scratch(scratch)

    monkeypatch.setattr(session_module, "_remove_scratch", stall_cleanup)
    monkeypatch.setattr(session_module, "_STOP_SECONDS", 1)
    retirement = None
    try:
        with capture_logs() as logs:
            if outcome == "handoff":
                [old] = SESSIONS.live
                retirement = SESSIONS.retire(old)
                assert (await complete(provider, request)).content == "Hello again."
                await retirement
            elif outcome == "signed-out":
                with pytest.raises(AuthenticationFailed, match="not signed in"):
                    await provider.preflight()
            else:
                await provider.preflight()
    finally:
        release.set()
        if retirement is not None:
            await asyncio.gather(retirement, return_exceptions=True)

    assert any(log["event"] == "github_copilot_scratch_cleanup_timed_out" for log in logs)
    lifecycle = [entry["kind"] for entry in cli.entries() if entry["kind"] in {"spawn", "exit"}]
    assert lifecycle == (["spawn", "exit", "spawn"] if outcome == "handoff" else ["spawn", "exit"])
    assert SESSIONS._slots == (1 if outcome == "handoff" else 0)


async def test_create_session_checks_dispatch_after_startup_and_before_transferring_content(tmp_path: Path) -> None:
    """A binding that went stale during startup must not supply a system prompt or tools to the CLI."""
    cli = fake_cli(tmp_path, {"text": ["Unexpected reply."]})
    error = ModelStageError("Selected stage changed")

    def refuse() -> None:
        assert cli.rpc("models.list")
        assert not cli.rpc("session.create")
        raise error

    request = ModelRequest(messages=[_SYSTEM, _user("Hi!")], tools=[_LOOKUP], check_dispatch=refuse)
    with pytest.raises(ModelStageError) as failure:
        await complete(cli.provider(), request)
    assert failure.value is error
    assert not cli.rpc("session.create")
    assert not cli.rpc("session.send")


async def test_a_reply_streams_reasoning_and_text_once_and_preserves_inclusive_input_tokens(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patch_turn_clock(monkeypatch, 0, 0.25, 8, 8.25, 9)
    cli = fake_cli(
        tmp_path,
        {
            "reasoning": ["Inspect ", "the greeting."],
            "text": ["Hello, ", "Alice ☀️."],
            "usage": {
                "inputTokens": 121,
                "outputTokens": 17,
                "cacheReadTokens": 100,
                "cacheWriteTokens": 16,
                "reasoningTokens": 6,
                "finishReason": "stop",
            },
        },
    )

    async with asyncio.timeout(10):
        events = await drain(cli.provider(), ModelRequest(messages=[_SYSTEM, _user("Hi!")]))

    assert [event.text for event in events if isinstance(event, ReasoningDelta)] == ["Inspect ", "the greeting."]
    assert [event.text for event in events if isinstance(event, TextDelta)] == ["Hello, ", "Alice ☀️."]
    turn = completed(events)
    assert turn.message.meta.model == ModelProvenance(model_id=MODEL_ID, provider="GitHub Copilot")
    assert turn.message.content == "Hello, Alice ☀️."
    assert turn.message.reasoning_content == "Inspect the greeting."
    assert (turn.stop_reason, turn.raw_stop_reason) == ("end", "stop")
    tokens = TokenCounts(
        input_tokens=121,
        output_tokens=17,
        total_tokens=138,
        cache_read_tokens=100,
        cache_write_tokens=16,
        reasoning_tokens=6,
    )
    assert turn.message.metrics.tokens == tokens
    assert (turn.message.metrics.decode_duration, turn.message.metrics.decode_output_tokens) == (0.25, 11)
    assert [(event.final, event.usage.tokens) for event in events if isinstance(event, UsageReported)] == [
        (False, tokens),
        (True, tokens),
    ]
    [sent] = cli.rpc("session.send")
    assert sent["prompt"] == "Hi!"


async def test_multiple_usage_events_in_one_dispatch_are_priced_as_separate_requests(tmp_path: Path) -> None:
    usage = {"inputTokens": 60_000, "finishReason": "stop"}
    cli = fake_cli(tmp_path, {"text": ["Hello."], "usage": usage, "final_usage": usage})
    provider = pipeline_provider(cli.provider())
    identity = provider.identity
    prices = {
        (identity.provider, identity.id): PricedModel(
            ModelPricing(input=1, output=0, tiers=[ModelPricingTier(above_input_tokens=100_000, input=5, output=0)]),
            input_includes_cache=True,
        ),
    }
    calls: list[ProviderCall] = []
    events = await drain(
        provider,
        ModelRequest(messages=[_user("Hi!")], provider_call_sink=ProviderCallSink(record=calls.append)),
    )
    reports = [event for event in events if isinstance(event, UsageReported)]
    assert [(event.final, event.usage.tokens.input_tokens) for event in reports] == [
        (False, 60_000),
        (False, 120_000),
        (True, 120_000),
    ]
    [settled] = calls
    snapshots = [(report.in_flight_call, report.usage.tokens) for report in reports]
    snapshots.append((settled, completed(events).message.metrics.tokens))
    for attempt, tokens in snapshots:
        assert attempt is not None
        cost, partial, _ = price_run_usage(
            RunMetrics(tokens=tokens),
            (attempt,),
            model_provider=identity.provider,
            model_id=identity.id,
            prices=prices,
        )
        assert cost == pytest.approx(tokens.input_tokens / 1_000_000)
        assert not partial


async def test_auto_only_account_passes_preflight_and_streams_a_turn(tmp_path: Path) -> None:
    cli = fake_cli(tmp_path, {"text": ["Hello", " there."]}, models=[], auto=auto_metadata(enabled=True))
    provider = cli.provider(model="auto")

    async with asyncio.timeout(10):
        await provider.preflight()
        assert not cli.rpc("session.create")
        events = await drain(provider, ModelRequest(messages=[_SYSTEM, _user("Hi!")]))

    assert [event.text for event in events if isinstance(event, TextDelta)] == ["Hello", " there."]
    assert completed(events).message.content == "Hello there."
    [created] = cli.rpc("session.create")
    assert created["model"] == "auto"


@pytest.mark.parametrize("scope", [_CONVERSATION, None], ids=["scoped", "unscoped"])
async def test_out_of_order_external_requests_yield_one_ordered_batch_and_resume_the_same_turn(
    tmp_path: Path,
    scope: ToolExecutionIdentity | None,
) -> None:
    cli = fake_cli(
        tmp_path,
        {
            "text": ["Looking."],
            "calls": [["call_a", "a"], ["call_b", "b"]],
            "announce_late": True,
            "usage": {"inputTokens": 84, "outputTokens": 11, "cacheReadTokens": 60, "finishReason": "tool_calls"},
            "final": ["{call_a}; {call_b}"],
            "final_usage": {"inputTokens": 107, "outputTokens": 7, "cacheReadTokens": 95, "finishReason": "stop"},
        },
    )
    provider = cli.provider(execution_identity=scope)
    messages = [_SYSTEM, _user("Look up markers a and b.")]

    async with asyncio.timeout(10):
        events = await drain(provider, ModelRequest(messages=messages, tools=[_LOOKUP]))

    asked = completed(events)
    calls = [tool_call("lookup", "call_a", key="a"), tool_call("lookup", "call_b", key="b")]
    assert asked.stop_reason == "tool_use"
    assert asked.message.content == "Looking."
    assert asked.message.tool_calls == calls
    assert [event.call for event in events if isinstance(event, ToolCallReady)] == calls
    assert asked.message.metrics.tokens.output_tokens == 11
    external = [
        entry["data"]["toolCallId"] for entry in cli.entries("event") if entry["type"] == "external_tool.requested"
    ]
    assert external == ["call_b", "call_a"]
    assert cli.rpc("session.tools.handlePendingToolCall") == []
    assert cli.rpc("session.detach") == []

    # The stores may return a processed batch out of order. One result also failed.
    results = [_result("call_b", "no marker b", error=True), _result("call_a", "LILAC-HERON")]
    async with asyncio.timeout(10):
        answered = await complete(
            provider,
            ModelRequest(messages=[*messages, asked.message, *results], tools=[_LOOKUP]),
        )

    assert answered.content == "LILAC-HERON; no marker b"
    assert answered.stop_reason == "end"
    assert answered.usage.tokens == TokenCounts(
        input_tokens=107,
        output_tokens=7,
        total_tokens=114,
        cache_read_tokens=95,
    )
    [sent] = cli.rpc("session.send")
    [created] = cli.rpc("session.create")
    assert len(cli.entries("spawn")) == 1
    delivered = {entry["requestId"]: entry for entry in cli.rpc("session.tools.handlePendingToolCall")}
    assert delivered == {
        "external-call_a": {
            "requestId": "external-call_a",
            "sessionId": sent["sessionId"],
            "result": {"textResultForLlm": "LILAC-HERON", "resultType": "success", "skipLargeOutputProcessing": True},
        },
        "external-call_b": {
            "requestId": "external-call_b",
            "sessionId": sent["sessionId"],
            "result": {
                "textResultForLlm": "no marker b",
                "resultType": "failure",
                "error": "no marker b",
                "skipLargeOutputProcessing": True,
            },
        },
    }
    assert len(cli.rpc("session.tools.handlePendingToolCall")) == 2
    assert created["sessionId"] == sent["sessionId"]


@pytest.mark.parametrize("rewritten", [False, True], ids=["runtime-lost-pending-call", "rewritten-history"])
async def test_a_stale_parked_process_is_retired_and_tool_results_are_replayed_cold(
    tmp_path: Path,
    *,
    rewritten: bool,
) -> None:
    parked = {"calls": [["call_a", "a"]], "stale_result": not rewritten}
    cli = fake_cli(tmp_path, parked, {"text": ["Rebuilt from history."]})
    provider = cli.provider(execution_identity=_CONVERSATION)
    original = "Look up a."
    current = "Compacted summary: find marker a." if rewritten else original

    async with asyncio.timeout(10):
        asked = await complete(provider, ModelRequest(messages=[_user(original)], tools=[_LOOKUP]))
        history = [_user(current), asked.message, _result("call_a", "LILAC-HERON")]
        answered = await complete(provider, ModelRequest(messages=history, tools=[_LOOKUP]))

    assert answered.content == "Rebuilt from history."
    first, rebuilt = cli.rpc("session.send")
    assert first["sessionId"] != rebuilt["sessionId"]
    assert rebuilt["prompt"].startswith("<conversation-checkpoint>")
    for text in (current, "call_a", "LILAC-HERON"):
        assert text in rebuilt["prompt"]
    assert {"sessionId": first["sessionId"]} in cli.rpc("session.detach")
    assert len(cli.entries("spawn")) == 2
    delivered = cli.rpc("session.tools.handlePendingToolCall")
    if rewritten:
        assert delivered == []
    else:
        [stale] = delivered
        assert stale["sessionId"] == first["sessionId"]
        assert stale["requestId"] == "external-call_a"
        assert stale["result"]["textResultForLlm"] == "LILAC-HERON"


async def test_a_user_message_after_waiting_results_rebuilds_instead_of_dropping_the_user_message(
    tmp_path: Path,
) -> None:
    cli = fake_cli(tmp_path, {"calls": [["call_a", "a"]]}, {"text": ["Read the new instruction."]})
    provider = cli.provider(execution_identity=_CONVERSATION)
    first = await complete(provider, ModelRequest(messages=[_user("Look up a.")], tools=[_LOOKUP]))
    directive = "Summarize progress so far."
    request = ModelRequest(
        messages=[_user("Look up a."), first.message, _result("call_a", "LILAC-HERON"), _user(directive)],
        tools=[_LOOKUP],
    )

    assert (await complete(provider, request)).content == "Read the new instruction."
    assert not cli.rpc("session.tools.handlePendingToolCall")
    original, rebuilt = cli.rpc("session.send")
    assert original["sessionId"] != rebuilt["sessionId"]
    assert "LILAC-HERON" in rebuilt["prompt"]
    assert rebuilt["prompt"].endswith(directive)


async def test_matching_history_reuses_an_idle_session_across_provider_instances(tmp_path: Path) -> None:
    cli = fake_cli(tmp_path, {"text": ["One."]}, {"text": ["Two."]})
    first_request = [_SYSTEM, _user("Count to one.")]

    async with asyncio.timeout(10):
        first = await complete(cli.provider(execution_identity=_CONVERSATION), ModelRequest(messages=first_request))
        next_request = [*first_request, first.message, _user("Next number?")]
        second = await complete(cli.provider(execution_identity=_CONVERSATION), ModelRequest(messages=next_request))

    assert second.content == "Two."
    first_send, second_send = cli.rpc("session.send")
    assert first_send["sessionId"] == second_send["sessionId"]
    assert second_send["prompt"] == "Next number?"
    assert len(cli.entries("spawn")) == 1
    assert len(cli.rpc("session.create")) == 1


async def test_an_uncached_summary_does_not_replace_or_park_an_idle_session(tmp_path: Path) -> None:
    cli = fake_cli(tmp_path, {"text": ["One."]}, {"text": ["Summary."]})
    provider = cli.provider(execution_identity=_CONVERSATION)
    await complete(provider, ModelRequest(messages=[_user("Count to one.")]))
    [idle] = SESSIONS.resting.values()

    summary = ModelRequest(
        messages=[_user("Summarize the conversation.")],
        overrides=RequestOverrides(prompt_cache=False),
    )
    assert (await complete(provider, summary)).content == "Summary."
    assert list(SESSIONS.resting.values()) == [idle]


async def test_prompt_image_is_an_inline_sdk_blob_and_one_call_follow_up_is_a_binary_tool_result(
    tmp_path: Path,
) -> None:
    cli = fake_cli(tmp_path, {"calls": [["call_a", "a"]], "final": ["I received {call_a}."]})
    provider = cli.provider(execution_identity=_CONVERSATION)
    image = Image(content=base64.b64decode(_PNG), format="png")
    messages = [Message(role="user", content="Inspect this image and find a matching swatch.", images=[image])]

    async with asyncio.timeout(10):
        asked = await complete(provider, ModelRequest(messages=messages, tools=[_LOOKUP]))
        result = _result("call_a", "a swatch image")
        result.images = [image]
        follow_up = media_follow_up([result])
        assert follow_up is not None
        assert result.images is None
        answered = await complete(
            provider,
            ModelRequest(messages=[*messages, asked.message, result, follow_up], tools=[_LOOKUP]),
        )

    assert answered.content == "I received a swatch image."
    [sent] = cli.rpc("session.send")
    assert sent["prompt"] == "Inspect this image and find a matching swatch.\n[Image 1]"
    assert sent["attachments"] == [{"type": "blob", "data": _PNG, "mimeType": "image/png", "displayName": "Image 1"}]
    [delivered] = cli.rpc("session.tools.handlePendingToolCall")
    assert delivered["sessionId"] == sent["sessionId"]
    assert delivered["requestId"] == "external-call_a"
    assert delivered["result"]["binaryResultsForLlm"] == [{"type": "image", "data": _PNG, "mimeType": "image/png"}]


async def test_document_blobs_reach_fresh_idle_and_rebuilt_copilot_turns(tmp_path: Path) -> None:
    cli = fake_cli(
        tmp_path,
        {"text": ["One."], "user_message": {"supportedNativeDocumentMimeTypes": [_PDF]}},
        {"calls": [["call_a", "a"]], "user_message": {"supportedNativeDocumentMimeTypes": [_DOCX]}},
        {"text": ["Rebuilt."], "user_message": {"supportedNativeDocumentMimeTypes": [_PDF, _DOCX]}},
    )
    provider = cli.provider(execution_identity=_CONVERSATION)
    path = tmp_path / "private.pdf"
    path.write_bytes(b"%PDF-1.4\nsynthetic")
    pdf = File(filepath=str(path), filename="private.pdf", mime_type=_PDF)
    docx = File(content=b"PK\x03\x04synthetic", mime_type=_DOCX)
    messages = [replace(_user("Read this."), files=[pdf])]
    one = await complete(provider, ModelRequest(messages=messages, tools=[_LOOKUP]))
    messages += [one.message, replace(_user("And this?"), files=[docx])]
    asked = await complete(provider, ModelRequest(messages=messages, tools=[_LOOKUP]))
    made = replace(_result("call_a", "Captured."), files=[pdf])
    follow_up = media_follow_up([made])
    assert follow_up is not None
    messages += [asked.message, made, follow_up]
    assert (await complete(provider, ModelRequest(messages=messages, tools=[_LOOKUP]))).content == "Rebuilt."

    fresh, idle, rebuilt = cli.rpc("session.send")
    assert fresh["sessionId"] == idle["sessionId"] != rebuilt["sessionId"]
    assert cli.rpc("session.tools.handlePendingToolCall") == []
    assert '"output": "Captured."' in rebuilt["prompt"]
    assert "</conversation-checkpoint>\nThe tool call above generated the attached media." in rebuilt["prompt"]
    for sent, expected in ((fresh, [pdf]), (idle, [docx]), (rebuilt, [pdf, docx, pdf])):
        assert "private.pdf" not in str(sent)
        assert [item["type"] for item in sent["attachments"]] == ["blob"] * len(expected)
        assert [item["mimeType"] for item in sent["attachments"]] == [file.mime_type for file in expected]
        assert [base64.b64decode(item["data"]) for item in sent["attachments"]] == [
            path.read_bytes() if file is pdf else docx.content for file in expected
        ]


async def test_copilot_skips_all_unreadable_documents_on_one_retry(tmp_path: Path) -> None:
    cli = fake_cli(tmp_path, {"text": ["Read the PDF."], "user_message": {"supportedNativeDocumentMimeTypes": [_PDF]}})
    provider = pipeline_provider(cli.provider())
    empty = File(id="att_empty", content=b"", mime_type=_PDF)
    missing = File(id="att_missing", filepath=str(tmp_path / "missing.pdf"), mime_type=_PDF)
    pdf = File(id="att_pdf", content=b"%PDF-synthetic", mime_type=_PDF)
    image = Image(content=base64.b64decode(_PNG), format="png")
    # The two rejected files straddle the checkpoint and current input.
    earlier = replace(_user("Read this too."), files=[empty])
    current = replace(_user("Compare these."), files=[missing, pdf], images=[image])
    messages = [earlier, Message(role="assistant", content="Ready."), current]

    assert (await complete(provider, ModelRequest(messages=messages, tools=[_LOOKUP]))).content == "Read the PDF."
    [sent] = cli.rpc("session.send")
    assert [item["mimeType"] for item in sent["attachments"]] == ["image/png", _PDF]
    assert base64.b64decode(sent["attachments"][-1]["data"]) == pdf.content
    assert "att_empty" in sent["prompt"]
    assert "att_missing" in sent["prompt"]
    assert "att_pdf" not in sent["prompt"]
    assert earlier.files == [empty]
    assert current.files == [missing, pdf]


_CORRUPTED_FILE = "The file you uploaded is unreadable or corrupted. Please replace the file and try again."


@pytest.mark.parametrize(
    "rejection",
    [
        "unsupported",
        "no-mime-info",
        "no-user-event",
        "other-turn",
        "path-fallback",
        "named-path",
        "missing-blob",
        "invalid",
        "corrupted",
        "generic-400",
    ],
)
async def test_copilot_document_rejection_keeps_unaffected_media_and_is_local_to_the_loop(
    tmp_path: Path,
    rejection: str,
) -> None:
    # The event may echo the exact same blobs and still not say they were sent natively.
    bad_mime = "application/zip" if rejection == "unsupported" else _PDF
    bad = File(id="att_bad", content=b"broken", mime_type=bad_mime)
    good = File(id="att_good", content=b"PK\x03\x04synthetic", mime_type=_DOCX)
    user_event = {
        "unsupported": {"supportedNativeDocumentMimeTypes": [_DOCX]},
        "no-mime-info": {},
        "no-user-event": None,
        "other-turn": {"supportedNativeDocumentMimeTypes": [_PDF], "clientTurnId": "past-turn"},
        "path-fallback": {
            "supportedNativeDocumentMimeTypes": [_PDF],
            "nativeDocumentPathFallbackPaths": ["/private/scratch/a.pdf"],
        },
        "named-path": {
            "supportedNativeDocumentMimeTypes": [_PDF, _DOCX],
            "nativeDocumentPathFallbackPaths": ["/private/scratch/a.pdf"],
            "attachments": [
                {"type": "file", "path": "/private/scratch/a.pdf", "displayName": "Document 2"},
                {"type": "blob", "mimeType": _DOCX, "displayName": "Document 3"},
            ],
        },
        "missing-blob": {"supportedNativeDocumentMimeTypes": [_PDF, _DOCX]},
        "invalid": {"supportedNativeDocumentMimeTypes": [_PDF, _DOCX]},
        "corrupted": {"supportedNativeDocumentMimeTypes": [_PDF]},
        "generic-400": {"supportedNativeDocumentMimeTypes": [_DOCX]},
    }[rejection]
    keep_good = rejection in {"unsupported", "named-path", "missing-blob", "invalid", "generic-400"}
    refused = {
        "user_message": user_event,
        "reasoning": ["Must not escape either."],
        "text": ["Must not escape."],
        "calls": [["call_a", "a"]],
    }
    if rejection == "missing-blob":
        refused["absent_blob"] = "Document 2"
    if rejection == "invalid":
        refused["session_error"] = {
            "errorType": "api_error",
            "statusCode": 400,
            "errorCode": "invalid_document",
            "message": "Invalid PDF at /private/scratch/a.pdf",
        }
    if rejection == "corrupted":
        refused["session_error"] = {
            "errorType": "api_error",
            "statusCode": 400,
            "errorCode": "invalid_request_error",
            "providerErrorCode": "invalid_request_error",
            "message": _CORRUPTED_FILE,
        }
    if rejection == "generic-400":
        refused["session_error"] = {"errorType": "api_error", "statusCode": 400, "message": "Bad request"}
    recovered = {"text": ["Saw the siblings."], "user_message": {"supportedNativeDocumentMimeTypes": [_DOCX]}}
    accepted_again = {"text": ["Read the original."], "user_message": {"supportedNativeDocumentMimeTypes": [bad_mime]}}
    cli = fake_cli(tmp_path, refused, recovered, recovered, accepted_again, models=[], auto=auto_metadata(enabled=True))
    provider = pipeline_provider(cli.provider(model="auto"))
    image = Image(content=base64.b64decode(_PNG), format="png")
    message = replace(_user("Compare these."), files=[bad, good] if keep_good else [bad], images=[image])
    request = ModelRequest(messages=[message], tools=[_LOOKUP], rejected_inline_files={})

    events = await drain(provider, request)
    assert [event.text for event in events if isinstance(event, TextDelta)] == ["Saw the siblings."]
    assert not any(isinstance(event, ReasoningDelta | ToolCallReady) for event in events)
    kept = ["image/png", _DOCX] if keep_good else ["image/png"]
    assert [item["mimeType"] for item in cli.rpc("session.send")[1].get("attachments", [])] == kept
    assert (await complete(provider, request)).content == "Saw the siblings."
    # On a new loop, Auto can send the same document to a model that accepts it.
    new_loop = replace(request, messages=[replace(message, files=[bad])], rejected_inline_files={})
    assert (await complete(provider, new_loop)).content == "Read the original."
    first, retry, next_step, same_file = cli.rpc("session.send")
    assert [item["mimeType"] for item in same_file["attachments"]] == ["image/png", bad_mime]
    assert base64.b64decode(same_file["attachments"][-1]["data"]) == bad.content
    assert "att_bad" not in same_file["prompt"]
    assert [item["mimeType"] for item in first["attachments"]] == ["image/png", bad_mime, *kept[1:]]
    for sent in (retry, next_step):
        assert [item["mimeType"] for item in sent["attachments"]] == kept
        assert base64.b64decode(sent["attachments"][0]["data"]) == image.content
        assert "att_bad" in sent["prompt"]
        assert "/private/" not in sent["prompt"]
    assert message.files == ([bad, good] if keep_good else [bad])
    assert all(session["tools"]["definitions"][0]["name"] == _LOOKUP.name for session in cli.rpc("session.create"))


@pytest.mark.parametrize(
    "error",
    [
        pytest.param({"statusCode": 400, "message": "Bad request"}, id="invalid-request"),
        pytest.param(
            {
                "statusCode": 400,
                "providerErrorCode": "context_length_exceeded",
                "message": "Maximum context length exceeded",
            },
            id="context-overflow",
        ),
    ],
)
async def test_remote_document_retry_keeps_an_unrelated_parked_session(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    error: dict[str, int | str],
) -> None:
    monkeypatch.setattr(SESSIONS, "max_processes", 2)
    other = fake_cli(tmp_path / "other", {"calls": [["call_parked", "a"]]})
    await complete(
        other.provider(execution_identity=_CONVERSATION),
        ModelRequest(messages=[_user("Look up a.")], tools=[_LOOKUP]),
    )
    parked = SESSIONS.resting.copy()
    assert len(parked) == 1

    refusal = {
        "user_message": {"supportedNativeDocumentMimeTypes": [_PDF]},
        "session_error": {"errorType": "api_error", **error},
    }
    cli = fake_cli(tmp_path / "request", refusal, {"text": ["Retried."]})
    idle_limit = 1.0
    provider = pipeline_provider(cli.provider(), idle_timeout_seconds=idle_limit)
    closing, release = asyncio.Event(), asyncio.Event()
    original_close = LiveSession.close

    async def hold_first_close(session: LiveSession) -> None:
        if not closing.is_set():
            closing.set()
            await release.wait()
        await original_close(session)

    monkeypatch.setattr(LiveSession, "close", hold_first_close)
    document = File(id="att_pdf", content=b"%PDF-1.4 synthetic", mime_type=_PDF)
    request = ModelRequest(messages=[replace(_user("Read this."), files=[document])], tools=[_LOOKUP])
    async with asyncio.timeout(10), asyncio.TaskGroup() as tasks:
        turn = tasks.create_task(complete(provider, request))
        try:
            await closing.wait()
            # Closing the rejected process must not run inside the adapter read deadline.
            await asyncio.sleep(idle_limit + 0.1)
        finally:
            release.set()

    assert turn.result().content == "Retried."
    assert SESSIONS.resting == parked
    first, retry = cli.rpc("session.send")
    assert [attachment["mimeType"] for attachment in first["attachments"]] == [_PDF]
    assert not retry.get("attachments")
    assert all(session["tools"]["definitions"][0]["name"] == _LOOKUP.name for session in cli.rpc("session.create"))


@pytest.mark.parametrize("confirmed", [True, False], ids=["matching-event", "no-event"])
async def test_copilot_merges_invalid_pdf_with_confirmed_document_rejections(
    tmp_path: Path,
    *,
    confirmed: bool,
) -> None:
    pdf = File(id="att_pdf", content=b"%PDF-broken", mime_type=_PDF)
    zip_file = File(id="att_zip", content=b"PK\x03\x04archive", mime_type="application/zip")
    docx = File(id="att_docx", content=b"PK\x03\x04document", mime_type=_DOCX)
    image = Image(content=base64.b64decode(_PNG), format="png")
    files = [pdf, zip_file, docx] if confirmed else [pdf, docx]
    recovered = {"text": ["Saw the siblings."], "user_message": {"supportedNativeDocumentMimeTypes": [_DOCX]}}
    cli = fake_cli(
        tmp_path,
        {
            "user_message": {"supportedNativeDocumentMimeTypes": [_PDF, _DOCX]} if confirmed else None,
            "session_error": {
                "errorType": "api_error",
                "statusCode": 400,
                "errorCode": "invalid_document",
                "message": "Invalid PDF at /private/scratch/a.pdf",
            },
        },
        recovered,
        recovered,
    )
    provider = pipeline_provider(cli.provider())
    message = replace(_user("Compare these."), files=files, images=[image])

    assert (await complete(provider, ModelRequest(messages=[message]))).content == "Saw the siblings."
    first, retry = cli.rpc("session.send")
    assert [item["mimeType"] for item in first["attachments"]] == ["image/png", *(file.mime_type for file in files)]
    assert [item["mimeType"] for item in retry["attachments"]] == ["image/png", _DOCX]
    assert base64.b64decode(retry["attachments"][-1]["data"]) == docx.content
    assert "att_pdf" in retry["prompt"]
    assert ("att_zip" in retry["prompt"]) is confirmed
    assert "/private/" not in retry["prompt"]
    assert message.files == files


@pytest.mark.parametrize("idle", [False, True], ids=["fresh", "idle"])
async def test_invalid_pdf_from_session_send_keeps_png_docx_and_tools(tmp_path: Path, *, idle: bool) -> None:
    pdf = File(id="att_pdf", content=b"%PDF-broken", mime_type=_PDF)
    docx = File(id="att_docx", content=b"PK\x03\x04synthetic", mime_type=_DOCX)
    image = Image(content=base64.b64decode(_PNG), format="png")
    message = replace(_user("Compare these."), files=[pdf, docx], images=[image])
    rejected = {"send_error": {"code": -32602, "message": "Invalid PDF at /private/scratch/a.pdf"}}
    recovered = {
        "calls": [["call_siblings", "siblings"]],
        "user_message": {"supportedNativeDocumentMimeTypes": [_DOCX]},
    }
    cli = fake_cli(tmp_path, *([{"text": ["Ready."]}] if idle else []), rejected, recovered)
    provider = pipeline_provider(cli.provider(execution_identity=_CONVERSATION))
    messages = []
    if idle:
        first = _user("Get ready.")
        answer = await complete(provider, ModelRequest(messages=[first], tools=[_LOOKUP]))
        messages += [first, answer.message]
    request = ModelRequest(messages=[*messages, message], tools=[_LOOKUP])

    turn = await complete(provider, request)

    assert turn.message.tool_calls == [tool_call("lookup", "call_siblings", key="siblings")]
    *earlier, first, retry = cli.rpc("session.send")
    if idle:
        assert earlier[0]["sessionId"] == first["sessionId"]
    assert first["sessionId"] != retry["sessionId"]
    assert [item["mimeType"] for item in first["attachments"]] == ["image/png", _PDF, _DOCX]
    assert [item["mimeType"] for item in retry["attachments"]] == ["image/png", _DOCX]
    assert [base64.b64decode(item["data"]) for item in retry["attachments"]] == [image.content, docx.content]
    assert "att_pdf" in retry["prompt"]
    assert "/private/" not in retry["prompt"]
    assert message.files == [pdf, docx]


async def test_permission_callback_denies_even_a_read_only_shell_request(tmp_path: Path) -> None:
    cli = fake_cli(tmp_path, {"permission": True, "final": ["Permission denied."]})

    async with asyncio.timeout(10):
        answer = await complete(cli.provider(), ModelRequest(messages=[_user("Please count the words.")]))

    assert answer.content == "Permission denied."
    [sent] = cli.rpc("session.send")
    assert cli.rpc("session.permissions.handlePendingPermissionRequest") == [
        {
            "sessionId": sent["sessionId"],
            "requestId": "shell-permission",
            "result": {"kind": "denied-by-rules", "rules": []},
        },
    ]
    assert cli.rpc("session.tools.handlePendingToolCall") == []


async def test_runtime_crash_interrupts_the_stream_without_idle_or_a_false_completion(tmp_path: Path) -> None:
    cli = fake_cli(tmp_path, {"text": ["A partial answer"], "crash": True})
    events: list[StreamEvent] = []

    async with asyncio.timeout(10):
        with pytest.raises(ProviderUnavailable, match="disconnected"):
            await drain_into(events, cli.provider(), ModelRequest(messages=[_user("Explain it.")]))

    assert [event.text for event in events if isinstance(event, TextDelta)] == ["A partial answer"]
    assert not any(isinstance(event, TurnCompleted) for event in events)
    assert len(cli.entries("crash")) == len(cli.entries("spawn")) == len(cli.entries("exit")) == 1
    assert not any(entry["type"] == "session.idle" for entry in cli.entries("event"))


@pytest.mark.parametrize(
    ("fields", "hint"),
    [
        pytest.param({"dlpBlock": "inline_restricted"}, "data loss prevention", id="dlp"),
        pytest.param(
            {"errorType": "policy", "errorCode": "misalignment_policy_violation"},
            "under its policy",
            id="policy",
        ),
        pytest.param({"errorType": "policy"}, "under its policy", id="policy-type-only"),
        pytest.param(
            {"errorType": "policy", "providerErrorType": "invalid_request_error"},
            "under its policy",
            id="policy-with-upstream-type",
        ),
        pytest.param({"errorCode": "misalignment_policy_violation"}, "under its policy", id="policy-code-only"),
        pytest.param({"errorCode": "content_filter"}, "under its policy", id="content-filter"),
        pytest.param({"errorCode": "safety"}, "under its policy", id="safety"),
    ],
)
async def test_session_refusals_do_not_retry_without_media(
    tmp_path: Path,
    fields: dict[str, str],
    hint: str,
) -> None:
    error = {"errorType": "runtime", "statusCode": 403, "message": _CORRUPTED_FILE, **fields}
    cli = fake_cli(tmp_path, {"session_error": error}, {"text": ["Answered without the image."]})
    provider = WrappedProvider(cli.provider(), partial(media_fallback_stream, fallback_prompt="Image omitted."))
    image = Image(content=base64.b64decode(_PNG), format="png")
    document = File(content=b"%PDF-synthetic", mime_type=_PDF)
    request = ModelRequest(
        messages=[Message(role="user", content="Inspect these.", images=[image], files=[document])],
    )

    async with asyncio.timeout(10):
        with pytest.raises(ProviderError, match=hint) as raised:
            await complete(provider, request)

    dlp = "dlpBlock" in fields
    assert type(raised.value) is (ProviderError if dlp else ModelSafeguardRefusal)
    assert (raised.value.status_code, raised.value.code) == (403, DLP_BLOCKED if dlp else SAFEGUARD_REFUSAL)
    assert fails_over(raised.value) is not dlp
    [sent] = cli.rpc("session.send")
    assert [item["mimeType"] for item in sent["attachments"]] == ["image/png", _PDF]


async def test_streamed_content_filter_takes_precedence_over_missing_document_support(tmp_path: Path) -> None:
    filtered = {"usage": {"contentFilterTriggered": True}, "text": ["Must not escape."]}
    cli = fake_cli(tmp_path, filtered)
    provider = pipeline_provider(cli.provider())
    events: list[StreamEvent] = []
    with pytest.raises(ModelSafeguardRefusal):
        await drain_into(events, provider, ModelRequest(messages=[replace(_user("Read."), files=[File(content=b"x")])]))
    assert not any(isinstance(event, TextDelta | ToolCallReady) for event in events)
    assert len(cli.rpc("session.send")) == 1


async def test_cyber_policy_refusal_calls_configured_fallback(tmp_path: Path) -> None:
    error = {
        "errorType": "query",
        "providerErrorType": "invalid_request_error",
        "errorCode": "cyber_policy",
        "providerErrorCode": "cyber_policy",
        "statusCode": 403,
        "message": "Rejected by the runtime.",
    }
    cli = fake_cli(tmp_path, {"session_error": error})
    fallback = ScriptedModel([answer("Fallback answered.")])
    provider = WrappedProvider(
        cli.provider(),
        partial(
            fallback_stream,
            model_name="copilot",
            cooldown_key="copilot-cyber-policy",
            chain=(ChainModel("fallback", None, lambda: fallback, "copilot-cyber-policy-fallback"),),
        ),
    )

    async with asyncio.timeout(10):
        turn = await complete(provider, ModelRequest(messages=[_user("Hello")]))

    assert turn.content == "Fallback answered."
    assert turn.message.meta.fallback_model == "fallback"
    assert len(fallback.requests) == 1


@pytest.mark.parametrize(
    ("code", "diagnostic", "kind", "status", "marker"),
    [
        (401, "rejected credential", AuthenticationFailed, 401, None),
        (-32603, "missing entitlement", AuthenticationFailed, 403, None),
        (-32603, "rate_limit_error", RateLimited, 429, None),
        (429, f"Account quota exceeded. {_CORRUPTED_FILE}", ProviderError, 402, QUOTA_EXHAUSTED),
        (403, "prompt_dlp_blocked", ProviderError, 403, DLP_BLOCKED),
        (-32603, "maximum context length exceeded", ContextWindowExceeded, None, None),
        (-32602, "parameters rejected", InvalidRequest, 400, None),
        (-32603, "unrecognized RPC failure", ProviderError, None, None),
    ],
)
async def test_rpc_failures_are_typed_without_exposing_cli_diagnostics(
    tmp_path: Path,
    code: int,
    diagnostic: str,
    kind: type[ProviderError],
    status: int | None,
    marker: str | None,
) -> None:
    private = "private-diagnostic /private/account/path"
    cli = fake_cli(tmp_path, send_error={"code": code, "message": f"{diagnostic}: Invalid PDF: {private}"})
    pdf = File(id="att_pdf", content=b"%PDF-synthetic", mime_type=_PDF)
    request = ModelRequest(messages=[replace(_user("Hello"), files=[pdf])])
    async with asyncio.timeout(10):
        with pytest.raises(kind, match="GitHub Copilot") as raised:
            await complete(cli.provider(), request)

    assert type(raised.value) is kind
    assert bool(raised.value.rejected_media) is (kind is InvalidRequest)
    assert (raised.value.status_code, raised.value.code) == (status, marker)
    assert private not in "".join(traceback.format_exception(raised.value))
    assert private not in str(describe_reply_error(raised.value).to_wire())
