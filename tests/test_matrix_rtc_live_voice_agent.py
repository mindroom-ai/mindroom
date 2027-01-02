"""GPT-Live delegation preserves caller context and owns background work."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, cast
from unittest.mock import AsyncMock, Mock

import pytest
from livekit.agents.llm import ChatContext, InputSpeechStartedEvent
from livekit.plugins.openai.realtime import GPTLiveDelegation, GPTLiveSession
from structlog.testing import capture_logs

from mindroom.matrix_rtc.live_relay import LiveRelay, desktop_turn
from mindroom.matrix_rtc.live_voice_agent import _live_speaking_rate_instruction, _LiveDelegationRunner
from mindroom.matrix_rtc.voice_agent import CallAgentResponse, LiveVoiceAgentOptions

if TYPE_CHECKING:
    from collections.abc import Callable

    from mindroom.matrix_rtc.live_webrtc import SettledCallerRequest


@pytest.fixture
def settled_request() -> type[SettledCallerRequest]:
    """Keep voice-only runner tests importable without the native extra."""
    pytest.importorskip("aiortc")
    from mindroom.matrix_rtc.live_webrtc import SettledCallerRequest  # noqa: PLC0415 - optional native transport

    return SettledCallerRequest


class CommentarySink:
    """Capture the provider-bound commentary without opening a connection."""

    def __init__(self) -> None:
        self.results: list[tuple[str, str | None]] = []

    def append_commentary(self, text: str, *, delegation_id: str | None = None) -> None:
        """Record one outgoing provider message."""
        self.results.append((text, delegation_id))


def _options(respond: object, **kwargs: object) -> LiveVoiceAgentOptions:
    return LiveVoiceAgentOptions(
        get_instructions=AsyncMock(return_value="Delegate tasks to the backend."),
        model="gpt-live-1",
        api_key="test-key",
        voice="marin",
        respond=respond,  # type: ignore[arg-type]
        **kwargs,  # type: ignore[arg-type]
    )


@pytest.mark.asyncio
async def test_live_delegations_capture_new_context_and_pending_speech_once() -> None:
    """Finalizing a previously pending utterance cannot repeat it next turn."""
    respond = AsyncMock(return_value=CallAgentResponse("Sunny."))
    sink = CommentarySink()
    runner = _LiveDelegationRunner(_options(respond), cast("GPTLiveSession", sink))
    context = ChatContext.empty()
    context.add_message(role="user", content="I am in Paris.")
    runner.submit(GPTLiveDelegation(id="one", pending_transcript="What is the weather?"), context)
    # The SDK finalizes this after emitting delegation_created.
    context.add_message(role="user", content="What is the weather?")
    await asyncio.gather(*runner._tasks)
    context.add_message(role="assistant", content="It is sunny.")
    runner.submit(GPTLiveDelegation(id="two", pending_transcript="And tomorrow?"), context)
    runner.submit(GPTLiveDelegation(id="two", pending_transcript="And tomorrow?"), context)
    await asyncio.gather(*runner._tasks)

    assert respond.await_count == 2
    first, second = [call.args[0] for call in respond.await_args_list]
    assert first.count("What is the weather?") == 1
    assert "I am in Paris." in first
    assert "What is the weather?" not in second
    assert "I am in Paris." not in second
    assert "It is sunny." in second
    assert "And tomorrow?" in second
    assert sink.results == [("Sunny.", "one"), ("Sunny.", "two")]
    await runner.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("pending", [False, True], ids=["finalized", "pending"])
@pytest.mark.parametrize(
    "first_result",
    [CallAgentResponse("", tool_names=("send_message",)), RuntimeError("failed after an action")],
    ids=["empty-result", "partial-failure"],
)
async def test_live_dispatched_request_cannot_replay_an_action(
    first_result: CallAgentResponse | Exception,
    pending: bool,
) -> None:
    """An attempted request may have side effects even without a response text."""
    respond = AsyncMock(side_effect=[first_result, CallAgentResponse("Done.")])
    runner = _LiveDelegationRunner(_options(respond), cast("GPTLiveSession", CommentarySink()))
    context = ChatContext.empty()
    if not pending:
        context.add_message(role="user", content="Send the update.")
    runner.submit(GPTLiveDelegation(id="one", pending_transcript="Send the update." if pending else ""), context)
    if pending:
        context.add_message(role="user", content="Send the update.")
    context.add_message(role="user", content="What is the weather?")
    runner.submit(GPTLiveDelegation(id="two", pending_transcript=""), context)
    await asyncio.gather(*runner._tasks)

    assert "Send the update." in respond.await_args_list[0].args[0]
    assert "Send the update." not in respond.await_args_list[1].args[0]
    assert "What is the weather?" in respond.await_args_list[1].args[0]
    await runner.aclose()


@pytest.mark.asyncio
async def test_live_empty_result_still_answers_without_claiming_completion() -> None:
    """An empty result also represents denied work, so it cannot claim success."""
    sink = CommentarySink()
    runner = _LiveDelegationRunner(
        _options(AsyncMock(return_value=CallAgentResponse(""))),
        cast("GPTLiveSession", sink),
    )
    runner.submit(GPTLiveDelegation(id="one", pending_transcript="Perform a task."), ChatContext.empty())
    await asyncio.gather(*runner._tasks)

    assert sink.results == [("No response is available from the agent for this request.", "one")]
    await runner.aclose()


@pytest.mark.asyncio
async def test_live_serializes_responder_admission_and_cancels_queued_work() -> None:
    """Only the active delegation enters the caller authorization boundary."""
    started = asyncio.Event()
    cancelled = asyncio.Event()
    requests: list[str] = []

    async def respond(text: str, _on_tools: Callable[[list[str]], None] | None) -> CallAgentResponse:
        requests.append(text)
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()
        return CallAgentResponse("unreachable")

    sink = CommentarySink()
    runner = _LiveDelegationRunner(_options(respond), cast("GPTLiveSession", sink))
    runner.submit(GPTLiveDelegation(id="one", pending_transcript="First task"), ChatContext.empty())
    await started.wait()
    runner.submit(GPTLiveDelegation(id="two", pending_transcript="Second task"), ChatContext.empty())
    await runner.aclose()
    runner.submit(GPTLiveDelegation(id="three", pending_transcript="Late task"), ChatContext.empty())

    assert cancelled.is_set()
    assert len(requests) == 1
    assert not runner._tasks
    assert sink.results == []


@pytest.mark.asyncio
async def test_live_reconnect_discards_results_from_old_connection() -> None:
    """Even a responder swallowing cancellation cannot send an obsolete ID."""
    started = asyncio.Event()

    async def respond(_text: str, _on_tools: Callable[[list[str]], None] | None) -> CallAgentResponse:
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            return CallAgentResponse("stale result")
        return CallAgentResponse("unreachable")

    sink = CommentarySink()
    runner = _LiveDelegationRunner(_options(respond), cast("GPTLiveSession", sink))
    runner.submit(GPTLiveDelegation(id="old", pending_transcript="Check status"), ChatContext.empty())
    await started.wait()
    runner.on_reconnected()
    await asyncio.gather(*runner._tasks)

    assert sink.results == []
    await runner.aclose()


@pytest.mark.asyncio
async def test_live_pending_speech_growth_only_delegates_new_words() -> None:
    """Multiple delegations during one unfinished utterance share its prefix."""
    respond = AsyncMock(return_value=CallAgentResponse("Done."))
    runner = _LiveDelegationRunner(_options(respond), cast("GPTLiveSession", CommentarySink()))
    runner.submit(GPTLiveDelegation(id="one", pending_transcript="Check weather"), ChatContext.empty())
    runner.submit(GPTLiveDelegation(id="two", pending_transcript="Check weather and trains"), ChatContext.empty())
    await asyncio.gather(*runner._tasks)
    assert "Check weather" in respond.await_args_list[0].args[0]
    assert "Check weather" not in respond.await_args_list[1].args[0]
    assert "and trains" in respond.await_args_list[1].args[0]
    await runner.aclose()


@pytest.mark.asyncio
async def test_live_reconnect_retains_context_from_cancelled_queue() -> None:
    """A snapshot queued behind a cancelled request has never reached history."""
    started = asyncio.Event()

    async def wait_for_cancel(_text: str, _on_tools: Callable[[list[str]], None] | None) -> CallAgentResponse:
        started.set()
        await asyncio.Event().wait()
        return CallAgentResponse("unreachable")

    respond = AsyncMock(side_effect=wait_for_cancel)
    runner = _LiveDelegationRunner(_options(respond), cast("GPTLiveSession", CommentarySink()))
    runner.submit(GPTLiveDelegation(id="one", pending_transcript="First"), ChatContext.empty())
    await started.wait()
    context = ChatContext.empty()
    context.add_message(role="user", content="Also check train times.")
    runner.submit(GPTLiveDelegation(id="queued", pending_transcript=""), context)
    runner.on_reconnected()
    await asyncio.gather(*runner._tasks, return_exceptions=True)
    respond.side_effect = None
    respond.return_value = CallAgentResponse("Done.")
    runner.submit(GPTLiveDelegation(id="new", pending_transcript="Please continue."), context)
    await asyncio.gather(*runner._tasks)
    assert "Also check train times." in respond.await_args.args[0]
    await runner.aclose()


@pytest.mark.asyncio
async def test_live_delegation_joins_split_speech_into_one_turn() -> None:
    """Fragments of one utterance reach the delegate as a single line per speaker."""
    respond = AsyncMock(return_value=CallAgentResponse("Done."))
    runner = _LiveDelegationRunner(_options(respond), cast("GPTLiveSession", CommentarySink()))
    context = ChatContext.empty()
    context.add_message(role="assistant", content=" Sure, one moment.")
    context.add_message(role="assistant", content=" I am checking.")
    context.add_message(role="user", content=" Wait")
    context.add_message(role="user", content=", can you check")
    runner.submit(
        GPTLiveDelegation(id="one", pending_transcript=". Can you check whether the bakery opens early?"),
        context,
    )
    await asyncio.gather(*runner._tasks)

    assert respond.await_args.args[0].endswith(
        "\n\nassistant: Sure, one moment. I am checking.\n"
        "user: Wait, can you check. Can you check whether the bakery opens early?",
    )
    await runner.aclose()


@pytest.mark.asyncio
async def test_live_finalized_speech_with_leading_space_does_not_repeat_dispatched_words() -> None:
    """Provider transcripts keep a leading space that the stripped pending text lacks."""
    respond = AsyncMock(return_value=CallAgentResponse("Done."))
    runner = _LiveDelegationRunner(_options(respond), cast("GPTLiveSession", CommentarySink()))
    context = ChatContext.empty()
    runner.submit(GPTLiveDelegation(id="one", pending_transcript=" Check weather"), context)
    await asyncio.gather(*runner._tasks)
    context.add_message(role="user", content=" Check weather and trains")
    runner.submit(GPTLiveDelegation(id="two", pending_transcript=""), context)
    await asyncio.gather(*runner._tasks)

    assert respond.await_args.args[0].endswith("\n\nuser: and trains")
    await runner.aclose()


@pytest.mark.asyncio
async def test_live_splits_large_unicode_results_without_losing_content() -> None:
    """Provider commentary stays below the per-append token cap."""
    result = "Status: 晴れです。 " * 200
    sink = CommentarySink()
    respond = AsyncMock(return_value=CallAgentResponse(result))
    runner = _LiveDelegationRunner(_options(respond), cast("GPTLiveSession", sink))
    runner.submit(GPTLiveDelegation(id="one", pending_transcript="Give details"), ChatContext.empty())
    await asyncio.gather(*runner._tasks)

    assert "".join(text for text, _ in sink.results) == result
    assert all(len(text.encode("utf-8")) <= 480 for text, _ in sink.results)
    assert all(identifier == "one" for _, identifier in sink.results)
    await runner.aclose()


@pytest.mark.asyncio
async def test_live_delegation_failure_returns_safe_notice_and_next_turn_works() -> None:
    """A provider exception neither leaks its payload nor poisons the queue."""
    respond = AsyncMock(side_effect=[ValueError("private-token"), CallAgentResponse("Done.")])
    notices: list[str] = []
    sink = CommentarySink()
    runner = _LiveDelegationRunner(
        _options(respond, on_session_error=notices.append),
        cast("GPTLiveSession", sink),
    )
    with capture_logs() as logs:
        runner.submit(GPTLiveDelegation(id="one", pending_transcript="First"), ChatContext.empty())
        runner.submit(GPTLiveDelegation(id="two", pending_transcript="Second"), ChatContext.empty())
        await asyncio.gather(*runner._tasks)

    assert len(notices) == 1
    assert "private-token" not in str(notices) + str(sink.results) + str(logs)
    failure = next(entry for entry in logs if entry["event"] == "call_live_delegation_failed")
    assert failure["error_type"] == "ValueError"
    assert any("live_voice_agent.py:" in frame for frame in failure["traceback_frames"])
    assert sink.results[-1] == ("Done.", "two")
    await runner.aclose()


@pytest.mark.asyncio
async def test_live_delegation_times_each_stage_and_matches_acks_by_client_event_id() -> None:
    """Queued work reports its lock wait, and each acknowledgement finds its chunk by sent event ID."""
    release = asyncio.Event()

    async def respond(_text: str, _on_tools: Callable[[list[str]], None] | None) -> CallAgentResponse:
        await release.wait()
        return CallAgentResponse("x" * 700)

    sink = CommentarySink()
    runner = _LiveDelegationRunner(_options(respond), cast("GPTLiveSession", sink))
    with capture_logs() as logs:
        runner.submit(GPTLiveDelegation(id="one", pending_transcript="First"), ChatContext.empty())
        runner.submit(GPTLiveDelegation(id="two", pending_transcript="Second"), ChatContext.empty())
        await asyncio.sleep(0.01)
        release.set()
        await asyncio.gather(*runner._tasks)
        # The SDK sends commentary in call order; a greeting append carries no delegation.
        runner.on_client_event({"type": "session.commentary.append", "event_id": "greet"})
        for index, (_text, delegation_id) in enumerate(sink.results):
            runner.on_client_event(
                {"type": "session.commentary.append", "event_id": f"append_{index}", "delegation_id": delegation_id},
            )
        for client_event_id in ("append_1", "greet", "append_0"):
            runner.on_commentary_acked({"type": "session.commentary.appended", "client_event_id": client_event_id})
    await runner.aclose()

    stages = [entry for entry in logs if entry["event"] == "call_delegation_stage"]
    assert [(entry["delegation_id"], entry["stage"]) for entry in stages] == [
        ("one", "created"),
        ("two", "created"),
        ("one", "lock_acquired"),
        ("one", "response_done"),
        ("one", "commentary_appended"),
        ("one", "commentary_appended"),
        ("two", "lock_acquired"),
        ("two", "response_done"),
        ("two", "commentary_appended"),
        ("two", "commentary_appended"),
        ("one", "commentary_acked"),
        ("one", "commentary_acked"),
    ]
    lock_waits = {entry["delegation_id"]: entry["elapsed_ms"] for entry in stages if entry["stage"] == "lock_acquired"}
    assert lock_waits["two"] >= 10
    assert {entry["response_chars"] for entry in stages if entry["stage"] == "response_done"} == {700}
    appended = [
        (entry["chunk_index"], entry["chunk_count"]) for entry in stages if entry["stage"] == "commentary_appended"
    ]
    assert appended == [(0, 2), (1, 2), (0, 2), (1, 2)]
    assert [entry["chunk_index"] for entry in stages if entry["stage"] == "commentary_acked"] == [1, 0]
    for delegation_id in ("one", "two"):
        elapsed = [entry["elapsed_ms"] for entry in stages if entry["delegation_id"] == delegation_id]
        assert elapsed == sorted(elapsed)


@pytest.mark.parametrize(
    ("rate", "expected_fragments", "is_reset"),
    [
        (0.5, ("0.5x", "very slowly", "silences"), False),
        (0.8, ("0.8x", "slower", "syllables"), False),
        (0.95, ("0.95x", "slower", "syllables"), False),
        (1.0, ("1x", "normal", "resetting"), True),
        (1.05, ("1.05x", "briskly", "connected"), False),
        (1.15, ("1.15x", "briskly", "connected"), False),
        (1.4, ("1.4x", "quickly", "connected"), False),
    ],
)
def test_live_speaking_rate_instruction_bands_are_concise_and_clear(
    rate: float,
    expected_fragments: tuple[str, ...],
    *,
    is_reset: bool,
) -> None:
    """Every GPT-Live pacing band stays under the 500-token cap and reserves 1x reset wording for exact 1.0."""
    instruction = _live_speaking_rate_instruction(rate)
    assert len(instruction.encode("utf-8")) < 480
    lowered = instruction.lower()
    for fragment in expected_fragments:
        assert fragment in lowered
    assert ("resetting" in lowered) is is_reset


@pytest.mark.asyncio
async def test_new_speech_strips_the_image_from_a_queued_delegation() -> None:
    """Only the latest utterance can still select a frame when the previous delegate releases the lock."""
    ordinary = AsyncMock(return_value=CallAgentResponse("Voice only."))
    old = AsyncMock(return_value=CallAgentResponse("Old."))
    new = AsyncMock(return_value=CallAgentResponse("New."))
    responders = iter((old, new))
    sink = CommentarySink()
    runner = _LiveDelegationRunner(
        _options(ordinary, speech_responder=lambda: next(responders)),
        cast("GPTLiveSession", sink),
    )
    async with runner._lock:
        runner.user_spoke()
        runner.submit(GPTLiveDelegation(id="queued", pending_transcript="First request"), ChatContext.empty())
        runner.user_spoke()
        runner.submit(GPTLiveDelegation(id="current", pending_transcript="Next request"), ChatContext.empty())
    await asyncio.gather(*runner._tasks)
    old.assert_not_called()
    assert "First request" in ordinary.await_args.args[0]
    assert "Next request" in new.await_args.args[0]
    assert sink.results == [("Voice only.", "queued"), ("New.", "current")]
    await runner.aclose()


@pytest.mark.asyncio
async def test_native_delegate_uses_desktop_relay_only_for_explicit_settled_control(
    settled_request: type[SettledCallerRequest],
) -> None:
    """A plain request never receives the paired binding, even with an open relay."""
    relay = Mock(spec=LiveRelay, turn="binding", closed=False)
    snapshot = Mock()
    requests: list[tuple[str, str | None]] = []

    async def respond(text: str, _on_tools: Callable[[list[str]], None] | None) -> CallAgentResponse:
        requests.append((text, desktop_turn.get()))
        return CallAgentResponse("Done.")

    runner = _LiveDelegationRunner(
        _options(
            respond,
            native_video=True,
            caller_speech_source=lambda: ("caller", "mic"),
            desktop_relay=lambda: relay,
            speech_responder=snapshot,
        ),
        cast("GPTLiveSession", CommentarySink()),
    )
    expires_at = asyncio.get_running_loop().time() + 5
    ordinary = "Remember that trains don't stop here on Sundays."
    control = "MindRoom, ask the agent to click Save, end request."
    corrected = f"{control} Actually, don't click it."
    runner.submit_native("ordinary", settled_request(ordinary, expires_at, ("caller", "mic")))
    runner.submit_native("correction", settled_request(corrected, expires_at, ("caller", "mic")))
    runner.on_speech_started(InputSpeechStartedEvent())
    runner.submit_native("control", settled_request(control, expires_at, ("caller", "mic")))
    await asyncio.gather(*runner._tasks)
    assert requests == [(ordinary, None), (corrected, None), (control, "binding")]
    snapshot.assert_not_called()
    relay.turn = "first"
    runner.on_speech_started(InputSpeechStartedEvent())
    relay.turn = "replacement"
    runner.submit_native("replaced", settled_request(control, expires_at, ("caller", "mic")))
    await asyncio.gather(*runner._tasks)
    assert requests[-1] == (control, None)
    await runner.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "loss",
    ["expired", "microphone-lost", "microphone-changed", "new-speech", "newer-request", "two-stale", "roster", "close"],
)
async def test_queued_native_delegate_rechecks_fresh_caller_authority(
    loss: str,
    settled_request: type[SettledCallerRequest],
) -> None:
    """Admission does not extend the deadline or survive loss of the verified microphone in the queue."""
    source: tuple[str, str] | None = ("caller", "mic")
    respond = AsyncMock(return_value=CallAgentResponse("Done."))
    sink = CommentarySink()
    runner = _LiveDelegationRunner(
        _options(respond, native_video=True, caller_speech_source=lambda: source),
        cast("GPTLiveSession", sink),
    )
    loop = asyncio.get_running_loop()
    async with runner._lock:
        deadline = loop.time() + (0.01 if loss == "expired" else 5)
        runner.submit_native("one", settled_request("Find train times.", deadline, ("caller", "mic")))
        if loss == "expired":
            elapsed = asyncio.Event()
            loop.call_at(deadline + 0.001, elapsed.set)
            await elapsed.wait()
        elif loss == "microphone-lost":
            source = None
        elif loss == "microphone-changed":
            source = "caller", "other mic"
        elif loss == "roster":
            runner.retire_speech(capture_only=False)
        elif loss == "close":
            runner.stop()
        else:
            runner.user_spoke()
            if loss in {"newer-request", "two-stale"}:
                runner.submit_native("two", settled_request("Find buses instead.", deadline, ("caller", "mic")))
                if loss == "two-stale":
                    runner.user_spoke()
        tasks = list(runner._tasks)
    await asyncio.gather(*tasks, return_exceptions=True)
    notice = "That follow-up wasn't run. Please ask again if you still want it."
    if loss == "newer-request":
        respond.assert_awaited_once_with("Find buses instead.", None)
        assert sink.results == [("Done.", "two")]
    else:
        respond.assert_not_awaited()
        expected = {"expired": [(notice, "one")], "new-speech": [(notice, "one")], "two-stale": [(notice, "two")]}
        assert sink.results == expected.get(loss, [])
    await runner.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("still", [False, True], ids=["control-without-relay", "still-bound"])
async def test_stale_native_capture_work_is_silent_even_without_a_relay(
    still: bool,
    settled_request: type[SettledCallerRequest],
) -> None:
    """Feedback is for ordinary work only, never for a request with capture or control authority."""
    respond, snapshot = AsyncMock(), AsyncMock()
    sink = CommentarySink()
    runner = _LiveDelegationRunner(
        _options(
            respond,
            native_video=True,
            speech_responder=lambda: snapshot if still else None,
            caller_speech_source=lambda: ("caller", "mic"),
        ),
        cast("GPTLiveSession", sink),
    )
    deadline = asyncio.get_running_loop().time() + 5
    prompt = "What is on the chart?" if still else "MindRoom, ask the agent to click Save, end request."
    async with runner._lock:
        runner.user_spoke()
        runner.submit_native("capture", settled_request(prompt, deadline, ("caller", "mic")))
        runner.user_spoke()
    await asyncio.gather(*runner._tasks)
    respond.assert_not_awaited()
    snapshot.assert_not_awaited()
    assert sink.results == []
    await runner.aclose()


@pytest.mark.asyncio
async def test_native_live_keeps_explicit_stills_but_not_the_paired_control_binding(
    settled_request: type[SettledCallerRequest],
) -> None:
    """A v1 speech snapshot is distinct from the independently scoped Desktop relay."""
    relay = Mock(spec=LiveRelay, turn="bound", closed=False)
    respond = AsyncMock()

    async def with_still(prompt: str, _tools: object) -> CallAgentResponse:
        assert prompt == "What is on the chart?"
        assert desktop_turn.get() is None
        return CallAgentResponse("A chart.")

    still_responder = AsyncMock(side_effect=with_still)
    sink = CommentarySink()
    runner = _LiveDelegationRunner(
        _options(
            respond,
            native_video=True,
            caller_speech_source=lambda: ("caller", "mic"),
            desktop_relay=lambda: relay,
            speech_responder=lambda: still_responder,
        ),
        cast("GPTLiveSession", sink),
    )
    runner.on_speech_started(InputSpeechStartedEvent())
    runner.user_spoke()
    expires_at = asyncio.get_running_loop().time() + 5
    runner.submit_native("stills", settled_request("What is on the chart?", expires_at, ("caller", "mic")))
    await asyncio.gather(*runner._tasks)
    still_responder.assert_awaited_once()
    respond.assert_not_awaited()
    assert sink.results == [("A chart.", "stills")]
    await runner.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("capture", ["stills", "paired"])
async def test_capture_boundary_preserves_accepted_voice_and_retires_only_bound_work(
    capture: str,
    settled_request: type[SettledCallerRequest],
) -> None:
    """Stop must not interrupt a plain research turn, even if a share-bound turn is queued."""
    entered, finish = asyncio.Event(), asyncio.Event()

    async def respond(prompt: str, _tools: object) -> CallAgentResponse:
        assert prompt == "Find the next train."
        entered.set()
        await finish.wait()
        return CallAgentResponse("The next train is at nine.")

    relay = Mock(spec=LiveRelay, turn="matched", closed=False)
    snapshot = AsyncMock()
    use_still = False
    sink = CommentarySink()
    runner = _LiveDelegationRunner(
        _options(
            respond,
            native_video=True,
            caller_speech_source=lambda: ("caller", "mic"),
            desktop_relay=lambda: relay,
            speech_responder=lambda: snapshot if use_still else None,
        ),
        cast("GPTLiveSession", sink),
    )
    deadline = asyncio.get_running_loop().time() + 5
    runner.submit_native("voice", settled_request("Find the next train.", deadline, ("caller", "mic")))
    async with asyncio.timeout(2):
        await entered.wait()
        use_still = capture == "stills"
        runner.on_speech_started(InputSpeechStartedEvent())
        runner.user_spoke()
        text = "What is visible?" if use_still else "MindRoom, ask the agent to click Save, end request."
        runner.submit_native("share", settled_request(text, deadline, ("caller", "mic")))
        ordinary, captured = tuple(runner._tasks)
        runner.retire_speech()
        finish.set()
        await asyncio.gather(ordinary, captured, return_exceptions=True)
    assert not ordinary.cancelled()
    assert captured.cancelled()
    relay.close.assert_called_once()
    snapshot.assert_not_awaited()
    assert sink.results == [("The next train is at nine.", "voice")]
    await runner.aclose()
