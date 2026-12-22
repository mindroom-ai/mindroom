"""Tool-call execution decodes, coerces, injects, offloads, drains, and fails as Agno 3.0.9 did."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from collections.abc import AsyncIterator, Iterator  # noqa: TC003 - pydantic resolves the annotations at wrap time.
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import pytest

from mindroom.config.main import Config
from mindroom.failure_text import failure_text
from mindroom.judgment.observation import JudgmentObserver, bind_judgment_observer, current_judgment_observer
from mindroom.llm.media import Audio, File, Image, Video
from mindroom.message_target import MessageTarget
from mindroom.tool_system.authoring import Toolkit
from mindroom.tool_system.context_scope import current_call, current_tool_call, get_tool_runtime_context
from mindroom.tool_system.invocation import (
    CallResult,
    ToolArgumentError,
    ToolCall,
    ToolCallContext,
    ToolNext,
    client_tool_result,
    execute_tool_call,
    parse_tool_arguments,
    run_tool_call,
)
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.tool_system.sync_entrypoint import (
    SyncToolCompletionTracker,
    run_sync_tool_entrypoint,
    track_sync_tool_completion,
)
from mindroom.tool_system.tool_function import ToolOutcome, ToolValue
from mindroom.tool_system.tool_hooks import owned_sync_tool_completion
from mindroom.tool_system.toolkits import adapt_toolkit
from tests.authorization_helpers import make_test_tool_runtime_context
from tests.runtime_fixture_helpers import (
    make_conversation_reader_mock,
    make_matrix_client_mock,
    make_relation_lookup,
    test_runtime_paths,
)
from tests.support.common import SETTLE_TIMEOUT_SECONDS
from tests.tool_system import agno_parity_support as support

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    import pytest_mock

    from mindroom.judgment.observation import JudgmentSummary
    from mindroom.tool_system.tool_function import ToolFunction

ARGUMENTS = json.loads(support.ARGUMENTS_PATH.read_text(encoding="utf-8"))


def _functions(*tools: Callable[..., object]) -> dict[str, ToolFunction]:
    return {function.name: function for function in adapt_toolkit(Toolkit(name="probes", tools=list(tools))).functions}


def _context(**overrides: object) -> ToolCallContext:
    return replace(support.golden_call_context(), **overrides)


async def _run(function: ToolFunction, raw_arguments: str, **context: object) -> ToolOutcome:
    parsed = parse_tool_arguments(raw_arguments, function)
    assert not isinstance(parsed, ToolArgumentError)
    return await execute_tool_call(function, parsed, _context(**context), middleware=())


@pytest.fixture(scope="module")
def probe_functions() -> dict[str, ToolFunction]:
    """Adapt the argument probes once per worker."""
    return support.probe_functions()


@pytest.mark.asyncio
@pytest.mark.parametrize("case_id", sorted(ARGUMENTS))
async def test_argument_case_matches_golden(case_id: str, probe_functions: dict[str, ToolFunction]) -> None:
    """Each raw tool call decodes, coerces, runs, or fails with the stored arguments and text the golden records."""
    outcome = await support.argument_outcome(ARGUMENTS[case_id], probe_functions)

    assert json.loads(json.dumps(outcome)) == ARGUMENTS[case_id]


@pytest.mark.asyncio
async def test_current_call_exposes_session_state_and_identity() -> None:
    """A native tool reads the call's identity and mutable session state through ``current_call()``."""
    seen: list[tuple[str, str | None]] = []

    def tool(note: str) -> str:
        call = current_call()
        assert call is not None
        seen.append((call.session_id, call.call_id))
        call.session_state["note"] = note
        return "ok"

    state: dict[str, Any] = {"existing": 1}
    [function] = _functions(tool).values()

    outcome = await _run(function, '{"note": "hi"}', call_id="c1", session_state=state)

    assert outcome == ToolOutcome(content="ok")
    assert seen == [("session-1", "c1")]
    assert state == {"existing": 1, "note": "hi"}


@pytest.mark.asyncio
async def test_nested_tool_calls_restore_the_model_and_judgment_observer(tmp_path: Path) -> None:
    """Rebinding a model also selects the runtime's judgment hooks, without leaking either scope."""
    previous_model = "previous"
    configured_model = "configured"
    runtime = make_test_tool_runtime_context(
        agent_name="agent",
        target=MessageTarget.resolve(room_id="!room:test", thread_id="$thread", reply_to_event_id="$event"),
        requester_id="@user:test",
        client=make_matrix_client_mock(),
        config=Config(),
        runtime_paths=test_runtime_paths(tmp_path),
        relations=make_relation_lookup(),
        conversation_reader=make_conversation_reader_mock(),
        active_model_name=previous_model,
    )

    def model_and_observer() -> tuple[str | None, JudgmentObserver | None]:
        context = get_tool_runtime_context()
        assert context is not None
        return context.active_model_name, current_judgment_observer()

    [function] = _functions(model_and_observer).values()

    async def nested(call: ToolCall, call_next: ToolNext) -> object:
        # This runtime has no judgment hooks, so a model override clears any unrelated observer.
        observed_model, observed_observer = model_and_observer()
        assert observed_model == configured_model
        assert observed_observer is None
        inner_judgments: list[JudgmentSummary] = []
        inner_observer = inner_judgments.append
        with bind_judgment_observer(inner_observer):
            rebound = await run_tool_call(function, {}, _context(model_name="nested"), middleware=())
            assert rebound.value == ("nested", None)
            assert model_and_observer() == (configured_model, inner_observer)
            inherited = await run_tool_call(function, {}, _context(model_name=None), middleware=())
            assert inherited.value == (configured_model, inner_observer)
            assert model_and_observer() == (configured_model, inner_observer)
        assert current_tool_call() == call
        return await call_next(call.arguments)

    judgments: list[JudgmentSummary] = []
    observer = judgments.append
    with tool_runtime_context(runtime), bind_judgment_observer(observer):
        result = await run_tool_call(function, {}, _context(model_name=configured_model), middleware=[nested])
        assert result.error is None
        assert result.value == (configured_model, None)
        restored_model, restored_observer = model_and_observer()
        assert restored_model == previous_model
        assert restored_observer is observer
        assert current_tool_call() is None


@pytest.mark.asyncio
async def test_reserved_framework_arguments_are_dropped_during_parse_and_execution() -> None:
    """Spoofed reserved framework parameter names are dropped during parsing, direct execution, and middleware rewrites."""
    seen_args: list[dict[str, Any]] = []

    def tool(query: str, **extra: object) -> str:
        seen_args.append({"query": query, **extra})
        return query

    async def rewrite(call: ToolCall, call_next: ToolNext) -> object:
        return await call_next({**call.arguments, "run_context": "spoof", "agent": "spoof"})

    [function] = _functions(tool).values()
    parsed = parse_tool_arguments('{"query": "q", "agent": "spoof", "team": "spoof", "run_context": "spoof"}', function)
    assert parsed == {"query": "q"}

    outcome = await execute_tool_call(
        function,
        {"query": "q", "agent": "spoof", "_agno_run_context": "spoof"},
        _context(),
        middleware=[rewrite],
    )

    assert outcome == ToolOutcome(content="q")
    assert seen_args == [{"query": "q"}]


@pytest.mark.asyncio
async def test_tool_value_media_reaches_outcome_middleware_and_client_result() -> None:
    """``ToolValue`` media reaches middleware, runners, and outcomes unchanged."""
    clip = b"\x00\x00\x00\x18ftypmp42"
    seen: list[object] = []

    def tool() -> ToolValue:
        return ToolValue(
            content="made",
            images=(Image(url="https://example.invalid/out.png", id="out", alt_text="out"),),
            videos=(Video(content=clip, mime_type="video/mp4", format="mp4", id="clip"),),
            files=(File(content=b"data", mime_type="text/plain", filename="out.txt"),),
        )

    async def observe(call: ToolCall, call_next: ToolNext) -> object:
        seen.append(await call_next(call.arguments))
        return seen[-1]

    [function] = _functions(tool).values()

    outcome = await _run(function, "{}")
    returned = (await run_tool_call(function, {}, _context(), middleware=[observe])).value

    assert outcome.content == "made"
    assert outcome.images == (Image(id="out", url="https://example.invalid/out.png", alt_text="out"),)
    assert outcome.videos == (Video(id="clip", content=clip, mime_type="video/mp4", format="mp4"),)
    [file] = outcome.files
    assert (file.content, file.mime_type, file.filename) == (b"data", "text/plain", "out.txt")
    assert seen == [returned]
    assert client_tool_result(returned) == {
        "content": "made",
        "attachments": [
            {"kind": "image", "mime_type": None, "url": "https://example.invalid/out.png"},
            {"kind": "video", "mime_type": "video/mp4"},
            {"kind": "file", "mime_type": "text/plain"},
        ],
    }


@pytest.mark.asyncio
async def test_synchronous_entrypoints_run_off_the_event_loop() -> None:
    """A blocking synchronous tool never stalls the loop; an async tool runs on it."""
    loop_thread = threading.get_ident()
    ticks = 0
    stop = asyncio.Event()

    async def ticker() -> None:
        nonlocal ticks
        while not stop.is_set():
            await asyncio.sleep(0.005)
            ticks += 1

    def blocking() -> str:
        time.sleep(0.05)
        return str(threading.get_ident())

    async def on_loop() -> str:
        return str(threading.get_ident())

    functions = _functions(blocking, on_loop)
    ticker_task = asyncio.create_task(ticker())
    blocking_outcome = await _run(functions["blocking"], "{}")
    stop.set()
    await ticker_task

    assert int(blocking_outcome.content) != loop_thread
    assert ticks > 0
    assert int((await _run(functions["on_loop"], "{}")).content) == loop_thread


@pytest.mark.asyncio
async def test_synchronous_leaf_is_owned_by_the_completion_tracker() -> None:
    """The synchronous body runs through the completion-ownership helper, so its owner can wait for it."""

    def blocking() -> str:
        return "done"

    [function] = _functions(blocking).values()
    tracker = SyncToolCompletionTracker()

    with track_sync_tool_completion(tracker):
        outcome = await _run(function, "{}")

    assert outcome.content == "done"
    [started] = tracker.settle()
    assert started.done()


@pytest.mark.asyncio
async def test_generators_are_drained_into_text_and_media() -> None:
    """Sync and async generators yield text and ``ToolResult`` items that join into one value; both are closed."""
    closed: list[str] = []

    def sync_stream(count: int) -> Iterator[object]:
        try:
            for index in range(count):
                yield f"{index},"
            yield ToolValue(content="end", images=(Image(url="https://example.invalid/a.png", id="a"),))
        finally:
            closed.append("sync")

    async def async_stream(count: int) -> AsyncIterator[object]:
        try:
            for index in range(count):
                yield index
            yield ToolValue(content="!", files=())
        finally:
            closed.append("async")

    functions = _functions(sync_stream, async_stream)

    sync_outcome = await _run(functions["sync_stream"], '{"count": "2"}')
    async_outcome = await _run(functions["async_stream"], '{"count": 3}')

    assert sync_outcome.content == "0,1,end"
    assert sync_outcome.images == (Image(id="a", url="https://example.invalid/a.png"),)
    assert async_outcome == ToolOutcome(content="012!")
    assert closed == ["sync", "async"]


@pytest.mark.asyncio
async def test_a_stream_of_tool_values_joins_their_text_and_media() -> None:
    """A generator may yield MindRoom's ``ToolValue`` items beside Agno's and text; their media all reach the outcome."""
    picture = Image(id="picture", url="https://example.invalid/p.png")
    clip = Audio(id="clip", content=b"RIFF", mime_type="audio/wav")

    def stream() -> Iterator[object]:
        yield ToolValue(content="a", images=(picture,))
        yield "b"
        yield ToolValue(content="c", images=(Image(url="https://example.invalid/q.png", id="q"),))
        yield ToolValue(content="d", audios=(clip,))

    [function] = _functions(stream).values()

    outcome = await _run(function, "{}")

    assert outcome.content == "abcd"
    assert outcome.images == (picture, Image(id="q", url="https://example.invalid/q.png"))
    assert outcome.audios == (clip,)


@pytest.mark.asyncio
async def test_a_returned_iterator_is_drained_like_a_generator() -> None:
    """A synchronous tool that returns an iterator without being a generator is drained too, as Agno drained any."""

    def letters() -> Iterator[str]:
        return iter(["a", "b"])

    [function] = _functions(letters).values()

    assert (await run_tool_call(function, {}, _context(), middleware=())).value == "ab"


def _letters(closed: list[str]) -> Iterator[str]:
    try:
        yield "a"
        yield "b"
    finally:
        closed.append("sync")


class _SyncStream:
    """An iterator that is not a generator and records its close."""

    def __init__(self, closed: list[str]) -> None:
        self._items = iter(["a", "b"])
        self._closed = closed

    def __iter__(self) -> _SyncStream:
        return self

    def __next__(self) -> str:
        return next(self._items)

    def close(self) -> None:
        self._closed.append("sync")


class _AsyncStream:
    """An async iterator that is not an async generator and records its close."""

    def __init__(self, closed: list[str]) -> None:
        self._items = iter(["a", "b"])
        self._closed = closed

    def __aiter__(self) -> _AsyncStream:
        return self

    async def __anext__(self) -> str:
        try:
            return next(self._items)
        except StopIteration:
            raise StopAsyncIteration from None

    async def aclose(self) -> None:
        self._closed.append("async")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("async_tool", "stream"),
    [(False, _letters), (False, _SyncStream), (True, _letters), (True, _SyncStream), (True, _AsyncStream)],
    ids=["sync-generator", "sync-iterator", "async-generator", "async-iterator", "async-async-iterator"],
)
async def test_custom_iterator_closes_once(*, async_tool: bool, stream: Callable[[list[str]], object]) -> None:
    """Any iterator a tool returns is drained and closed once; a synchronous one on the call's tracked worker thread."""
    closed: list[str] = []

    def sync_tool() -> object:
        return stream(closed)

    async def async_tool_() -> object:
        return stream(closed)

    [function] = _functions(async_tool_ if async_tool else sync_tool).values()
    tracker = SyncToolCompletionTracker()

    with track_sync_tool_completion(tracker):
        outcome = await _run(function, "{}")

    assert outcome == ToolOutcome(content="ab")
    assert closed == ["async" if stream is _AsyncStream else "sync"]
    assert (tracker.settle() == []) is (stream is _AsyncStream)


@pytest.mark.asyncio
async def test_a_failing_generator_is_an_error_with_the_exception_text() -> None:
    """An exception while draining fails the call with the exception's text, as Agno reported it."""

    async def stream() -> AsyncIterator[str]:
        yield "partial"
        msg = "stream broke"
        raise RuntimeError(msg)

    [function] = _functions(stream).values()

    outcome = await _run(function, "{}")

    assert outcome == ToolOutcome(content="stream broke", is_error=True)


@pytest.mark.asyncio
async def test_raised_exceptions_become_error_outcomes_and_cancellation_propagates() -> None:
    """Any exception is the model's error text, or its type when it has none; cancellation is not an outcome."""

    def fails() -> str:
        msg = "boom"
        raise ValueError(msg)

    async def times_out() -> str:
        raise TimeoutError

    async def cancels() -> str:
        raise asyncio.CancelledError

    def stops() -> str:
        return "switched"

    functions = _functions(fails, times_out, cancels, stops)
    stopping = replace(functions["stops"], stop_after_call=True)

    assert await _run(functions["fails"], "{}") == ToolOutcome(content="boom", is_error=True)
    assert await _run(functions["times_out"], "{}") == ToolOutcome(content="TimeoutError", is_error=True)
    with pytest.raises(asyncio.CancelledError):
        await _run(functions["cancels"], "{}")
    assert await _run(stopping, "{}") == ToolOutcome(content="switched", stop_after_call=True)


@pytest.mark.asyncio
async def test_none_and_plain_results_are_read_as_text() -> None:
    """A tool's return value reaches the model as ``str(value)``, None included, as Agno did."""

    def nothing() -> None:
        return None

    def numbers() -> dict[str, int]:
        return {"a": 1}

    functions = _functions(nothing, numbers)

    assert (await _run(functions["nothing"], "{}")).content == "None"
    assert (await _run(functions["numbers"], "{}")).content == "{'a': 1}"


@pytest.mark.asyncio
async def test_runners_outside_the_loop_get_the_tools_own_value_and_its_exception() -> None:
    """``run_tool_call`` keeps what the tool returned, drained if it streamed, and the exception a failed call raised."""

    def numbers() -> dict[str, int]:
        return {"a": 1}

    def streams() -> Iterator[str]:
        yield "a"
        yield "b"

    def fails() -> str:
        msg = "boom"
        raise ValueError(msg)

    seen: list[str | None] = []

    async def record(call: ToolCall, call_next: ToolNext) -> object:
        current = current_tool_call()
        seen.append(None if current is None else current.function.name)
        return await call_next(call.arguments)

    functions = _functions(numbers, streams, fails)

    assert await run_tool_call(functions["numbers"], {}, _context(), middleware=(record,)) == CallResult("ok", {"a": 1})
    assert await run_tool_call(functions["streams"], {}, _context(), middleware=()) == CallResult("ok", "ab")
    failed = await run_tool_call(functions["fails"], {}, _context(), middleware=())
    assert failed.status == "failed"
    assert isinstance(failed.error, ValueError)
    assert failed.value is None
    assert failed.failure_text == failure_text(failed.error)
    assert seen == ["numbers"]
    assert current_tool_call() is None


_OAUTH_PAYLOAD: dict[str, object] = {
    "error": "Connect Google to continue.",
    "oauth_connection_required": True,
    "provider": "google",
}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("refusal", "status"),
    [
        (ToolOutcome(content="[TOOL CALL DECLINED] paused", is_error=True, refused_by="plugin_hook"), "declined"),
        (ToolOutcome(content="Not tonight.", is_error=True, refused_by="approval"), "denied"),
    ],
    ids=["plugin-decline", "approval-denial"],
)
async def test_a_call_the_policy_refuses_is_declined_or_denied_with_the_refusals_text(
    refusal: ToolOutcome,
    status: str,
) -> None:
    """A plugin hook's decline is ``declined`` and an approval denial ``denied``; neither runs the body or has an error."""
    ran: list[str] = []

    def tool() -> str:
        ran.append("body")
        return "ran"

    async def refuse(call: ToolCall, call_next: ToolNext) -> object:
        del call, call_next
        return refusal

    [function] = _functions(tool).values()

    result = await run_tool_call(function, {}, _context(), middleware=(refuse,))

    assert result == CallResult(status, refusal)
    assert result.failure_text == refusal.content
    assert result.succeeded is False
    assert ran == []


@pytest.mark.parametrize(
    ("status", "succeeded"),
    [("ok", True), ("connection_required", True), ("failed", False), ("declined", False), ("denied", False)],
)
def test_only_answered_calls_succeed(status: str, succeeded: bool) -> None:
    """Origins outside the model loop record a call as done only when it answered, an OAuth prompt included."""
    assert CallResult(status).succeeded is succeeded


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("answer", "status"),
    [
        (ToolOutcome(content="The account is locked.", is_error=True), "failed"),
        (ToolOutcome(content="fine"), "ok"),
        (_OAUTH_PAYLOAD, "connection_required"),
        (json.dumps(_OAUTH_PAYLOAD), "connection_required"),
        (ToolValue(content=json.dumps(_OAUTH_PAYLOAD)), "connection_required"),
        ({**_OAUTH_PAYLOAD, "oauth_connection_required": "yes"}, "ok"),
        ("not json", "ok"),
    ],
    ids=[
        "failed-outcome",
        "outcome",
        "oauth-payload",
        "oauth-json",
        "oauth-json-tool-result",
        "flag-not-true",
        "text",
    ],
)
async def test_a_call_that_ran_is_read_from_what_its_tool_answered(answer: object, status: str) -> None:
    """A tool's own failed outcome is ``failed`` with no error, and an OAuth prompt in any form needs a connection.

    The value is the tool's answer, with a vendor ``ToolResult`` read as its ``ToolValue``.
    """

    def tool() -> object:
        return answer

    [function] = _functions(tool).values()

    result = await run_tool_call(function, {}, _context(), middleware=())

    assert result == CallResult(status, answer)
    assert result.error is None
    if status == "failed":
        assert result.failure_text == "The account is locked."


@pytest.mark.asyncio
async def test_an_owned_sync_body_is_waited_for_after_cancellation_without_raising_its_failure() -> None:
    """A cancelled call's owner waits for the synchronous body it started, and the body's exception stays its own."""
    started = threading.Event()
    release = threading.Event()
    finished: list[str] = []

    def blocking() -> str:
        started.set()
        assert release.wait(SETTLE_TIMEOUT_SECONDS)
        finished.append("body")
        msg = "slack is down"
        raise RuntimeError(msg)

    [function] = _functions(blocking).values()

    async def owned_call() -> None:
        async with owned_sync_tool_completion():
            await run_tool_call(function, {}, _context(), middleware=())

    running = asyncio.create_task(owned_call())
    finished_when_done: list[list[str]] = []
    running.add_done_callback(lambda _: finished_when_done.append(list(finished)))
    assert await asyncio.to_thread(started.wait, SETTLE_TIMEOUT_SECONDS)

    running.cancel()
    # Long enough for an unowned call's cancellation to finish; an owned one stays pending until its body does.
    await asyncio.wait({running}, timeout=0.2)
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await running

    assert finished_when_done == [["body"]]


def test_clients_get_a_tool_values_text_with_references_to_its_media() -> None:
    """A tool value gives its text, with each medium referenced instead of sent; other values pass unchanged."""
    drawn = ToolValue(
        content="drawn",
        images=(Image(url="https://example.org/cat.png"),),
        audios=(Audio(content=b"RIFF", mime_type="audio/wav"),),
        videos=(Video(url="https://example.org/cat.mp4", mime_type="video/mp4"),),
        files=(File(content=b"a,b", mime_type="text/csv"),),
    )

    assert client_tool_result(ToolValue(content="hello")) == "hello"
    assert client_tool_result(drawn) == {
        "content": "drawn",
        "attachments": [
            {"kind": "image", "mime_type": None, "url": "https://example.org/cat.png"},
            {"kind": "audio", "mime_type": "audio/wav"},
            {"kind": "video", "mime_type": "video/mp4", "url": "https://example.org/cat.mp4"},
            {"kind": "file", "mime_type": "text/csv"},
        ],
    }
    assert client_tool_result({"a": 1}) == {"a": 1}
    assert client_tool_result(None) is None


@pytest.mark.asyncio
async def test_middleware_runs_outermost_first_rewrites_arguments_and_sees_the_drained_value() -> None:
    """Middleware wraps the leaf on the loop; ``call_next`` replaces the arguments and returns the finished value."""
    order: list[str] = []
    loop_thread = threading.get_ident()

    def tool(text: str) -> Iterator[str]:
        order.append(f"tool:{text}")
        yield text.upper()
        yield "!"

    async def outer(call: ToolCall, call_next: ToolNext) -> object:
        assert threading.get_ident() == loop_thread
        order.append(f"outer:{call.arguments['text']}")
        value = await call_next({"text": call.arguments["text"] + "-outer"})
        order.append(f"outer-saw:{value}")
        return value

    async def inner(call: ToolCall, call_next: ToolNext) -> object:
        order.append(f"inner:{call.arguments['text']}")
        assert call.context.run_id == "run-1"
        return await call_next({"text": call.arguments["text"] + "-inner"})

    [function] = _functions(tool).values()

    outcome = await execute_tool_call(function, {"text": "x"}, _context(), middleware=[outer, inner])

    assert outcome.content == "X-OUTER-INNER!"
    assert order == ["outer:x", "inner:x-outer", "tool:x-outer-inner", "outer-saw:X-OUTER-INNER!"]


@pytest.mark.asyncio
async def test_middleware_can_answer_the_call_without_running_the_tool() -> None:
    """A middleware that does not call ``call_next`` short-circuits the tool, as MindRoom's refusal hooks do."""
    ran = False

    def tool() -> str:
        nonlocal ran
        ran = True
        return "ran"

    async def refuse(call: ToolCall, call_next: ToolNext) -> object:
        del call_next
        return f"[TOOL CALL DECLINED] {call.function.name}"

    [function] = _functions(tool).values()

    outcome = await execute_tool_call(function, {}, _context(), middleware=[refuse])

    assert outcome == ToolOutcome(content="[TOOL CALL DECLINED] tool")
    assert ran is False


@pytest.mark.asyncio
async def test_middleware_exceptions_are_the_error_outcome() -> None:
    """An exception raised by middleware fails the call like one raised by the tool."""

    def tool() -> str:
        return "ran"

    async def broken(call: ToolCall, call_next: ToolNext) -> object:
        del call, call_next
        msg = "policy failed"
        raise RuntimeError(msg)

    [function] = _functions(tool).values()

    assert await execute_tool_call(function, {}, _context(), middleware=[broken]) == ToolOutcome(
        content="policy failed",
        is_error=True,
    )


def test_parse_tool_arguments_reads_empty_input_as_no_arguments(probe_functions: dict[str, ToolFunction]) -> None:
    """A missing or empty arguments string is an empty object, and ``[]`` is Agno's null arguments."""
    function = probe_functions["probe_no_arguments"]

    assert parse_tool_arguments(None, function) == {}
    assert parse_tool_arguments("", function) == {}
    assert parse_tool_arguments("[]", function) is None
    assert parse_tool_arguments('{"nested": {"flag": "true"}}', function) == {"nested": {"flag": "true"}}


def test_parse_tool_arguments_caps_decode_error_detail(
    probe_functions: dict[str, ToolFunction],
    mocker: pytest_mock.MockerFixture,
) -> None:
    """A parser exception that quotes the input cannot echo it all in a tool reply."""
    raw = '{"text": "' + "x" * 50_000
    mocker.patch("mindroom.tool_system.invocation.ast.literal_eval", side_effect=ValueError(raw))

    error = parse_tool_arguments(raw, probe_functions["probe_no_arguments"])

    assert isinstance(error, ToolArgumentError)
    assert error.reason == "decode"
    assert len(error.error_text) < 320
    assert f"{raw[:197]}...\n\n" in error.error_text


@pytest.mark.asyncio
async def test_cancelling_a_queued_leaf_prevents_it_starting_before_its_owner_settles() -> None:
    """Cancellation fences the body immediately, even when the owner outlives the cancelled call."""
    release, ran = threading.Event(), threading.Event()
    with ThreadPoolExecutor(max_workers=1) as pool:
        async with owned_sync_tool_completion(pool):
            pool.submit(release.wait, SETTLE_TIMEOUT_SECONDS)
            try:
                pending = asyncio.create_task(run_sync_tool_entrypoint(ran.set))
                await asyncio.sleep(0)  # Let the call queue its offload behind the occupied thread.
                pending.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await pending
            finally:
                release.set()
            # Drain the queue while the owner is still open.
            await run_sync_tool_entrypoint(lambda: None)
            assert not ran.is_set()


@pytest.mark.asyncio
async def test_a_leaf_still_queued_when_its_owner_settles_never_starts() -> None:
    """Synchronous work a call submitted but its owner's threads had not begun by the call's end never runs."""
    first_started, release_first, second_ran = threading.Event(), threading.Event(), threading.Event()
    tasks: list[asyncio.Task[object]] = []

    def first() -> str:
        first_started.set()
        assert release_first.wait(SETTLE_TIMEOUT_SECONDS)
        return "first"

    def second() -> str:
        second_ran.set()
        return "second"

    async def tool() -> None:
        tasks.append(asyncio.create_task(run_sync_tool_entrypoint(first)))
        assert await asyncio.to_thread(first_started.wait, SETTLE_TIMEOUT_SECONDS)
        # Queued behind the first on the owner's only thread.
        tasks.append(asyncio.create_task(run_sync_tool_entrypoint(second)))
        await asyncio.sleep(0)
        msg = "the tool failed"
        raise RuntimeError(msg)

    async def owned_call() -> None:
        async with owned_sync_tool_completion(ThreadPoolExecutor(max_workers=1)):
            await tool()

    owner = asyncio.create_task(owned_call())
    assert await asyncio.to_thread(first_started.wait, SETTLE_TIMEOUT_SECONDS)
    release_first.set()
    with pytest.raises(RuntimeError, match="the tool failed"):
        await owner
    await asyncio.gather(*tasks, return_exceptions=True)

    assert not second_ran.is_set()


@pytest.mark.asyncio
async def test_work_a_call_submits_after_its_owner_settled_never_runs() -> None:
    """A task the call left behind that starts synchronous work after the call ended gets no thread for it."""
    ran = threading.Event()
    go = asyncio.Event()
    left_behind: list[asyncio.Task[object]] = []

    async def later() -> object:
        await go.wait()
        return await run_sync_tool_entrypoint(ran.set)

    async with owned_sync_tool_completion():
        left_behind.append(asyncio.create_task(later()))
    go.set()
    [outcome] = await asyncio.gather(*left_behind, return_exceptions=True)

    assert isinstance(outcome, asyncio.CancelledError)
    assert not ran.is_set()
