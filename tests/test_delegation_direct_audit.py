"""Direct delegation records outside native Matrix approval continuation."""

from __future__ import annotations

import asyncio
import json
import re
from dataclasses import replace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, patch

import pytest

from mindroom.agent_loop.model_loop import EMPTY_REQUEST, LoopHooks
from mindroom.agent_loop.run import run_agent
from mindroom.agent_loop.spec import AgentSpec, RunContext, UnstoredSession
from mindroom.ai import TurnResult, run_delegated_child_response
from mindroom.config.agent import AgentConfig
from mindroom.config.models import ModelPricing
from mindroom.constants import REDACTION_MAX_TEXT_INPUT_CHARS
from mindroom.custom_tools.delegate import DelegateTools
from mindroom.delegation.lifecycle import (
    child_run_context,
    observe_child_event,
    prepare_child_turn,
    start_child_turn,
)
from mindroom.delegation.sessions import SubagentSessionError, load_subagent
from mindroom.delegation.state import child_execution_identity
from mindroom.llm.errors import ProviderError
from mindroom.llm.events import RunFinished, ToolStarted
from mindroom.llm.message_meta import MessageMeta, ModelProvenance
from mindroom.llm.messages import Message
from mindroom.llm.provider import ModelIdentity, TextDelta
from mindroom.llm.runs import RunRecord, RunStatus, ToolExecution
from mindroom.redaction import REDACTED, REDACTION_FAILED, redact_sensitive_text
from mindroom.tool_system.invocation import ToolCall, ToolCallContext, ToolNext, execute_tool_call, run_tool_call
from mindroom.tool_system.progress import shown_progress, tool_progress_reporter
from mindroom.tool_system.runtime_context import current_execution_identity, tool_runtime_context
from mindroom.tool_system.toolkits import adapt_toolkit
from mindroom.tool_system.worker_routing import (
    ToolExecutionIdentity,
    agent_workspace_root_path,
)
from tests.access_schema_support import with_responder_access
from tests.agent_loop.helpers import collect, toolkit
from tests.agent_tool_helpers import toolkit_offers
from tests.delegation_helpers import (
    ScriptedAgents,
    _delegate_runtime_context,
    _runtime_paths,
    default_delegation_executor,
    direct_failure_text,
)
from tests.fakes.scripted_model import Await, ScriptedModel, answer, calls, usage
from tests.fakes.scripted_model import tool_call as scripted_call
from tests.identity_helpers import entity_ids
from tests.test_delegate_tools import _make_config

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from pathlib import Path

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.response_turn import ResponseTurnContext, TurnSinks

_CHILD_MODEL = MessageMeta(model=ModelProvenance("test-model", "test-provider"))


def _identity() -> ToolExecutionIdentity:
    return ToolExecutionIdentity(
        channel="matrix",
        agent_name="leader",
        requester_id="@alice:example.org",
        room_id="!room:example.org",
        thread_id="$thread",
        resolved_thread_id="$thread",
        session_id="parent-session",
    )


def _tools(tmp_path: Path) -> tuple[DelegateTools, Config, RuntimePaths]:
    config = _make_config(
        {
            "leader": AgentConfig(display_name="Leader", delegate_to=["child"]),
            "child": AgentConfig(display_name="Child"),
        },
    )
    runtime_paths = _runtime_paths(tmp_path)
    identity = _identity()
    return (
        DelegateTools(
            "leader",
            runtime_paths,
            config,
            agent_workspace_root_path(runtime_paths.storage_root, "leader"),
            execution_identity=identity,
            delegation_executor=default_delegation_executor(),
        ),
        config,
        runtime_paths,
    )


def _only_run(tmp_path: Path) -> dict[str, object]:
    paths = list(tmp_path.glob("agents/child/workspace/.mindroom/delegations/*/*/run.json"))
    assert len(paths) == 1
    value = json.loads(paths[0].read_text(encoding="utf-8"))
    assert isinstance(value, dict)
    return value


@pytest.mark.asyncio
async def test_stopped_direct_child_keeps_finished_tool_and_cost(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Continue a stopped child with its finished work in history and its stopped turn priced."""
    tools, config, paths = _tools(tmp_path)
    config.agents["child"].tools = ["calculator"]
    config.memory.backend = "none"
    config.models["default"].pricing = ModelPricing(input=1, output=1)
    entity_ids(config, paths)
    started = asyncio.Event()

    async def wait_for_stop() -> None:
        started.set()
        await asyncio.Event().wait()

    report = scripted_call("calculate", "finished", action="add", a=2, b=3)
    child = ScriptedModel(
        [calls(report, metrics=usage(10_000, 0)), [Await(wait_for_stop)], answer("Continued")],
        identity=ModelIdentity(id=config.models["default"].id, provider="OpenAI"),
    )
    ScriptedAgents({"child": child}).install(monkeypatch)
    context = _delegate_runtime_context(config, paths, execution_identity=_identity())
    with tool_runtime_context(context):
        running = asyncio.create_task(tools.run_subagent(agent_name="child", task="Write it"))
        try:
            await asyncio.wait_for(started.wait(), 10)
        finally:
            running.cancel()
            with pytest.raises(asyncio.CancelledError):
                await running
        record = _only_run(tmp_path)
        subagent_id = str(record["subagent_id"])
        stopped = await load_subagent(
            subagent_id,
            owner=context.execution_identity,
            config=config,
            runtime_paths=paths,
            depth=0,
        )
        assert stopped.status == "cancelled"
        assert "Continued" in str(await tools.continue_subagent(subagent_id, "What did you finish?"))
    history = child.requests[-1].messages
    assert any(report in (message.tool_calls or []) for message in history)
    assert any(
        message.tool_call_id == "finished" and message.content == '{"operation": "addition", "result": 5.0}'
        for message in history
    )
    assert stopped.cost_usd == pytest.approx(0.01)


@pytest.mark.asyncio
async def test_direct_delegation_does_not_infer_success_from_unretained_text(tmp_path: Path) -> None:
    """A text return without a retained terminal run must not be labeled successful."""
    tools, config, runtime_paths = _tools(tmp_path)
    context = _delegate_runtime_context(config, runtime_paths, execution_identity=_identity())

    with (
        tool_runtime_context(context),
        patch(
            "mindroom.ai.ai_response",
            new_callable=AsyncMock,
            return_value=TurnResult("child answer"),
        ) as child_response,
    ):
        result = await tools.run_subagent(agent_name="child", task="Do the work")

    run = _only_run(tmp_path)
    assert run["parent_delegation_id"] is None
    assert run["status"] == "failed"
    assert run["output"] is None
    assert run["error"] == "Delegated run ended without a retained terminal outcome."
    assert run["source_room_id"] == "!room:example.org"
    assert run["source_thread_id"] == "$thread"
    delivery = json.loads(direct_failure_text(result))
    assert "Partial text (not a final answer):\nchild answer" in delivery["result"]
    assert str(run["delegation_id"]) in delivery["receipt"]
    assert str(run["record_reference"]) in delivery["receipt"]
    # The caller reads the child's text, so no Matrix tool display markers belong in it.
    assert child_response.call_args.args[0].show_tool_calls is False


@pytest.mark.asyncio
async def test_direct_delegation_records_real_tool_before_provider_error(tmp_path: Path) -> None:
    """A real tool result the loop ran must survive a later provider failure in the same run."""
    tools, config, runtime_paths = _tools(tmp_path)
    context = _delegate_runtime_context(config, runtime_paths, execution_identity=_identity())

    def lookup(query: str) -> str:
        """Look something up.

        Args:
            query: What to look up.

        """
        return f"found: {query}"

    async def fail() -> None:
        msg = "provider failed after tool"
        raise ProviderError(msg, provider="Synthetic")

    async def run_real_envelope(
        ctx: ResponseTurnContext,
        *_args: object,
        sinks: TurnSinks,
        **_kwargs: object,
    ) -> TurnResult:
        callback = sinks.on_attempt_start
        assert callback is not None
        await callback("real-child-run", ctx.active_model_name)
        model = ScriptedModel([calls(scripted_call("lookup", "actual-call", query="full query")), [Await(fail)]])
        spec = AgentSpec(id="child", name="child", model=model, system_messages=(), toolkits=(toolkit(lookup),))
        events = run_agent(
            spec,
            [Message(role="user", content="run the tool")],
            ctx=RunContext(run_id="real-child-run", session=UnstoredSession(ctx.session_id or "")),
            persist=None,
            request_template=EMPTY_REQUEST,
        )
        try:
            # The failed run's record ends its stream, which ``ai_response`` passes to the observer as this does.
            async for event in events:
                await observe_child_event(event)
        except ProviderError as error:
            return TurnResult(f"Error generating response: {error}")
        pytest.fail("The loop did not surface the provider failure")

    with (
        tool_runtime_context(context),
        patch("mindroom.ai.ai_response", side_effect=run_real_envelope),
    ):
        result = await tools.run_subagent(agent_name="child", task="Do the work")

    paths = list(tmp_path.glob("agents/child/workspace/.mindroom/delegations/*/*"))
    assert len(paths) == 1
    events = [json.loads(line) for line in (paths[0] / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    run = _only_run(tmp_path)
    assert run["status"] == "failed"
    assert run["error"] == "provider failed after tool"
    tool_call = next(event for event in events if event["kind"] == "tool_call")
    tool_result = next(event for event in events if event["kind"] == "tool_result")
    assert tool_call["event_id"] == "run:real-child-run:tool:actual-call:call"
    assert tool_call["data"]["arguments"] == {"query": "full query"}
    assert tool_result["event_id"] == "run:real-child-run:tool:actual-call:result"
    assert tool_result["data"]["result"] == "found: full query"
    text = direct_failure_text(result)
    assert "provider failed after tool" in text
    assert str(run["record_reference"]) in text


@pytest.mark.asyncio
async def test_real_parent_tool_call_records_direct_provenance_without_schema_fields(tmp_path: Path) -> None:
    """A parent's call binds its run and call IDs to the child without exposing them in the tool schema."""
    tools, config, runtime_paths = _tools(tmp_path)
    config = with_responder_access(config, "child", users=[_identity().requester_id])
    context = _delegate_runtime_context(config, runtime_paths, execution_identity=_identity())
    function = toolkit_offers(tools, "run_subagent")
    # Minimal mode is hidden here because no allowed subagent can run it.
    assert set(function.parameters["properties"]) == {
        "agent_name",
        "task",
        "title",
        "model",
        "max_cost_usd",
        "fork_of",
        "at_turn",
    }

    raw = '{"ok": true}'

    async def complete_child(
        ctx: ResponseTurnContext,
        *_args: object,
        sinks: TurnSinks,
        **_kwargs: object,
    ) -> TurnResult:
        callback = sinks.on_attempt_start
        assert callback is not None
        await callback("direct-child-run", ctx.active_model_name)
        await observe_child_event(
            RunFinished(
                RunRecord(
                    run_id="direct-child-run",
                    session_id=ctx.session_id,
                    status=RunStatus.completed,
                    content=raw,
                    messages=[Message(role="assistant", content=raw, meta=_CHILD_MODEL)],
                ),
            ),
        )
        return TurnResult(raw)

    with (
        tool_runtime_context(context),
        patch("mindroom.ai.ai_response", side_effect=complete_child),
    ):
        outcome = await execute_tool_call(
            function,
            {"agent_name": "child", "task": "Do the work"},
            ToolCallContext(
                run_id="parent-run",
                session_id="parent-session",
                user_id=_identity().requester_id,
                call_id="parent-delegate-call",
            ),
            middleware=(),
        )

    assert not outcome.is_error
    delivery = json.loads(str(outcome.content))
    assert delivery["result"] == raw
    assert delivery["runtime"]["status"] == "completed"
    assert "Subagent ID: " in delivery["receipt"]
    run = _only_run(tmp_path)
    assert run["parent_run_id"] == "parent-run"
    assert run["parent_tool_call_id"] == "parent-delegate-call"


async def _deny_call(_call: ToolCall, _call_next: ToolNext) -> str:
    return "denied before delegation"


async def _deny_through_the_loop(tools: DelegateTools) -> None:
    """Deny the leader's delegation inside the loop, which runs each tool call in a task of its own."""
    parent = ScriptedModel(
        [
            calls(scripted_call("run_subagent", "denied-call", agent_name="child", task="Skip")),
            answer("parent complete"),
        ],
    )
    spec = AgentSpec(id="leader", name="leader", model=parent, system_messages=(), toolkits=(adapt_toolkit(tools),))
    _events, record = await collect(
        run_agent(
            spec,
            [Message(role="user", content="delegate")],
            ctx=RunContext(
                run_id="denied-parent-run",
                session=UnstoredSession("denied-parent-session"),
                user_id=_identity().requester_id,
            ),
            hooks=LoopHooks(tool_middleware=(_deny_call,)),
            persist=None,
            request_template=EMPTY_REQUEST,
        ),
    )
    assert record.status is RunStatus.completed
    assert parent.requests[-1].messages[-1].content == "denied before delegation"


async def _deny_in_the_callers_task(tools: DelegateTools) -> None:
    """Deny the delegation through a runner outside the loop, which runs the call in the caller's task."""
    [delegate] = [function for function in adapt_toolkit(tools).functions if function.name == "run_subagent"]
    result = await run_tool_call(
        delegate,
        {"agent_name": "child", "task": "Skip"},
        ToolCallContext(
            run_id="denied-parent-run",
            session_id="denied-parent-session",
            call_id="denied-call",
            user_id=None,
        ),
        middleware=(_deny_call,),
    )
    assert result.value == "denied before delegation"


@pytest.mark.asyncio
@pytest.mark.parametrize("deny", [_deny_through_the_loop, _deny_in_the_callers_task], ids=["loop", "same-task"])
async def test_denied_tool_middleware_clears_direct_provenance(
    tmp_path: Path,
    deny: Callable[[DelegateTools], Awaitable[None]],
) -> None:
    """A tool middleware that skips the tool body must not leak its parent IDs into a later direct call."""
    tools, config, runtime_paths = _tools(tmp_path)
    config = with_responder_access(config, "child", users=[_identity().requester_id])
    context = _delegate_runtime_context(config, runtime_paths, execution_identity=_identity())

    with tool_runtime_context(context):
        await deny(tools)
    assert not list(tmp_path.glob("agents/child/workspace/.mindroom/delegations/*/*/run.json"))

    async def complete_child(
        ctx: ResponseTurnContext,
        *_args: object,
        sinks: TurnSinks,
        **_kwargs: object,
    ) -> TurnResult:
        callback = sinks.on_attempt_start
        assert callback is not None
        await callback("later-child-run", ctx.active_model_name)
        await observe_child_event(
            RunFinished(
                RunRecord(
                    run_id="later-child-run",
                    session_id=ctx.session_id,
                    status=RunStatus.completed,
                    content="later result",
                    messages=[Message(role="assistant", content="later result", meta=_CHILD_MODEL)],
                ),
            ),
        )
        return TurnResult("later result")

    with (
        tool_runtime_context(context),
        patch("mindroom.ai.ai_response", side_effect=complete_child),
    ):
        await tools.run_subagent(agent_name="child", task="Run later")

    run = _only_run(tmp_path)
    assert run["parent_run_id"] is None
    assert run["parent_tool_call_id"] is None


@pytest.mark.asyncio
async def test_a_subagent_reports_what_it_says_and_calls_as_progress(tmp_path: Path) -> None:
    """A subagent's latest words and tool calls are its caller's progress."""
    tools, config, runtime_paths = _tools(tmp_path)
    context = _delegate_runtime_context(config, runtime_paths, execution_identity=_identity())
    reports: list[str] = []

    async def talking_child(
        ctx: ResponseTurnContext,
        *_args: object,
        sinks: TurnSinks,
        **_kwargs: object,
    ) -> TurnResult:
        assert sinks.on_attempt_start is not None
        await sinks.on_attempt_start("child-run", ctx.active_model_name)
        first = "Reading the logs.\npassword=" + "x" * 9_000
        second = "y" * 2_000 + "\nready"
        await observe_child_event(TextDelta(first))
        await observe_child_event(TextDelta(second))
        await observe_child_event(
            ToolStarted(ToolExecution(tool_call_id="call-1", tool_name="lookup", tool_args={}).call),
        )
        await observe_child_event(TextDelta("x" * REDACTION_MAX_TEXT_INPUT_CHARS))
        await observe_child_event(TextDelta("later"))
        return TurnResult("done")

    with (
        tool_runtime_context(context),
        tool_progress_reporter(lambda text: reports.append(shown_progress(text))),
        patch("mindroom.ai.ai_response", side_effect=talking_child),
    ):
        await tools.run_subagent(agent_name="child", task="Inspect the logs")

    prefix = f"Reading the logs.\npassword={REDACTED}"
    assert reports[:2] == [prefix, prefix + "\nready"]
    assert re.fullmatch(re.escape(prefix) + r"\nready\nCalling lookup \(started \d\d:\d\d:\d\d UTC\)\n", reports[2])
    assert reports[3:] == [REDACTION_FAILED, REDACTION_FAILED]


@pytest.mark.asyncio
async def test_retried_child_does_not_inherit_previous_attempt_error(tmp_path: Path) -> None:
    """A failed replacement run owns its error even if an earlier attempt emitted one."""
    tools, config, runtime_paths = _tools(tmp_path)
    context = _delegate_runtime_context(config, runtime_paths, execution_identity=_identity())

    async def retry_child(ctx: ResponseTurnContext, *_args: object, sinks: TurnSinks, **_kwargs: object) -> TurnResult:
        callback = sinks.on_attempt_start
        assert callback is not None
        await callback("first-run", ctx.active_model_name)
        await observe_child_event(
            RunFinished(
                RunRecord(
                    run_id="first-run",
                    session_id=ctx.session_id,
                    status=RunStatus.error,
                    content="earlier provider failure",
                ),
            ),
        )
        await callback("replacement-run", ctx.active_model_name)
        await observe_child_event(
            RunFinished(
                RunRecord(
                    run_id="replacement-run",
                    session_id=ctx.session_id,
                    status=RunStatus.error,
                    content="replacement provider failure",
                ),
            ),
        )
        return TurnResult("replacement provider failure")

    with tool_runtime_context(context), patch("mindroom.ai.ai_response", side_effect=retry_child):
        await tools.run_subagent(agent_name="child", task="Run with a replacement attempt")

    assert _only_run(tmp_path)["error"] == "replacement provider failure"


@pytest.mark.asyncio
async def test_a_replacement_attempt_without_a_record_does_not_settle_on_the_replaced_one(tmp_path: Path) -> None:
    """The record of an attempt the turn replaced is not the outcome of the attempt that replaced it."""
    tools, config, runtime_paths = _tools(tmp_path)
    context = _delegate_runtime_context(config, runtime_paths, execution_identity=_identity())

    async def replaced_child(
        ctx: ResponseTurnContext,
        *_args: object,
        sinks: TurnSinks,
        **_kwargs: object,
    ) -> TurnResult:
        callback = sinks.on_attempt_start
        assert callback is not None
        await callback("empty-run", ctx.active_model_name)
        await observe_child_event(
            RunFinished(RunRecord(run_id="empty-run", session_id=ctx.session_id, status=RunStatus.completed)),
        )
        # The retry of the empty reply fails before its run hands over a record.
        await callback("retry-run", ctx.active_model_name)
        return TurnResult("retry failed before its run")

    with tool_runtime_context(context), patch("mindroom.ai.ai_response", side_effect=replaced_child):
        result = await tools.run_subagent(agent_name="child", task="Run with a replacement attempt")

    run = _only_run(tmp_path)
    assert run["status"] == "failed"
    assert run["error"] == "Delegated run ended without a retained terminal outcome."
    assert "retry failed before its run" in direct_failure_text(result)


@pytest.mark.asyncio
async def test_a_record_of_another_run_does_not_replace_the_child_s_own(tmp_path: Path) -> None:
    """Only a record naming the child's run and session is the child's outcome."""
    tools, config, runtime_paths = _tools(tmp_path)
    context = _delegate_runtime_context(config, runtime_paths, execution_identity=_identity())

    async def child_then_other(
        ctx: ResponseTurnContext,
        *_args: object,
        sinks: TurnSinks,
        **_kwargs: object,
    ) -> TurnResult:
        callback = sinks.on_attempt_start
        assert callback is not None
        await callback("child-run", ctx.active_model_name)
        await observe_child_event(
            RunFinished(
                RunRecord(
                    run_id="child-run",
                    session_id=ctx.session_id,
                    status=RunStatus.completed,
                    content="Child completed.",
                    messages=[Message(role="assistant", content="Child completed.", meta=_CHILD_MODEL)],
                ),
            ),
        )
        await observe_child_event(
            RunFinished(
                RunRecord(
                    run_id="other-run",
                    session_id="other-session",
                    status=RunStatus.error,
                    error="Other failed.",
                ),
            ),
        )
        return TurnResult("Child completed.")

    with tool_runtime_context(context), patch("mindroom.ai.ai_response", side_effect=child_then_other):
        await tools.run_subagent(agent_name="child", task="Do the work")

    run = _only_run(tmp_path)
    assert (run["status"], run["output"]) == ("completed", "Child completed.")


@pytest.mark.asyncio
async def test_a_direct_delegation_that_fails_hands_over_and_records_its_redacted_reason(tmp_path: Path) -> None:
    """A child failure whose text names a credential reaches the caller and the audit record redacted."""
    tools, config, runtime_paths = _tools(tmp_path)
    context = _delegate_runtime_context(config, runtime_paths, execution_identity=_identity())
    failure = "child exploded: api_key=example-secret"

    with (
        tool_runtime_context(context),
        patch("mindroom.ai.ai_response", new_callable=AsyncMock, side_effect=RuntimeError(failure)),
    ):
        result = await tools.run_subagent(agent_name="child", task="Do the work")

    run = _only_run(tmp_path)
    assert run["error"] == redact_sensitive_text(failure)
    text = direct_failure_text(result)
    assert f"Delegation to 'child' failed: {redact_sensitive_text(failure)}" in text
    assert "example-secret" not in text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "reason"),
    [(RuntimeError("child exploded"), "child exploded"), (TimeoutError(), "TimeoutError")],
    ids=["with_text", "without_text"],
)
async def test_direct_delegation_records_failure_and_returns_receipt(
    tmp_path: Path,
    error: Exception,
    reason: str,
) -> None:
    """Converting an exception into text without a failed audit record must fail this test.

    An exception without text, such as a bare ``TimeoutError``, reports its type.
    """
    tools, config, runtime_paths = _tools(tmp_path)
    context = _delegate_runtime_context(config, runtime_paths, execution_identity=_identity())

    with (
        tool_runtime_context(context),
        patch("mindroom.ai.ai_response", new_callable=AsyncMock, side_effect=error),
    ):
        result = await tools.run_subagent(agent_name="child", task="Do the work")

    run = _only_run(tmp_path)
    assert run["status"] == "failed"
    assert run["error"] == reason
    text = direct_failure_text(result)
    assert f"Delegation to 'child' failed: {reason}" in text
    assert str(run["record_reference"]) in text


@pytest.mark.asyncio
async def test_direct_delegation_reports_a_refused_reservation_as_a_tool_failure(tmp_path: Path) -> None:
    """A reservation refused after preparing the child is also an inline error, with no child run."""
    tools, config, runtime_paths = _tools(tmp_path)
    context = _delegate_runtime_context(config, runtime_paths, execution_identity=_identity())
    message = "This subagent already has an active turn."
    with (
        tool_runtime_context(context),
        patch("mindroom.delegation.direct.reserve_child_turn", side_effect=SubagentSessionError(message)),
    ):
        result = await tools.run_subagent(agent_name="child", task="Do the work")
    assert direct_failure_text(result) == message


@pytest.mark.asyncio
async def test_direct_delegation_records_cancellation_before_propagating(tmp_path: Path) -> None:
    """Propagating cancellation without settling the child record must fail this test."""
    tools, config, runtime_paths = _tools(tmp_path)
    context = _delegate_runtime_context(config, runtime_paths, execution_identity=_identity())

    with (
        tool_runtime_context(context),
        patch(
            "mindroom.ai.ai_response",
            new_callable=AsyncMock,
            side_effect=asyncio.CancelledError,
        ),
        pytest.raises(asyncio.CancelledError),
    ):
        await tools.run_subagent(agent_name="child", task="Do the work")

    run = _only_run(tmp_path)
    assert run["status"] == "cancelled"
    assert run["error"] == "Delegation cancelled."


@pytest.mark.asyncio
@pytest.mark.parametrize("error_type", [asyncio.CancelledError, RuntimeError])
async def test_direct_delegation_preserves_completed_outcome_after_envelope_error(
    tmp_path: Path,
    error_type: type[BaseException],
) -> None:
    """Cleanup must retain the child outcome and preserve the envelope's cancellation."""
    tools, config, runtime_paths = _tools(tmp_path)
    context = _delegate_runtime_context(config, runtime_paths, execution_identity=_identity())
    error = error_type("Envelope interrupted after child completion")

    async def complete_then_interrupt(
        ctx: ResponseTurnContext,
        *_args: object,
        sinks: TurnSinks,
        **_kwargs: object,
    ) -> TurnResult:
        callback = sinks.on_attempt_start
        assert callback is not None
        await callback("completed-child-run", ctx.active_model_name)
        await observe_child_event(
            RunFinished(
                RunRecord(
                    run_id="completed-child-run",
                    session_id=ctx.session_id,
                    status=RunStatus.completed,
                    content="Child completed.",
                    messages=[Message(role="assistant", content="Child completed.", meta=_CHILD_MODEL)],
                ),
            ),
        )
        raise error

    with (
        tool_runtime_context(context),
        patch("mindroom.ai.ai_response", side_effect=complete_then_interrupt),
    ):
        if error_type is asyncio.CancelledError:
            with pytest.raises(asyncio.CancelledError) as caught:
                await tools.run_subagent(agent_name="child", task="Do the work")
            assert caught.value is error
        else:
            result = await tools.run_subagent(agent_name="child", task="Do the work")
            assert str(error) in direct_failure_text(result)

    run = _only_run(tmp_path)
    assert run["status"] == "completed"
    assert run["output"] == "Child completed."
    assert run["error"] is None


@pytest.mark.asyncio
async def test_native_delegation_leaves_record_ownership_to_driver(tmp_path: Path) -> None:
    """Starting a second record from the native execution envelope must fail this test."""
    _toolkit, config, runtime_paths = _tools(tmp_path)
    context = _delegate_runtime_context(config, runtime_paths, execution_identity=_identity())

    with (
        tool_runtime_context(context),
        patch(
            "mindroom.ai.ai_response",
            new_callable=AsyncMock,
            return_value=TurnResult("native child answer"),
        ) as response,
    ):
        child = prepare_child_turn(
            "leader",
            "child",
            "Do the work",
            owner=_identity(),
            config=config,
            runtime_paths=runtime_paths,
            depth=0,
            budget_monitor=None,
            model=None,
            agent_mode="standard",
            previous=None,
            persona=None,
        )
        # The driver starts the child's record and runs the envelope inside the child's run.
        await start_child_turn(
            child,
            parent_run_id=None,
            config=config,
            runtime_paths=runtime_paths,
            caller_execution_identity=_identity(),
        )
        async with child_run_context(child, config=config, runtime_paths=runtime_paths):
            result = await run_delegated_child_response(
                child,
                prompt=child.task,
                config=config,
                runtime_paths=runtime_paths,
                refresh_scheduler=None,
                supports_native_tool_approval=True,
            )

    assert result == "native child answer"
    response.assert_awaited_once()
    # The driver's record is the only one.
    _only_run(tmp_path)


@pytest.mark.asyncio
async def test_a_delegated_child_runs_its_tools_as_itself(tmp_path: Path) -> None:
    """Workflow participants run through this envelope too, so the child's identity, not its caller's, is current."""
    _toolkit, config, runtime_paths = _tools(tmp_path)
    # The caller's reply answers through its own account, as every bot-built context does.
    identity = replace(_identity(), transport_agent_name="leader")
    context = replace(
        _delegate_runtime_context(config, runtime_paths, execution_identity=identity),
        transport_agent_name="leader",
    )
    seen: list[ToolExecutionIdentity | None] = []

    async def respond(*_args: object, **_kwargs: object) -> TurnResult:
        seen.append(current_execution_identity())
        return TurnResult("child answer")

    with tool_runtime_context(context), patch("mindroom.ai.ai_response", respond):
        child = prepare_child_turn(
            "leader",
            "child",
            "Do the work",
            owner=identity,
            config=config,
            runtime_paths=runtime_paths,
            depth=0,
            budget_monitor=None,
            model=None,
            agent_mode="standard",
            previous=None,
            persona=None,
        )
        await start_child_turn(
            child,
            parent_run_id=None,
            config=config,
            runtime_paths=runtime_paths,
            caller_execution_identity=identity,
        )
        async with child_run_context(child, config=config, runtime_paths=runtime_paths):
            await run_delegated_child_response(
                child,
                prompt=child.task,
                config=config,
                runtime_paths=runtime_paths,
                refresh_scheduler=None,
                supports_native_tool_approval=True,
            )
        assert current_execution_identity() == identity

    assert seen == [child_execution_identity(child)]
