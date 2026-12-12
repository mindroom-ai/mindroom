"""Foreground response ownership across automatic approval checkpoints."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from itertools import count
from typing import TYPE_CHECKING, Literal
from unittest.mock import AsyncMock, patch

import nio
import pytest

from mindroom.background_tasks import wait_for_background_tasks
from mindroom.event_journal.approval_calls import ApprovalCall, ApprovalDecision
from mindroom.event_journal.models import EventClass, EventKind, InboundEvent
from mindroom.event_journal.projection import ProjectedEvent
from mindroom.llm.runs import RunRequirement, ToolExecution
from mindroom.reply_turn.request import ResponseRequest
from mindroom.response_sources import Owned
from mindroom.response_turn import CompletedApprovalRun, PausedAttempt
from mindroom.run_metadata_keys import AI_RUN_METADATA_KEY
from mindroom.tool_system.plugins import publish_plugins
from mindroom.tool_system.runtime_context import tool_runtime_context
from tests.approval_continuation_helpers import approval_continuation, dispatch_approval, resumed_approval
from tests.identity_helpers import persist_entity_accounts
from tests.memory_plugin_support import memory_provider, memory_turn
from tests.reply_span_helpers import paused_for_approval
from tests.response_runner_helpers import _bot, _noop_typing, _plain_request, _target
from tests.support.common import SETTLE_TIMEOUT_SECONDS
from tests.support.turn_deps import unwrap_extracted_collaborator

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.bot import AgentBot
    from mindroom.event_journal.approval_continuations import ApprovalContinuation
    from mindroom.message_target import MessageTarget
    from mindroom.response_runner import ResponseRunner
    from mindroom.response_sources import SourceFate
    from mindroom.streaming import ProgressPublisher
    from mindroom.tool_system.events import ToolTraceEntry
    from mindroom.tool_system.runtime_context import ToolRuntimeContext


async def _runner_with_source(tmp_path: Path) -> tuple[AgentBot, ResponseRunner]:
    bot = _bot(tmp_path)
    runner = unwrap_extracted_collaborator(bot._response_runner)
    client = runner.locked.client()
    event_ids = count(1)
    client.room_send.side_effect = lambda *_args, **_kwargs: nio.RoomSendResponse(
        event_id=f"$response-{next(event_ids)}",
        room_id="!room:localhost",
    )
    await runner.deps.replies.store.admit(
        InboundEvent(
            event_id="$source",
            room_id="!room:localhost",
            thread_id="$thread",
            kind=EventKind.MESSAGE,
            event_class=EventClass.ACTIONABLE,
            sender="@user:localhost",
            origin_server_ts=1,
            source={"event_id": "$source", "content": {"body": "Read the reports"}},
        ),
        ProjectedEvent(
            event_id="$source",
            room_id="!room:localhost",
            thread_id="$thread",
            sender="@user:localhost",
            origin_server_ts=1,
            content={"body": "Read the reports"},
            replaces_event_id=None,
            redacts_event_id=None,
        ),
    )
    return bot, runner


def _pause(call_id: str) -> PausedAttempt:
    return PausedAttempt(
        session_id="session-1",
        run_id="run-1",
        requirements=(RunRequirement(ToolExecution(tool_call_id=call_id, tool_name="read_report", tool_args={})),),
        toolkit_owners={("general", "read_report"): "reports"},
        response_text="The first report is read; another remains.",
    )


def _ready_continuation() -> ApprovalContinuation:
    return approval_continuation(
        approval_id="approval-1",
        continuation_count=2,
        response_event_id="$original-response",
        calls=(
            ApprovalCall(
                tool_call_id="call-1",
                tool_name="read_report",
                invoking_agent="general",
                toolkit_name="reports",
                expires_at_ns=2**62,
                decision=ApprovalDecision.APPROVED,
                human_approval_required=False,
            ),
        ),
        show_tool_calls=False,
    )


async def _seed_ready_continuation(bot: AgentBot) -> None:
    """Pause a reply for a ready continuation, then start the bot that resumes it."""
    continuation = _ready_continuation()
    assert await paused_for_approval(bot.journal_principal(), continuation) == continuation
    await bot._take_over_replies()


@pytest.mark.asyncio
@pytest.mark.parametrize("recover", [False, True])
@pytest.mark.parametrize("terminal_run_id", ["continued-run", None, "", 7])
async def test_final_approval_links_the_delivered_attempt(
    tmp_path: Path,
    terminal_run_id: str | int | None,
    *,
    recover: bool,
) -> None:
    """Live and recovered finals persist the attempt identified by their durable metadata."""
    bot, runner = await _runner_with_source(tmp_path)
    continuation = _ready_continuation()
    assert await paused_for_approval(runner.deps.replies.store, continuation) == continuation
    target = _target(thread_id="$thread", reply_to_event_id="$source")
    persist_event_id = AsyncMock()
    completed = CompletedApprovalRun(
        response_text="Finished after refreshing the tools.",
        metadata_content={AI_RUN_METADATA_KEY: {"run_id": terminal_run_id, "status": "completed"}},
    )
    with (
        patch.object(runner.approvals, "_continue_entity_call", new=AsyncMock(return_value=completed)),
        patch.object(runner.approvals, "_approval_response_event_persistence", return_value=persist_event_id),
    ):
        async with resumed_approval(bot, continuation) as claimed:
            if recover:
                request = _plain_request(target, source_event_id="$source")
                await runner.approvals._execute_claimed_approval(
                    claimed,
                    request=request,
                    target=target,
                    identity=runner.locked.build_lifecycle(request, response_kind="ai").identity,
                )
                await dispatch_approval(runner.approvals, claimed, target=target)
            else:
                await runner.approvals._run_claimed_approval_lifecycle(claimed, target=target)

    expected_run_id = terminal_run_id if isinstance(terminal_run_id, str) and terminal_run_id else "run-1"
    persist_event_id.assert_awaited_once_with(expected_run_id, "$original-response")


@pytest.mark.asyncio
async def test_approval_memory_keeps_resume_selector_across_reload(tmp_path: Path) -> None:
    """Changing only the agent override mid-resume must not redirect the completed turn."""
    bot, runner = await _runner_with_source(tmp_path)
    target = _target(thread_id="$thread", reply_to_event_id="$source")
    continuation = replace(
        _ready_continuation(),
        memory_prompt="Read the reports",
        execution_identity=runner.deps.tool_runtime.build_execution_identity(target=target, user_id="@user:localhost"),
    )
    assert await paused_for_approval(runner.deps.replies.store, continuation) == continuation

    async def resume(*_args: object, tool_context: ToolRuntimeContext, **_kwargs: object) -> CompletedApprovalRun:
        assert tool_context.config is bot.config
        reloaded = bot.config.model_copy(deep=True)
        reloaded.agents["general"].memory_backend = "plugin:other"
        bot.orchestrator.config = reloaded
        return CompletedApprovalRun("Done", {})

    async with memory_turn(tmp_path, stores_conversations=True) as turn:
        publish_plugins(turn.plugins.generation)
        bot.config.plugins = turn.config.plugins
        bot.config.memory.backend = "plugin:notes"
        bot.config.agents["other"] = turn.config.agents["other"]
        persist_entity_accounts(bot.config, runner.deps.runtime_paths)
        with (
            tool_runtime_context(None),
            patch("mindroom.reply_turn.request.typing_indicator", _noop_typing),
            patch.object(type(runner.approvals._approval_execution), "continue_run", new=resume),
        ):
            async with resumed_approval(bot, continuation) as claimed:
                await runner.approvals._run_claimed_approval_lifecycle(claimed, target=target)
            assert await wait_for_background_tasks(SETTLE_TIMEOUT_SECONDS, owner=runner.deps.runtime)
        assert bot.config.agents["general"].memory_backend == "plugin:other"
        assert not memory_provider(turn.plugins, "other").calls
        [(action, ctx, _)] = memory_provider(turn.plugins).calls
        assert (action, ctx.backend) == ("store", "plugin:notes")


async def _drain_tasks(*tasks: asyncio.Task[object] | None) -> None:
    """Keep a failed assertion from leaving blocked test tasks behind."""
    started = [task for task in tasks if task is not None]
    for task in started:
        if not task.done():
            task.cancel()
    await asyncio.gather(*started, return_exceptions=True)


async def _run_follow_up(
    runner: ResponseRunner,
    target: MessageTarget,
    dispatched: asyncio.Event,
    order: list[str],
) -> SourceFate:
    async def answer() -> SourceFate:
        order.append("follow-up")
        return Owned()

    dispatched.set()
    return await runner._run_locked_response_lifecycle(
        _plain_request(target, source_event_id="$follow-up"),
        response_kind="ai",
        locked_operation=answer,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("checkpoint", ["initial", "chained"])
async def test_automatic_checkpoint_keeps_foreground_until_handoff(  # noqa: PLR0915 - two checkpoint flows
    tmp_path: Path,
    checkpoint: Literal["initial", "chained"],
) -> None:
    """A follow-up cannot run between automatically approved generations."""
    bot, runner = await _runner_with_source(tmp_path)
    target = _target(thread_id="$thread", reply_to_event_id="$source")
    request = _plain_request(target, source_event_id="$source")
    if checkpoint == "chained":
        await _seed_ready_continuation(bot)
    batch_started = asyncio.Event()
    release_batch = asyncio.Event()
    follow_up_dispatched = asyncio.Event()
    order: list[str] = []
    generations: list[int] = []
    lifecycle = runner.lifecycle_coordinator

    async def continue_model(
        continuation: ApprovalContinuation,
        *,
        request: ResponseRequest,
        target: MessageTarget,
        tool_trace_collector: list[ToolTraceEntry],
        recorder: object,
        memory_exposures: object,
        on_tool_context: object,
        progress: ProgressPublisher | None,
        cli_approval_handler: object = None,
    ) -> CompletedApprovalRun | PausedAttempt:
        assert cli_approval_handler is None
        assert callable(on_tool_context)
        assert memory_exposures == []
        del request, tool_trace_collector, recorder, progress
        generations.append(continuation.generation)
        assert continuation.continuation_count == 2
        if checkpoint == "chained" and len(generations) == 1:
            order.append("first batch")
            batch_started.set()
            await release_batch.wait()
            return _pause("call-2")
        assert lifecycle._conversation_for(target).has_pending_human_messages()
        order.append("original handoff")
        return CompletedApprovalRun(
            response_text="A newer message arrived. One report is read; one remains. I will resume after your update.",
            metadata_content={},
        )

    async def initial_model() -> SourceFate:
        resolved_target = request.response_envelope.target
        assert checkpoint == "initial"
        # The turn claims its reply, as the locked generation does before the model runs.
        history_scope = runner.deps.state_writer.history_scope()
        claimed_request = await runner._claim_reply_span(request, history_scope=history_scope)
        assert isinstance(claimed_request, ResponseRequest)
        order.append("initial model")
        batch_started.set()
        await release_batch.wait()
        await runner.approvals.suspend_for_approval(
            replace(_pause("call-1"), continuation_count=2),
            request=claimed_request,
            target=resolved_target,
            execution_identity=runner.deps.tool_runtime.build_execution_identity(
                target=resolved_target,
                user_id=request.user_id,
            ),
            entity_kind="agent",
            history_scope=history_scope,
            show_tool_calls=False,
        )
        # The approval owns the source now.
        return Owned()

    with patch.object(runner.approvals, "_continue_entity_call", new=continue_model):
        original = asyncio.create_task(
            runner._run_locked_response_lifecycle(request, response_kind="ai", locked_operation=initial_model),
        )
        follow_up: asyncio.Task[SourceFate] | None = None
        try:
            await asyncio.wait_for(batch_started.wait(), timeout=5)
            follow_up = asyncio.create_task(
                _run_follow_up(runner, target, follow_up_dispatched, order),
            )
            await asyncio.wait_for(follow_up_dispatched.wait(), timeout=5)
            assert lifecycle._conversation_for(target).has_pending_human_messages()
            release_batch.set()
            await asyncio.wait_for(asyncio.gather(original, follow_up), timeout=5)
        finally:
            release_batch.set()
            await _drain_tasks(original, follow_up)

    assert order == ["initial model" if checkpoint == "initial" else "first batch", "original handoff", "follow-up"]
    assert generations == ([0] if checkpoint == "initial" else [0, 1])
    assert await runner.deps.approval_store.approval_continuation_for_source("$source") is None
    assert not await runner.deps.replies.store.is_pending("$source")
    assert not original.cancelled()
    assert follow_up is not None
    assert not follow_up.cancelled()


@pytest.mark.asyncio
async def test_human_approval_wait_releases_foreground_for_follow_up(tmp_path: Path) -> None:
    """A chained pause gives up the conversation's lock, so a turn that already waited on it runs.

    Messages that arrive later wait for the approval, which still holds the conversation.
    """
    bot, runner = await _runner_with_source(tmp_path)
    await _seed_ready_continuation(bot)
    target = _target(thread_id="$thread", reply_to_event_id="$source")
    batch_started = asyncio.Event()
    release_batch = asyncio.Event()
    follow_up_dispatched = asyncio.Event()
    order: list[str] = []

    async def continue_model(
        continuation: ApprovalContinuation,
        *,
        request: ResponseRequest,
        target: MessageTarget,
        tool_trace_collector: list[ToolTraceEntry],
        recorder: object,
        memory_exposures: object,
        on_tool_context: object,
        progress: ProgressPublisher | None,
        cli_approval_handler: object = None,
    ) -> PausedAttempt:
        assert cli_approval_handler is None
        assert callable(on_tool_context)
        assert memory_exposures == []
        del continuation, request, target, tool_trace_collector, recorder, progress
        order.append("first batch")
        batch_started.set()
        await release_batch.wait()
        return replace(
            _pause("call-needs-human"),
            requirements=(
                RunRequirement(
                    ToolExecution(
                        tool_call_id="call-needs-human",
                        tool_name="read_report",
                        tool_args={},
                        requires_confirmation=True,
                    ),
                ),
            ),
        )

    async def publish_cards(continuation: ApprovalContinuation, *_args: object, **_kwargs: object) -> None:
        # Only external card publication is replaced: release its real journal
        # publication lease without granting the still-undecided tool call.
        assert all(call.decision is None for call in continuation.calls)
        activated = await runner.deps.approval_store.activate_approval_continuation(
            continuation.approval_id,
            expected_generation=continuation.generation,
        )
        assert activated is not None
        assert activated.state == "waiting"

    with (
        patch.object(runner.approvals, "_continue_entity_call", new=continue_model),
        patch("mindroom.approval.response._publish_cards", new=publish_cards),
    ):
        original = asyncio.create_task(runner._resume_approval_source("$source"))
        follow_up: asyncio.Task[SourceFate] | None = None
        try:
            await asyncio.wait_for(batch_started.wait(), timeout=5)
            follow_up = asyncio.create_task(_run_follow_up(runner, target, follow_up_dispatched, order))
            await asyncio.wait_for(follow_up_dispatched.wait(), timeout=5)
            assert runner.lifecycle_coordinator._conversation_for(target).has_pending_human_messages()
            release_batch.set()
            await asyncio.wait_for(asyncio.gather(original, follow_up), timeout=5)
        finally:
            release_batch.set()
            await _drain_tasks(original, follow_up)

    assert order == ["first batch", "follow-up"]
    waiting = await runner.deps.approval_store.approval_continuation_for_source("$source")
    assert waiting is not None
    assert waiting.state == "waiting"
    assert waiting.generation == 1
    assert waiting.continuation_count == 2
    assert waiting.calls[0].decision is None
    assert await runner.deps.replies.store.is_pending("$source")
    assert runner.lifecycle_coordinator.approval_holds(target.room_id, target.resolved_thread_id)
    assert not original.cancelled()
    assert follow_up is not None
    assert not follow_up.cancelled()
