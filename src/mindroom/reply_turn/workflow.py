"""Attend a saved workflow as the reply's generation, without a lead model."""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
from time import perf_counter
from typing import TYPE_CHECKING

from mindroom.cancellation import current_task_is_process_shutdown
from mindroom.config.resolution import entity_timezone
from mindroom.execution_preparation import render_current_prompt
from mindroom.history.interrupted_replay import persist_interrupted_replay_snapshot
from mindroom.llm.messages import Message
from mindroom.llm.runs import RunRecord, RunStatus
from mindroom.logging_config import get_logger
from mindroom.redaction import redact_sensitive_text
from mindroom.response_turn import build_matrix_run_metadata
from mindroom.run_metadata_keys import AI_RUN_METADATA_KEY
from mindroom.run_telemetry import workflow_reply_summary
from mindroom.session_storage.lanes import run_session_storage_operation
from mindroom.session_storage.types import ConversationSession
from mindroom.tool_system.events import FailedReply
from mindroom.tool_system.worker_routing import serialize_tool_execution_identity
from mindroom.workflow_runs.models import WorkflowRun, WorkflowRunState
from mindroom.workflow_runs.start import authorize_direct_start, reserve_workflow, workflow_limits
from mindroom.workflow_runs.store import WorkflowRunStoreError

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Iterator
    from typing import Any

    from mindroom.history.types import CompactionLifecycle, HistoryScope
    from mindroom.hooks.types import WorkflowPlan
    from mindroom.reply_turn.request import PreparedResponseRuntime, ResponseRequest
    from mindroom.response_turn import TurnSinks
    from mindroom.session_storage.store import ConversationStore
    from mindroom.tool_system.runtime_context import ToolRuntimeContext
    from mindroom.workflow_runs.engine import WorkflowEngine
    from mindroom.workflow_runs.store import WorkflowRunStore

__all__ = ["stream_workflow_reply"]


@contextmanager
def _observing(run_id: str, status: RunStatus, phase: str) -> Iterator[None]:
    """Keep observation failures from replacing the result or an already propagating Stop."""
    try:
        yield
    except (Exception, asyncio.CancelledError) as error:
        if isinstance(error, asyncio.CancelledError) and status != RunStatus.cancelled:
            raise
        get_logger(__name__).exception("workflow_reply_observation_failed", run_id=run_id, phase=phase)


def _start_arguments(
    selection: WorkflowPlan | WorkflowRun,
    context: ToolRuntimeContext,
    engine: WorkflowEngine,
    origin: str,
) -> dict[str, Any]:
    if isinstance(selection, WorkflowRun):
        identity = serialize_tool_execution_identity(context.execution_identity)
        same_owner = selection.owner == origin and selection.execution_identity == identity
        access = engine.authorize(selection) if same_owner else None
        if access is None or isinstance(access, str) or context.persona is not None:
            msg = "This turn no longer has access to its workflow."
            raise WorkflowRunStoreError(msg)
        name = selection.title
    else:
        name = selection.name
    call = {"name": name, "args": selection.args, "title": name}
    if selection.max_cost_usd is not None:
        call["max_cost_usd"] = selection.max_cost_usd
    return call


def _workflow_text(run: WorkflowRun) -> str:
    text = run.outcome_text()
    if run.state is not WorkflowRunState.COMPLETED:
        lines = (line.strip() for line in reversed(text.splitlines()))
        raise WorkflowRunStoreError(next((line for line in lines if line and line != "Output:"), ""))
    return text if text.strip() else "Workflow completed without text."


async def _settle_reply(
    sinks: TurnSinks,
    storage: Callable[[], ConversationStore],
    session: ConversationSession,
    record: RunRecord,
    workflows: WorkflowRunStore,
    owner: str | None,
) -> None:
    recorder = sinks.turn_recorder
    assert recorder is not None
    run_id, status = record.run_id, record.status
    if status != RunStatus.completed and not current_task_is_process_shutdown():
        with _observing(run_id, status, "history"):
            recorder.record_interrupted(
                run_id=run_id,
                run_metadata=record.metadata,
                assistant_text=record.content or "",
                original_status=status,
                completed_tools=(),
                interrupted_tools=(),
            )
            if sinks.persist_interrupted:
                event_id = sinks.response_event_id() if sinks.response_event_id is not None else None
                snapshot = recorder.interrupted_snapshot(response_event_id=event_id)

                def save(store: ConversationStore) -> None:
                    persist_interrupted_replay_snapshot(
                        storage=store,
                        session=session,
                        run_id=run_id,
                        snapshot=snapshot,
                    )

                await run_session_storage_operation(storage, save, session_id=session.session_id)
    assert recorder.telemetry is not None
    assert sinks.run_metadata_collector is not None
    with _observing(run_id, status, "summary"):
        telemetry, payload = await asyncio.to_thread(
            workflow_reply_summary,
            workflows,
            owner,
            run_id,
            session.session_id,
            recorder.telemetry.config,
        )
        recorder.telemetry.run = telemetry
        sinks.run_metadata_collector[AI_RUN_METADATA_KEY] = {**payload, "status": status.name}
        if sinks.live_ai_run is not None:
            sinks.live_ai_run.set_workflow_progress(payload)


def _failed_reply(error: Exception, run_id: str) -> FailedReply:
    if isinstance(error, WorkflowRunStoreError):
        detail = redact_sensitive_text(str(error), max_length=240)
        return FailedReply(f"Workflow failed: {detail}" if detail else "Workflow failed.", error)
    get_logger(__name__).exception("workflow_reply_failed", run_id=run_id)
    return FailedReply("Workflow failed.", error)


async def stream_workflow_reply(
    runtime: PreparedResponseRuntime,
    _active_event_ids: set[str],
    _compaction: CompactionLifecycle | None,
    sinks: TurnSinks,
    *,
    request: ResponseRequest,
    origin: str,
    run_id: str,
    selection: WorkflowPlan | WorkflowRun,
    history_scope: HistoryScope,
    storage: Callable[[], ConversationStore],
    matrix_metadata: dict[str, Any],
) -> AsyncIterator[str | FailedReply]:
    """Join or start the owned run, then report its outcome through the ordinary collected reply."""
    context = runtime.tool_context
    assert context.orchestrator is not None
    engine = context.orchestrator.workflow_engine
    target = context.target
    metadata = build_matrix_run_metadata(
        target.reply_to_event_id,
        list(request.sources.logical_source_event_ids),
        room_id=target.room_id,
        thread_id=target.resolved_thread_id,
        requester_id=context.requester_id,
        correlation_id=context.correlation_id,
        extra_metadata=matrix_metadata,
    )
    recorder = sinks.turn_recorder
    assert recorder is not None
    turn_origin = request.response_envelope.origin
    recorder.start(
        user_message=render_current_prompt(
            request.prompt,
            config=context.config,
            timezone=entity_timezone(context.config, context.agent_name),
            sender_id=turn_origin.speaker_id or context.requester_id,
            timestamp_ms=request.current_timestamp_ms,
            event_id=request.reply_to_event_id,
            structured=request.current_prompt_is_structured,
            member_display_names=request.member_display_names,
            handoff_requester=context.requester_id if turn_origin.handoff_author_id is not None else None,
            sent_by_you=(
                turn_origin.handoff_author_id is not None and turn_origin.handoff_author_id == context.client.user_id
            ),
        ),
        user_message_is_structured=True,
        run_metadata=metadata,
    )
    scope_id = history_scope.scope_id
    session = ConversationSession(session_id=target.session_id, kind=history_scope.kind, owner_id=scope_id)
    record = RunRecord(
        run_id=run_id,
        session_id=session.session_id,
        agent_id=scope_id,
        user_id=context.requester_id,
        metadata=metadata,
        status=RunStatus.error,
    )
    after = call_error = failure = None
    started_at = perf_counter()
    try:
        arguments = _start_arguments(selection, context, engine, origin)
        after = await authorize_direct_start(context, arguments)
        limits = await asyncio.to_thread(workflow_limits, context, context.agent_name)

        async def reserve() -> WorkflowRun:
            run = selection
            if not isinstance(run, WorkflowRun):
                run = await reserve_workflow(limits, engine, context, origin, arguments)
            metadata["workflow_run_id"] = run.run_id
            return run

        text = _workflow_text(await engine.attend(origin, reserve, context, limits))
        record.content, record.status = text, RunStatus.completed
        record.messages = [Message(role="user", content=recorder.user_message), Message(role="assistant", content=text)]
        await run_session_storage_operation(
            storage,
            lambda store: store.save_run(session, record, record_usage=False),
            session_id=session.session_id,
        )
        recorder.record_completed(run_id=run_id, run_metadata=metadata, assistant_text=text, completed_tools=())
    except asyncio.CancelledError as error:
        record.status, record.content, call_error = RunStatus.cancelled, None, error
        raise
    except Exception as error:
        call_error = error
        failure = _failed_reply(error, run_id)
        record.status, record.content = RunStatus.error, failure.text
    finally:
        status = record.status
        duration_ms = (perf_counter() - started_at) * 1000
        try:
            await _settle_reply(sinks, storage, session, record, engine.store, origin if after is not None else None)
        finally:
            if after is not None:
                with _observing(run_id, status, "after_call"):
                    output = record.content if status == RunStatus.completed else None
                    await after(result=output, error=call_error, duration_ms=duration_ms)
    yield failure if failure is not None else (record.content or "")
