"""Attend a saved workflow as the reply's generation, without a lead model."""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
from functools import partial
from time import perf_counter
from typing import TYPE_CHECKING

from mindroom.constants import AI_RUN_METADATA_KEY
from mindroom.llm.messages import Message
from mindroom.llm.runs import RunRecord, RunStatus
from mindroom.logging_config import get_logger
from mindroom.redaction import redact_sensitive_text
from mindroom.response_turn import build_matrix_run_metadata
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

    from mindroom.history.types import HistoryScope
    from mindroom.hooks.types import WorkflowPlan
    from mindroom.reply_turn.request import ResponseRequest
    from mindroom.response_turn import TurnSinks
    from mindroom.session_storage.store import ConversationStore
    from mindroom.tool_system.runtime_context import ToolRuntimeContext


@contextmanager
def _observing(run_id: str, status: RunStatus, phase: str) -> Iterator[None]:
    """Keep observation failures from replacing the result or an already propagating Stop."""
    try:
        yield
    except (Exception, asyncio.CancelledError) as error:
        if isinstance(error, asyncio.CancelledError) and status != RunStatus.cancelled:
            raise
        get_logger(__name__).exception("workflow_reply_observation_failed", run_id=run_id, phase=phase)


async def stream_workflow_reply(  # noqa: C901, PLR0915 - one attempt, one terminal snapshot
    context: ToolRuntimeContext,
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
    assert recorder.telemetry is not None
    assert sinks.run_metadata_collector is not None
    status, after, call_error = RunStatus.error, None, None
    started_at = perf_counter()
    saved = selection if isinstance(selection, WorkflowRun) else None
    try:
        if saved is not None:
            identity = serialize_tool_execution_identity(context.execution_identity)
            same_owner = saved.owner == origin and saved.execution_identity == identity
            access = engine.authorize(saved) if same_owner else None
            if access is None or isinstance(access, str) or context.persona is not None:
                msg = "This turn no longer has access to its workflow."
                raise WorkflowRunStoreError(msg)  # noqa: TRY301
        name = selection.title if isinstance(selection, WorkflowRun) else selection.name
        arguments = {"name": name, "args": selection.args, "title": name}
        if selection.max_cost_usd is not None:
            arguments["max_cost_usd"] = selection.max_cost_usd
        after = await authorize_direct_start(context, arguments)
        limits = await asyncio.to_thread(workflow_limits, context, context.agent_name)

        async def reserve() -> WorkflowRun:
            return saved or await reserve_workflow(limits, engine, context, origin, arguments)

        run = await engine.attend(origin, reserve, context, limits)
        if run.state is not WorkflowRunState.COMPLETED:
            failure = WorkflowRunStoreError(run.outcome_text().strip().rpartition("\n")[2])
            raise failure  # noqa: TRY301 - a terminal workflow error uses the same reply as start refusal.
        text = run.outcome_text()
        text = text if text.strip() else "Workflow completed without text."
        metadata["workflow_run_id"] = run.run_id
        record = RunRecord(
            run_id=run_id,
            session_id=target.session_id,
            status=RunStatus.completed,
            agent_id=history_scope.scope_id,
        )
        record.user_id, record.content, record.metadata = context.requester_id, text, metadata
        record.messages = [Message(role="user", content=request.prompt), Message(role="assistant", content=text)]
        session = ConversationSession(
            session_id=target.session_id,
            kind=history_scope.kind,
            owner_id=history_scope.scope_id,
        )
        await run_session_storage_operation(storage, lambda store: store.save_run(session, record, record_usage=False))
        recorder.record_completed(run_id=run_id, run_metadata=metadata, assistant_text=text, completed_tools=())
        status, result = RunStatus.completed, text
    except asyncio.CancelledError as error:
        status, call_error = RunStatus.cancelled, error
        raise
    except Exception as error:
        call_error = error
        if not isinstance(error, WorkflowRunStoreError):
            get_logger(__name__).exception("workflow_reply_failed", run_id=run_id)
        detail = redact_sensitive_text(str(error), max_length=240) if isinstance(error, WorkflowRunStoreError) else ""
        text = f"Workflow failed: {detail}" if detail else "Workflow failed."
        result = FailedReply(text, error)
    finally:
        if status != RunStatus.completed:
            recorder.record_interrupted(run_id=run_id, run_metadata=metadata, original_status=status)
        duration_ms = (perf_counter() - started_at) * 1000
        observe = partial(_observing, run_id, status)
        try:
            with observe("summary"):
                owner = origin if after is not None else None
                snapshot = partial(workflow_reply_summary, engine.store, owner, run_id, target.session_id, status)
                telemetry, payload = await asyncio.to_thread(snapshot)
                recorder.telemetry.run = telemetry
                sinks.run_metadata_collector[AI_RUN_METADATA_KEY] = payload
                if sinks.live_ai_run is not None:
                    sinks.live_ai_run.set_workflow_progress(payload)
        finally:
            if after is not None:
                with observe("after_call"):
                    output = result if status == RunStatus.completed else None
                    await after(result=output, error=call_error, duration_ms=duration_ms)
    yield result
