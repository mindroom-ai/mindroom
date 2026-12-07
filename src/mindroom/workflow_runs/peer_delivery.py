"""Deliver a workflow child's stored inbox at the agent loop's request boundaries."""

from __future__ import annotations

import asyncio
import json
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING

from mindroom.agent_loop.model_loop import ContinueText, PassText, SendRequest
from mindroom.background_tasks import run_coroutine_until_complete
from mindroom.delegation.lifecycle import running_child_run
from mindroom.llm.message_meta import MessageMeta
from mindroom.llm.messages import Message, is_own_model_message
from mindroom.tool_system.context_scope import get_tool_runtime_context
from mindroom.workflow_runs.peers import NodeRef, drain_unread, has_unread

if TYPE_CHECKING:
    from collections.abc import Iterator

    from mindroom.agent_loop.model_loop import LoopState, TextContinuation
    from mindroom.llm.provider import TurnCompleted
    from mindroom.llm.runs import RunRecord
    from mindroom.workflow_runs.engine import WorkflowEngine
    from mindroom.workflow_runs.store import WorkflowRunStore

__all__ = [
    "continue_for_peer_mail",
    "deliver_peer_mail",
    "peer_continuation_answer",
    "workflow_peer_engine",
    "workflow_peer_engine_scope",
]

_PEER_ENGINE: ContextVar[WorkflowEngine | None] = ContextVar("headless_workflow_peer_engine", default=None)
_PEER_CONTINUED = "workflow_peer_continued"


@contextmanager
def workflow_peer_engine_scope(engine: WorkflowEngine) -> Iterator[None]:
    """Bind a roomless workflow's own peer service to its invocation."""
    token = _PEER_ENGINE.set(engine)
    try:
        yield
    finally:
        _PEER_ENGINE.reset(token)


def workflow_peer_engine() -> WorkflowEngine | None:
    """Resolve the peer service shared by automatic delivery and explicit tool calls."""
    context = get_tool_runtime_context()
    if context is not None and context.orchestrator is not None:
        return context.orchestrator.workflow_engine
    return _PEER_ENGINE.get()


async def _inbox(state: LoopState) -> tuple[WorkflowRunStore, str, NodeRef, tuple[str, ...]] | None:
    obs = running_child_run()
    if obs is None or not obs.owns(state.record) or obs.child.worker_sandbox is not None:
        return None
    run_id, key = obs.child.workflow_run_id, obs.child.workflow_node_key
    if not run_id or not key or (engine := workflow_peer_engine()) is None:
        return None
    node = await asyncio.to_thread(engine.store.get_node, run_id, key)
    if node is None or node.stale or obs.child.workflow_generation not in (None, node.generation):
        return None
    reader = NodeRef(key, node.generation, node.name or f"n{node.seq}", node.session_key)
    names = (node.name, "*") if node.name else ("*",)
    return engine.store, run_id, reader, names


async def deliver_peer_mail(state: LoopState) -> SendRequest:
    """Add unread mail before this request is sized and checkpointed."""
    if (inbox := await _inbox(state)) is not None:

        async def deliver() -> None:
            if mail := await asyncio.to_thread(drain_unread, *inbox):
                state.messages.append(
                    Message(
                        role="user",
                        content=f"Unread workflow peer messages:\n{json.dumps(mail, ensure_ascii=False)}",
                        meta=MessageMeta(runtime_event="workflow_peer"),
                    ),
                )

        # Once the cursor write starts, put its mail in the run even if cancellation wins the request.
        await run_coroutine_until_complete(deliver())
    return SendRequest()


async def continue_for_peer_mail(state: LoopState, turn: TurnCompleted) -> TextContinuation:
    """Allow one mail-triggered continuation, leaving anything we cannot deliver unread."""
    metadata = state.record.metadata or {}
    if not state.can_request or metadata.get(_PEER_CONTINUED) or not turn.message.get_content_string().strip():
        return PassText()
    if (inbox := await _inbox(state)) is None or not await asyncio.to_thread(has_unread, *inbox):
        return PassText()
    # Also retained on a pause, so resuming the same run does not restore its allowance.
    state.record.metadata = {**metadata, _PEER_CONTINUED: True}
    return ContinueText()


def peer_continuation_answer(record: RunRecord, *, structured: bool) -> str:
    """Hand over only the final answer for a schema, not a draft and its revision concatenated."""
    if structured and (record.metadata or {}).get(_PEER_CONTINUED):
        final = next((m for m in reversed(record.messages) if is_own_model_message(m)), None)
        return final.get_content_string() if final is not None and not final.tool_calls else ""
    return record.handover_content or ""
