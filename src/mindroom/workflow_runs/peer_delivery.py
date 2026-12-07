"""Deliver a workflow child's stored inbox at the agent loop's request boundaries."""

from __future__ import annotations

import asyncio
import json
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from mindroom.agent_loop.model_loop import ContinueText, PassText, SendRequest
from mindroom.background_tasks import run_coroutine_until_complete
from mindroom.delegation.lifecycle import running_child_run
from mindroom.llm.message_meta import MessageMeta
from mindroom.llm.messages import Message, is_own_model_message
from mindroom.tool_system.context_scope import get_tool_runtime_context
from mindroom.workflow_runs.peers import MAX_PEER_BYTES, NodeRef, ack_unread, peek_unread

if TYPE_CHECKING:
    from collections.abc import Iterator

    from mindroom.agent_loop.model_loop import (
        AfterTurnHook,
        BeforeRequestHook,
        ContinueAfterTextHook,
        LoopState,
        TextContinuation,
    )
    from mindroom.llm.provider import ModelProvider, ModelRequest, TurnCompleted
    from mindroom.llm.runs import RunRecord
    from mindroom.workflow_runs.engine import WorkflowEngine
    from mindroom.workflow_runs.store import WorkflowRunStore

__all__ = [
    "peer_continuation_answer",
    "peer_mail_hooks",
    "workflow_peer_engine",
    "workflow_peer_engine_scope",
]

_PEER_ENGINE: ContextVar[WorkflowEngine | None] = ContextVar("headless_workflow_peer_engine", default=None)
_PEER_CONTINUED = "workflow_peer_continued"
_MAIL_HEADER = "Unread workflow peer messages:\n"

type _Inbox = tuple[WorkflowRunStore, str, NodeRef, tuple[str, ...]]


@dataclass(frozen=True, slots=True)
class _Delivery:
    inbox: _Inbox
    message: Message
    entries: tuple[tuple[int, str], ...]  # Sequence IDs and their encoded payloads.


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


async def _inbox(state: LoopState) -> _Inbox | None:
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


def _fits(model: ModelProvider, request: ModelRequest, limit: int | None, message: Message) -> bool:
    if limit is None:
        # No known model window: keep one automatic batch within the mailbox's own payload bound.
        return len(message.get_content_string().encode()) <= MAX_PEER_BYTES
    return model.request_tokens(replace(request, messages=(*request.messages, message))) <= limit


def _delivery(
    inbox: _Inbox,
    model: ModelProvider,
    request: ModelRequest,
    limit: int | None,
    *,
    staged: _Delivery | None = None,
    first_only: bool = False,
) -> _Delivery | None:
    """Find the fitting prefix of the inbox without fetching or acknowledging the rest."""
    # A retry reuses the prefix, unless the new request's envelope needs more room.
    if staged is not None and not _fits(model, request, limit, staged.message):
        staged = None
    entries = list(staged.entries) if staged is not None else []
    fitted = None
    with peek_unread(*inbox, after_seq=entries[-1][0] if entries else 0) as unread:
        for seq, payload in unread:
            entries.append((seq, json.dumps(payload, ensure_ascii=False, separators=(",", ":"))))
            message = Message(
                role="user",
                content=f"{_MAIL_HEADER}[{','.join(part for _, part in entries)}]",
                meta=MessageMeta(runtime_event="workflow_peer"),
            )
            if not _fits(model, request, limit, message):
                entries.pop()
                break
            fitted = message
            if first_only:
                break
    return _Delivery(inbox, fitted, tuple(entries)) if fitted is not None else staged


async def _load_delivery(
    state: LoopState,
    model: ModelProvider,
    limit: int | None,
    *,
    staged: _Delivery | None = None,
    first_only: bool = False,
) -> _Delivery | None:
    inbox = await _inbox(state)
    if inbox is None:
        return None
    request = state.request()
    return await asyncio.to_thread(_delivery, inbox, model, request, limit, staged=staged, first_only=first_only)


async def _acknowledge(state: LoopState, delivery: _Delivery) -> None:
    store, run_id, reader, _names = delivery.inbox
    await asyncio.to_thread(ack_unread, store, run_id, reader, [seq for seq, _ in delivery.entries])
    state.staged_message_ids.discard(delivery.message.id)


def peer_mail_hooks(
    model: ModelProvider,
    input_limit: int | None,
) -> tuple[BeforeRequestHook, AfterTurnHook, ContinueAfterTextHook]:
    """Stage mail for a workflow child's request and acknowledge it only once the model answers."""
    staged: _Delivery | None = None

    async def stage(state: LoopState) -> SendRequest:
        nonlocal staged
        if staged is not None:
            message_id = staged.message.id
            state.messages[:] = [m for m in state.messages if m.id != message_id]
            state.staged_message_ids.discard(message_id)
        staged = await _load_delivery(state, model, input_limit, staged=staged)
        if staged is not None:
            state.messages.append(staged.message)
            state.staged_message_ids.add(staged.message.id)
        return SendRequest()

    async def acknowledge(state: LoopState, _request: ModelRequest, answer: Message) -> None:
        nonlocal staged
        if staged is None or not (answer.tool_calls or answer.get_content_string().strip()):
            return
        # Make the mail replayable along with the accepted turn even if an orderly shutdown interrupts the hook.
        await run_coroutine_until_complete(_acknowledge(state, staged))
        staged = None

    async def continue_for_mail(state: LoopState, turn: TurnCompleted) -> TextContinuation:
        metadata = state.record.metadata or {}
        if not state.can_request or metadata.get(_PEER_CONTINUED) or not turn.message.get_content_string().strip():
            return PassText()
        if await _load_delivery(state, model, input_limit, first_only=True) is None:
            return PassText()
        # Also retained on a pause, so resuming the same run does not restore its allowance.
        state.record.metadata = {**metadata, _PEER_CONTINUED: True}
        return ContinueText()

    return stage, acknowledge, continue_for_mail


def peer_continuation_answer(record: RunRecord, *, structured: bool) -> str:
    """Hand over only the final answer for a schema, not a draft and its revision concatenated."""
    if structured and (record.metadata or {}).get(_PEER_CONTINUED):
        final = next((m for m in reversed(record.messages) if is_own_model_message(m)), None)
        return final.get_content_string() if final is not None and not final.tool_calls else ""
    return record.handover_content or ""
