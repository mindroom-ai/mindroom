"""Deliver a workflow child's stored inbox at the agent loop's request boundaries."""

from __future__ import annotations

import asyncio
import json
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from mindroom.agent_cli.lifetime import current_cli_lifetime
from mindroom.agent_loop.model_loop import ContinueText, PassText, SendRequest
from mindroom.approval.tool_approval import tool_may_require_approval, toolkit_approval_alias
from mindroom.approval.tool_owners import agent_rooms_preserved, check_prepared_catalog_authority
from mindroom.background_tasks import run_coroutine_until_complete
from mindroom.delegation.lifecycle import running_child_run
from mindroom.history.policy import resolve_history_preparation_inputs
from mindroom.history.request_size import request_sizer
from mindroom.llm.message_meta import MessageMeta
from mindroom.llm.messages import Message, is_own_model_message
from mindroom.tool_jobs.instances import get_background_runtime
from mindroom.tool_jobs.runtime import JobAccessError
from mindroom.tool_system.context_scope import get_tool_runtime_context
from mindroom.tool_system.plugins import config_plugins
from mindroom.tool_system.runtime_context import live_runtime_config
from mindroom.tool_system.tool_access import ToolKey
from mindroom.workflow_runs.peers import MAX_PEER_BYTES, NodeRef, ack_unread, peek_unread

if TYPE_CHECKING:
    from collections.abc import Iterator

    from mindroom.agent_loop.build import AgentBuild
    from mindroom.agent_loop.model_loop import (
        AfterTurnHook,
        BeforeRequestHook,
        ContinueAfterTextHook,
        LoopState,
        TextContinuation,
    )
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.history.request_size import RequestSizer
    from mindroom.history.types import HistoryPreparationInputs
    from mindroom.llm.provider import ModelRequest, TurnCompleted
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
_PEER_CONTINUED_ANSWER = "workflow_peer_continued_answer"
_MAIL_HEADER = "Unread workflow peer messages:\n"
_PEER_READER = ToolKey("workflow_peers", "read_peer_messages")

type _Inbox = tuple[WorkflowRunStore, str, NodeRef, tuple[str, ...]]


@dataclass(frozen=True, slots=True)
class _Delivery:
    inbox: _Inbox
    message: Message
    seqs: tuple[int, ...]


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


def _offers_peer_inbox(build: AgentBuild) -> bool:
    """Use the approved surface, including eager bindings that minimal mode prepares behind Bash."""
    minimal = build.surface.mode == "minimal"
    # model_functions includes wire-deferred tools, whose schemas tool search reveals later.
    offered = build.spec.functions if minimal else build.spec.model_functions
    reader = offered.get(_PEER_READER.function)
    return (
        reader is not None
        and reader.registered_toolkit == _PEER_READER.toolkit
        and reader.gate is None
        and not reader.require_explicit_approval
        and not (minimal and reader.direct_only)
    )


def _minimal_peer_read_allowed(state: LoopState, live: Config) -> bool:
    lifetime = current_cli_lifetime()
    owner = lifetime.owner if lifetime is not None else None
    if owner is None or owner.catalog.run.run_id != state.record.run_id:
        return False
    try:
        return check_prepared_catalog_authority(owner.catalog, key=_PEER_READER) is live
    except PermissionError:
        return False


def _managed_peer_read_allowed(build: AgentBuild, runtime_paths: RuntimePaths) -> bool:
    """Recheck requester access even when the running turn's configuration has not changed."""
    context = get_tool_runtime_context()
    if context is not None and build.tool_jobs is not None:
        tool = build.tool_jobs.tools.get(_PEER_READER.function)
        if tool is not None and (runtime := get_background_runtime(runtime_paths)) is not None:
            try:
                runtime.authorize_execution(context.execution_identity, tool, {})
            except JobAccessError:
                return False
    return True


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


def _fits(sizer: RequestSizer, request: ModelRequest, limit: int | None, message: Message) -> bool:
    if limit is None:
        # No known model window: keep one automatic batch within the mailbox's own payload bound.
        return len(message.get_content_string().encode()) <= MAX_PEER_BYTES
    return sizer.size(replace(request, messages=(*request.messages, message))).tokens <= limit


def _delivery(
    inbox: _Inbox,
    sizer: RequestSizer,
    request: ModelRequest,
    limit: int | None,
    *,
    first_only: bool = False,
) -> _Delivery | None:
    """Find the fitting prefix of the current inbox without fetching or acknowledging the rest."""
    seqs: list[int] = []
    entries: list[str] = []
    fitted = None
    with peek_unread(*inbox) as unread:
        for seq, payload in unread:
            entries.append(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
            message = Message(
                role="user",
                content=f"{_MAIL_HEADER}[{','.join(entries)}]",
                meta=MessageMeta(runtime_event="workflow_peer"),
            )
            if not _fits(sizer, request, limit, message):
                break
            seqs.append(seq)
            fitted = message
            if first_only:
                break
    return _Delivery(inbox, fitted, tuple(seqs)) if fitted is not None else None


async def _acknowledge(state: LoopState, delivery: _Delivery) -> None:
    store, run_id, reader, _names = delivery.inbox
    await asyncio.to_thread(ack_unread, store, run_id, reader, delivery.seqs)
    state.staged_message_ids.discard(delivery.message.id)


def _live_input_limit(
    live: Config,
    *,
    agent_name: str,
    model_name: str,
    initial_inputs: HistoryPreparationInputs,
) -> int | None:
    inputs = resolve_history_preparation_inputs(
        config=live,
        history_settings=live.resolve_scope(agent_name).history_settings,
        active_model_name=model_name,
        active_context_window=initial_inputs.execution_plan.active_context_window,
        pin_active_context_window=True,
    )
    return inputs.execution_plan.limit_tokens


def peer_mail_hooks(  # noqa: C901 - Counts branches across the independent hooks sharing this closure.
    build: AgentBuild,
    *,
    config: Config,
    runtime_paths: RuntimePaths,
    model_name: str,
    history_inputs: HistoryPreparationInputs | None,
) -> tuple[BeforeRequestHook, BeforeRequestHook, AfterTurnHook, ContinueAfterTextHook] | None:
    """Stage mail when the child offers an ungated read and acknowledge it only once the model answers."""
    if not _offers_peer_inbox(build):
        return None
    initial_inputs = history_inputs or resolve_history_preparation_inputs(
        config=config,
        history_settings=build.history_settings,
        active_model_name=model_name,
    )
    sizer = request_sizer(build.spec.model, config, model_name)
    initial_limit = initial_inputs.execution_plan.limit_tokens
    staged: _Delivery | None = None

    async def load_delivery(state: LoopState, *, first_only: bool = False) -> _Delivery | None:
        inbox = await _inbox(state)
        if inbox is None:
            return None
        live = live_runtime_config()
        # The runtime-attached peer tool uses the managed caller's authority, not config tool availability.
        if not _managed_peer_read_allowed(build, runtime_paths):
            return None
        if live is None or live is config:
            limit = initial_limit
        else:
            agent_name = build.spec.id
            if not agent_rooms_preserved(config, live, agent_name):
                return None
            key = _PEER_READER
            alias = toolkit_approval_alias(live, config_plugins(live, runtime_paths).tools, key.toolkit, key.function)
            if tool_may_require_approval(live, key.function, alias, agent_name=agent_name):
                return None
            if build.surface.mode == "minimal" and not _minimal_peer_read_allowed(state, live):
                return None
            limit = _live_input_limit(live, agent_name=agent_name, model_name=model_name, initial_inputs=initial_inputs)
        return await asyncio.to_thread(_delivery, inbox, sizer, state.request(), limit, first_only=first_only)

    async def unstage(state: LoopState) -> SendRequest:
        # Only mail accepted on an earlier step belongs in the next step's compaction input.
        nonlocal staged
        if staged is not None:
            message_id = staged.message.id
            state.messages[:] = [m for m in state.messages if m.id != message_id]
            state.staged_message_ids.discard(message_id)
            staged = None
        return SendRequest()

    async def stage(state: LoopState) -> SendRequest:
        nonlocal staged
        # An unacknowledged batch is still in the inbox unless it was withdrawn in the meantime.
        staged = await load_delivery(state)
        if staged is not None:
            state.messages.append(staged.message)
            state.staged_message_ids.add(staged.message.id)
        return SendRequest()

    async def acknowledge(state: LoopState, _request: ModelRequest, answer: Message) -> None:
        nonlocal staged
        metadata = state.record.metadata
        text = answer.get_content_string()
        has_text = bool(text.strip())
        if metadata is not None and metadata.get(_PEER_CONTINUED) and has_text:
            metadata[_PEER_CONTINUED_ANSWER] = text
        if staged is None or not (answer.tool_calls or has_text):
            return
        # Make the mail replayable along with the accepted turn even if an orderly shutdown interrupts the hook.
        await run_coroutine_until_complete(_acknowledge(state, staged))
        staged = None

    async def continue_for_mail(state: LoopState, turn: TurnCompleted) -> TextContinuation:
        metadata = state.record.metadata or {}
        if (
            not state.can_request
            or metadata.get(_PEER_CONTINUED)
            or not (text := turn.message.get_content_string()).strip()
        ):
            return PassText()
        if await load_delivery(state, first_only=True) is None:
            return PassText()
        # Also retained on a pause, so resuming the same run does not restore its allowance.
        state.record.metadata = {**metadata, _PEER_CONTINUED: True, _PEER_CONTINUED_ANSWER: text}
        return ContinueText()

    return unstage, stage, acknowledge, continue_for_mail


def peer_continuation_answer(record: RunRecord, *, structured: bool) -> str:
    """Hand over only the final answer for a schema, not a draft and its revision concatenated."""
    metadata = record.metadata or {}
    if structured and metadata.get(_PEER_CONTINUED):
        # A mid-turn fold may have replaced the last accepted answer with a summary.
        fallback = metadata.get(_PEER_CONTINUED_ANSWER)
        return next(
            (
                text
                for message in reversed(record.messages)
                if is_own_model_message(message) and (text := message.get_content_string()).strip()
            ),
            fallback if isinstance(fallback, str) else "",
        )
    return record.handover_content or ""
