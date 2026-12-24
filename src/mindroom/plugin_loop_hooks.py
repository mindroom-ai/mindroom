"""A plugin rewrite changes one model request, never the live run.

An answer decision never skips waiting input.
"""

from __future__ import annotations

import asyncio
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from mindroom.agent_loop.model_loop import ContinueText, PassText, StopText
from mindroom.history.policy import resolve_history_preparation_inputs
from mindroom.history.replay import configured_replay_plan
from mindroom.history.request_messages import replayed_history, request_layout
from mindroom.history.request_size import request_sizer
from mindroom.history.summary_message import is_compaction_summary, is_scope_summary
from mindroom.hooks.context import AfterAnswerContext, BeforeRequestContext, RequestMessage, RequestToolCall
from mindroom.hooks.enrichment import continuation_notice_message
from mindroom.hooks.execution import emit_after_answer, emit_before_request
from mindroom.hooks.types import EVENT_TOOL_BEFORE_BATCH, EVENT_TURN_AFTER_ANSWER, EVENT_TURN_BEFORE_REQUEST
from mindroom.llm.message_meta import EMPTY_META
from mindroom.llm.messages import Message, is_media_follow_up, is_queued_notice_message, stored_tool_call
from mindroom.llm.runs import RunRecord
from mindroom.logging_config import get_logger
from mindroom.native_compaction import native_replay
from mindroom.tool_system.tool_hooks import resolve_loop_hooks

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from mindroom.agent_loop.model_loop import ContinueAfterTextHook, LoopState, RewriteRequestHook, TextContinuation
    from mindroom.history.types import HistoryScope, ResolvedHistorySettings
    from mindroom.hooks.registry import HookRegistry
    from mindroom.llm.provider import ModelProvider, ModelRequest, NativeCompactionReplay, TurnCompleted
    from mindroom.loop_hooks import HookTurn


logger = get_logger(__name__)


def _request_view(message: Message) -> RequestMessage:
    return RequestMessage(
        role=message.role,
        id=message.id,
        text=message.authored_text(),
        tool_calls=tuple(
            RequestToolCall(id=call["id"], name=function["name"], arguments=function.get("arguments") or "{}")
            for call in message.tool_calls or ()
            if call.get("id") and (function := call.get("function")) and function.get("name")
        ),
        tool_call_id=message.tool_call_id,
        tool_name=message.tool_name,
        has_media=bool(message.images or message.audio or message.videos or message.files),
        is_context=(
            message.is_turn_context
            or is_compaction_summary(message)
            or is_queued_notice_message(message)
            or is_media_follow_up(message)
        ),
    )


def _render_request_message(view: RequestMessage, originals: Mapping[str, tuple[Message, RequestMessage]]) -> Message:
    if (original := originals.get(view.id)) is not None:
        message, earlier = original
        if view == earlier:
            return message
        return replace(
            message,
            content=view.text,
            compressed_content=None,
            provider_data=None,
            reasoning_content=None,
            redacted_reasoning_content=None,
            meta=EMPTY_META,
        )
    return Message(
        id=view.id,
        role=view.role,
        content=view.text,
        tool_call_id=view.tool_call_id,
        tool_name=view.tool_name,
        tool_calls=[stored_tool_call(call.id, call.name, call.arguments) for call in view.tool_calls] or None,
    )


def _whole_request_history(
    turn: HookTurn,
    scope: HistoryScope,
    settings: ResolvedHistorySettings,
    messages: Sequence[Message],
) -> Sequence[Message]:
    plan, storage = turn.replay_plan, turn.storage
    if plan is None or not plan.cut_to_fit or storage is None:
        return messages
    history, summary = replayed_history(
        storage.session,
        scope,
        settings,
        configured_replay_plan(history_settings=settings, estimated_tokens=0),
    )
    current = {message.id: message for message in messages if message.from_history}
    existing_summary = next((message for message in messages if is_scope_summary(message)), None)
    layout = request_layout(
        summary=summary,
        history=[
            *(message for message in messages if message.role == "system"),
            *(current.get(message.id, message) for message in history),
            *(m for m in messages if m.role != "system" and not m.from_history and not is_scope_summary(m)),
        ],
    )
    return [existing_summary if existing_summary is not None and is_scope_summary(m) else m for m in layout]


def _native_after_rewrite(
    model: ModelProvider,
    request: ModelRequest,
    rewritten: Sequence[Message],
) -> NativeCompactionReplay | None:
    native = request.native_compaction
    if native is None:
        return None
    replay = native_replay(
        request.messages,
        native.route,
        reset_scope=model.capabilities.replay_reset_scope,
        stripped=request.strip_encrypted_replay,
    )
    if replay.route is None or replay.boundary < 0:
        return native
    prefix = (message for message in request.messages[: replay.boundary + 1] if message.role != "system")
    new = (message for message in rewritten if message.role != "system")
    return native if all(message is next(new, None) for message in prefix) else None


def plugin_loop_context(
    turn: HookTurn,
    state: LoopState,
    agent: str | None,
    registry: HookRegistry | None,
    event: str,
    *,
    entity: str | None = None,
) -> tuple[HookRegistry, dict[str, Any]] | None:
    """Resolve this event's registry and context for the current loop identity."""
    resolved = resolve_loop_hooks(
        event,
        turn.config,
        turn.runtime_paths,
        identity=turn.execution_identity,
        detached_registry=registry,
    )
    if resolved is None:
        return None
    kwargs = resolved.turn_hook_context_kwargs(event)
    if event != EVENT_TOOL_BEFORE_BATCH:
        kwargs.pop("shown")
    kwargs.update(
        agent_name=agent or resolved.agent_name or entity,
        requester_id=resolved.requester_id or state.run.user_id,
        session_id=resolved.session_id or state.run.session_id,
    )
    return resolved.hooks.registry, kwargs


def request_rewriter(
    turn: HookTurn,
    model: ModelProvider,
    scope: HistoryScope,
    settings: ResolvedHistorySettings,
    agent: str,
    registry: HookRegistry | None,
) -> RewriteRequestHook:
    """Expose the full permitted history without changing a request the plugin leaves alone."""

    async def rewrite(state: LoopState, request: ModelRequest) -> ModelRequest:
        resolved = plugin_loop_context(turn, state, agent, registry, EVENT_TURN_BEFORE_REQUEST)
        if resolved is None:
            return request
        hooks, kwargs = resolved

        def prepare() -> tuple[
            Sequence[Message],
            tuple[RequestMessage, ...],
            dict[str, tuple[Message, RequestMessage]],
        ]:
            messages = _whole_request_history(turn, scope, settings, request.messages)
            views = tuple(map(_request_view, messages))
            originals = {message.id: (message, view) for message, view in zip(messages, views, strict=True)}
            return messages, views, originals

        messages, views, originals = await asyncio.to_thread(prepare)
        inputs = turn.history_inputs or resolve_history_preparation_inputs(
            config=turn.config,
            history_settings=settings,
            active_model_name=turn.model_name,
        )

        def replaced(views: Sequence[RequestMessage]) -> ModelRequest:
            rewritten = tuple(_render_request_message(view, originals) for view in views)
            return replace(
                request,
                messages=rewritten,
                native_compaction=_native_after_rewrite(model, request, rewritten),
                portable_replay=True,
                prompt_hold=None,
                prompt_hold_pin=None,
            )

        def fitted_replacement(views: Sequence[RequestMessage], limit: int) -> ModelRequest:
            candidate = replaced(views)
            sizer = request_sizer(model, turn.config, turn.model_name)
            tokens = sizer.size(candidate).tokens
            if tokens > limit and tokens > sizer.size(request).tokens:
                logger.warning("Widened plugin rewrite exceeds the request limit", tokens=tokens, token_limit=limit)
                return request
            return candidate

        async def count_tokens(views: Sequence[RequestMessage]) -> int:
            sizer = request_sizer(model, turn.config, turn.model_name)
            return (await asyncio.to_thread(sizer.size, replaced(views))).tokens

        token_limit = inputs.execution_plan.fit_limit_tokens
        result = await emit_before_request(
            hooks,
            BeforeRequestContext(
                **kwargs,
                messages=views,
                model_name=turn.model_name,
                token_limit=token_limit,
                _count_tokens=count_tokens,
            ),
        )
        if result is None or (result == views and messages is request.messages):
            return request
        if messages is not request.messages and token_limit is not None:
            return await asyncio.to_thread(fitted_replacement, result, token_limit)
        return replaced(result)

    return rewrite


_PLUGIN_CONTINUATIONS = "mindroom.turn.plugin_continuations"


def answer_plugins(
    turn: HookTurn,
    agent: str,
    registry: HookRegistry | None,
    check_queue: Callable[[ContinueAfterTextHook], ContinueAfterTextHook] | None,
) -> tuple[ContinueAfterTextHook, ContinueAfterTextHook]:
    """Install the plugin decision before waiting input, and its goal override after waiting input."""
    stopped_at: TurnCompleted | None = None

    async def decide(state: LoopState, answer: TurnCompleted) -> TextContinuation:
        if (
            answer.stop_reason not in (None, "end")
            or not state.can_request
            or (isinstance(state.record, RunRecord) and state.record.child_budget_stop)
            or not (text := answer.message.authored_text()).strip()
        ):
            return PassText()
        resolved = plugin_loop_context(turn, state, agent, registry, EVENT_TURN_AFTER_ANSWER)
        if resolved is None:
            return PassText()
        hooks, kwargs = resolved
        count = (state.record.metadata or {}).get(_PLUGIN_CONTINUATIONS, 0)
        continuations = count if isinstance(count, int) else 0
        views = await asyncio.to_thread(lambda: tuple(map(_request_view, state.messages)))
        choice = await emit_after_answer(
            hooks,
            AfterAnswerContext(
                **kwargs,
                messages=views,
                answer=text,
                continuations=continuations,
            ),
        )
        if choice is None:
            return PassText()
        if choice is False:
            decision = StopText()
        else:
            notice = continuation_notice_message(choice)

            async def propose(_state: LoopState, _answer: TurnCompleted) -> TextContinuation:
                return ContinueText(notice)

            decision = ContinueText(notice) if check_queue is None else await check_queue(propose)(state, answer)
            if isinstance(decision, ContinueText) and decision.notice is notice:
                state.record.metadata = {**(state.record.metadata or {}), _PLUGIN_CONTINUATIONS: continuations + 1}
        if isinstance(decision, StopText):
            nonlocal stopped_at
            stopped_at = answer
            return PassText()
        return decision

    async def skip_goal(_state: LoopState, answer: TurnCompleted) -> TextContinuation:
        return StopText() if stopped_at is answer else PassText()

    return decide, skip_goal


__all__ = ["answer_plugins", "plugin_loop_context", "request_rewriter"]
