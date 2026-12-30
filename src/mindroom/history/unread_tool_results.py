"""Carry plain results from the latest tool batch once after it has folded into a summary."""

from __future__ import annotations

from dataclasses import replace
from html import escape
from typing import TYPE_CHECKING

from mindroom.history.message_content import has_in_turn_fallback
from mindroom.llm.messages import Message, is_own_model_message, media_items

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from mindroom.agent_loop.model_loop import AfterTurnHook, LoopState, OptionalInputHook
    from mindroom.llm.provider import ModelProvider, ModelRequest

__all__ = ["sized_unread_results", "unread_tool_result_hooks"]


def unread_tool_result_hooks() -> tuple[Callable[[Message], None], OptionalInputHook, AfterTurnHook]:
    """Offer a committed fold's unread results once and keep them out of replay."""
    pending: Message | None = None

    def offer(message: Message) -> None:
        nonlocal pending
        pending = message

    async def optional_input(_state: LoopState) -> Message | None:
        nonlocal pending
        tail, pending = pending, None
        return tail

    async def consume(state: LoopState, request: ModelRequest, answer: Message) -> None:
        # The loop inserts the accepted optional message just before the answer.
        # An active exchange needs this exact prefix, even though the optional input will never be stored.
        if request.optional_tail_id is not None and answer.provider_exchange is None:
            tail = request.messages[-1]
            if tail.ephemeral and len(state.messages) > 1 and state.messages[-2] is tail:
                del state.messages[-2]

    return offer, optional_input, consume


def _latest_folded_batch(original: Sequence[Message], folded: Sequence[Message]) -> Sequence[Message]:
    """Only an uninterrupted, fully folded tail is eligible; never fall back to an older exchange."""
    end = len(original)
    start = end
    while start and original[start - 1].role == "tool":
        start -= 1
    if not 0 < start < end or has_in_turn_fallback(original):
        return ()
    batch = original[start - 1 :]
    assistant = batch[0]
    if not is_own_model_message(assistant) or assistant.meta.attempt_rewritten or any(media_items(assistant)):
        return ()
    if len(batch) > len(folded) or any(a is not b for a, b in zip(batch, folded[-len(batch) :], strict=True)):
        return ()
    return batch


def _render_unread_results(batch: Sequence[Message]) -> list[str]:
    assistant, *results = batch
    calls = assistant.tool_calls or ()
    ids = [result.tool_call_id for result in results]
    if not all(ids) or len(ids) != len(set(ids)) or [call.get("id") for call in calls] != ids:
        return []
    lines: list[str] = []
    for call, result in zip(calls, results, strict=True):
        function = call.get("function") or {}
        name = function.get("name")
        if (
            not isinstance(name, str)
            or not name
            or name != result.tool_name
            or result.from_history
            or any(media_items(result))
        ):
            return []
        if name == "compact_context":
            continue
        if not isinstance(result.content, str) or result.compressed_content is not None:
            return []
        call_id = call["id"]
        if any(not value.isprintable() or escape(value, quote=True) != value for value in (name, call_id)):
            return []
        # Only arguments already supplied by the model, not any inputs resolved by tool execution.
        arguments = function.get("arguments")
        bodies = (result.content, arguments) if isinstance(arguments, str) else (result.content,)
        # Leave bodies literal, or omit the whole packet if they could imitate its framing.
        if any("<untrusted_tool_" in body or "</untrusted_tool_" in body for body in map(str.lower, bodies)):
            return []
        error = str(result.tool_call_error).lower()
        lines.append(f'<untrusted_tool_result name="{name}" call_id="{call_id}" error="{error}">')
        if isinstance(arguments, str):
            lines.extend(("<untrusted_tool_arguments>", arguments, "</untrusted_tool_arguments>"))
        lines.extend(
            ("<untrusted_tool_output>", result.content, "</untrusted_tool_output>", "</untrusted_tool_result>"),
        )
    return lines


def sized_unread_results(
    model: ModelProvider,
    request: ModelRequest,
    original: Sequence[Message],
    folded: Sequence[Message],
    limit: int,
) -> Message | None:
    """Return a one-shot packet only when the prepared request with it fits the replay budget."""
    if request.compact_on_demand:
        return None
    if not (batch := _latest_folded_batch(original, folded)) or not (lines := _render_unread_results(batch)):
        return None
    tail = Message(
        role="user",
        content="\n".join(("<untrusted_tool_results>", *lines, "</untrusted_tool_results>")),
        ephemeral=True,
        is_turn_context=True,
    )
    candidate = replace(request, messages=(*request.messages, tail), optional_tail_id=tail.id)
    return tail if model.request_tokens(candidate) <= limit else None
