"""Memory prompt and conversation shaping helpers."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from mindroom.prompt_message_tags import render_msg_tag
from mindroom.prompt_rendering.templates import render_prompt_template
from mindroom.redaction import REDACTION_FAILED, redact_private_keys, redact_sensitive_text
from mindroom.tool_system.events import body_without_tool_markers

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mindroom.matrix.client_visible_messages import ResolvedVisibleMessage

    from .shared import MemoryResult

__all__ = ["build_memory_messages", "format_memories_as_context", "redact_memory_text", "strip_user_turn_time_prefix"]

_USER_TURN_TIME_PREFIX_RE = re.compile(r"^\[(?:\d{4}-\d{2}-\d{2} )?\d{2}:\d{2} [^\]]+\]\s")


def redact_memory_text(text: str) -> str:
    """Remove credential-like values, on a best-effort basis, from conversation text kept in memory automatically.

    Private keys, which span several lines, are removed whole first. Then each line is redacted on its own and a line
    redaction cannot read, one over 64 KiB, is dropped, so it does not cost the rest of the message; a value on the line
    after its key is not recognized.
    """
    lines = (redact_sensitive_text(line) for line in redact_private_keys(text).splitlines())
    return "\n".join(line for line in lines if line != REDACTION_FAILED)


def format_memories_as_context(
    memories: list[MemoryResult],
    context_type: str = "agent",
    *,
    prompt_template: str,
) -> str:
    """Format memories into a context string."""
    if not memories:
        return ""

    memory_lines = "\n".join(f"- {memory.get('memory', '')}" for memory in memories)
    return render_prompt_template(prompt_template, context_type=context_type, memory_lines=memory_lines)


def strip_user_turn_time_prefix(text: str) -> str:
    """Remove bot-injected timestamp metadata from a user turn."""
    return _USER_TURN_TIME_PREFIX_RE.sub("", text, count=1)


def build_memory_messages(
    prompt: str,
    thread_history: Sequence[ResolvedVisibleMessage] | None,
    user_id: str | None,
    *,
    include_speakers: bool = False,
    handoff_author_id: str | None = None,
) -> list[dict[str, str]]:
    """Redact automatic writes, keeping the current prompt as the final user message."""
    messages: list[dict[str, str]] = []
    if thread_history and user_id:
        for message in thread_history:
            role = "user" if message.sender == user_id else "assistant"
            body = redact_memory_text(body_without_tool_markers(message.body, message.content)).strip()
            if body:
                item = {"role": role, "content": body}
                if include_speakers:
                    item["speaker"] = message.sender
                messages.append(item)
    body = redact_memory_text(prompt)
    if body and handoff_author_id is not None:
        body = render_msg_tag(sender=handoff_author_id, body=body, requester_id=user_id)
    current = {"role": "user", "content": body}
    if include_speakers and user_id and handoff_author_id is None:
        current["speaker"] = user_id
    messages.append(current)
    return messages
