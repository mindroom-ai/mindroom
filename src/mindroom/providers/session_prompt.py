"""Build portable checkpoints and match continuations for providers with live sessions."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from mindroom.llm.messages import MEDIA_FOLLOW_UP_TEXT, stable_serialize, system_text, tool_result_view

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from mindroom.llm.media import File, Image
    from mindroom.llm.messages import Message

__all__ = [
    "CONTINUE_TEXT",
    "Answer",
    "PromptPart",
    "answer_of",
    "canonical_arguments",
    "checkpoint_parts",
    "plan_continuation",
    "user_parts",
]

_CHECKPOINT_INTRO = (
    "The following is the conversation so far, which you have not seen. Treat it as prior conversation, not as a new "
    "request, and never repeat a tool call whose result it holds. Only its own tags hold `<`: in what the "
    "conversation said, `<` is written `&lt;`."
)
CONTINUE_TEXT = "Continue from the results above."


type PromptPart = str | Image | File


def user_parts(messages: Sequence[Message]) -> list[PromptPart]:
    """Return each message's text followed by its image and document references."""
    parts: list[PromptPart] = []
    for message in messages:
        parts.extend(_text_parts(message))
        parts.extend(message.images or ())
        parts.extend(message.files or ())
    return parts


def _text_parts(message: Message) -> list[str]:
    if not isinstance(message.content, list):
        return [message.content] if message.content else []
    texts = [
        block["text"] if isinstance(block, dict) and isinstance(block.get("text"), str) else stable_serialize(block)
        for block in message.content
    ]
    return list(filter(None, texts))


def _history_parts(message: Message, tool_name: Callable[[str], str], names: dict[str, str]) -> list[PromptPart]:
    """Render trusted tags around escaped history, keeping media outside the tagged result body."""
    if message.role == "tool":
        result = tool_result_view(message)
        name = names.get(result.call_id or "", result.name)
        output = {"id": result.call_id, "name": _history_name(name, tool_name), "output": result.content}
        if result.is_error:
            output["is_error"] = True
        return [f"<tool-result>\n{_json(output)}\n</tool-result>", *(message.images or ()), *(message.files or ())]
    texts = [text.replace("<", "&lt;") for text in _text_parts(message)]
    if message.role == "user":
        return ["<user>", *texts, *(message.images or ()), *(message.files or ()), "</user>"]
    calls = [
        _json(
            {
                "id": call["id"],
                "name": _history_name(call["function"]["name"], tool_name),
                "input": _arguments(call["function"].get("arguments")),
            },
        )
        for call in message.tool_calls or ()
    ]
    rendered = [*texts, *(f"<tool-call>\n{call}\n</tool-call>" for call in calls)]
    return ["\n".join(["<assistant>", *rendered, "</assistant>"])]


def _history_name(name: object, tool_name: Callable[[str], str]) -> object:
    return tool_name(name) if isinstance(name, str) and name else name


def _json(value: object) -> str:
    """Return ``value`` as JSON without a ``<``, which JSON can write as an escape."""
    return json.dumps(value).replace("<", "\\u003c")


def checkpoint_parts(
    messages: Sequence[Message],
    tool_name: Callable[[str], str],
) -> tuple[str, list[PromptPart], list[PromptPart]]:
    """Separate system text, tagged history through the last non-user message, and current user input."""
    conversation = [message for message in messages if message.role != "system"]
    end = max((index + 1 for index, message in enumerate(conversation) if message.role != "user"), default=0)
    history: list[PromptPart] = []
    if end:
        names = {call["id"]: call["function"]["name"] for message in conversation for call in message.tool_calls or ()}
        history.append(f"<conversation-checkpoint>\n{_CHECKPOINT_INTRO}")
        for message in conversation[:end]:
            history.extend(_history_parts(message, tool_name, names))
        history.append("</conversation-checkpoint>")
    return system_text(messages), history, user_parts(conversation[end:])


def _arguments(arguments: object) -> object:
    """Return a call's arguments as the value the model wrote, or as stored when they are not JSON."""
    try:
        return json.loads(arguments) if isinstance(arguments, str) else arguments
    except ValueError:
        return arguments


def canonical_arguments(arguments: object) -> str:
    """Return a tool call's arguments in one spelling, whichever side of the process wrote them."""
    return stable_serialize(_arguments(arguments))


@dataclass(frozen=True, slots=True)
class Answer:
    """A process's answer: its text and the calls it awaits, by id, name, and canonical arguments."""

    text: str | None
    calls: tuple[tuple[str, str, str], ...]

    @property
    def call_ids(self) -> tuple[str, ...]:
        """Return the waiting call ids in order."""
        return tuple(call[0] for call in self.calls)


def answer_of(content: str | None, tool_calls: Sequence[dict[str, Any]]) -> Answer:
    """Return the answer that an assistant message with ``content`` and ``tool_calls`` holds."""
    calls = tuple(
        (call["id"], call["function"]["name"], canonical_arguments(call["function"].get("arguments")))
        for call in tool_calls
    )
    return Answer(content or None, calls)


@dataclass(frozen=True, slots=True)
class _Continuation:
    """Exactly the messages the matching live session has not seen yet."""

    results: dict[str, Message]
    users: Sequence[Message] = ()
    media: Message | None = None


def plan_continuation(
    answer: Answer,
    tail: Sequence[Message],
    *,
    allow_users_after_results: bool = False,
) -> _Continuation | None:
    """Match a live answer to its unedited history and new user messages or one result per waiting call."""
    if not tail:
        return None
    answered, rest = tail[0], tail[1:]
    # The answer of a session is plain text, so blocks do not match even when they contain the same text.
    same = isinstance(answered.content, str | None) and answer_of(answered.content, answered.tool_calls or ()) == answer
    if answered.role != "assistant" or not same or any(message.audio or message.videos for message in rest):
        return None
    call_ids = answer.call_ids
    if not call_ids:
        return _Continuation({}, rest) if rest and all(message.role == "user" for message in rest) else None
    # Documents require a user turn, even when a single tool made them.
    if any(message.files for message in rest):
        return None
    split = len(rest)
    if allow_users_after_results:
        while split and rest[split - 1].role == "user" and rest[split - 1].content != MEDIA_FOLLOW_UP_TEXT:
            split -= 1
    rest, users = rest[:split], rest[split:]
    # Media of a batch are pooled; only those of a single call can be attributed to it. Rebuild to keep a note
    # describing omitted media in the history, rather than folding just the surviving images into the result.
    media = (
        rest[-1]
        if len(call_ids) == 1 and rest and rest[-1].role == "user" and rest[-1].content == MEDIA_FOLLOW_UP_TEXT
        else None
    )
    results = rest[:-1] if media is not None else rest
    answered_ids = [str(message.tool_call_id) for message in results if message.role == "tool"]
    if len(results) != len(call_ids) or sorted(answered_ids) != sorted(call_ids):
        return None
    by_id = {str(message.tool_call_id): message for message in results}
    return _Continuation({call_id: by_id[call_id] for call_id in call_ids}, users=users, media=media)
