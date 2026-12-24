"""Keep sending a conversation's system prompt unchanged while its prompt cache can be reused.

The system prompt leads every request, so a changed one makes the provider read the whole conversation again. A
request that names its conversation's hold (``ModelRequest.prompt_hold``) to a route that takes a system prompt
update (``Capabilities.system_updates``) is therefore sent the system prompt the conversation last sent, and a change
to any of its leading system messages, such as an edited ``AGENTS.md`` or ``MEMORY.md``, as a system prompt update:
a system message after the newest user message, which every later request sends again in the same place. So
a line deleted from the prompt, such as a forgotten memory, stays quoted in the update until the hold starts over.

One rule decides it, here and nowhere else: a request is sent the held prompt and its updates only if the file was
written for the same cache route, tools, and settings, was used within the cache lifetime, holds as many system
messages as the request, and every anchor it stores (the digest of the first message, and of the messages before
each update) matches the request's messages. Any other request is sent exactly as it was built, and the hold starts
over from it if it can be fingerprinted.
So a request whose conversation a compaction or a history limit rewrote sends its own prompt, and one that replays
the same messages, such as a retry or a resumed run, sends the same held prompt and updates.

Only a conversation's own turns write its file. A run that only reads it (``ModelRequest.prompt_hold_pin``), such
as an approval resumed after its turn, is sent what the file held at its first request
when it continues that as it is and its newest answer records a request sent the same, and its own requests
otherwise: every request of the run is sent the same prompt, the one the run it continues was sent.

The stage records on each answer the identity of its request as it was sent, so the usage a provider reported for
it sizes only a later request sent the same prompt and updates: the file may hold another by then.

The file lies in the agent's state root, so a restart keeps it and one requester's private prompt stays out of
another's; its modification time records the last completed request of one of the conversation's own turns.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import time
from contextlib import suppress
from dataclasses import replace
from difflib import SequenceMatcher
from functools import lru_cache
from typing import TYPE_CHECKING, Any, cast

from mindroom.background_tasks import run_blocking_until_complete
from mindroom.file_locks import advisory_file_lock
from mindroom.llm.message_meta import MessageMeta
from mindroom.llm.messages import Message
from mindroom.llm.prompt_cache import FIXED_24H_PROMPT_CACHE, assess_idle_prompt_cache
from mindroom.llm.provider import TurnCompleted
from mindroom.llm.request_context import has_bound_request_headers
from mindroom.llm.request_identity import matching_answer_indices, message_digest, request_prefixes
from mindroom.native_compaction import native_replay
from mindroom.providers.names import is_openrouter_anthropic_model
from mindroom.providers.pipeline.wrapped import RequestProjection, WrappedProvider
from mindroom.tool_system.context_bound_streams import closing_async_stream
from mindroom.yaml_io import write_text_atomic

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Sequence
    from pathlib import Path

    from mindroom.llm.provider import ModelProvider, ModelRequest, StreamEvent

__all__ = ["held_request", "prompt_hold_path", "prompt_hold_stream"]

# What a conversation's file holds; and the messages a request sends with what the file holds once it sent them.
type _State = dict[str, Any]
type _Plan = tuple[Sequence[Message], _State]

# Sibling routes share this directory; even a shorter route must honor the longest built-in cold bound.
_PRUNE_IDLE_SECONDS = FIXED_24H_PROMPT_CACHE.cold_ttl_seconds
# An update longer than this reads better as a new prompt.
_MAX_UPDATE_CHARS = 8000
# The unchanged lines an update quotes around each change.
_CONTEXT_LINES = 2
_UPDATE_HEADER = (
    "MindRoom system prompt update. Your system prompt changed since this conversation began. This message replaces "
    "every earlier system prompt update in this conversation; where it and the system prompt differ, this message "
    "is in force."
)
_UPDATE_WITHDRAWN = (
    "MindRoom system prompt update. Every earlier system prompt update in this conversation is withdrawn; "
    "the system prompt applies as written."
)


def prompt_hold_path(database: Path, session_id: str) -> Path:
    """Return the hold file of conversation ``session_id``, in the state root of the ``database`` that stores its runs.

    Two requesters' private instances of one agent may share a session id, and never read each other's prompt.
    """
    return database.parent.parent / "prompt_holds" / f"{hashlib.sha256(session_id.encode()).hexdigest()}.json"


# Each sizing and send of a request recomputes its update until the hold stores it.
@lru_cache(maxsize=8)
def _update_text(held: tuple[str, ...], fresh: tuple[str, ...]) -> str | None:
    """Return the update that tells a model sent the ``held`` system texts that ``fresh`` are in force, or None.

    It states the whole difference, so the newest update alone says what is in force: a unified diff without line
    numbers, whose hunks quote each change with the lines around it and are split by a bare ``@@`` line. Each text
    that changed is diffed on its own, so no hunk spans two. Every hunk's old side stands exactly once within the
    held texts, and within the texts the hunks above it made of them (a passage never runs from one text into the
    next), so the update and ``held`` give ``fresh`` and no other text, read either way; a change that cannot be
    told so is not told.
    """
    if held == fresh:
        return _UPDATE_WITHDRAWN
    texts = [(old.split("\n"), new.split("\n")) for old, new in zip(held, fresh, strict=True)]
    body: list[str] = []
    for at, (old, new) in enumerate(texts):
        if old == new:
            continue
        for group in SequenceMatcher(None, old, new, autojunk=False).get_grouped_opcodes(_CONTEXT_LINES):
            before = old[group[0][1] : group[-1][2]]
            # Read in ``held``, and in what the hunks above it made of ``held``: any later held text is read in both.
            made = [*(done for _, done in texts[:at]), [*new[: group[0][3]], *old[group[0][1] :]]]
            for read in ([lines for lines, _ in texts], made):
                spans = (lines[i : i + len(before)] for lines in read for i in range(len(lines) - len(before) + 1))
                if sum(span == before for span in spans) != 1:
                    return None
            body += ["@@"] if body else []
            for tag, i1, i2, j1, j2 in group:
                if tag == "equal":
                    body += [f" {line}" for line in old[i1:i2]]
                else:
                    body += [f"-{line}" for line in old[i1:i2]] + [f"+{line}" for line in new[j1:j2]]
    fence = "`" * max([3, *(len(run) + 1 for line in body for run in re.findall(r"`+", line))])
    text = "\n".join([_UPDATE_HEADER, "Change the system prompt as this diff shows:", f"{fence}diff", *body, fence])
    return text if len(text) <= _MAX_UPDATE_CHARS else None


def _anchors(messages: Sequence[Message], lengths: Sequence[int]) -> list[str | None]:
    """Return, for each of the ascending ``lengths``, the digest of what the first that many ``messages`` send.

    None for a length they do not reach, or one whose messages hold content unknown here (``message_digest``). A
    queued-message notice counts by its text, which the request sends, though the identity of a request leaves it out.
    """
    digest = hashlib.sha256()
    anchors: list[str | None] = []
    done = 0
    for length in lengths:
        while done < min(length, len(messages)):
            piece = message_digest(messages[done], count_queued_notices=True)
            if piece is None:
                break
            digest.update(piece)
            done += 1
        anchors.append(digest.hexdigest() if done == length else None)
    return anchors


def _may_stand(messages: Sequence[Message], position: int) -> bool:
    """Return whether an update may stand before ``messages[position]``: after a user message, before a reply or the end.

    Claude takes a system message nowhere else, and OpenRouter silently sends one placed elsewhere as the user's text.
    """
    return messages[position - 1].role == "user" and (
        position == len(messages) or messages[position].role == "assistant"
    )


def _read(inner: ModelProvider, request: ModelRequest, path: Path, now: float) -> _State | None:
    """Return the held state while the route could still reuse its prefix."""
    with suppress(OSError, ValueError):
        cache = assess_idle_prompt_cache(
            inner.capabilities.prompt_cache,
            last_touched_at=path.stat().st_mtime,
            now=now,
            prompt_cache_override=request.overrides.prompt_cache,
        )
        if cache.should_preserve_prefix:
            state = json.loads(path.read_text(encoding="utf-8"))
            return state if isinstance(state, dict) else None
    return None


def _continued(state: _State, route: str, system: Sequence[Message], rest: Sequence[Message]) -> _Plan | None:
    """Return the plan of a request that continues the hold ``state``, or None when the hold must start over."""
    if state["route"] != route:
        return None
    held, updates, current = state["system"], state["updates"], state["current"]
    fresh = [message.content for message in system]
    # A hold main wrote kept only the first text it was last told, and held the others as they were.
    current = [current, *held[1:]] if isinstance(current, str) else current
    lengths = [length for length, _, _ in updates]
    first, *anchors = _anchors(rest, [1, *lengths])
    if (
        len(held) != len(system)
        # A route leaves an empty text out, where an update could not say its lines go.
        or any(bool(text) != bool(now) for text, now in zip(held, fresh, strict=True))
        or first is None
        or first != state["first"]
        or any(
            anchor is None or anchor != stored or not _may_stand(rest, length)
            for anchor, (length, stored, _) in zip(anchors, updates, strict=True)
        )
    ):
        return None
    if fresh != current:
        # It is told after the newest user message, which no earlier update follows, or not at all.
        # `_holds` admits only text system messages.
        text = _update_text(tuple(held), cast("tuple[str, ...]", tuple(fresh)))
        anchor = _anchors(rest, [len(rest)])[0]
        if text is None or anchor is None or not _may_stand(rest, len(rest)) or len(rest) <= max(lengths, default=0):
            return None
        new_update: list[Any] = [len(rest), anchor, text]
        updates = [*updates, new_update]
        state = {**state, "current": fresh, "updates": updates}
    sent = [
        message if message.content == text else replace(message, content=text) for message, text in zip(system, held)
    ]
    start = 0
    for length, _, text in updates:
        update = Message(role="user", content=text, is_turn_context=True, meta=MessageMeta(prompt_update=True))
        sent += [*rest[start:length], update]
        start = length
    return (*sent, *rest[start:]), state


def _split(messages: Sequence[Message]) -> tuple[Sequence[Message], Sequence[Message]]:
    """Return the leading system messages of ``messages`` and the messages after them."""
    count = next((index for index, message in enumerate(messages) if message.role != "system"), len(messages))
    return messages[:count], messages[count:]


def _holds(inner: ModelProvider, request: ModelRequest) -> bool:
    """Return whether ``request`` may hold a prompt: whether ``inner`` caches its system prompt, which an update keeps.

    Not a request to a route that takes no update, one whose own content turns the cache off, nor one without a
    leading system text and a message after it.
    """
    system, rest = _split(request.messages)
    takes = inner.capabilities.system_updates
    return (
        takes is not None
        and inner.capabilities.prompt_cache is not None
        and request.overrides.prompt_cache
        and bool(system and rest)
        and all(isinstance(message.content, str) for message in system)
        and takes(request)
    )


def _plan(inner: ModelProvider, request: ModelRequest, state: _State | None) -> _Plan | None:
    """Return the plan of a ``request`` that ``_holds``, for a conversation whose file holds ``state``.

    None sends it as it was built: an unknown wire context or a read-only request that does not continue the hold.
    """
    # A participation decision turns off tool choice but shares the reply's held prompt.
    route = inner.context_key(replace(request, messages=(), tool_choice=None))
    if route is None:
        return None
    messages = request.messages
    system, rest = _split(messages)
    texts = [message.content for message in system]
    if state is not None:
        with suppress(KeyError, TypeError, ValueError, IndexError):
            continued = _continued(state, route, system, rest)
            # A read-only request continues the hold only as it is, without an update it would have to add.
            if continued is not None and (continued[1] is state or request.prompt_hold_pin is None):
                return continued
    if request.prompt_hold_pin is not None:
        return None
    first = _anchors(rest, [1])[0]
    return messages, {"route": route, "system": texts, "current": texts, "first": first, "updates": []}


def _identities(inner: ModelProvider, request: ModelRequest, sent: ModelRequest) -> list[str | None]:
    """Return the identity of what precedes each message of ``request`` when ``inner`` is sent it as ``sent``."""
    as_sent = WrappedProvider(inner, prompt_hold_stream, RequestProjection(lambda _inner, _request: sent))
    return request_prefixes(as_sent, request)


def held_request(inner: ModelProvider, request: ModelRequest) -> ModelRequest:
    """Return ``request`` as ``inner`` is sent it, with the held system prompt and updates."""
    return _read_hold(inner, request)[0]


def _read_hold(
    inner: ModelProvider,
    request: ModelRequest,
    *,
    pins: bool = False,
) -> tuple[ModelRequest, list[str | None] | None]:
    """Project a read-only hold, retaining the prefixes used to verify its first pinned request."""
    pin = request.prompt_hold_pin
    if request.prompt_hold is None:
        return request, None
    prefixes = None
    state = pin[0] if pin else _read(inner, request, request.prompt_hold, time.time())
    plan = _plan(inner, request, state) if _holds(inner, request) else None
    sent = replace(request, messages=request.messages if plan is None else plan[0], prompt_hold=None)
    if pin is not None and not pin:
        # The run it continues may have been sent another prompt than the file holds: only its newest answer tells.
        newest = max((at for at, message in enumerate(request.messages) if message.role == "assistant"), default=-1)
        recorded = request.messages[newest].meta.request_identity if plan and newest >= 0 else None
        if recorded is not None:
            prefixes = _identities(inner, request, sent)
        if prefixes is None or recorded != prefixes[newest]:
            state, sent, prefixes = None, replace(request, prompt_hold=None), None
        if pins:
            pin.append(state)
    return sent, prefixes


def _commit(inner: ModelProvider, request: ModelRequest) -> tuple[ModelRequest, os.stat_result | None]:
    """Project ``request`` and record its hold, saving updates even if sending the request fails."""
    now = time.time()
    path = request.prompt_hold
    assert path is not None
    sent = replace(request, prompt_hold=None)
    if not _holds(inner, request):
        return sent, None
    policy = inner.capabilities.prompt_cache
    prune_idle_seconds = (
        max(_PRUNE_IDLE_SECONDS, policy.cold_ttl_seconds) if policy is not None else _PRUNE_IDLE_SECONDS
    )
    try:
        with advisory_file_lock(path.parent / ".lock"):
            for other in path.parent.glob("*.json"):
                # A hold a compaction check dropped outside the lock may be gone already.
                with suppress(FileNotFoundError):
                    if now - other.stat().st_mtime >= prune_idle_seconds:
                        other.unlink()
            state = _read(inner, request, path, now)
            plan = _plan(inner, request, state)
            if plan is None:
                return sent, None
            if plan[1] != state:
                old_mtime = path.stat().st_mtime if state is not None else None
                write_text_atomic(path, json.dumps(plan[1]))
                if old_mtime is not None:
                    os.utime(path, (old_mtime, old_mtime))
            version = path.stat()
    except OSError:
        return sent, None
    return replace(sent, messages=plan[0]), version


def _touch_completed_hold(path: Path, version: os.stat_result) -> None:
    """Refresh only the hold this request actually sent, not a replacement or an invalidated file."""
    with suppress(OSError), advisory_file_lock(path.parent / ".lock"):
        current = path.stat()
        now = time.time()
        if current.st_ino == version.st_ino and version.st_mtime_ns <= current.st_mtime_ns and current.st_mtime <= now:
            os.utime(path, (now, now))


def _cache_anchor(
    inner: ModelProvider,
    request: ModelRequest,
    prefixes: Sequence[str | None],
) -> str | None:
    route = request.native_compaction.route if request.native_compaction is not None else None
    boundary = native_replay(
        request.messages,
        route,
        reset_scope=inner.capabilities.replay_reset_scope,
        stripped=request.strip_encrypted_replay,
    ).boundary
    index = next(matching_answer_indices(inner, request, prefixes, boundary), None)
    return request.messages[index].id if index is not None else None


def _uses_cache_anchor(inner: ModelProvider, request: ModelRequest) -> bool:
    """Whether the route has a Claude message ladder and can reuse the static replay route."""
    policy, identity = inner.capabilities.prompt_cache, inner.identity
    return (
        request.overrides.prompt_cache
        and policy is not None
        and policy.fixed_ttl
        and not has_bound_request_headers()
        and not request.strip_encrypted_replay
        and (
            identity.provider in {"Anthropic", "AwsBedrock", "VertexAI"}
            or (identity.provider == "OpenRouter" and is_openrouter_anthropic_model(identity.id))
        )
    )


async def prompt_hold_stream(inner: ModelProvider, request: ModelRequest) -> AsyncIterator[StreamEvent]:
    """Stream ``request`` with its conversation's held system prompt, which only a request that may write it records."""
    sent = request
    path = request.prompt_hold
    version = prefixes = None
    if path is not None:
        if request.prompt_hold_pin is None:
            sent, version = await run_blocking_until_complete(_commit, inner, request)
        else:
            sent, prefixes = await asyncio.to_thread(_read_hold, inner, request, pins=True)
    held = sent is not request
    if _uses_cache_anchor(inner, request):
        prefixes = prefixes or await asyncio.to_thread(_identities, inner, request, sent)
        if (anchor_id := _cache_anchor(inner, request, prefixes)) is not None:
            sent = replace(sent, cache_anchor_id=anchor_id)
    events = inner.stream(sent)
    async with closing_async_stream(events):
        async for event in events:
            if not isinstance(event, TurnCompleted) or event.message.meta.attempt_rewritten:
                yield event
                continue
            if held:
                if path is not None and version is not None:
                    await run_blocking_until_complete(_touch_completed_hold, path, version)
                # Reading the hold again would not surely give the request that was sent.
                prefixes = prefixes or await asyncio.to_thread(_identities, inner, request, sent)
                if prefixes[-1] is not None:
                    event.message.meta = replace(event.message.meta, request_identity=prefixes[-1])
            yield event if prefixes is None else replace(event, sent_request_identity=prefixes[-1])
