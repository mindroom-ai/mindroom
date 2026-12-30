# Adapted from Agno (https://github.com/agno-agi/agno), Copyright 2025-2026 Agno Inc., Apache License 2.0; modified by MindRoom.
"""Select the stored, explicit, or canonical replay of a Responses request."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass, field, replace
from itertools import takewhile
from typing import TYPE_CHECKING, Any, Literal

from mindroom.llm.errors import RequestAnchorUnavailableError
from mindroom.llm.messages import is_queued_notice_message, media_items
from mindroom.llm.request_identity import is_v2_stamp
from mindroom.native_compaction import checkpoint_items, native_replay
from mindroom.prompts import INLINE_MEDIA_FALLBACK_PROMPT
from mindroom.providers.openai.tool_ids import reformat_tool_call_ids
from mindroom.providers.openai.video_protocol import video_sources

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence

    from mindroom.llm.messages import Message
    from mindroom.llm.provider import ModelRequest, NativeCompactionReplay
    from mindroom.providers.openai.video_protocol import VideoSource

__all__ = [
    "CONVERSATION_DIGEST_KEY",
    "ENCRYPTED_OWNER_KEY",
    "ResponsesReplay",
    "ResponsesWire",
    "VideoExchange",
    "conversation_digest",
    "function_call",
    "matches_encrypted_owner",
    "request_replay",
    "request_store",
]

ENCRYPTED_OWNER_KEY = "mindroom_codex_account"
CONVERSATION_DIGEST_KEY = "mindroom_conversation_sha256"


@dataclass(frozen=True, slots=True, kw_only=True)
class ResponsesWire:
    """How one Responses route shapes requests: its storage setting, prompt-cache behavior, and Codex instructions."""

    route: Literal["openai", "codex"]
    store: bool | None
    explicit_breakpoint: bool
    # Only Codex requests read it, as their instructions; the openai route carries the same prompt unused.
    default_instructions: str
    # Route scope for persisted sticky-replay reset boundaries (OpenRouter Responses only).
    reset_scope: str | None = None
    client_video: bool = False
    media_fallback_prompt: str = INLINE_MEDIA_FALLBACK_PROMPT


def request_store(wire: ResponsesWire, request: ModelRequest) -> bool | None:
    """Return the request's storage setting; native compaction replays self-contained history, never stored."""
    return False if request.native_compaction is not None or request.live_vision is not None else wire.store


@dataclass(frozen=True, slots=True, kw_only=True)
class ResponsesReplay:
    """How one request continues its history, decided once for both its parameters and its input.

    A request chaining to ``previous_response_id`` sends only ``history[sent_from:]``, the messages after that
    response; any other request sends all of ``history``. ``history`` is already projected to the latest checkpoint
    on ``native_route``.
    """

    history: list[Message]
    sent_from: int
    previous_response_id: str | None
    native_route: str | None
    # Messages before this index in ``history`` rebuild from canonical text and calls without encrypted state.
    encrypted_from: int = 0
    encrypted_owner: str | None = None
    # Maps the in-memory wire parts to canonical File IDs without embedding those IDs in the request body.
    inline_file_ids: dict[int, str] | None = field(default=None, compare=False, repr=False)
    client_video: bool = False
    videos: dict[str, VideoSource] = field(default_factory=dict, compare=False, repr=False)
    video_frames: dict[int, VideoExchange] = field(default_factory=dict, compare=False, repr=False)
    video_prefix: _VideoPrefix | None = None
    video_work: tuple[VideoExchange, ...] = field(default=(), compare=False, repr=False)

    def sizing_projection(self, messages: Sequence[Message], start: int) -> tuple[tuple[int, ...], int]:
        """Map the fully planned replay onto the same slots of the media-free sizing messages."""
        positions = {id(message): index for index, message in enumerate(messages)}
        indices = tuple(positions[id(message)] for message in self.history)
        if not start:
            return indices, 0
        if start not in indices or tuple(sorted(set(indices))) != indices:
            msg = "The replay does not extend the request's sizing anchor."
            raise RequestAnchorUnavailableError(msg)
        return indices, indices.index(start)


@dataclass(frozen=True, slots=True, kw_only=True)
class VideoExchange:
    """One Responses-owned binding: exact projected prefix and authorized sources, plus untouched wire output."""

    route: str
    prefix: _VideoPrefix
    turn: str
    parent: str | None
    sources: dict[str, bytes | tuple[int, ...]]
    response_id: str | None
    output: list[dict[str, Any]]
    results: list[dict[str, Any]]
    result_bytes: int
    retains_prefix: bool

    @property
    def pending(self) -> bool:
        """Whether the response added results to send on the next inference."""
        return bool(self.results)

    def project_turn(self, before: Message, after: Message) -> VideoExchange | None:
        """Allow the resolver and wire projector to translate a bound turn, never to bless edited history."""
        if self.turn != conversation_digest((before,)):
            return None
        return replace(self, turn=conversation_digest((after,)))

    @staticmethod
    def matches_output(message: Message, output: list[dict[str, Any]]) -> bool:
        """Check the original, ordered calls and text before allowing either trusted projection to bind them."""
        calls = []
        for item in output:
            if item.get("type") == "function_call":
                if not isinstance(arguments := item.get("arguments"), str):
                    return False
                calls.append(function_call(item, arguments))
        text = "".join(
            part.get("text", "")
            for item in output
            if item.get("type") == "message"
            for part in item.get("content", ())
            if part.get("type") == "output_text"
        )
        return calls == (message.tool_calls or []) and text == (message.content or "")


def _latest_response(messages: Sequence[Message]) -> tuple[int, Message, str] | None:
    """Return the index, message, and response id of the latest assistant message that records one."""
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if (
            message.role == "assistant"
            and message.provider_data
            and isinstance(response_id := message.provider_data.get("response_id"), str)
            and response_id
        ):
            return index, message, response_id
    return None


def conversation_digest(messages: Sequence[Message]) -> str:
    """Return the digest of the conversation ``messages`` hold, which each stored response records for its request.

    It covers what a request sends of each message, the system text and the turn context (``is_turn_context=True``)
    included, and leaves out what only storage reads: ids, replay flags, usage, a reply's provider data and reasoning,
    and inline media bytes, which a media item's id and source stand for. Each message is encoded alone, which gives
    the digest of the list encoded in one call, so a worker thread computing it lets the event loop take the GIL
    between messages.
    """
    digest = hashlib.sha256(b"[")
    for index, message in enumerate(messages):
        sent = {
            "role": message.role,
            "content": message.content,
            "tool_call_id": message.tool_call_id,
            "tool_call_error": message.tool_call_error,
            "tool_calls": message.tool_calls,
            "media": [item.to_dict(include_content=False) for _, item in media_items(message)],
        }
        encoded = json.dumps(sent, ensure_ascii=False, sort_keys=True, default=str)
        digest.update(f"{', ' if index else ''}{encoded}".encode())
    digest.update(b"]")
    return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class _VideoPrefix:
    """Exact identity can chain; matching only the stable prefix must replay explicitly."""

    exact: bytes
    stable: bytes


def _video_prefixes(history: Sequence[Message], optional_tail_id: str | None) -> Iterator[_VideoPrefix]:
    """Hash each contribution once; omit only known, media-free runtime notices from the stable prefix."""
    exact, stable = hashlib.sha256(), hashlib.sha256()
    for index, message in enumerate(history):
        yield _VideoPrefix(exact.digest(), stable.digest())
        media = tuple(media_items(message))
        exact_only = (
            message.role == "user"
            and isinstance(message.content, str)
            and not media
            and (
                is_queued_notice_message(message)
                or (
                    index == len(history) - 1
                    and message.id == optional_tail_id
                    and message.unread_results
                    and message.ephemeral
                )
            )
        )
        digest = hashlib.sha256(bytes.fromhex(conversation_digest((message,))))
        for kind, item in media:
            # Videos have their own authority and source stamps.
            if kind != "video" and (content := item.content) is not None:
                raw = b"s" + content.encode() if isinstance(content, str) else content
                digest.update(b"b" + hashlib.sha256(raw).digest())
        contribution = digest.digest()
        exact.update(contribution)
        if not exact_only:
            stable.update(contribution)
    yield _VideoPrefix(exact.digest(), stable.digest())


def _continuable(message: Message, before: Sequence[Message], cache_route_key: str | None) -> bool:
    """Return whether a request can continue the response ``message`` recorded, after the messages ``before``.

    The provider keeps a stored response's context, the conversation its request sent or continued, and a continuing
    request never resends it, so the response continues only when that conversation is what the request replays
    before the response. A resumed run sends its paused request again, and a later turn replays a finished turn's
    context where it was sent, so both continue; a later turn whose replay left out what that conversation held, such
    as a changed system text or history a replay limit or compaction dropped, replays the history instead. Only a
    stored response records its digest, so an unstored one never continues.
    Sending the system text as ``instructions``, which a chain does not carry over, would keep the chain across a
    changed system text, but ``instructions`` cannot hold the explicit prompt-cache breakpoint of the stable system
    message.
    """
    # LEGACY_COMPAT: Stored Responses replies without the digest of their conversation.
    # Legacy format: a stored Responses reply, an assistant message whose ``provider_data`` records a ``response_id``
    # but no ``mindroom_conversation_sha256`` and whose ``mindroom_response_stored`` is not false: replies through
    # v2026.10.525 recorded no digest, and replies from v2026.10.526 recorded only ``mindroom_system_sha256``, the
    # digest of their system text. An unstored reply records no digest by design and is not legacy.
    # Last legacy release: v2026.10.611, which recorded only the system-text digest; replacement: the first release
    # after it, which records the conversation digest on every stored response.
    # Handling: the missing digest never equals the request's, so the next request replays the history explicitly
    # once and continues the response it stores from then on; ``mindroom_system_sha256`` is ignored.
    # Coverage: tests/providers/test_openai_family_requests.py::test_a_reply_stored_without_a_conversation_digest_replays_once
    if message.meta.fallback_model is not None:
        return False
    stamped_route = message.meta.cache_routing
    if cache_route_key is not None and is_v2_stamp(stamped_route) and stamped_route != cache_route_key:
        return False
    return (message.provider_data or {}).get(CONVERSATION_DIGEST_KEY) == conversation_digest(before)


def matches_encrypted_owner(message: Message, encrypted_owner: str | None) -> bool:
    """Check the account scope that owns an assistant reply's encrypted state."""
    stored = (message.provider_data or {}).get(ENCRYPTED_OWNER_KEY)
    return (stored if isinstance(stored, str) else None) == encrypted_owner


def _responses_replay(
    messages: Sequence[Message],
    *,
    store: bool | None,
    portable_replay: bool,
    native_compaction: NativeCompactionReplay | None,
    reset_scope: str | None = None,
    strip_encrypted: bool = False,
    cache_route_key: str | None = None,
    encrypted_owner: str | None = None,
) -> ResponsesReplay:
    """Decide whether a request with storage setting ``store`` continues the latest stored response in ``messages``.

    Portable replay, an unstored request, a history without a stored response, and one whose latest response was not
    stored or holds another conversation send the history explicitly. A mismatch with the encrypted owner or a
    known mismatch with the stored cache route also rules out chaining. The history is ``native_replay``'s projection,
    which a reset on ``reset_scope`` or a request that sends no encrypted state (``strip_encrypted``) starts over.
    """
    route = native_compaction.route if native_compaction is not None else None
    if route is not None and not strip_encrypted:
        latest_checkpoint = next((message for message in reversed(messages) if checkpoint_items(message, route)), None)
        if latest_checkpoint is not None and not matches_encrypted_owner(latest_checkpoint, encrypted_owner):
            # Rebuilding the checkpoint's message cannot recover the prefix it replaced.
            route = None
    projected = native_replay(messages, route, reset_scope=reset_scope, stripped=strip_encrypted)
    history, encrypted_from = projected.messages, projected.encrypted_from
    latest = _latest_response(history)
    continues = (
        latest is not None
        and latest[0] >= encrypted_from
        and matches_encrypted_owner(latest[1], encrypted_owner)
        and not portable_replay
        and store is not False
        and _continuable(latest[1], history[: latest[0]], cache_route_key)
    )
    chained = latest if continues else None
    return ResponsesReplay(
        history=history,
        sent_from=0 if chained is None else chained[0] + 1,
        previous_response_id=None if chained is None else chained[2],
        native_route=projected.route,
        encrypted_from=encrypted_from,
        encrypted_owner=encrypted_owner,
    )


def request_replay(
    wire: ResponsesWire,
    request: ModelRequest,
    *,
    cache_route_key: str | None = None,
    encrypted_owner: str | None = None,
) -> ResponsesReplay:
    """Return how ``request`` continues its history on ``wire`` (``_responses_replay``)."""
    store = request_store(wire, request)
    replay = _responses_replay(
        request.messages,
        store=store,
        portable_replay=request.portable_replay,
        native_compaction=request.native_compaction,
        reset_scope=wire.reset_scope,
        strip_encrypted=request.strip_encrypted_replay,
        cache_route_key=cache_route_key,
        encrypted_owner=encrypted_owner,
    )
    if not wire.client_video:
        return replay
    # A tool-free, fallback, or compaction request cannot carry a pending client exchange.
    replay = replace(replay, client_video=True)
    if (
        request.tool_choice is not None
        or request.tool_free_text
        or request.compact_on_demand
        or request.live_vision is not None
        or request.fallback_model is not None
    ):
        return replay
    if not (sources := video_sources(replay.history)):
        return replay
    prefixes = list(_video_prefixes(replay.history, request.optional_tail_id))
    frames = _video_frames(replay, prefixes, sources, cache_route_key)
    # An ordinary stored response did not see any client video references in its prefix.
    sent_from, previous_id = replay.sent_from, replay.previous_response_id
    if any(source.message_index < sent_from for source in sources.values()):
        sent_from, previous_id = 0, None
    if frames:
        index = next(reversed(frames))
        latest = frames[index]
        if (
            latest.response_id
            and latest.prefix.exact == prefixes[index].exact
            and store is not False
            and not (request.portable_replay)
        ):
            sent_from, previous_id = index + 1, latest.response_id
        elif any(
            item.get("type") == "reasoning" and not item.get("encrypted_content")
            for frame in frames.values()
            for item in frame.output
        ):
            # An unencrypted group can only continue on the server, not be resent in pieces.
            frames = {}
    return replace(
        replay,
        videos=sources,
        video_frames=frames,
        video_prefix=prefixes[-1],
        # Pressure can make samples ineligible to send, but cannot refund work already done in this run.
        video_work=tuple(
            frame
            for message in request.messages
            if not message.from_history
            and isinstance(frame := message.provider_exchange, VideoExchange)
            and frame.results
        ),
        sent_from=sent_from,
        previous_response_id=previous_id,
    )


def _video_frames(
    replay: ResponsesReplay,
    prefixes: Sequence[_VideoPrefix],
    sources: dict[str, VideoSource],
    route: str | None,
) -> dict[int, VideoExchange]:
    """Retain only a complete live chain on this route and authorized prefix, past the last reset."""
    canonical = reformat_tool_call_ids(replay.history, "responses")
    frames: dict[int, VideoExchange] = {}
    parent = None
    for index in range(replay.encrypted_from, len(canonical)):
        message = replay.history[index]
        if message.role != "assistant":
            continue
        frame = message.provider_exchange
        if (
            isinstance(frame, VideoExchange)
            and frame.route == route
            and frame.parent == parent
            and (frame.prefix.exact == prefixes[index].exact or frame.prefix.stable == prefixes[index].stable)
            and frame.turn == conversation_digest((message,))
            and canonical[index].tool_calls == message.tool_calls
            and _answered_functions(message, canonical[index + 1 :])
            and frame.sources == {ref: source.stamp for ref, source in sources.items() if source.message_index < index}
        ):
            frames[index] = frame
            parent = message.id
        else:
            frames.clear()
            parent = None
    return frames


def _answered_functions(message: Message, suffix: Sequence[Message]) -> bool:
    if not message.tool_calls:
        return True
    answers = Counter(
        item.tool_call_id for item in takewhile(lambda item: item.role != "assistant", suffix) if item.role == "tool"
    )
    return all(
        sum(answers[key] for key in {call.get("id"), call.get("call_id")} - {None}) == 1 for call in message.tool_calls
    )


def function_call(item: Mapping[str, Any], arguments: str) -> dict[str, Any]:
    """Return a function-call output item as the turn's tool call, with the ``call_`` id its result references.

    A call to a tool that a hosted search loaded under a namespace keeps its ``namespace``, which its replay must name.
    """
    call: dict[str, Any] = {
        "id": item.get("id"),
        "call_id": item.get("call_id") or item.get("id"),
        "type": "function",
        "function": {"name": item.get("name"), "arguments": arguments},
    }
    if namespace := item.get("namespace"):
        call["namespace"] = namespace
    return call
