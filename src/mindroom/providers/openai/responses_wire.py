# Adapted from Agno (https://github.com/agno-agi/agno), Copyright 2025-2026 Agno Inc., Apache License 2.0; modified by MindRoom.
"""Responses API request bodies and event parsing for the OpenAI and Codex routes.

Stored responses continue with ``previous_response_id`` while the conversation the chain holds is the one the request
replays before that response. Any other request sends the history explicitly, each reply as the ordered output its
response recorded when that carries encrypted reasoning, so a later request can replay a tool loop exactly
(``response_replay``). ``store: false`` responses and portable replay ask for encrypted reasoning; a reply stored
without portable replay has none unless the route's ``include`` asks for it, so a changed conversation on its route
otherwise resends it rebuilt from its text and calls.
A turn ends only when ``response.completed`` or ``response.incomplete`` arrives.
"""

from __future__ import annotations

import copy
import hashlib
import json
import time
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from itertools import takewhile
from typing import TYPE_CHECKING, Any, Literal

from mindroom.llm.errors import ModelSafeguardRefusal
from mindroom.llm.message_meta import EMPTY_META, MessageMeta
from mindroom.llm.messages import media_items, tool_result_view
from mindroom.llm.provider import (
    ReasoningDelta,
    StopReason,
    StreamProgress,
    TextDelta,
    ToolCallReady,
    UsageReported,
    hosted_tool_started,
)
from mindroom.llm.request_identity import is_v2_stamp
from mindroom.llm.usage import MessageMetrics, TokenCounts
from mindroom.native_compaction import checkpoint_items, native_checkpoint_state, native_replay
from mindroom.prompts import INLINE_MEDIA_FALLBACK_PROMPT
from mindroom.providers.errors import classify_provider_error
from mindroom.providers.openai.adapter_common import stream_int
from mindroom.providers.openai.chat_wire import function_definition, sdk_call_kwargs
from mindroom.providers.openai.codex_auth import codex_installation_metadata, codex_session_headers
from mindroom.providers.openai.errors import body_retry_after, rejected_download_media
from mindroom.providers.openai.media import (
    responses_audio_part,
    responses_file_part,
    responses_image_part,
    responses_video_part,
)
from mindroom.providers.openai.response_replay import (
    RESPONSE_OUTPUT_KEY,
    assistant_replay_items,
    replay_safe_compaction,
)
from mindroom.providers.openai.schema import strict_response_schema
from mindroom.providers.openai.settings import CODEX_REJECTED_FIELDS
from mindroom.providers.openai.tool_ids import reformat_tool_call_ids
from mindroom.providers.openai.tool_search import request_params_with_deferred_tool_search
from mindroom.providers.openai.video_protocol import (
    VIDEO_CALL_TYPES,
    VIDEO_TOOL,
    VideoSource,
    is_client_video_item,
    video_sources,
)
from mindroom.providers.pipeline.media import with_media_omission
from mindroom.providers.tool_policy import disable_tool_selection
from mindroom.providers.wire_options import merge_headers

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from mindroom.llm.errors import ProviderError
    from mindroom.llm.media import Video
    from mindroom.llm.messages import Message
    from mindroom.llm.provider import MediaKind, ModelRequest, NativeCompactionReplay, StreamEvent, ToolSpec
    from mindroom.providers.openai.settings import ResponsesSettings

__all__ = [
    "ResponsesEvent",
    "ResponsesReplay",
    "ResponsesStream",
    "ResponsesTurnParts",
    "ResponsesWire",
    "VideoExchange",
    "conversation_digest",
    "is_heartbeat_event",
    "replays_encrypted_state",
    "request_replay",
    "request_store",
    "responses_request_kwargs",
    "responses_stop_reason",
    "usage_report",
]

_ENCRYPTED_REASONING = "reasoning.encrypted_content"
# The events that end a response's turn, completed or incomplete; each carries the response with its usage.
_ENDED_EVENT_TYPES = frozenset({"response.completed", "response.incomplete"})
# The events that end a response, a failed one included.
_TERMINAL_EVENT_TYPES = _ENDED_EVENT_TYPES | {"response.failed"}
# The output items the model writes itself; every other item is a hosted tool's call or output.
_MODEL_ITEM_TYPES = frozenset({"message", "reasoning", "function_call"})
_STORED_KEY = "mindroom_response_stored"
_ENCRYPTED_OWNER_KEY = "mindroom_codex_account"
_CONVERSATION_DIGEST_KEY = "mindroom_conversation_sha256"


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


# --- Input ----------------------------------------------------------------------------------------------------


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
    video_prefix: str = ""


@dataclass(frozen=True, slots=True, kw_only=True)
class VideoExchange:
    """One Responses-owned binding: exact projected prefix and authorized sources, plus untouched wire output."""

    route: str
    prefix: str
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
                calls.append(_function_call(item, arguments))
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


def _video_prefixes(history: Sequence[Message]) -> Iterator[str]:
    """Bind each prefix including inline media bytes, without changing the durable conversation digest format."""
    digest = hashlib.sha256()
    yield digest.hexdigest()
    for message in history:
        digest.update(b"m" + bytes.fromhex(conversation_digest((message,))))
        for kind, media in media_items(message):
            # Videos have their own authority and source stamps.
            if kind != "video" and (content := media.content) is not None:
                raw = b"s" + content.encode() if isinstance(content, str) else content
                digest.update(b"b" + hashlib.sha256(raw).digest())
        yield digest.hexdigest()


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
    return (message.provider_data or {}).get(_CONVERSATION_DIGEST_KEY) == conversation_digest(before)


def _matches_encrypted_owner(message: Message, encrypted_owner: str | None) -> bool:
    stored = (message.provider_data or {}).get(_ENCRYPTED_OWNER_KEY)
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
        if latest_checkpoint is not None and not _matches_encrypted_owner(latest_checkpoint, encrypted_owner):
            # Rebuilding the checkpoint's message cannot recover the prefix it replaced.
            route = None
    projected = native_replay(messages, route, reset_scope=reset_scope, stripped=strip_encrypted)
    history, encrypted_from = projected.messages, projected.encrypted_from
    latest = _latest_response(history)
    continues = (
        latest is not None
        and latest[0] >= encrypted_from
        and _matches_encrypted_owner(latest[1], encrypted_owner)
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
    prefixes = list(_video_prefixes(replay.history))
    frames = {} if request.strip_encrypted_replay else _video_frames(replay.history, prefixes, sources, cache_route_key)
    # An ordinary stored response did not see any client video references in its prefix.
    sent_from, previous_id = replay.sent_from, replay.previous_response_id
    if any(source.message_index < sent_from for source in sources.values()):
        sent_from, previous_id = 0, None
    if frames:
        index = next(reversed(frames))
        response_id = frames[index].response_id
        if response_id and store is not False and not request.portable_replay:
            sent_from, previous_id = index + 1, response_id
        elif any(
            item.get("type") == "reasoning" and not item.get("encrypted_content")
            for frame in frames.values()
            for item in frame.output
        ):
            frames = {}
    return replace(
        replay,
        videos=sources,
        video_frames=frames,
        video_prefix=prefixes[-1],
        sent_from=sent_from,
        previous_response_id=previous_id,
    )


def _video_frames(
    history: Sequence[Message],
    prefixes: Sequence[str],
    sources: dict[str, VideoSource],
    route: str | None,
) -> dict[int, VideoExchange]:
    """Retain only a complete live chain, rooted in this exact projected and authorized history."""
    canonical = reformat_tool_call_ids(history, "responses")
    frames: dict[int, VideoExchange] = {}
    parent = None
    for index, message in enumerate(history):
        if message.role != "assistant":
            continue
        frame = message.provider_exchange
        if (
            isinstance(frame, VideoExchange)
            and frame.route == route
            and frame.parent == parent
            and frame.prefix == prefixes[index]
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
    answers = Counter(item.tool_call_id for item in _batch_suffix(suffix) if item.role == "tool")
    return all(
        sum(answers[key] for key in {call.get("id"), call.get("call_id")} - {None}) == 1 for call in message.tool_calls
    )


def _prompt_item(
    message: Message,
    provider: str,
    inline_file_ids: dict[int, str] | None,
    *,
    video_refs: Mapping[int, str] | None = None,
    fallback_prompt: str = INLINE_MEDIA_FALLBACK_PROMPT,
) -> dict[str, Any]:
    """Return a system or user message as a Responses input message with its inline media."""
    item: dict[str, Any] = {"role": "developer" if message.role == "system" else "user"}
    content = message.content
    if video_refs is not None and message.videos:
        lost: list[tuple[MediaKind, Video]] = [
            ("video", video) for slot, video in enumerate(message.videos) if slot not in video_refs
        ]
        if lost:
            content = with_media_omission(content, lost, fallback_prompt)
    # The media pipeline has already omitted the kinds the route does not support.
    media = [
        *(
            part
            for image in message.images or ()
            if (part := responses_image_part(image, provider=provider)) is not None
        ),
        *(part for clip in message.audio or () if (part := responses_audio_part(clip, provider=provider)) is not None),
        *(
            [{"type": "input_video_reference", "execution": "client", "video_id": ref} for ref in video_refs.values()]
            if video_refs is not None
            else [part for video in message.videos or () if (part := responses_video_part(video, provider=provider))]
        ),
    ]
    for file in message.files or ():
        if (part := responses_file_part(file, provider=provider)) is not None:
            media.append(part)
            if inline_file_ids is not None and "file_data" in part:
                inline_file_ids[id(part)] = file.id
    if isinstance(content, list):
        # Media fallback appends a plain text block; Responses needs input_text for prompt blocks.
        parts = [
            {**part, "type": "input_text"} if isinstance(part, dict) and part.get("type") == "text" else part
            for part in content
            if video_refs is None or not isinstance(part, dict) or part.get("type") != "input_video_reference"
        ]
        parts.extend(media)
        item["content"] = parts
    elif media or message.files or (message.images and isinstance(content, str)):
        item["content"] = [{"type": "input_text", "text": content or ""}, *media]
    elif content is not None:
        item["content"] = content
    return item


def _call_ids(messages: Sequence[Message]) -> dict[str, str]:
    """Map each function-call item id (``fc_``) to the ``call_`` id its result must reference."""
    call_ids: dict[str, str] = {}
    for message in messages:
        for call in message.tool_calls or ():
            item_id = call.get("id")
            call_id = call.get("call_id") or item_id
            if item_id and isinstance(call_id, str):
                call_ids[item_id] = call_id
    return call_ids


def _assistant_items(message: Message, index: int, replay: ResponsesReplay) -> list[dict[str, Any]]:
    encrypted = index >= replay.encrypted_from and _matches_encrypted_owner(message, replay.encrypted_owner)
    return assistant_replay_items(message, replay.native_route, encrypted=encrypted)


def _batch_suffix(messages: Sequence[Message]) -> Iterator[Message]:
    return takewhile(lambda message: message.role != "assistant", messages)


def _function_result(message: Message, call_ids: dict[str, str]) -> dict[str, Any] | None:
    result = tool_result_view(message)
    if not result.call_id:
        return None
    return {
        "type": "function_call_output",
        "call_id": call_ids.get(result.call_id, result.call_id),
        "output": result.content,
    }


def _frame_results(
    frame: VideoExchange,
    history: list[Message],
    start: int,
    call_ids: dict[str, str],
    moved: set[int],
) -> list[dict[str, Any]]:
    """Pair native and ordinary results in provider output order, including a resumed batch's earlier answers."""
    if not frame.results:
        return []
    results = {result["call_id"]: result for result in frame.results}
    order = [item["call_id"] for item in frame.output if isinstance(item.get("call_id"), str)]
    for index, message in enumerate(_batch_suffix(history[start:]), start=start):
        if message.role == "tool" and (result := _function_result(message, call_ids)) and result["call_id"] in order:
            results[result["call_id"]] = result
            moved.add(index)
    return [results.pop(call_id) for call_id in order if call_id in results]


def _input_items(replay: ResponsesReplay, provider: str, fallback_prompt: str) -> list[Any]:
    """Convert the messages a request sends to Responses input items, under the tool-call ids the request sends.

    Another provider's calls carry ids outside the Responses rule, so every message converts after the ids are
    rewritten (``reformat_tool_call_ids``), its replayed output included.
    """
    canonical = reformat_tool_call_ids(replay.history, "responses")
    call_ids = _call_ids(canonical)
    items: list[Any] = []
    moved: set[int] = set()
    refs: defaultdict[int, dict[int, str]] = defaultdict(dict)
    for ref, source in replay.videos.items():
        refs[source.message_index][source.slot] = ref
    if previous := replay.video_frames.get(replay.sent_from - 1):
        items.extend(_frame_results(previous, canonical, replay.sent_from, call_ids, moved))
    for index, message in enumerate(canonical[replay.sent_from :], start=replay.sent_from):
        if message.role in {"user", "system"}:
            items.append(
                _prompt_item(
                    message,
                    provider,
                    replay.inline_file_ids,
                    video_refs=refs[index] if replay.client_video else None,
                    fallback_prompt=fallback_prompt,
                ),
            )
        elif message.role == "tool":
            if index not in moved and (result := _function_result(message, call_ids)) is not None:
                items.append(result)
        elif frame := replay.video_frames.get(index):
            items.extend(frame.output)
            items.extend(_frame_results(frame, canonical, index + 1, call_ids, moved))
        else:
            items.extend(_assistant_items(message, index, replay))
    return items


def _with_system_prefix_breakpoint(formatted_input: list[Any]) -> list[Any]:
    """Put an explicit cache breakpoint after the first system message, the stable prompt (``agent_loop.prompt``).

    The turn's context follows in its own system message, so it can change without invalidating the prefix.
    """
    first_message = formatted_input[0] if formatted_input else None
    if not isinstance(first_message, dict) or first_message.get("role") not in {"system", "developer"}:
        return formatted_input
    content = first_message.get("content")
    if not isinstance(content, str) or not content.strip():
        return formatted_input
    prefix_block = {"type": "input_text", "text": content, "prompt_cache_breakpoint": {"mode": "explicit"}}
    return [{**first_message, "content": [prefix_block]}, *formatted_input[1:]]


def replays_encrypted_state(replay: ResponsesReplay) -> bool:
    """Return whether ``replay`` sends a provider-encrypted compaction checkpoint or reasoning item."""
    canonical = reformat_tool_call_ids(replay.history, "responses")
    return any(
        item.get("encrypted_content")
        for index, message in enumerate(canonical[replay.sent_from :], start=replay.sent_from)
        if message.role == "assistant"
        for item in _assistant_items(message, index, replay)
    )


def _responses_input(
    replay: ResponsesReplay,
    *,
    cache_system_prompt: bool,
    explicit_breakpoint: bool,
    provider: str,
    fallback_prompt: str = INLINE_MEDIA_FALLBACK_PROMPT,
) -> list[Any]:
    """Return the ``input`` items for one request.

    ``provider`` names the adapter in the error for an attachment file that cannot be read.
    """
    formatted = _input_items(replay, provider, fallback_prompt)
    if cache_system_prompt and explicit_breakpoint:
        formatted = _with_system_prefix_breakpoint(formatted)
    return formatted


# --- Request --------------------------------------------------------------------------------------------------


def _has_optional_properties(parameters: Mapping[str, Any]) -> bool:
    """Return whether ``parameters`` declares at least one property not listed in ``required``."""
    properties = parameters.get("properties")
    if not isinstance(properties, Mapping) or not properties:
        return False
    raw_required = parameters.get("required")
    required = {item for item in raw_required if isinstance(item, str)} if isinstance(raw_required, list) else set()
    return any(name not in required for name in properties)


def _tool_dicts(tools: Sequence[ToolSpec]) -> list[dict[str, Any]]:
    """Return tools sorted by name with function definitions flattened as Responses expects, schemas as authored.

    OpenAI's Responses API defaults an omitted ``strict`` field to ``true``, which would normalize optional
    parameters into required ones; tools with unset ``strict`` and optional properties therefore send
    ``strict: false`` explicitly.
    """
    functions = [
        {
            **function_definition(
                replace(tool, strict=False)
                if tool.strict is None and _has_optional_properties(tool.parameters)
                else tool,
            ),
            "type": "function",
        }
        for tool in tools
    ]
    return sorted(functions, key=lambda tool: tool["name"])


def _with_encrypted_reasoning(params: dict[str, Any], *, effective: bool = False) -> None:
    # The SDK's extra body wins over its named arguments. For client video, own the effective include.
    body = params.get("extra_body")
    if effective and isinstance(body, Mapping) and "include" in body:
        params["extra_body"] = updated = dict(body)
    else:
        updated = params
    include = list(updated.get("include") or [])
    if _ENCRYPTED_REASONING not in include:
        include.append(_ENCRYPTED_REASONING)
    updated["include"] = include


def _codex_params(
    params: dict[str, Any],
    settings: ResponsesSettings,
    wire: ResponsesWire,
    *,
    codex_home: str | None,
) -> None:
    """Add what the Codex endpoint requires and drop what it rejects."""
    params.setdefault("instructions", wire.default_instructions)
    # Like the Codex CLI, ask for the reasoning summary unless the model sets one; without it a reply shows no reasoning.
    params["reasoning"] = {"summary": "auto", **(params.get("reasoning") or {})}
    if settings.prompt_cache_key:
        params.setdefault("prompt_cache_key", settings.prompt_cache_key)
    if settings.session_id:
        params["extra_headers"] = merge_headers(codex_session_headers(settings.session_id), params.get("extra_headers"))
    if (
        codex_home is not None
        and (settings.prompt_cache_key or settings.session_id)
        and (client_metadata := codex_installation_metadata(codex_home=codex_home))
    ):
        extra_body = dict(params.get("extra_body") or {})
        existing = extra_body.get("client_metadata")
        if isinstance(existing, dict):
            extra_body["client_metadata"] = {**client_metadata, **existing}
        elif existing is None:
            extra_body["client_metadata"] = client_metadata
        params["extra_body"] = extra_body
    # Codex ``extra_kwargs`` cannot set these fields, but a request's temperature override and raw ``request_params`` can.
    for name in CODEX_REJECTED_FIELDS:
        params.pop(name, None)


def _base_params(settings: ResponsesSettings, request: ModelRequest) -> dict[str, Any]:
    """Return the configured request parameters that are set, with reasoning and the text format."""
    reasoning = dict(settings.reasoning or {})
    if settings.reasoning_effort is not None:
        reasoning["effort"] = settings.reasoning_effort
    if settings.reasoning_summary is not None:
        reasoning["summary"] = settings.reasoning_summary
    text: dict[str, Any] = {}
    if settings.verbosity is not None:
        text["verbosity"] = settings.verbosity
    if not request.overrides.plain_text and (schema := request.output_schema) is not None:
        text["format"] = {
            "type": "json_schema",
            "name": schema.__name__,
            "schema": strict_response_schema(schema),
            "strict": settings.strict_output,
        }
    params = {
        **settings.request_fields(),
        "include": copy.deepcopy(settings.include),
        "reasoning": reasoning,
        "text": text or None,
    }
    return {key: value for key, value in params.items() if value is not None}


def _add_continuation(params: dict[str, Any], store: bool | None, replay: ResponsesReplay) -> None:
    """Continue the last stored response, or replay with encrypted reasoning when nothing is stored."""
    params["store"] = store is not False
    if store is False:
        _with_encrypted_reasoning(params)
    elif replay.previous_response_id is not None:
        params["previous_response_id"] = replay.previous_response_id


def _add_replay_policy(params: dict[str, Any], request: ModelRequest) -> None:
    if request.portable_replay:
        # An authored ``previous_response_id`` would chain a request that replays its history explicitly.
        params.pop("previous_response_id", None)
        if isinstance(extra_body := params.get("extra_body"), Mapping):
            params["extra_body"] = {key: value for key, value in extra_body.items() if key != "previous_response_id"}
        _with_encrypted_reasoning(params)
    if request.native_compaction is not None:
        params["context_management"] = [
            {"type": "compaction", "compact_threshold": request.native_compaction.threshold},
        ]


def _without_text_format(params: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(text := params.get("text"), Mapping) or "format" not in text:
        return params
    result = {key: value for key, value in params.items() if key != "text"}
    if remaining := {key: value for key, value in text.items() if key != "format"}:
        result["text"] = remaining
    return result


def responses_request_kwargs(
    *,
    model_id: str,
    request: ModelRequest,
    settings: ResponsesSettings,
    wire: ResponsesWire,
    provider: str,
    replay: ResponsesReplay | None = None,
    codex_home: str | None = None,
) -> dict[str, Any]:
    """Return the ``responses.create`` keyword arguments for one streamed request.

    Fields the SDK names are its keywords and the rest travel in ``extra_body`` (``sdk_call_kwargs``).
    """
    store = request_store(wire, request)
    replay = replay or request_replay(wire, request)
    params = _base_params(settings, request)
    tools = _tool_dicts(request.tools)
    if replay.videos:
        tools.append(VIDEO_TOOL)
    if tools:
        params["tools"] = tools
    if request.tool_choice is not None:
        params["tool_choice"] = request.tool_choice
    _add_continuation(params, store, replay)
    # ``store`` in request_params already became the route's storage setting.
    params.update({key: value for key, value in (settings.request_params or {}).items() if key != "store"})
    _add_replay_policy(params, request)
    if replay.videos:
        # Never create a durable encrypted checkpoint of an active native exchange.
        params.pop("context_management", None)
        _with_encrypted_reasoning(params, effective=True)
    params = disable_tool_selection(
        request_params_with_deferred_tool_search(params, request.deferred_tools.names),
        request.tool_choice,
    )
    if wire.route == "codex":
        _codex_params(params, settings, wire, codex_home=codex_home)
    if request.overrides.plain_text:
        params = _without_text_format(params)
        if isinstance(body := params.get("extra_body"), dict):
            params["extra_body"] = _without_text_format(body)
    formatted_input = _responses_input(
        replay,
        cache_system_prompt=settings.cache_system_prompt and request.overrides.prompt_cache,
        explicit_breakpoint=wire.explicit_breakpoint,
        provider=provider,
        fallback_prompt=wire.media_fallback_prompt,
    )
    if request.compact_on_demand:
        formatted_input.append({"type": "compaction_trigger"})
    return sdk_call_kwargs({"model": model_id, "input": formatted_input, **params, "stream": True}, "responses")


# --- Responses ------------------------------------------------------------------------------------------------


type ResponsesEvent = Mapping[str, Any]


def _mapping(value: object) -> Mapping[str, Any] | None:
    return value if isinstance(value, Mapping) else None


def _usage(usage: Mapping[str, Any]) -> MessageMetrics:
    input_details = _mapping(usage.get("input_tokens_details")) or {}
    output_details = _mapping(usage.get("output_tokens_details")) or {}
    counts = TokenCounts(
        input_tokens=stream_int(usage.get("input_tokens")) or 0,
        output_tokens=stream_int(usage.get("output_tokens")) or 0,
        # The total is the one the provider reports.
        total_tokens=stream_int(usage.get("total_tokens")) or 0,
        cache_read_tokens=stream_int(input_details.get("cached_tokens")) or 0,
        cache_write_tokens=stream_int(input_details.get("cache_write_tokens")) or 0,
        reasoning_tokens=stream_int(output_details.get("reasoning_tokens")) or 0,
    )
    return MessageMetrics(tokens=counts)


@dataclass(slots=True, kw_only=True)
class ResponsesTurnParts:
    """One finished Responses turn before it becomes the assistant message."""

    content: str | None = None
    reasoning: str | None = None
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    provider_data: dict[str, Any] = field(default_factory=dict)
    meta: MessageMeta = EMPTY_META
    usage: MessageMetrics | None = None
    status: str | None = None
    incomplete_reason: str | None = None
    refused: bool = False


def _function_call(item: Mapping[str, Any], arguments: str) -> dict[str, Any]:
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


def responses_stop_reason(parts: ResponsesTurnParts) -> StopReason | None:
    """Map a response's terminal status to the normalized stop vocabulary."""
    if parts.status == "completed":
        return "tool_use" if parts.tool_calls else "refusal" if parts.refused else "end"
    if parts.status == "incomplete":
        if parts.incomplete_reason == "max_output_tokens":
            return "output_limit"
        return "content_filter" if parts.incomplete_reason == "content_filter" else "incomplete"
    return None if parts.status is None else "incomplete"


def is_heartbeat_event(event: object) -> bool:
    """Return whether the decoded frame carries neither response activity nor an error."""
    if not isinstance(event, Mapping):
        return True
    kind = event.get("type")
    return (
        not isinstance(kind, str)
        or kind == "response.keepalive"
        or (kind != "error" and not kind.startswith("response."))
    )


def _replay_item(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Keep SDK replay serialization, which omits model nulls but preserves nulls in opaque JSON schemas."""
    from openai._models import BaseModel, construct_type  # noqa: PLC0415 - keep the SDK out of module import time
    from openai.types.responses import ResponseOutputItem  # noqa: PLC0415

    item = construct_type(type_=ResponseOutputItem, value=raw)
    if isinstance(item, BaseModel):
        return item.model_dump(mode="json", exclude_none=True)
    return dict(item) if isinstance(item, Mapping) else dict(raw)


@dataclass(slots=True)
class ResponsesStream:
    """Fold streamed Responses events into deltas and one finished turn.

    An output item other than the model's own message, reasoning, or function call is a hosted tool at work, and
    its start is reported as such. The turn's reasoning is the reasoning summary text the response returns.
    ``provider`` is the provider name a failed response's error carries. ``sent_messages`` identifies the attachments
    this request sent in case the provider rejects them.
    """

    provider: str
    store: bool | None
    portable_replay: bool
    native_compaction: NativeCompactionReplay | None
    conversation_digest: str
    sent_messages: Sequence[Message] = field(default=(), kw_only=True)
    encrypted_replay_reset: str | None = None
    encrypted_owner: str | None = None
    compact_on_demand: bool = False
    client_video: bool = False
    parts: ResponsesTurnParts = field(default_factory=ResponsesTurnParts)
    # Whether the response ended, completed or incomplete; a stream that stops before then did not finish the turn.
    ended: bool = False
    _content: list[str] = field(default_factory=list)
    _reasoning: list[str] = field(default_factory=list)
    _pending_calls: dict[int, tuple[Mapping[str, Any], list[str]]] = field(default_factory=dict)
    _completed_calls: dict[int, dict[str, Any]] = field(default_factory=dict)
    _items: dict[int, dict[str, Any]] = field(default_factory=dict)
    _reasoning_started_at: float | None = None
    _summary_part: tuple[str | None, int | None] | None = None

    def _failure(self, event: ResponsesEvent) -> ProviderError:
        flat = event.get("type") == "error"
        response = _mapping(event.get("response")) or {}
        failure = event if flat else _mapping(response.get("error")) or {}
        type_field = "error_type" if flat else "type"  # A flat event's `type` is its discriminant.
        raw_type = failure.get(type_field)
        error_type = raw_type if isinstance(raw_type, str) and raw_type != "error" else None
        normalized = classify_provider_error(
            failure.get("message") or "OpenAI Responses stream failed",
            provider=self.provider,
            code=failure.get("code"),
            error_type=error_type,
            retry_after_seconds=body_retry_after(failure),
        )
        if isinstance(normalized, ModelSafeguardRefusal) and isinstance(usage := response.get("usage"), Mapping):
            normalized.usage = _usage(usage)
        normalized.rejected_media = rejected_download_media(normalized, self.sent_messages, error_type=error_type)
        return normalized

    def add(self, event: ResponsesEvent) -> list[StreamEvent]:
        """Fold one event and return the deltas it carried; failure events raise."""
        match event.get("type") if isinstance(event, Mapping) else None:
            case "error" | "response.failed":
                raise self._failure(event)
            case "response.refusal.delta":
                self.parts.refused = True
            case "response.content_part.added" | "response.content_part.done":
                self.parts.refused |= (_mapping(event.get("part")) or {}).get("type") == "refusal"
            case "response.output_item.added" | "response.output_item.done" as kind:
                return self._output_item(event, done=kind == "response.output_item.done")
            case "response.output_text.delta" if isinstance(delta := event.get("delta"), str):
                self._content.append(delta)
                return [TextDelta(delta)]
            case "response.reasoning_summary_text.delta" if isinstance(delta := event.get("delta"), str):
                # Each summary part opens with its own bold title, so a new part starts a new paragraph.
                part = (event.get("item_id"), event.get("summary_index"))
                text = delta if part == self._summary_part or not self._reasoning else f"\n\n{delta}"
                self._summary_part = part
                self._reasoning.append(text)
                return [ReasoningDelta(text, started_at=self._reasoning_started_at)]
            case "response.function_call_arguments.delta":
                return self._call_delta(event)
            case str(kind) if kind in _ENDED_EVENT_TYPES and isinstance(response := event.get("response"), Mapping):
                # The ended response can include calls whose individual done events never arrived.
                events = self._ready_calls(sorted(self._pending_calls))
                self._end(response if kind == "response.completed" else {**response, "status": "incomplete"})
                return events
        return []

    def _output_item(self, event: ResponsesEvent, *, done: bool) -> list[StreamEvent]:
        """Track an output item as it starts, or buffer the raw item at completion for possible replay."""
        if not isinstance(item := event.get("item"), Mapping):
            return []
        kind, index = item.get("type"), stream_int(event.get("output_index"))
        if done:
            if index is None:
                return []
            self._items[index] = dict(item)
            return self._ready_calls((index,)) or ([StreamProgress(produced_work=True)] if kind == "reasoning" else [])
        if kind == "reasoning":
            # Its summary streams seconds after the model began reasoning, so the summary's deltas carry this start.
            self._reasoning_started_at = time.monotonic()
        elif kind == "function_call" and index is not None:
            arguments = item.get("arguments")
            arguments = arguments if isinstance(arguments, str) else ""
            self._pending_calls[index] = (item, [arguments] if arguments else [])
            key = (item.get("id") or index) if arguments else None
            return [StreamProgress(produced_work=True, tool_args=arguments, tool_call_key=key)]
        elif isinstance(kind, str) and kind not in _MODEL_ITEM_TYPES:
            return [
                StreamProgress(produced_work=True)
                if self.client_video and kind in VIDEO_CALL_TYPES
                else hosted_tool_started(kind),
            ]
        return []

    def _call_delta(self, event: ResponsesEvent) -> list[StreamEvent]:
        delta, index = event.get("delta"), stream_int(event.get("output_index"))
        if isinstance(delta, str) and delta and index is not None and (pending := self._pending_calls.get(index)):
            item, fragments = pending
            fragments.append(delta)
            return [StreamProgress(produced_work=True, tool_args=delta, tool_call_key=item.get("id") or index)]
        return []

    def _ready_calls(self, indexes: Sequence[int]) -> list[StreamEvent]:
        """Finish any pending function calls at these output indexes."""
        ready: list[StreamEvent] = []
        for index in indexes:
            if (pending := self._pending_calls.pop(index, None)) is not None:
                item, fragments = pending
                call = _function_call(item, "".join(fragments))
                self._completed_calls[index] = call
                ready.append(ToolCallReady(call))
        return ready

    def _end(self, response: Mapping[str, Any]) -> None:
        """Record what the ended response says about its turn.

        A completed and an incomplete response both end the turn, and ``responses_stop_reason`` reads its stop from the
        status and the incomplete reason. Both record the response id, its storage provenance, the
        ``conversation_digest`` of its request when stored, and its ordered output for replay, which is the ended
        response's or, when that lists none, the streamed items'. Only a completed response records its replay policy
        and native-compaction state.
        """
        self.ended = True
        parts = self.parts
        parts.status = response.get("status")
        parts.incomplete_reason = (_mapping(response.get("incomplete_details")) or {}).get("reason")
        if isinstance(usage := response.get("usage"), Mapping):
            parts.usage = _usage(usage)
        if response_id := response.get("id"):
            parts.provider_data["response_id"] = response_id
        parts.provider_data[_STORED_KEY] = self.store is not False
        if self.encrypted_owner is not None:
            parts.provider_data[_ENCRYPTED_OWNER_KEY] = self.encrypted_owner
        if self.store is not False:
            parts.provider_data[_CONVERSATION_DIGEST_KEY] = self.conversation_digest
        if self.encrypted_replay_reset is not None:
            parts.meta = replace(parts.meta, encrypted_replay_reset=self.encrypted_replay_reset)
        final_output = response.get("output")
        selected = (
            [item for item in final_output if isinstance(item, Mapping)] if isinstance(final_output, list) else []
        )
        items = [_replay_item(item) for item in selected or [self._items[index] for index in sorted(self._items)]]
        # A checkpoint is native-compaction state, which only a completed response records.
        output = [item for item in items if item.get("type") != "compaction"]
        has_client_video = any(map(is_client_video_item, output))
        if parts.status != "completed" or (has_client_video and not self.client_video):
            # An incomplete response's reasoning may lack the item that must follow it, so the turn replays rebuilt
            # from its text and calls, after the searches it ran.
            if has_client_video:
                parts.provider_data.clear()
            parts.provider_data[RESPONSE_OUTPUT_KEY] = [
                item for item in output if item.get("type") != "reasoning" and not is_client_video_item(item)
            ]
            return
        if self.client_video and has_client_video:
            self._completed_calls = {
                index: _function_call(item, item["arguments"])
                for index, item in enumerate(output)
                if item.get("type") == "function_call" and isinstance(item.get("arguments"), str)
            }
        message_parts = [
            part
            for item in output
            if item.get("type") == "message" and isinstance(content := item.get("content"), list)
            for part in content
            if isinstance(part, Mapping)
        ]
        parts.refused = (parts.refused or any(part.get("type") == "refusal" for part in message_parts)) and not (
            any(part.get("type") == "output_text" and (part.get("text") or "").strip() for part in message_parts)
            or any(item.get("type") == "function_call" for item in output)
        )
        parts.meta = replace(
            parts.meta,
            portable_replay=self.portable_replay,
            native_compaction=native_checkpoint_state(
                [replay_safe_compaction(item) for item in items],
                self.native_compaction,
                on_demand=self.compact_on_demand,
            ),
        )
        parts.provider_data[RESPONSE_OUTPUT_KEY] = output

    def finish(self) -> ResponsesTurnParts:
        """Return the finished turn after the response ended."""
        self.parts.content = "".join(self._content) or None
        self.parts.reasoning = "".join(self._reasoning) or None
        self.parts.tool_calls = [self._completed_calls[index] for index in sorted(self._completed_calls)]
        self.parts.refused &= not ((self.parts.content or "").strip() or self.parts.tool_calls)
        return self.parts


def usage_report(event: object) -> UsageReported | None:
    """Return the usage a response's terminal event reports, as a partial report to publish when it arrives.

    The finished turn's final report replaces it; a stream cut off after it, such as a reply cancelled or stalled
    before the stream ends, or a failed response, still settles what the provider billed.
    """
    if (
        not isinstance(event, Mapping)
        or not isinstance(kind := event.get("type"), str)
        or kind not in _TERMINAL_EVENT_TYPES
    ):
        return None
    usage = (_mapping(event.get("response")) or {}).get("usage")
    return UsageReported(_usage(usage), final=False) if isinstance(usage, Mapping) else None
