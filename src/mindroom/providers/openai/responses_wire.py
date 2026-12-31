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
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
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
from mindroom.providers.openai.client_video import (
    VIDEO_TOOL,
    client_video_protocol_error,
    is_client_video_item,
    video_ref,
    video_sources,
)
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
    message_parts,
    output_text,
    replay_safe_compaction,
)
from mindroom.providers.openai.schema import strict_response_schema
from mindroom.providers.openai.settings import CODEX_REJECTED_FIELDS
from mindroom.providers.openai.tool_ids import reformat_tool_call_ids
from mindroom.providers.openai.tool_search import request_params_with_deferred_tool_search
from mindroom.providers.pipeline.media import with_media_omission
from mindroom.providers.tool_policy import disable_tool_selection
from mindroom.providers.wire_options import merge_headers

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mindroom.llm.errors import ProviderError
    from mindroom.llm.media import Video
    from mindroom.llm.messages import Message
    from mindroom.llm.provider import MediaKind, ModelRequest, NativeCompactionReplay, StreamEvent, ToolSpec
    from mindroom.providers.openai.client_video import VideoSource
    from mindroom.providers.openai.settings import ResponsesSettings

__all__ = [
    "ConversationDigest",
    "ResponsesEvent",
    "ResponsesReplay",
    "ResponsesStream",
    "ResponsesTurnParts",
    "ResponsesWire",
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
    """Return the pre-plan storage policy; an admitted client-video exchange also disables storage."""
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
    store: bool | None
    # Messages before this index in ``history`` rebuild from canonical text and calls without encrypted state.
    encrypted_from: int = 0
    encrypted_owner: str | None = None
    # Maps the in-memory wire parts to canonical File IDs without embedding those IDs in the request body.
    inline_file_ids: dict[int, str] | None = field(default=None, compare=False, repr=False)
    # None uses the compatible wire; an empty map omits client video without encoding originals.
    videos: dict[str, VideoSource] | None = field(default=None, compare=False, repr=False)
    media_fallback_prompt: str = INLINE_MEDIA_FALLBACK_PROMPT

    @property
    def sent_messages(self) -> Sequence[Message]:
        """The suffix sent explicitly to the provider."""
        return self.history[self.sent_from :]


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


class ConversationDigest:
    """Hash successive prefixes of one request's canonical messages, without closing the live hash.

    The digest covers what a request sends of each message, including system text and turn context
    (``is_turn_context=True``). It excludes ids, replay flags, usage, provider data, reasoning, and inline media bytes
    (represented by the media item's id and source). Encoding each message separately gives the same digest as
    encoding the whole list and lets the event loop take the GIL between messages while the worker computes it.
    """

    __slots__ = ("_count", "_digest")

    def __init__(self) -> None:
        self._digest = hashlib.sha256(b"[")
        self._count = 0

    def through(self, messages: Sequence[Message], *, stop: int | None = None) -> str:
        """Extend to the given boundary (or the end) and return that prefix's closed digest."""
        end = len(messages) if stop is None else stop
        encode = json.JSONEncoder(ensure_ascii=False, sort_keys=True, default=str).encode
        update = self._digest.update
        for index in range(self._count, end):
            message = messages[index]
            sent = {
                "role": message.role,
                "content": message.content,
                "tool_call_id": message.tool_call_id,
                "tool_call_error": message.tool_call_error,
                "tool_calls": message.tool_calls,
                "media": [item.to_dict(include_content=False) for _, item in media_items(message)],
            }
            if index:
                update(b", ")
            update(encode(sent).encode())
        self._count = end
        closed = self._digest.copy()
        closed.update(b"]")
        return closed.hexdigest()


def _continuable(
    history: Sequence[Message],
    index: int,
    cache_route_key: str | None,
    digest: ConversationDigest | None,
) -> bool:
    """Return whether a request can continue the response at ``index`` in its history.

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
    message = history[index]
    if message.meta.fallback_model is not None:
        return False
    stamped_route = message.meta.cache_routing
    if cache_route_key is not None and is_v2_stamp(stamped_route) and stamped_route != cache_route_key:
        return False
    return (message.provider_data or {}).get(_CONVERSATION_DIGEST_KEY) == (digest or ConversationDigest()).through(
        history,
        stop=index,
    )


def _matches_encrypted_owner(message: Message, encrypted_owner: str | None) -> bool:
    stored = (message.provider_data or {}).get(_ENCRYPTED_OWNER_KEY)
    return (stored if isinstance(stored, str) else None) == encrypted_owner


def request_replay(
    wire: ResponsesWire,
    request: ModelRequest,
    *,
    cache_route_key: str | None = None,
    encrypted_owner: str | None = None,
    digest: ConversationDigest | None = None,
    omit_client_video: bool = False,
) -> ResponsesReplay:
    """Plan explicit replay or check the stored prefix, extending the dispatch digest if needed.

    Client video, portable replay, and unstored requests send the projected history explicitly.
    A stored continuation must match the projected prefix, cache route, and encrypted owner.
    """
    messages, native_compaction = request.messages, request.native_compaction
    route = native_compaction.route if native_compaction is not None else None
    if route is not None and not request.strip_encrypted_replay:
        latest_checkpoint = next((message for message in reversed(messages) if checkpoint_items(message, route)), None)
        if latest_checkpoint is not None and not _matches_encrypted_owner(latest_checkpoint, encrypted_owner):
            # Rebuilding the checkpoint's message cannot recover the prefix it replaced.
            route = None
    projected = native_replay(messages, route, reset_scope=wire.reset_scope, stripped=request.strip_encrypted_replay)
    history, encrypted_from = projected.messages, projected.encrypted_from
    sources = None
    if wire.client_video:
        eligible = (
            not omit_client_video
            and not (
                request._reject_client_video_calls or request.overrides.warm_cache_only or request.compact_on_demand
            )
            and not (request._video_budget is not None and request._video_budget.exhausted)
            and not request.tool_free_text
            and request.tool_choice in (None, "auto")
        )
        sources = video_sources(history) if eligible else {}
    store = False if sources else request_store(wire, request)
    latest = None if store is False else _latest_response(history)
    continues = (
        latest is not None
        and latest[0] >= encrypted_from
        and _matches_encrypted_owner(latest[1], encrypted_owner)
        and not request.portable_replay
        and _continuable(history, latest[0], cache_route_key, digest)
    )
    chained = latest if continues else None
    return ResponsesReplay(
        history=history,
        sent_from=0 if chained is None else chained[0] + 1,
        previous_response_id=None if chained is None else chained[2],
        native_route=projected.route,
        store=store,
        encrypted_from=encrypted_from,
        encrypted_owner=encrypted_owner,
        videos=sources,
        media_fallback_prompt=wire.media_fallback_prompt,
    )


def _prompt_item(
    message: Message,
    provider: str,
    inline_file_ids: dict[int, str] | None,
    video_refs: dict[int, str] | None,
    fallback_prompt: str,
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


def _responses_input(
    replay: ResponsesReplay,
    *,
    cache_system_prompt: bool,
    explicit_breakpoint: bool,
    provider: str,
) -> list[Any]:
    """Build wire input using the IDs this Responses route accepts, including for rebuilt tool history."""
    canonical = reformat_tool_call_ids(replay.history, "responses")
    call_ids = _call_ids(canonical)
    items: list[Any] = []
    for index, message in enumerate(canonical[replay.sent_from :], start=replay.sent_from):
        if message.role in {"user", "system"}:
            refs = (
                None
                if replay.videos is None
                else {
                    slot: ref
                    for slot in range(len(message.videos or ()))
                    if (ref := video_ref(index, slot)) in replay.videos
                }
            )
            items.append(_prompt_item(message, provider, replay.inline_file_ids, refs, replay.media_fallback_prompt))
        elif message.role == "tool":
            result = tool_result_view(message)
            if result.call_id:
                call_id = call_ids.get(result.call_id, result.call_id)
                items.append({"type": "function_call_output", "call_id": call_id, "output": result.content})
        else:
            items.extend(_assistant_items(message, index, replay))
    return _with_system_prefix_breakpoint(items) if cache_system_prompt and explicit_breakpoint else items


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


def _with_encrypted_reasoning(params: dict[str, Any]) -> None:
    include = list(params.get("include") or [])
    if _ENCRYPTED_REASONING not in include:
        include.append(_ENCRYPTED_REASONING)
    params["include"] = include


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


def _add_continuation(params: dict[str, Any], replay: ResponsesReplay) -> None:
    """Continue the last stored response, or replay with encrypted reasoning when nothing is stored."""
    params["store"] = replay.store is not False
    if replay.store is False:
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
    replay = replay or request_replay(wire, request)
    params = _base_params(settings, request)
    if tools := _tool_dicts(request.tools):
        params["tools"] = tools
    if request.tool_choice is not None:
        params["tool_choice"] = request.tool_choice
    _add_continuation(params, replay)
    # ``store`` in request_params already became the route's storage setting.
    params.update({key: value for key, value in (settings.request_params or {}).items() if key != "store"})
    _add_replay_policy(params, request)
    params = disable_tool_selection(
        request_params_with_deferred_tool_search(params, request.deferred_tools.names),
        request.tool_choice,
    )
    if replay.videos:
        params.pop("context_management", None)
        params["tools"] = [*(params.get("tools") or ()), VIDEO_TOOL]
        if isinstance(extra_body := params.get("extra_body"), Mapping):
            params["extra_body"] = {key: value for key, value in extra_body.items() if key not in {"include", "store"}}
            if "include" in extra_body:
                params["include"] = extra_body["include"]
        _with_encrypted_reasoning(params)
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
    request_tokens: tuple[TokenCounts, ...] | None = None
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
    client_video: Literal["capture", "reject"] | None = None
    video_output: list[dict[str, Any]] = field(default_factory=list, init=False)
    parts: ResponsesTurnParts = field(default_factory=ResponsesTurnParts)
    # Whether the response ended, completed or incomplete; a stream that stops before then did not finish the turn.
    ended: bool = False
    _content: list[str] = field(default_factory=list)
    _reasoning: list[str] = field(default_factory=list)
    _pending_calls: dict[int, tuple[Mapping[str, Any], list[str]]] = field(default_factory=dict)
    _completed_calls: dict[int, dict[str, Any]] = field(default_factory=dict)
    _items: dict[int, dict[str, Any]] = field(default_factory=dict)
    _video_items: dict[int, tuple[str, object]] = field(default_factory=dict)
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

    def add(self, event: ResponsesEvent) -> list[StreamEvent]:  # noqa: C901, PLR0911 - dispatch by wire event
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
                return [
                    StreamProgress(produced_work=bool(delta)) if self.client_video == "capture" else TextDelta(delta),
                ]
            case "response.reasoning_summary_text.delta" if isinstance(delta := event.get("delta"), str):
                if self.client_video == "capture":
                    return [StreamProgress(produced_work=bool(delta))]
                # Each summary part opens with its own bold title, so a new part starts a new paragraph.
                part = (event.get("item_id"), event.get("summary_index"))
                text = delta if part == self._summary_part or not self._reasoning else f"\n\n{delta}"
                self._summary_part = part
                self._reasoning.append(text)
                return [ReasoningDelta(text, started_at=self._reasoning_started_at)]
            case "response.function_call_arguments.delta":
                if self.client_video == "capture":
                    return [StreamProgress(produced_work=bool(event.get("delta")))]
                return self._call_delta(event)
            case str(kind) if kind in _ENDED_EVENT_TYPES and isinstance(response := event.get("response"), Mapping):
                # The ended response can include calls whose individual done events never arrived.
                events = self._ready_calls(sorted(self._pending_calls))
                self._end(response)
                return events
        return []

    def _output_item(self, event: ResponsesEvent, *, done: bool) -> list[StreamEvent]:  # noqa: C901, PLR0911, PLR0912
        """Track an output item as it starts, or buffer the raw item at completion for possible replay."""
        if not isinstance(item := event.get("item"), Mapping):
            return []
        kind, index = item.get("type"), stream_int(event.get("output_index"))
        if self.client_video is not None and is_client_video_item(item):
            if self.client_video == "reject" or index is None or index < 0:
                raise client_video_protocol_error(self.provider)
            key = (kind, item.get("id"))
            if self._video_items.setdefault(index, key) != key:
                raise client_video_protocol_error(self.provider)
            return [StreamProgress(produced_work=True)]
        if self.client_video == "capture" and index is not None and index >= 0:
            if kind == "function_call":
                self._items[index] = dict(item)
            else:
                self._items.pop(index, None)
        if not done and isinstance(kind, str) and kind not in _MODEL_ITEM_TYPES:
            return [hosted_tool_started(kind)]
        if self.client_video == "capture":
            return [StreamProgress(produced_work=kind == "function_call" or (done and kind == "reasoning"))]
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

    def _end(self, response: Mapping[str, Any]) -> None:  # noqa: C901 - private capture or ordinary replay
        """Record what the ended response says about its turn.

        A completed and an incomplete response both end the turn, and ``responses_stop_reason`` reads its stop from the
        status and the incomplete reason. Both record the response id, its storage provenance, the
        conversation digest of its request when stored, and its ordered output for replay, which is the ended
        response's or, when that lists none, the streamed items'. Only a completed response records its replay policy
        and native-compaction state.
        """
        self.ended = True
        parts = self.parts
        parts.status = response.get("status")
        parts.incomplete_reason = (_mapping(response.get("incomplete_details")) or {}).get("reason")
        if isinstance(usage := response.get("usage"), Mapping):
            parts.usage = _usage(usage)
        final_output = response.get("output")
        selected = (
            [item for item in final_output if isinstance(item, Mapping)] if isinstance(final_output, list) else []
        )
        if self.client_video == "capture":
            if (
                not isinstance(final_output, list)
                or len(selected) != len(final_output)
                or any(
                    index >= len(selected) or (selected[index].get("type"), selected[index].get("id")) != key
                    for index, key in self._video_items.items()
                )
            ):
                raise client_video_protocol_error(self.provider)
            self.video_output = [dict(item) for item in selected]
            if responses_stop_reason(parts) == "output_limit":
                # A cutoff can omit trailing function items that had already started streaming.
                self.video_output.extend(self._items[index] for index in sorted(self._items) if index >= len(selected))
            return
        if response_id := response.get("id"):
            parts.provider_data["response_id"] = response_id
        parts.provider_data[_STORED_KEY] = self.store is not False
        if self.encrypted_owner is not None:
            parts.provider_data[_ENCRYPTED_OWNER_KEY] = self.encrypted_owner
        if self.store is not False:
            parts.provider_data[_CONVERSATION_DIGEST_KEY] = self.conversation_digest
        if self.encrypted_replay_reset is not None:
            parts.meta = replace(parts.meta, encrypted_replay_reset=self.encrypted_replay_reset)
        items = [_replay_item(item) for item in selected or [self._items[index] for index in sorted(self._items)]]
        if self.client_video == "reject" and any(map(is_client_video_item, items)):
            raise client_video_protocol_error(self.provider)
        # A checkpoint is native-compaction state, which only a completed response records.
        output = [item for item in items if item.get("type") != "compaction"]
        if parts.status != "completed":
            # An incomplete response's reasoning may lack the item that must follow it, so the turn replays rebuilt
            # from its text and calls, after the searches it ran.
            parts.provider_data[RESPONSE_OUTPUT_KEY] = [item for item in output if item.get("type") != "reasoning"]
            return
        self._terminal_refusal(output)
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

    def _terminal_refusal(self, output: list[dict[str, Any]]) -> None:
        self.parts.refused = (
            self.parts.refused or any(part.get("type") == "refusal" for part in message_parts(output))
        ) and not (output_text(output).strip() or any(item.get("type") == "function_call" for item in output))

    def finish(self) -> ResponsesTurnParts:
        """Return the finished turn; private captures reach this only after validation and classification."""
        parts = self.parts
        parts.content = "".join(self._content) or None
        cut_off = responses_stop_reason(parts) == "output_limit"
        if self.client_video == "capture" and (parts.status == "completed" or cut_off):
            output = self.video_output
            if not cut_off:
                self._terminal_refusal(output)
                parts.content = output_text(output) or None
            # The cutoff policy needs only call identities; JSON null cannot be dispatched as an argument object.
            parts.tool_calls = [
                _function_call(item, "null" if cut_off else item["arguments"])
                for item in output
                if item["type"] == "function_call"
            ]
        else:
            parts.tool_calls = [self._completed_calls[index] for index in sorted(self._completed_calls)]
        parts.reasoning = "".join(self._reasoning) or None
        parts.refused &= not ((parts.content or "").strip() or parts.tool_calls)
        return parts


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
