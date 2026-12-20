"""Voice message handling with light transcript normalization, and the speech-to-text call transcripts share."""

from __future__ import annotations

import asyncio
import mimetypes
import re
import time
import uuid
from collections import OrderedDict
from contextlib import AsyncExitStack, ExitStack, contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import httpx

from mindroom.agent_loop.helper import complete_prompt
from mindroom.ai_policy import AIPolicyError, entity_ai_policy_scope, require_tags_allowed
from mindroom.attachments.storage import register_audio_attachment
from mindroom.authorization import (
    classify_responder_candidates_from_cached_room,
    responder_candidate_entities_from_cached_room,
)
from mindroom.config.voice import normalize_speech_base_url
from mindroom.constants import (
    ATTACHMENT_IDS_KEY,
    ORIGINAL_SENDER_KEY,
    SOURCE_KIND_KEY,
    VOICE_PREFIX,
    VOICE_RAW_AUDIO_FALLBACK_KEY,
    VOICE_TRANSCRIPT_KEY,
)
from mindroom.contacts.turns import contact_admission
from mindroom.credentials.sync import resolve_speech_api_key
from mindroom.dispatch_source import VOICE_SOURCE_KIND
from mindroom.entity_resolution import EntityIdentityRegistry, entity_identity_registry
from mindroom.helper_usage import record_system_usage
from mindroom.llm.media import Audio, canonical_mime_type
from mindroom.llm.message_meta import ModelProvenance
from mindroom.llm.provider import RequestOverrides
from mindroom.llm.usage import HelperUsage, MessageMetrics, RequestUsage, RunMetrics, TokenCounts
from mindroom.logging_config import get_logger
from mindroom.matrix.identity import parse_current_matrix_user_id
from mindroom.matrix.media import (
    AudioMessageEvent,
    carried_media_content,
    download_media_bytes,
    extract_media_caption,
    media_mime_type,
)
from mindroom.matrix.mentions import format_message_with_mentions, resolve_entity_name_for_mention_localpart
from mindroom.matrix.room_membership import cached_joined_member_ids
from mindroom.model_defaults import OPENAI_BASE_URL_DEFAULT
from mindroom.providers import registry as provider_registry
from mindroom.voice.word_times import SpeechWord, transcription_words

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    import nio

    from mindroom.agent_reply_membership import AgentReplyMembershipIndex
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths

__all__ = [
    "prepare_raw_voice_fallback_message",
    "prepare_voice_message",
    "require_voice_message_stt_allowed",
    "resolve_stt_connection",
    "room_voice_ai_policy_scope",
    "transcribe_speech",
]

logger = get_logger(__name__)
# Allow slow transcription without giving an unavailable service a second attempt.
# The overall deadline also bounds upload time and responses that keep trickling data.
_STT_TOTAL_TIMEOUT_SECONDS = 60.0
_STT_HTTP_TIMEOUT = httpx.Timeout(_STT_TOTAL_TIMEOUT_SECONDS, connect=5.0, write=10.0, pool=5.0)
_STT_PROMPT_MAX_CHARS = 800
_STT_BASE_PROMPT_MAX_CHARS = 400
_STT_MODELS_WITHOUT_PROMPT = frozenset({"gpt-4o-transcribe-diarize"})
_STT_AUDIO_EXTENSION_BY_MIME_TYPE = {
    "audio/aac": ".aac",
    "audio/flac": ".flac",
    "audio/m4a": ".m4a",
    "audio/mp4": ".m4a",
    "audio/mpeg": ".mp3",
    "audio/mp3": ".mp3",
    "audio/ogg": ".ogg",
    "audio/wav": ".wav",
    "audio/wave": ".wav",
    "audio/webm": ".webm",
    "audio/x-m4a": ".m4a",
    "audio/x-wav": ".wav",
}
_VOICE_MENTION_PATTERN = re.compile(
    r"(?<![\w])@(?P<localpart>[A-Za-z0-9._=/+\-]+)(?::(?P<domain>[A-Za-z0-9.\-:\[\]]+))?",
)
_VOICE_MENTION_TRAILING_PUNCTUATION = ".,!?:;"


@dataclass(frozen=True)
class _PreparedVoiceMessage:
    """Normalized text + attachment metadata derived from one audio event."""

    text: str
    source: dict[str, Any]


@dataclass(frozen=True)
class _NormalizedVoiceMessage:
    """Cached audio normalization shared across bots for one room/thread event."""

    attachment_id: str | None
    transcribed_message: str | None


_VOICE_NORMALIZATION_CACHE_MAX_ENTRIES = 128
# Ingress lanes serialize per-sender delivery behind voice readiness, so a hung
# normalization (download, STT, or the normalizer LLM call) wedges every later
# message from that sender. Both timeouts exist to bound that failure mode: the
# LLM cleanup call fails open to the raw transcription, and the shared
# normalization task fails into the raw-audio fallback path.
_VOICE_NORMALIZER_LLM_TIMEOUT_SECONDS = 45.0
_VOICE_NORMALIZATION_TOTAL_TIMEOUT_SECONDS = 300.0
_voice_normalization_cache: OrderedDict[tuple[str, str, str, str], _NormalizedVoiceMessage] = OrderedDict()
_voice_normalization_tasks: dict[tuple[str, str, str, str], asyncio.Task[_NormalizedVoiceMessage | None]] = {}


def _voice_cache_key(
    storage_path: Path,
    room_id: str,
    event_id: str,
    thread_id: str | None,
) -> tuple[str, str, str, str]:
    """Build a stable cache key for one audio event in one room/thread context."""
    return (str(storage_path.resolve()), room_id, event_id, thread_id or "")


def _get_cached_voice_normalization(
    cache_key: tuple[str, str, str, str],
) -> _NormalizedVoiceMessage | None:
    """Return a cached normalization result and refresh its LRU position."""
    cached = _voice_normalization_cache.get(cache_key)
    if cached is None:
        return None
    _voice_normalization_cache.move_to_end(cache_key)
    return cached


def _store_cached_voice_normalization(
    cache_key: tuple[str, str, str, str],
    normalized: _NormalizedVoiceMessage,
) -> None:
    """Persist a normalization result in the bounded in-memory cache."""
    _voice_normalization_cache[cache_key] = normalized
    _voice_normalization_cache.move_to_end(cache_key)
    while len(_voice_normalization_cache) > _VOICE_NORMALIZATION_CACHE_MAX_ENTRIES:
        _voice_normalization_cache.popitem(last=False)


def _finalize_inflight_voice_normalization_task(
    cache_key: tuple[str, str, str, str],
    task: asyncio.Task[_NormalizedVoiceMessage | None],
) -> None:
    """Persist successful results and remove an in-flight normalization task."""
    try:
        normalized = task.result()
    except (asyncio.CancelledError, AIPolicyError):
        normalized = None
    except Exception:
        logger.exception("Voice normalization task failed")
        normalized = None

    if normalized is not None:
        _store_cached_voice_normalization(cache_key, normalized)
    if _voice_normalization_tasks.get(cache_key) is task:
        _voice_normalization_tasks.pop(cache_key, None)


async def _compute_normalized_voice_message(
    client: nio.AsyncClient,
    storage_path: Path,
    room: nio.MatrixRoom,
    event: AudioMessageEvent,
    config: Config,
    runtime_paths: RuntimePaths,
    membership_index: AgentReplyMembershipIndex,
    *,
    thread_id: str | None,
) -> _NormalizedVoiceMessage | None:
    """Download, register, and transcribe one audio event."""
    audio = await _download_audio(client, event)
    if audio is None or audio.content is None:
        logger.error("Failed to download audio file")
        return None

    attachment_record = await register_audio_attachment(
        storage_path,
        event_id=event.event_id,
        audio_bytes=audio.content,
        mime_type=audio.mime_type,
        room_id=room.room_id,
        thread_id=thread_id,
        sender=event.sender,
        event_timestamp=event.server_timestamp,
        filename=event.body if isinstance(event.body, str) else None,
    )

    transcribed_message = await _handle_voice_message(
        client,
        room,
        event,
        config,
        runtime_paths,
        membership_index,
        audio=audio,
    )
    if not isinstance(transcribed_message, str) or not transcribed_message.strip():
        transcribed_message = None

    return _NormalizedVoiceMessage(
        attachment_id=attachment_record.attachment_id if attachment_record is not None else None,
        transcribed_message=transcribed_message,
    )


async def _normalize_voice_message(
    client: nio.AsyncClient,
    storage_path: Path,
    room: nio.MatrixRoom,
    event: AudioMessageEvent,
    config: Config,
    runtime_paths: RuntimePaths,
    membership_index: AgentReplyMembershipIndex,
    *,
    thread_id: str | None,
) -> _NormalizedVoiceMessage | None:
    """Download, register, and transcribe one audio event at most once per context."""
    cache_key = _voice_cache_key(storage_path, room.room_id, event.event_id, thread_id)
    cached = _get_cached_voice_normalization(cache_key)
    if cached is not None:
        return cached

    task = _voice_normalization_tasks.get(cache_key)
    if task is None:

        async def _compute_bounded() -> _NormalizedVoiceMessage | None:
            # Hard deadline so a hung download/STT/normalizer fails this shared
            # task instead of wedging every waiter (and their ingress lanes).
            async with asyncio.timeout(_VOICE_NORMALIZATION_TOTAL_TIMEOUT_SECONDS):
                return await _compute_normalized_voice_message(
                    client,
                    storage_path,
                    room,
                    event,
                    config,
                    runtime_paths,
                    membership_index,
                    thread_id=thread_id,
                )

        task = asyncio.create_task(_compute_bounded())
        _voice_normalization_tasks[cache_key] = task
        task.add_done_callback(lambda done_task: _finalize_inflight_voice_normalization_task(cache_key, done_task))

    return await asyncio.shield(task)


async def prepare_voice_message(
    client: nio.AsyncClient,
    storage_path: Path,
    room: nio.MatrixRoom,
    event: AudioMessageEvent,
    config: Config,
    *,
    runtime_paths: RuntimePaths,
    thread_id: str | None,
    membership_index: AgentReplyMembershipIndex,
) -> _PreparedVoiceMessage | None:
    """Download/register audio and normalize it into a synthetic text event."""
    with room_voice_ai_policy_scope(room, event.sender, config, runtime_paths, membership_index):
        require_voice_message_stt_allowed(config)
    normalized = await _normalize_voice_message(
        client,
        storage_path,
        room,
        event,
        config,
        runtime_paths,
        membership_index,
        thread_id=thread_id,
    )
    if normalized is None:
        return None

    attachment_id = normalized.attachment_id
    text = (
        normalized.transcribed_message
        or f"{VOICE_PREFIX}{extract_media_caption(event, default='[Attached voice message]')}"
    )
    return _build_prepared_voice_message(
        event,
        config,
        runtime_paths,
        text=text,
        attachment_id=attachment_id,
        thread_id=thread_id,
        raw_audio_fallback=normalized.transcribed_message is None,
    )


async def prepare_raw_voice_fallback_message(
    client: nio.AsyncClient,
    storage_path: Path,
    room: nio.MatrixRoom,
    event: AudioMessageEvent,
    config: Config,
    *,
    runtime_paths: RuntimePaths,
    thread_id: str | None,
    membership_index: AgentReplyMembershipIndex,
) -> _PreparedVoiceMessage:
    """Download/register audio and build a fallback text event without STT."""
    with room_voice_ai_policy_scope(room, event.sender, config, runtime_paths, membership_index):
        require_voice_message_stt_allowed(config)
    attachment_id = None
    try:
        async with asyncio.timeout(_VOICE_NORMALIZATION_TOTAL_TIMEOUT_SECONDS):
            audio = await _download_audio(client, event)
            if audio is None or audio.content is None:
                logger.error("Failed to download audio file for raw voice fallback")
            else:
                attachment_record = await register_audio_attachment(
                    storage_path,
                    event_id=event.event_id,
                    audio_bytes=audio.content,
                    mime_type=audio.mime_type,
                    room_id=room.room_id,
                    thread_id=thread_id,
                    sender=event.sender,
                    event_timestamp=event.server_timestamp,
                    filename=event.body if isinstance(event.body, str) else None,
                )
                attachment_id = attachment_record.attachment_id if attachment_record is not None else None
    except TimeoutError:
        logger.warning(
            "voice_raw_fallback_timeout",
            timeout_seconds=_VOICE_NORMALIZATION_TOTAL_TIMEOUT_SECONDS,
        )

    return _build_prepared_voice_message(
        event,
        config,
        runtime_paths,
        text=f"{VOICE_PREFIX}{extract_media_caption(event, default='[Attached voice message]')}",
        attachment_id=attachment_id,
        thread_id=thread_id,
        raw_audio_fallback=True,
    )


def _build_prepared_voice_message(
    event: AudioMessageEvent,
    config: Config,
    runtime_paths: RuntimePaths,
    *,
    text: str,
    attachment_id: str | None,
    thread_id: str | None,
    raw_audio_fallback: bool,
) -> _PreparedVoiceMessage:
    """Build the prepared text/source wrapper for normalized or fallback voice."""
    extra_content: dict[str, Any] = {
        ORIGINAL_SENDER_KEY: event.sender,
        SOURCE_KIND_KEY: VOICE_SOURCE_KIND,
    }
    if attachment_id is not None:
        extra_content[ATTACHMENT_IDS_KEY] = [attachment_id]
    if raw_audio_fallback:
        extra_content[VOICE_RAW_AUDIO_FALLBACK_KEY] = True
    else:
        extra_content[VOICE_TRANSCRIPT_KEY] = True
    carried = carried_media_content(event)
    relates_to = carried.pop("m.relates_to", None)
    extra_content.update(carried)

    source = dict(event.source) if isinstance(event.source, dict) else {}
    content: dict[str, Any] = {}
    if relates_to is not None:
        content["m.relates_to"] = relates_to
    content.update(
        format_message_with_mentions(
            config,
            runtime_paths,
            text,
            extra_content=extra_content,
        ),
    )
    if thread_id is not None:
        content["m.relates_to"] = {"rel_type": "m.thread", "event_id": thread_id}
    source["content"] = content

    return _PreparedVoiceMessage(
        text=text,
        source=source,
    )


@contextmanager
def room_voice_ai_policy_scope(
    room: nio.MatrixRoom,
    sender_id: str,
    config: Config,
    runtime_paths: RuntimePaths,
    membership_index: AgentReplyMembershipIndex,
) -> Iterator[None]:
    """Intersect allowed, pending, and contact-admitted responders' trust zones for enabled inbound voice."""
    with ExitStack() as stack:
        if config.voice.enabled:
            candidates = classify_responder_candidates_from_cached_room(
                room,
                sender_id,
                config,
                runtime_paths,
                membership_index,
            )
            registry = entity_identity_registry(config, runtime_paths)
            responders = (*candidates.allowed, *candidates.pending)
            for responder in responders:
                entity = registry.current_entity_name_for_user_id(responder.full_id, include_router=False)
                if entity is not None:
                    stack.enter_context(entity_ai_policy_scope(config, entity))
            # A contact can start a turn as the personal agent's owner without a direct access grant.
            for user_id in sorted(cached_joined_member_ids(room).difference(r.full_id for r in responders)):
                entity = registry.current_entity_name_for_user_id(user_id, include_router=False)
                if entity is None or entity not in config.agents:
                    continue
                admission = contact_admission(
                    config,
                    runtime_paths,
                    room_id=room.room_id,
                    agent_name=entity,
                    sender_ids=(sender_id,),
                )
                if admission is not None and admission.requester_id is not None:
                    stack.enter_context(entity_ai_policy_scope(config, entity))
        yield


async def _handle_voice_message(
    client: nio.AsyncClient,
    room: nio.MatrixRoom,
    event: AudioMessageEvent,
    config: Config,
    runtime_paths: RuntimePaths,
    membership_index: AgentReplyMembershipIndex,
    audio: Audio | None = None,
) -> str | None:
    """Handle a voice message event.

    Args:
        client: Matrix client
        room: Matrix room
        event: Voice message event
        config: Application configuration
        runtime_paths: Explicit runtime context for secrets and agent mention resolution
        membership_index: Shared authoritative grant-room membership index
        audio: Optional pre-downloaded audio payload to reuse across fallbacks

    Returns:
        The transcribed and formatted message, or None if transcription failed

    """
    if not config.voice.enabled:
        return None

    try:
        voice_audio = audio or await _download_audio(client, event)
        if voice_audio is None or voice_audio.content is None:
            logger.error("Failed to download audio file")
            return None

        available_agent_names, available_team_names = _get_available_entities_for_sender(
            room,
            event.sender,
            config,
            runtime_paths,
            membership_index,
        )

        with room_voice_ai_policy_scope(room, event.sender, config, runtime_paths, membership_index):
            # Transcribe the audio
            transcription = await _transcribe_audio(
                voice_audio.content,
                config,
                runtime_paths,
                mime_type=voice_audio.mime_type,
            )
            if not transcription:
                logger.warning("Failed to transcribe audio or empty transcription")
                return None

            logger.info("voice_transcription_received", transcription=transcription)

            # Normalize mentions and light ASR errors without inventing commands
            formatted_message = await _process_transcription(
                transcription,
                config,
                runtime_paths,
                available_agent_names=available_agent_names,
                available_team_names=available_team_names,
            )

        logger.info("voice_message_formatted", formatted_message=formatted_message)

        if formatted_message:
            # Add a note that this was transcribed from voice
            return f"{VOICE_PREFIX}{formatted_message}"

    except AIPolicyError:
        raise
    except Exception:
        logger.exception("Error handling voice message")
        return None
    return None


async def _download_audio(
    client: nio.AsyncClient,
    event: AudioMessageEvent,
) -> Audio | None:
    """Download Matrix audio as an audio clip."""
    audio_data = await download_media_bytes(client, event)
    if audio_data is None:
        return None

    return Audio(content=audio_data, mime_type=media_mime_type(event))


def _stt_upload_filename_and_mime_type(mime_type: str | None) -> tuple[str, str]:
    """Return multipart filename and MIME type for an STT upload."""
    normalized_mime_type = canonical_mime_type(mime_type) or "audio/ogg"
    if not normalized_mime_type.startswith("audio/"):
        logger.warning(
            "Non-audio MIME type declared for STT upload; using OGG fallback",
            mime_type=normalized_mime_type,
        )
        normalized_mime_type = "audio/ogg"

    extension = _STT_AUDIO_EXTENSION_BY_MIME_TYPE.get(normalized_mime_type)
    if extension is None:
        extension = mimetypes.guess_extension(normalized_mime_type)
        if extension is None:
            logger.warning(
                "Unknown audio MIME type for STT upload; using .bin extension",
                mime_type=normalized_mime_type,
            )
            extension = ".bin"
    return f"audio{extension}", normalized_mime_type


def _bounded_stt_int(value: str) -> int | None:
    """Do not let oversized JSON numbers in optional metadata invalidate the text."""
    return int(value) if len(value) <= 64 else None


def _token_counter(value: object) -> int | None:
    """Reject booleans, negative values, and non-integer counters."""
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def _transcription_token_usage(result: object) -> TokenCounts | None:
    """Accept only complete, consistent provider-reported token counters."""
    if not isinstance(result, dict):
        return None
    usage = cast("dict[str, object]", result).get("usage")
    if not isinstance(usage, dict) or cast("dict[str, object]", usage).get("type") != "tokens":
        return None
    token_usage = cast("dict[str, object]", usage)
    input_tokens = _token_counter(token_usage.get("input_tokens"))
    output_tokens = _token_counter(token_usage.get("output_tokens"))
    total_tokens = _token_counter(token_usage.get("total_tokens"))
    if (
        input_tokens is None
        or output_tokens is None
        or total_tokens is None
        or input_tokens + output_tokens != total_tokens
    ):
        return None
    token_details = token_usage.get("input_token_details")
    audio_tokens = (
        cast("dict[str, object]", token_details).get("audio_tokens") if isinstance(token_details, dict) else None
    )
    audio_count = 0 if audio_tokens is None else _token_counter(audio_tokens)
    if audio_count is None or audio_count > input_tokens:
        return None
    counts = TokenCounts(input_tokens=input_tokens, output_tokens=output_tokens, audio_input_tokens=audio_count)
    return counts.with_totals()


def _transcription_usage(
    usage: TokenCounts,
    *,
    model: str | None,
    provider: str | None,
    created_at: int,
) -> HelperUsage:
    """Represent one provider response without retaining transcription content."""
    return HelperUsage(
        run_id=str(uuid.uuid4()),
        model=model,
        provider=provider,
        metrics=RunMetrics(tokens=usage),
        requests=(
            RequestUsage(
                created_at=created_at,
                metrics=MessageMetrics(tokens=usage),
                model=ModelProvenance(model_id=model, provider=provider) if model and provider else None,
            ),
        ),
        created_at=created_at,
    )


@dataclass(frozen=True, slots=True)
class _SpeechTranscript:
    """What speech-to-text heard in one recording, and the provider's token usage for it, if it reported any."""

    text: str
    usage: HelperUsage | None
    words: tuple[SpeechWord, ...] = ()


async def _transcribe_audio(
    audio_data: bytes,
    config: Config,
    runtime_paths: RuntimePaths,
    *,
    mime_type: str | None = None,
) -> str | None:
    """Transcribe a voice message, recording the provider's usage as voice transcription.

    Returns:
        Transcription text or None if failed

    """
    transcript = await transcribe_speech(audio_data, config, runtime_paths, mime_type=mime_type)
    if transcript is None:
        return None
    if transcript.usage is not None:
        await record_system_usage(transcript.usage, runtime_paths=runtime_paths, kind="voice_transcription")
    return transcript.text


def _require_stt_allowed(config: Config) -> None:
    """Refuse speech-to-text when the configured destination is blocked."""
    require_tags_allowed(config.ai_policy, purpose="speech", destination="voice.stt", tags=config.voice.stt.tags)


def require_voice_message_stt_allowed(config: Config) -> None:
    """Refuse voice message processing only when voice STT is enabled and blocked."""
    if config.voice.enabled:
        _require_stt_allowed(config)


def resolve_stt_connection(config: Config, runtime_paths: RuntimePaths) -> tuple[str, str] | None:
    """Resolve the STT endpoint and key, refusing policy-blocked destinations before reading credentials."""
    _require_stt_allowed(config)
    stt_base_url = normalize_speech_base_url(config.voice.stt.host)
    api_key = resolve_speech_api_key(config.voice.stt, runtime_paths)
    if not api_key:
        return None
    return f"{stt_base_url or OPENAI_BASE_URL_DEFAULT}/audio/transcriptions", api_key


def _apply_stt_prompt(form_data: dict[str, object], prompt: str | None) -> None:
    """Merge an optional dictation prompt with ``extra_kwargs.prompt`` while preserving operator vocabulary."""
    cleaned_prompt = prompt.strip() if prompt is not None else ""
    if not cleaned_prompt:
        return
    existing_prompt = form_data.get("prompt")
    base_prompt = existing_prompt.strip() if isinstance(existing_prompt, str) else ""
    if not base_prompt:
        form_data["prompt"] = cleaned_prompt[-_STT_PROMPT_MAX_CHARS:]
        return
    preserved_base = base_prompt[:_STT_BASE_PROMPT_MAX_CHARS].rstrip()
    tail_budget = _STT_PROMPT_MAX_CHARS - len(preserved_base) - 1
    tail = cleaned_prompt[-tail_budget:].lstrip()
    form_data["prompt"] = f"{preserved_base} {tail}".strip()


def _stt_http_timeout(timeout_seconds: float) -> httpx.Timeout:
    """Return an httpx timeout matching ``timeout_seconds`` without widening short connect/write/pool caps."""
    if timeout_seconds == _STT_HTTP_TIMEOUT.read:
        return _STT_HTTP_TIMEOUT
    return httpx.Timeout(
        timeout_seconds,
        connect=min(5.0, timeout_seconds),
        write=min(10.0, timeout_seconds),
        pool=min(5.0, timeout_seconds),
    )


async def transcribe_speech(
    audio: bytes,
    config: Config,
    runtime_paths: RuntimePaths,
    *,
    mime_type: str | None = "audio/wav",
    language: str | None = None,
    prompt: str | None = None,
    timeout_seconds: float | None = None,
    http_client: httpx.AsyncClient | None = None,
    word_timing_seconds: float | None = None,
) -> _SpeechTranscript | None:
    """Transcribe audio with the ``voice.stt`` speech service, through its OpenAI-compatible API.

    Records no usage: the caller records ``usage`` under its own kind.

    Args:
        audio: Audio file bytes, never written to disk
        config: Application configuration, read for this request
        runtime_paths: Explicit runtime context for STT credential lookup
        mime_type: Declared MIME type of the audio
        language: Language code hinted to the speech service, over one in its ``extra_kwargs``
        prompt: Optional context prompt combined with any configured ``extra_kwargs.prompt``
        timeout_seconds: Optional total deadline in seconds (defaults to ``_STT_TOTAL_TIMEOUT_SECONDS``)
        http_client: Optional pooled HTTP client to reuse without closing
        word_timing_seconds: Validated audio duration to retain incidental word times, if requested

    Returns:
        The transcript, or None if transcription failed

    """
    effective_timeout = _STT_TOTAL_TIMEOUT_SECONDS if timeout_seconds is None else timeout_seconds
    try:
        connection = resolve_stt_connection(config, runtime_paths)
        if connection is None:
            logger.error("No OpenAI-compatible STT API key configured for speech-to-text")
            return None
        url, api_key = connection
        stt_base_url = normalize_speech_base_url(config.voice.stt.host)
        headers = {"Authorization": f"Bearer {api_key}"}

        filename, upload_mime_type = _stt_upload_filename_and_mime_type(mime_type)
        files = {"file": (filename, audio, upload_mime_type)}
        form_data: dict[str, object] = {"model": config.voice.stt.model}
        form_data.update(config.voice.stt.extra_kwargs)
        if language is not None:
            form_data["language"] = language
        if config.voice.stt.model in _STT_MODELS_WITHOUT_PROMPT:
            form_data.pop("prompt", None)
        else:
            _apply_stt_prompt(form_data, prompt)

        http_timeout = _stt_http_timeout(effective_timeout)
        async with asyncio.timeout(effective_timeout), AsyncExitStack() as stack:
            if http_client is not None:
                client = http_client
                post_kwargs: dict[str, Any] = {"timeout": http_timeout}
            else:
                client = await stack.enter_async_context(httpx.AsyncClient(timeout=http_timeout))
                post_kwargs = {}
            request_started_at = int(time.time())
            response = await client.post(url, headers=headers, files=files, data=form_data, **post_kwargs)
            if response.status_code != 200:
                logger.error("stt_api_error", status_code=response.status_code)
                return None

            # Bound optional metadata's integers before conversion; no extra fields are sent to the provider.
            result = response.json() if word_timing_seconds is None else response.json(parse_int=_bounded_stt_int)

        tokens = _transcription_token_usage(result)
        usage = None
        if tokens is not None:
            model = form_data.get("model")
            usage = _transcription_usage(
                tokens,
                model=model if isinstance(model, str) else None,
                provider="openai" if config.voice.stt.provider == "openai" and stt_base_url is None else None,
                created_at=request_started_at,
            )
        text = result.get("text", "").strip()
        words = transcription_words(text, result.get("words"), word_timing_seconds) if word_timing_seconds else ()
        return _SpeechTranscript(text=text, usage=usage, words=words)

    except AIPolicyError:
        raise
    except TimeoutError:
        logger.warning("stt_transcription_timeout", timeout_seconds=effective_timeout)
        return None
    except Exception:
        logger.exception("Error transcribing audio")
        return None


async def _process_transcription(
    transcription: str,
    config: Config,
    runtime_paths: RuntimePaths,
    *,
    available_agent_names: list[str] | None = None,
    available_team_names: list[str] | None = None,
) -> str:
    """Process transcription to normalize mentions and light ASR cleanup.

    Args:
        transcription: Raw transcription text
        config: Application configuration
        runtime_paths: Explicit runtime context for agent and team mention resolution
        available_agent_names: Optional room-scoped list of available agent names
        available_team_names: Optional room-scoped list of available team names

    Returns:
        Formatted message with proper mentions and cleanup

    """
    agent_names = available_agent_names if available_agent_names is not None else list(config.agents.keys())
    team_names = available_team_names if available_team_names is not None else list(config.teams.keys())
    try:
        agent_display_names = {name: config.agents[name].display_name for name in agent_names if name in config.agents}
        team_display_names = {name: config.teams[name].display_name for name in team_names if name in config.teams}
        registry = entity_identity_registry(config, runtime_paths)

        agent_list = (
            "\n".join(
                [
                    f"  - @{name} or {registry.current_id(name).full_id} (spoken as: {agent_display_names[name]})"
                    for name in agent_names
                ],
            )
            if agent_names
            else "  (none)"
        )
        team_list = (
            "\n".join(
                [
                    f"  - @{name} or {registry.current_id(name).full_id} (spoken as: {team_display_names[name]})"
                    for name in team_names
                ],
            )
            if team_names
            else "  (none)"
        )

        # Build the prompt for the AI
        prompt = config.render_prompt(
            "VOICE_TRANSCRIPTION_NORMALIZER_PROMPT_TEMPLATE",
            agent_list=agent_list,
            team_list=team_list,
            transcription=transcription,
        )

        provider = await provider_registry.abuild_model_provider(
            config,
            runtime_paths,
            config.voice.intelligence.model,
            purpose="speech",
        )

        # The transcription is already usable, so a slow or hung normalizer model fails open to it instead of
        # blocking voice readiness (and the ingress lane serialized behind it).
        try:
            async with asyncio.timeout(_VOICE_NORMALIZER_LLM_TIMEOUT_SECONDS):
                response = await complete_prompt(
                    provider,
                    prompt,
                    instructions=[
                        "Normalize voice transcriptions while preserving natural language and mention intent",
                    ],
                    overrides=RequestOverrides(prompt_cache=False),
                )
        except TimeoutError:
            logger.warning(
                "voice_transcription_normalizer_timeout",
                timeout_seconds=_VOICE_NORMALIZER_LLM_TIMEOUT_SECONDS,
            )
        else:
            await record_system_usage(response.usage, runtime_paths=runtime_paths, kind="voice_normalization")
            if response.content:
                return _sanitize_unavailable_mentions(
                    response.content.strip(),
                    allowed_entities=set(agent_names) | set(team_names),
                    config=config,
                    runtime_paths=runtime_paths,
                )

    except AIPolicyError:
        pass  # Keep the raw transcript; the model gate already logged the block.
    except Exception:
        logger.exception("Error processing transcription")

    return _sanitize_unavailable_mentions(
        transcription,
        allowed_entities=set(agent_names) | set(team_names),
        config=config,
        runtime_paths=runtime_paths,
    )


def _get_available_entities_for_sender(
    room: nio.MatrixRoom,
    sender_id: str,
    config: Config,
    runtime_paths: RuntimePaths,
    membership_index: AgentReplyMembershipIndex,
) -> tuple[list[str], list[str]]:
    """Return available agent and team names in this room for a specific sender."""
    available_agent_names: list[str] = []
    available_team_names: list[str] = []
    registry = entity_identity_registry(config, runtime_paths)

    for matrix_id in responder_candidate_entities_from_cached_room(
        room,
        sender_id,
        config,
        runtime_paths,
        membership_index,
    ):
        name = registry.current_entity_name_for_user_id(matrix_id.full_id, include_router=False)
        if name is None:
            continue
        if name in config.agents:
            available_agent_names.append(name)
        elif name in config.teams:
            available_team_names.append(name)

    return available_agent_names, available_team_names


def _sanitize_unavailable_mentions(
    text: str,
    *,
    allowed_entities: set[str],
    config: Config,
    runtime_paths: RuntimePaths,
) -> str:
    """Strip @ from mentions that target configured but unavailable entities."""
    if not text:
        return text

    allowed_lower = {name.lower() for name in allowed_entities}
    registry = entity_identity_registry(config, runtime_paths)

    def _replace(match: re.Match[str]) -> str:
        raw_token = match.group(0)
        token = raw_token.rstrip(_VOICE_MENTION_TRAILING_PUNCTUATION)
        trailing_punctuation = raw_token[len(token) :]
        configured_name = _voice_mention_entity_name(token, registry, config)
        if configured_name is None:
            return raw_token
        if configured_name.lower() in allowed_lower:
            return raw_token
        # Strip only '@', preserving exact matched token shape (mindroom_ prefix/domain suffix/case).
        return f"{token[1:]}{trailing_punctuation}"

    return _VOICE_MENTION_PATTERN.sub(_replace, text)


def _voice_mention_entity_name(
    token: str,
    registry: EntityIdentityRegistry,
    config: Config,
) -> str | None:
    """Resolve one voice-normalizer mention token using Matrix mention semantics."""
    body = token[1:]
    localpart, separator, _domain = body.partition(":")
    if separator:
        try:
            user_id = parse_current_matrix_user_id(token)
        except ValueError:
            return None
        return registry.current_entity_name_for_user_id(user_id, include_router=False)

    return resolve_entity_name_for_mention_localpart(localpart, config)
