"""Prepare durable voice input: transcribe a voice message once and checkpoint the result."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from mindroom.ai_policy import AIPolicyError
from mindroom.coalescing.ingress_lanes import IngressRetryError
from mindroom.constants import (
    MID_TURN_MODE_KEY,
    ORIGINAL_SENDER_KEY,
    SOURCE_KIND_KEY,
    VOICE_PREFIX,
    VOICE_RAW_AUDIO_FALLBACK_KEY,
)
from mindroom.dispatch_handoff import PreparedIngress
from mindroom.dispatch_source import VOICE_SOURCE_KIND
from mindroom.inbound_turn_normalizer import VoiceNormalizationRequest
from mindroom.matrix.media import carried_media_content, extract_media_caption
from mindroom.timing import attach_dispatch_pipeline_timing
from mindroom.turn_record import PreparedVoiceSource
from mindroom.voice.handler import require_voice_message_stt_allowed, room_voice_ai_policy_scope

if TYPE_CHECKING:
    import nio
    import structlog

    from mindroom.inbound_turn_normalizer import InboundTurnNormalizer
    from mindroom.matrix.media import AudioMessageEvent
    from mindroom.message_target import MessageTarget
    from mindroom.timing import DispatchPipelineTiming
    from mindroom.turn_store import TurnStore

__all__ = ["VoiceReadiness"]


def _text_only_fallback(event: AudioMessageEvent, *, thread_id: str | None) -> PreparedIngress:
    """Return a dispatchable fallback when voice normalization itself fails.

    It registers no audio attachment, and the voice lane trusts its metadata, so it
    carries no attachment IDs: those in the sender's own event are not MindRoom's.
    """
    body = f"{VOICE_PREFIX}{extract_media_caption(event, default='[Attached voice message]')}"
    source = dict(event.source) if isinstance(event.source, dict) else {}
    content: dict[str, Any] = {
        "msgtype": "m.text",
        "body": body,
        ORIGINAL_SENDER_KEY: event.sender,
        SOURCE_KIND_KEY: VOICE_SOURCE_KIND,
        VOICE_RAW_AUDIO_FALLBACK_KEY: True,
        **carried_media_content(event),
    }
    if thread_id is not None:
        content["m.relates_to"] = {"rel_type": "m.thread", "event_id": thread_id}
    source["content"] = content
    return PreparedIngress(
        sender=event.sender,
        event_id=event.event_id,
        body=body,
        source=source,
        server_timestamp=event.server_timestamp if isinstance(event.server_timestamp, int) else None,
        payload_trusted=True,
    )


@dataclass(frozen=True)
class VoiceReadiness:
    """Own preparation and checkpointing before voice lane handoff."""

    normalizer: InboundTurnNormalizer
    turn_store: TurnStore
    logger: structlog.stdlib.BoundLogger

    async def prepared_source(self, source_event_id: str) -> PreparedVoiceSource | None:
        """Read the checkpoint before voice ingress resolves the conversation target."""
        try:
            return await self.turn_store.prepared_voice_for_source(source_event_id)
        except Exception as exc:
            self.logger.exception("Prepared voice checkpoint read failed", event_id=source_event_id)
            raise IngressRetryError from exc

    async def prepare(
        self,
        *,
        room: nio.MatrixRoom,
        event: AudioMessageEvent,
        target: MessageTarget,
        coalescing_thread_id: str | None,
        dispatch_timing: DispatchPipelineTiming | None,
    ) -> PreparedIngress:
        """Return one transcribed event only after its checkpoint is saved."""
        try:
            checkpoint = await self.prepared_source(event.event_id)
            if checkpoint is not None:
                deps = self.normalizer.deps
                config = deps.runtime.config
                memberships = deps.runtime.agent_reply_memberships
                with room_voice_ai_policy_scope(room, event.sender, config, deps.runtime_paths, memberships):
                    require_voice_message_stt_allowed(config)
                prepared_event = PreparedIngress(
                    sender=event.sender,
                    event_id=event.event_id,
                    body=checkpoint.body,
                    source=event.source,
                    server_timestamp=event.server_timestamp,
                    payload_trusted=True,
                )
            else:
                if dispatch_timing is not None:
                    dispatch_timing.mark("ingress_normalize_start")
                prepared_event = await self._normalize(
                    VoiceNormalizationRequest(room=room, event=event, thread_id=target.resolved_thread_id),
                )
                if dispatch_timing is not None:
                    dispatch_timing.mark("ingress_normalize_ready")
                checkpoint = await self.turn_store.record_prepared_voice(
                    room.room_id,
                    event.event_id,
                    PreparedVoiceSource.from_content(
                        prepared_event.body,
                        prepared_event.source["content"],
                        thread_id=target.resolved_thread_id,
                        coalescing_thread_id=coalescing_thread_id,
                    ),
                )
            if (
                checkpoint is None
                or checkpoint.thread_id != target.resolved_thread_id
                or checkpoint.coalescing_thread_id != coalescing_thread_id
            ):
                raise IngressRetryError  # noqa: TRY301 - preserve expected retry without exception logging
            content = checkpoint.to_content()
            # LEGACY_COMPAT: Prepared voice checkpoints without the original send choice.
            # Legacy format: stored transcription content omitted io.mindroom.mid_turn even if the source carried it.
            # Last legacy release: v2026.12.687; the unreleased writer carries the mode into prepared voice content.
            # Handling: prefer the raw Matrix event's choice, including on replay of a checkpoint without it.
            # Coverage: tests/test_turns_focused.py::test_voice_ingress_preserves_mid_turn_mode
            if MID_TURN_MODE_KEY in event.source["content"]:
                content[MID_TURN_MODE_KEY] = event.source["content"][MID_TURN_MODE_KEY]
            prepared_event = replace(
                prepared_event,
                body=checkpoint.body,
                source={**prepared_event.source, "content": content},
            )
            attach_dispatch_pipeline_timing(prepared_event.source, dispatch_timing)
        except (AIPolicyError, IngressRetryError):
            raise
        except Exception as exc:
            self.logger.exception(
                "Voice preparation checkpoint failed; deferring this voice turn",
                event_id=event.event_id,
                room_id=room.room_id,
            )
            raise IngressRetryError from exc
        return prepared_event

    async def _normalize(self, request: VoiceNormalizationRequest) -> PreparedIngress:
        """Limit audio fallback to input preparation failures, before checkpointing."""
        try:
            normalized = await self.normalizer.prepare_voice_event(request)
        except AIPolicyError:
            raise
        except Exception:
            self.logger.exception(
                "Voice normalization failed; preparing raw-audio fallback",
                event_id=request.event.event_id,
                room_id=request.room.room_id,
            )
            normalized = None
        if normalized is not None:
            return normalized.event
        try:
            return (await self.normalizer.prepare_raw_voice_fallback_event(request)).event
        except AIPolicyError:
            raise
        except Exception:
            self.logger.exception(
                "Voice raw-audio preparation failed; using text-only fallback",
                event_id=request.event.event_id,
                room_id=request.room.room_id,
            )
            return _text_only_fallback(request.event, thread_id=request.thread_id)
