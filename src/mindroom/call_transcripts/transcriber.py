"""Speech-to-text for one stretch of a call, through the voice-message settings ``voice.stt``."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from mindroom.ai_policy import AIPolicyError
from mindroom.call_transcripts.segments import SpeechResult
from mindroom.helper_usage import record_system_usage
from mindroom.logging_config import get_logger
from mindroom.voice.handler import transcribe_speech

if TYPE_CHECKING:
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths

__all__ = ["SpeechTranscriber"]

logger = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class SpeechTranscriber:
    """Transcribe stretches with the voice STT settings and first of ``calls.transcripts.languages``."""

    runtime_paths: RuntimePaths

    async def transcribe(
        self,
        audio: bytes,
        *,
        config: Config,
        call_id: str,
        user_id: str,
        seconds: float,
        mime_type: str = "audio/wav",
        prompt: str | None = None,
        word_times: bool = False,
    ) -> SpeechResult | None:
        """Return what was said, recording the speech service's usage; None when it could not be transcribed."""
        settings = config.calls.transcripts
        languages = settings.languages
        try:
            transcript = await transcribe_speech(
                audio,
                config,
                self.runtime_paths,
                mime_type=mime_type,
                language=languages[0] if languages else None,
                prompt=prompt if settings.participant_name_hints else None,
                word_timing_seconds=seconds if word_times else None,
            )
        except AIPolicyError:
            return None
        if transcript is None:
            return None
        if transcript.usage is not None:
            await record_system_usage(transcript.usage, runtime_paths=self.runtime_paths, kind="call_transcript")
        logger.debug("call_transcript_stretch_transcribed", call_id=call_id, user_id=user_id, seconds=seconds)
        return SpeechResult(text=transcript.text, words=transcript.words)
