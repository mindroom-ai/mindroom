"""Own temporary Files API uploads for one official Responses dispatch."""

from __future__ import annotations

import asyncio
import mimetypes
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from mindroom.background_tasks import run_coroutine_until_complete
from mindroom.llm.errors import InvalidRequest
from mindroom.logging_config import get_logger
from mindroom.model_defaults import OPENAI_BASE_URL_DEFAULT
from mindroom.providers.openai.errors import provider_error, sdk_failures
from mindroom.providers.openai.media import video_mime_type

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from openai import AsyncOpenAI

    from mindroom.llm.errors import ProviderError
    from mindroom.llm.media import Video

__all__ = ["TemporaryVideos"]

logger = get_logger(__name__)
_MINIMUM_EXPIRY_SECONDS = 3600


def _read_video(path: Path) -> bytes | None:
    with suppress(OSError):
        if path.is_file():
            return path.read_bytes()
    return None


@dataclass(slots=True)
class TemporaryVideos:
    """Replace planned video parts with fresh references, and delete only the uploads this attempt owns."""

    client: AsyncOpenAI
    provider: str
    headers: Mapping[str, str]
    _ids: dict[str, str] = field(default_factory=dict, init=False)

    async def _upload(self, video: Video) -> None:
        data = video.content if video.filepath is None else await asyncio.to_thread(_read_video, Path(video.filepath))
        if not data:
            msg = "The video attachment could not be read or is empty"
            raise InvalidRequest(msg, provider=self.provider, rejected_media=frozenset({video.id}))
        mime = video_mime_type(video)
        name = "video" + (mimetypes.guess_extension(mime) or ".mp4")
        try:
            uploaded = await self.client.files.create(
                file=(name, data, mime),
                purpose="user_data",
                expires_after={"anchor": "created_at", "seconds": _MINIMUM_EXPIRY_SECONDS},
                extra_headers=self.headers,
                timeout=60,
            )
        except sdk_failures() as error:
            failure = provider_error(error, provider=self.provider, endpoint=OPENAI_BASE_URL_DEFAULT)
            failure.args = ("OpenAI could not upload the temporary video attachment",)
            failure.rejected_media = frozenset({video.id})
        else:
            self._ids[video.id] = uploaded.id
            return
        # Do not retain any request/response body or upload diagnostics on the SDK exception.
        raise failure

    async def bind(self, upload_parts: Sequence[tuple[dict[str, Any], Video]]) -> None:
        """Fill request-local parts only after admission and request logging have run."""
        if str(self.client.base_url).rstrip("/") != OPENAI_BASE_URL_DEFAULT:
            msg = "Hosted video requires the official OpenAI Files API"
            raise InvalidRequest(
                msg,
                provider=self.provider,
                rejected_media=frozenset(video.id for _, video in upload_parts),
            )
        for part, video in upload_parts:
            if video.id not in self._ids:
                # On cancellation, finish an in-flight upload so its returned ID can still be deleted.
                await run_coroutine_until_complete(self._upload(video))
            part["file_id"] = self._ids[video.id]

    def without_ids(self, failure: ProviderError) -> None:
        """Keep provider rejection wording for fallback without leaking temporary handles."""
        message = str(failure)
        for file_id in self._ids.values():
            message = message.replace(file_id, "[temporary video]")
        failure.args = (message,)

    async def close(self) -> None:
        """Delete our files on all exit paths; the server expiry covers unacknowledged uploads and failed deletes."""

        async def delete_files() -> None:
            for file_id in self._ids.values():
                try:
                    await self.client.files.delete(file_id, extra_headers=self.headers, timeout=5)
                except sdk_failures():
                    logger.warning("openai_temporary_video_delete_failed")

        if self._ids:
            await run_coroutine_until_complete(delete_files())
