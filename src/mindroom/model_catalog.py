"""Allowlisted model catalog and bounded Matrix raster icon publication."""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import warnings
from collections import OrderedDict
from itertools import batched
from pathlib import Path
from typing import TYPE_CHECKING, NotRequired, TypedDict
from urllib.parse import urlsplit

import nio

from mindroom.logging_config import get_logger
from mindroom.matrix_identifiers import valid_matrix_server_name

if TYPE_CHECKING:
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths

__all__ = [
    "ModelCatalog",
    "ModelCatalogEntry",
]

_MAX_ICON_BYTES = 1024 * 1024
_MAX_CACHE_ENTRIES = 256
_ICON_BATCH_SIZE = 8
_RASTER_TYPES = {"PNG": "image/png", "JPEG": "image/jpeg", "WEBP": "image/webp", "GIF": "image/gif"}
logger = get_logger(__name__)


class ModelCatalogEntry(TypedDict):
    """Allowlisted JSON fields published for one configured model."""

    key: str
    display_name: str
    provider: str
    id: str
    icon_url: NotRequired[str]
    reasoning_levels: NotRequired[list[str]]
    reasoning_default: NotRequired[str]


def _matrix_uri(value: str) -> bool:
    try:
        uri = urlsplit(value)
        return (
            uri.scheme == "mxc"
            and valid_matrix_server_name(uri.netloc)
            and uri.path.startswith("/")
            and uri.path.count("/") == 1
            and len(uri.path) > 1
            and not uri.query
            and not uri.fragment
            and not any(char.isspace() for char in value)
        )
    except ValueError:
        return False


def _read_raster(path: Path, config_dir: Path, *, upload_icons: bool) -> tuple[bytes, str | None] | None:
    """Read bounded bytes and verify the raster only when it could be uploaded."""
    # Pillow can import NumPy; defer it to requested icon work off the event loop.
    from PIL import Image, UnidentifiedImageError  # noqa: PLC0415

    try:
        directory = config_dir.resolve()
        path = path.resolve()
        if not path.is_relative_to(directory) or not path.is_file():
            return None
        with path.open("rb") as handle:
            data = handle.read(_MAX_ICON_BYTES + 1)
        if len(data) > _MAX_ICON_BYTES:
            return None
        if not upload_icons:
            return data, None  # A digest match can reuse an already verified upload.
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as image:
                mime = _RASTER_TYPES.get(image.format or "")
                if mime is None:
                    return None
                image.verify()
            # verify() is a no-op for some decoders; load pixels as well.
            with Image.open(io.BytesIO(data)) as image:
                image.load()
    except (
        OSError,
        RuntimeError,
        ValueError,
        SyntaxError,
        UnidentifiedImageError,
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
    ):
        return None
    return data, mime


def _prepare_icon_batch(
    config_dir: Path,
    values: tuple[str, ...],
    *,
    upload_icons: bool,
) -> dict[str, tuple[bytes, str | None, str]]:
    prepared: dict[str, tuple[bytes, str | None, str]] = {}
    for value in values:
        if raster := _read_raster(config_dir / value, config_dir, upload_icons=upload_icons):
            data, mime = raster
            prepared[value] = (data, mime, hashlib.sha256(data).hexdigest())
    return prepared


class ModelCatalog:
    """Own icon upload serialization and cache for one runtime Matrix client."""

    def __init__(self, *, client: nio.AsyncClient, runtime_paths: RuntimePaths) -> None:
        self._client = client
        self._config_dir = runtime_paths.config_path.parent
        self._uploads: OrderedDict[str, str] = OrderedDict()
        self._upload_lock = asyncio.Lock()

    async def _upload_icon(self, data: bytes, mime: str, digest: str, key: str) -> str | None:
        async with self._upload_lock:
            if digest in self._uploads:
                self._uploads.move_to_end(digest)
                return self._uploads[digest]
            with io.BytesIO(data) as stream:
                response, _ = await self._client.upload(
                    stream,
                    content_type=mime,
                    filename="model-icon",
                    filesize=len(data),
                )
            if not isinstance(response, nio.UploadResponse) or not _matrix_uri(response.content_uri):
                logger.warning("model_catalog_icon_upload_failed", model=key)
                return None
            self._uploads[digest] = response.content_uri
            if len(self._uploads) > _MAX_CACHE_ENTRIES:
                self._uploads.popitem(last=False)
            return response.content_uri

    async def _resolve_local_icons(self, icons: dict[str, list[ModelCatalogEntry]], *, upload_icons: bool) -> None:
        # Re-read current bytes each time, but bound the payloads waiting for upload.
        for batch in batched(icons, _ICON_BATCH_SIZE, strict=False):
            prepared = await asyncio.to_thread(_prepare_icon_batch, self._config_dir, batch, upload_icons=upload_icons)
            for value in batch:
                entries = icons[value]
                key = entries[0]["key"]
                if (raster := prepared.pop(value, None)) is None:
                    logger.warning("model_catalog_icon_unavailable", model=key)
                    continue
                data, mime, digest = raster
                uri = self._uploads.get(digest) if mime is None else await self._upload_icon(data, mime, digest, key)
                if uri is not None:
                    for entry in entries:
                        entry["icon_url"] = uri

    async def snapshot(self, config: Config, *, upload_icons: bool = True) -> tuple[list[ModelCatalogEntry], str]:
        """Build the catalog with Matrix icon URIs, optionally uploading missing local icons."""
        entries: list[ModelCatalogEntry] = []
        entries_by_icon: dict[str, list[ModelCatalogEntry]] = {}
        for key, model in sorted(config.models.items()):
            entry: ModelCatalogEntry = {
                "key": key,
                "display_name": model.display_name or key,
                "provider": model.provider,
                "id": model.id,
            }
            if icon := model.icon:
                if _matrix_uri(icon):
                    entry["icon_url"] = icon
                # Never fetch network URLs or expose a configured filesystem path.
                elif "://" in icon or Path(icon).is_absolute():
                    logger.warning("model_catalog_icon_unavailable", model=key)
                elif upload_icons or self._uploads:
                    entries_by_icon.setdefault(icon, []).append(entry)
            if model.reasoning is not None:
                entry["reasoning_levels"] = list(model.reasoning.levels)
                entry["reasoning_default"] = model.reasoning.default
            entries.append(entry)
        await self._resolve_local_icons(entries_by_icon, upload_icons=upload_icons)
        serialized = json.dumps(entries, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        return entries, hashlib.sha256(serialized).hexdigest()
