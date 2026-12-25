"""Direct client-session routes for Find anything status and bounded query and document embeddings.

The routes are not exposed over Matrix HTTP.
"""

from __future__ import annotations

import asyncio
import base64
import math
import struct
import time
from collections import Counter, OrderedDict, deque
from contextlib import contextmanager
from typing import TYPE_CHECKING, Annotated

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.requests import ClientDisconnect

from mindroom.ai_policy import AIPolicyError, require_embedder_allowed
from mindroom.api.app_state import app_state
from mindroom.api.client_sessions import presented_session
from mindroom.api.composer_access import authorize_composer_user
from mindroom.api.config_lifecycle import rebind_current_request_snapshot
from mindroom.embeddings.base import EmbeddingPurpose  # noqa: TC001 - Pydantic resolves the type
from mindroom.embeddings.errors import EmbedderRequestError
from mindroom.embeddings.factory import PreparedRecallEmbedder, prepare_recall_embedder
from mindroom.logging_config import get_logger
from mindroom.origins import allowed_client_origins
from mindroom.requester_identity import canonical_human_requester_id
from mindroom.runtime_env_policy import COMPUTER_ALLOWED_ORIGINS_ENV

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from mindroom.api.config_lifecycle import ApiSnapshot
    from mindroom.config.main import Config

__all__ = ["RecallLimiter", "router"]

_MAX_TEXTS = 16
_MAX_CHARS = 2000
_MAX_REQUEST_BYTES = 131072
_MAX_RESPONSE_BYTES = 262144
_BODY_TIMEOUT_SECONDS = 15.0
_EMBED_TIMEOUT_SECONDS = 25.0
_UNAVAILABLE = "Meaning search is unavailable."
_DENIED = "Meaning search is not permitted on this MindRoom."
_DISABLED = "Meaning search is disabled on this MindRoom."
_TOO_LARGE = "Meaning search request or response exceeds the size limit."
_INVALID = "Invalid meaning search request."
_RATE_WINDOW_SECONDS = 60
_CONCURRENCY_RETRY_SECONDS = 2
_RATE_BUDGET: dict[EmbeddingPurpose, int] = {"query": 60, "document": 600}

logger = get_logger(__name__)
router = APIRouter(prefix="/api/recall/v1", tags=["recall"])


class _EmbedRequest(BaseModel):
    # Pydantic otherwise keeps short submitted strings in a process-wide cache.
    model_config = ConfigDict(extra="forbid", strict=True, cache_strings=False)

    purpose: EmbeddingPurpose
    texts: list[Annotated[str, Field(min_length=1, max_length=_MAX_CHARS)]] = Field(min_length=1, max_length=_MAX_TEXTS)
    expected_signature: str = Field(alias="expectedSignature", min_length=1, max_length=256)


def _throttled(seconds: int) -> HTTPException:
    return HTTPException(429, "Meaning search is throttled.", headers={"Retry-After": str(seconds)})


class RecallLimiter:
    """App-scoped inference slots and separate sliding windows for query and document work."""

    def __init__(self, *, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._active: Counter[str] = Counter()
        self._total = 0
        self._documents: set[str] = set()
        self._history: OrderedDict[tuple[str, EmbeddingPurpose], deque[tuple[float, int]]] = OrderedDict()

    def _charge(self, user_id: str, purpose: EmbeddingPurpose, count: int) -> None:
        now = self._clock()
        cutoff = now - _RATE_WINDOW_SECONDS
        while self._history and next(iter(self._history.values()))[-1][0] <= cutoff:
            self._history.popitem(last=False)
        key = (user_id, purpose)
        entries = self._history.setdefault(key, deque())
        while entries and entries[0][0] <= cutoff:
            entries.popleft()
        excess = sum(used for _, used in entries) + count - _RATE_BUDGET[purpose]
        if excess > 0:
            for timestamp, used in entries:
                excess -= used
                if excess <= 0:
                    raise _throttled(max(1, math.ceil(timestamp - cutoff)))
        entries.append((now, count))
        self._history.move_to_end(key)

    @contextmanager
    def slot(self, user_id: str, purpose: EmbeddingPurpose, count: int) -> Iterator[None]:
        """Refuse instead of queuing; keep at least one of the eight slots available to queries, not documents."""
        document = purpose == "document"
        if (
            self._active[user_id] >= 2
            or self._total >= 8
            or (document and (user_id in self._documents or len(self._documents) >= 7))
        ):
            raise _throttled(_CONCURRENCY_RETRY_SECONDS)
        self._charge(user_id, purpose, count)
        self._active[user_id] += 1
        self._total += 1
        if document:
            self._documents.add(user_id)
        try:
            yield
        finally:
            if document:
                self._documents.remove(user_id)
            self._total -= 1
            self._active[user_id] -= 1
            if not self._active[user_id]:
                del self._active[user_id]


async def _admit(request: Request, room_id: str | None) -> tuple[ApiSnapshot, Config, str]:
    """Authorize the presented user against live config, then return their canonical human ID."""
    user_id = presented_session(request).user_id
    for _ in range(2):
        snapshot = rebind_current_request_snapshot(request)
        config = snapshot.runtime_config
        if config is None:
            raise HTTPException(503, _UNAVAILABLE)
        origin = request.headers.get("origin")
        if origin is not None and origin not in allowed_client_origins(
            snapshot.runtime_paths,
            COMPUTER_ALLOWED_ORIGINS_ENV,
        ):
            raise HTTPException(403, _DENIED)
        try:
            await authorize_composer_user(request, user_id, snapshot, config, room_id=room_id)
        except HTTPException as exc:
            raise HTTPException(exc.status_code, _DENIED if exc.status_code == 403 else _UNAVAILABLE) from None
        if rebind_current_request_snapshot(request).runtime_config is config:
            presented_session(request)  # It could expire or be revoked during a room membership read.
            requester_id = canonical_human_requester_id(user_id, config, snapshot.runtime_paths)
            if requester_id is None:
                raise HTTPException(403, _DENIED)
            return snapshot, config, requester_id
    raise HTTPException(503, _UNAVAILABLE)


def _prepare(config: Config, snapshot: ApiSnapshot) -> PreparedRecallEmbedder:
    prepared = prepare_recall_embedder(config, snapshot.runtime_paths)
    if prepared is None:
        raise HTTPException(503, _UNAVAILABLE)
    return prepared


def _require_enabled(config: Config) -> None:
    if not config.recall.enabled:
        raise HTTPException(404, _DISABLED)
    try:
        require_embedder_allowed(config)
    except AIPolicyError:
        raise HTTPException(403, _DENIED) from None


async def _read_body(request: Request) -> _EmbedRequest:
    if request.headers.get("content-type", "").split(";", 1)[0].strip().lower() != "application/json":
        raise HTTPException(400, _INVALID)
    declared = request.headers.get("content-length", "").lstrip("0")
    limit = str(_MAX_REQUEST_BYTES)
    if declared.isascii() and declared.isdecimal() and (len(declared), declared) > (len(limit), limit):
        raise HTTPException(413, _TOO_LARGE)
    raw = bytearray()
    try:
        async with asyncio.timeout(_BODY_TIMEOUT_SECONDS):
            async for chunk in request.stream():
                if len(raw) + len(chunk) > _MAX_REQUEST_BYTES:
                    raise HTTPException(413, _TOO_LARGE)
                raw.extend(chunk)
        body = _EmbedRequest.model_validate_json(raw)
    except (ValidationError, TimeoutError, ClientDisconnect):
        raise HTTPException(400, _INVALID) from None
    if (body.purpose == "query" and len(body.texts) != 1) or any(not text.strip() for text in body.texts):
        raise HTTPException(400, _INVALID)
    return body


async def _expire_on_disconnect(request: Request, deadline: asyncio.Timeout) -> None:
    """End inference early when the client hangs up after sending the body."""
    while (await request.receive())["type"] != "http.disconnect":
        pass
    if not deadline.expired():
        deadline.reschedule(asyncio.get_running_loop().time())


def _wire_body(signature: str, dimensions: int, vectors: list[str]) -> dict[str, object]:
    return {"signature": signature, "dimensions": dimensions, "vectors": vectors}


def _wire_size(signature: str, width: int, count: int) -> int:
    envelope = len(JSONResponse(_wire_body(signature, width, [])).body)
    return envelope + count * (4 * ((4 * width + 2) // 3) + 2) + count - 1


def _encode_vectors(prepared: PreparedRecallEmbedder, vectors: list[list[float]], count: int) -> JSONResponse:
    if len(vectors) != count:
        raise HTTPException(503, _UNAVAILABLE)
    width = len(vectors[0])
    if not width or (prepared.dimensions is not None and prepared.dimensions != width):
        raise HTTPException(503, _UNAVAILABLE)
    if _wire_size(prepared.signature, width, count) > _MAX_RESPONSE_BYTES:
        raise HTTPException(413, _TOO_LARGE)
    encoded: list[str] = []
    layout = f"<{width}f"
    for vector in vectors:
        if len(vector) != width or not all(math.isfinite(value) for value in vector):
            raise HTTPException(503, _UNAVAILABLE)
        try:
            packed = struct.pack(layout, *vector)
        except (OverflowError, struct.error):
            raise HTTPException(503, _UNAVAILABLE) from None
        if not any(struct.unpack(layout, packed)):
            raise HTTPException(503, _UNAVAILABLE)
        encoded.append(base64.b64encode(packed).decode("ascii"))
    return JSONResponse(_wire_body(prepared.signature, width, encoded))


@router.get("/status")
async def _status(request: Request, room_id: str | None = None) -> dict[str, object]:
    """Advertise only the public identity and bounds, without initializing a client or sending text."""
    snapshot, config, _ = await _admit(request, room_id)
    if not config.recall.enabled:
        return {"enabled": False}
    try:
        prepared = _prepare(config, snapshot)
    except AIPolicyError:
        return {"enabled": False}
    return {
        "enabled": True,
        "provider": prepared.provider,
        "model": prepared.model,
        "tags": prepared.tags,
        "dimensions": prepared.dimensions,
        "signature": prepared.signature,
        "maxTextsPerRequest": _MAX_TEXTS,
        "maxCharsPerText": _MAX_CHARS,
        "maxRequestBytes": _MAX_REQUEST_BYTES,
        "maxResponseBytes": _MAX_RESPONSE_BYTES,
    }


@router.post("/embed")
async def _embed(request: Request, room_id: str | None = None) -> JSONResponse:
    """Embed only the bounded, supplied texts at the destination the client accepted."""
    _, config, _ = await _admit(request, room_id)
    _require_enabled(config)
    body = await _read_body(request)
    snapshot, config, requester_id = await _admit(request, room_id)
    _require_enabled(config)
    prepared = _prepare(config, snapshot)
    if prepared.signature != body.expected_signature:
        raise HTTPException(409, "Meaning search destination changed.")
    count = len(body.texts)
    if (
        prepared.dimensions is not None
        and _wire_size(prepared.signature, prepared.dimensions, count) > _MAX_RESPONSE_BYTES
    ):
        raise HTTPException(413, _TOO_LARGE)

    state = app_state(request.app)
    if state.recall_limiter is None:
        state.recall_limiter = RecallLimiter()
    disconnected = False
    try:
        with state.recall_limiter.slot(requester_id, body.purpose, count):
            client = prepared.create_embedder()
            async with asyncio.timeout(_EMBED_TIMEOUT_SECONDS) as deadline:
                watcher = asyncio.create_task(_expire_on_disconnect(request, deadline))
                try:
                    vectors = await client.aembed(body.texts, purpose=body.purpose)
                finally:
                    # The watcher returns normally only after receiving a disconnect.
                    disconnected = watcher.done() and not watcher.cancelled() and watcher.exception() is None
                    watcher.cancel()
                    await asyncio.gather(watcher, return_exceptions=True)
    except TimeoutError:
        if not disconnected:
            logger.warning("recall_embedding_failed", error_kind="timeout", text_count=count)
        raise HTTPException(503, _UNAVAILABLE) from None
    except EmbedderRequestError as exc:
        if not disconnected:
            logger.warning("recall_embedding_failed", error_kind=exc.kind, text_count=count)
        retry = exc.retry_after_seconds
        seconds = max(1, math.ceil(retry)) if retry is not None and math.isfinite(retry) else None
        if exc.kind == "rate_limit":
            raise _throttled(seconds or _CONCURRENCY_RETRY_SECONDS) from None
        headers = {"Retry-After": str(seconds)} if seconds is not None else None
        raise HTTPException(503, _UNAVAILABLE, headers=headers) from None
    return _encode_vectors(prepared, vectors, count)
