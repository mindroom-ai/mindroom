"""Room settings the runtime keeps a copy of: `reply_mode`, `model`, `thread_mode` and `allowed_models`, set by commands, plugin routes, or a client.

Each setting is the room's `io.mindroom.room_settings` state under its own state key with content `{"value": value}`;
`{}` or no event leaves it unset. Invalid preferences also count as unset, but a malformed allowlist is not an unlock.
The runtime keeps a copy per room and setting,
so checks that cannot wait for the homeserver use it, and the room is read before each of its events is dispatched
unless a read confirmed the copy recently.

One rule keeps each copy: every read and write is numbered when it starts, every write's acknowledgement and every
live event when it arrives, and a result never replaces one numbered after it. So a read that started before a write
took effect, or before a change arrived in sync, changes nothing once that write or change is in. Only a read confirms
the copy. A live event applies at once but stays unconfirmed, since each bot's sync delivers it on its own schedule and
it may be a late copy of an older change; the bot that saw it reads the room again.

Runtimes before a setting stored its override in a file. That override applies while the runtime has no copy, and moves
into the room's state on the first read that finds the room without the setting.
"""

from __future__ import annotations

import asyncio
import hashlib
import itertools
import json
import os
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, cast, get_args
from weakref import WeakValueDictionary

from mindroom.atomic_file import atomic_write_bytes_at
from mindroom.config.agent import RoomReplyMode
from mindroom.file_locks import advisory_file_lock
from mindroom.legacy_room_settings import drop_legacy_room_override, legacy_room_override
from mindroom.logging_config import get_logger
from mindroom.matrix.event_types import ROOM_SETTINGS_EVENT_TYPE
from mindroom.matrix.state_failures import StateFailure, state_failure

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Container, Iterable, Mapping
    from pathlib import Path

    import nio

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.hooks.types import EnrichmentItem

logger = get_logger(__name__)

RoomThreadMode = Literal["thread", "room"]
ROOM_REPLY_MODES: tuple[RoomReplyMode, ...] = get_args(RoomReplyMode)
ROOM_THREAD_MODES: tuple[RoomThreadMode, ...] = get_args(RoomThreadMode)
# A change made while no bot's sync timeline showed it, such as during a sync gap, applies after this long.
_REREAD_AFTER_SECONDS = 600.0
# A turn waits for the read and a command for the write, so a stalled homeserver costs them a few seconds at most.
# It bounds each request: a read that also moves an older runtime's override into the room can take twice as long.
_REQUEST_TIMEOUT_SECONDS = 5.0
ROOM_TEXT_SETTING_MAX_LENGTH = 2000
_order = itertools.count(1)

type _PutState = Callable[..., Awaitable[nio.RoomPutStateResponse | nio.RoomPutStateError | None]]


type _SettingValue = str | tuple[str, ...]


class _Malformed:
    """A state event that exists but does not carry a usable allowlist."""


_MALFORMED = _Malformed()


@dataclass(frozen=True)
class RoomSetting[T: _SettingValue]:
    """One setting: its state key, how a stored value reads, and the file and record field an older runtime kept it in."""

    key: str
    parse: Callable[[object], T | None]
    legacy_filename: str | None = None
    legacy_field: str | None = None


def _one_of[T: str](values: tuple[T, ...]) -> Callable[[object], T | None]:
    return lambda value: cast("T", value) if value in values else None


def _model_reference(value: object) -> str | None:
    return (value.strip() or None) if isinstance(value, str) else None


def _allowed_model_aliases(value: object) -> tuple[str, ...] | None:
    if not isinstance(value, list) or not value:
        return None
    aliases: list[str] = []
    for alias in value:
        if not isinstance(alias, str) or not alias.strip() or "@" in alias:
            return None
        aliases.append(alias)
    return tuple(aliases) if len(aliases) == len(set(aliases)) else None


REPLY_MODE: RoomSetting[RoomReplyMode] = RoomSetting(
    "reply_mode",
    _one_of(ROOM_REPLY_MODES),
    "room_reply_modes.json",
    "mode",
)
# A model reference, `name` or `name@level`, kept whatever it names: whether this runtime configures it is decided
# each time it is used, so a config reload can bring it back.
MODEL: RoomSetting[str] = RoomSetting("model", _model_reference, "room_model_overrides.json", "model")
THREAD_MODE: RoomSetting[RoomThreadMode] = RoomSetting(
    "thread_mode",
    _one_of(ROOM_THREAD_MODES),
    "room_thread_modes.json",
    "mode",
)
ALLOWED_MODELS: RoomSetting[tuple[str, ...]] = RoomSetting("allowed_models", _allowed_model_aliases)
_SETTINGS: tuple[RoomSetting[Any], ...] = (REPLY_MODE, MODEL, THREAD_MODE, ALLOWED_MODELS)


class _Copy(NamedTuple):
    value: _SettingValue | _Malformed | None
    # The number of the read, acknowledgement, or event it came from.
    order: int
    # Successful reads, writes and live events all observe a value, but only a confirmed read saves a reread.
    observed_at: float | None
    confirmed: bool = False
    read_failed: bool = False

    @property
    def recent(self) -> bool:
        return self.observed_at is not None and time.monotonic() - self.observed_at < _REREAD_AFTER_SECONDS


class SettingRead[T: _SettingValue](NamedTuple):
    """What one refresh found: the room's setting, or with ``ok`` False what the runtime knew when the room was unread."""

    ok: bool
    value: T | None
    malformed: bool = False


class AllowedModelsState(NamedTuple):
    """The last observed allowlist, and whether it is malformed or cannot be relied on after a failed read."""

    values: tuple[str, ...] | None
    malformed: bool
    read_failed_unverified: bool


class _RoomModelOverride(NamedTuple):
    """A room's `model` setting: ``active`` when this runtime configures the model it names, else ``stale``."""

    active: str | None
    stale: str | None


type _Key = tuple[Path, str, str]
_known: dict[_Key, _Copy] = {}
_NEVER_READ = _Copy(None, 0, None)
# One setting's writes run one at a time, so an older runtime's override moves into it once and after no newer write.
_writes: WeakValueDictionary[_Key, asyncio.Lock] = WeakValueDictionary()
# Each model setting that names no configured model, which is logged once.
_stale_models_logged: set[_Key] = set()
# The number at which each room's last read before an event failed to read its reply mode.
_event_reads_failed: dict[tuple[Path, str], int] = {}
# What a runtime has tell a room's steward that a read found the room's `thread_mode` changed.
_thread_mode_changed: dict[Path, Callable[[str], object]] = {}


def _key(setting: RoomSetting[Any], runtime_paths: RuntimePaths, room_id: str) -> _Key:
    return (runtime_paths.storage_root, room_id, setting.key)


def _value_from_content[T: _SettingValue](setting: RoomSetting[T], content: object) -> T | _Malformed | None:
    value = setting.parse(content.get("value")) if isinstance(content, dict) else None
    return _MALFORMED if setting is ALLOWED_MODELS and value is None and content != {} else value


def _setting_of(source: Mapping[str, object]) -> RoomSetting[Any] | None:
    if source.get("type") != ROOM_SETTINGS_EVENT_TYPE:
        return None
    return next((setting for setting in _SETTINGS if setting.key == source.get("state_key")), None)


def _history_cutoff_path(runtime_paths: RuntimePaths, room_id: str) -> Path:
    root = runtime_paths.control_state_root or runtime_paths.storage_root / "control_state"
    return root / "thread_export_cutoffs" / f"{hashlib.sha256(room_id.encode()).hexdigest()}.json"


class _RoomHistoryCutoff(NamedTuple):
    timestamp_ms: int
    matrix: bool
    configured: bool


def _read_history_cutoff(path: Path) -> _RoomHistoryCutoff:
    try:
        with path.open(encoding="utf-8") as file:
            return _RoomHistoryCutoff(**json.load(file))
    except FileNotFoundError:
        return _RoomHistoryCutoff(0, matrix=False, configured=False)


def room_history_cutoff_ms(runtime_paths: RuntimePaths, room_id: str) -> int | None:
    """Return the durable exclusion boundary for a room's exports and shared learning."""
    return _read_history_cutoff(_history_cutoff_path(runtime_paths, room_id)).timestamp_ms or None


def observe_room_history_lock(
    runtime_paths: RuntimePaths,
    room_id: str,
    *,
    source: Literal["matrix", "configured"],
    locked: bool,
) -> None:
    """Remember lock entry and exit, including unlock after a restart with no export while locked."""
    path = _history_cutoff_path(runtime_paths, room_id)
    held = _read_history_cutoff(path)
    if (held.matrix if source == "matrix" else held.configured) == locked:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with advisory_file_lock(path.with_suffix(".lock")):
        held = _read_history_cutoff(path)
        updated = _RoomHistoryCutoff(
            max(held.timestamp_ms, time.time_ns() // 1_000_000),
            matrix=locked if source == "matrix" else held.matrix,
            configured=locked if source == "configured" else held.configured,
        )
        directory_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            atomic_write_bytes_at(
                directory_fd,
                path.name,
                json.dumps(updated._asdict()).encode(),
                temp_prefix=".cutoff.",
            )
        finally:
            os.close(directory_fd)


def _take(
    key: _Key,
    value: _SettingValue | _Malformed | None,
    order: int,
    *,
    runtime_paths: RuntimePaths,
    confirmed: bool,
) -> None:
    """Keep a result unless one numbered after it is kept already."""
    known = _known.get(key)
    if known is None or known.order < order:
        if key[2] == ALLOWED_MODELS.key:
            observe_room_history_lock(runtime_paths, key[1], source="matrix", locked=value is not None)
        _known[key] = _Copy(value, order, time.monotonic(), confirmed=confirmed)


def _as_read[T: _SettingValue](
    value: T | _Malformed | None,
    *,
    ok: bool = True,
) -> SettingRead[T]:
    if isinstance(value, _Malformed):
        return SettingRead(ok, None, malformed=True)
    return SettingRead(ok, value)


def _failed_read[T: _SettingValue](
    setting: RoomSetting[T],
    runtime_paths: RuntimePaths,
    room_id: str,
    started: int,
) -> SettingRead[T]:
    key = _key(setting, runtime_paths, room_id)
    known = _known.get(key, _NEVER_READ)
    if setting is ALLOWED_MODELS and known.order < started:
        _known[key] = known._replace(read_failed=True)
    value = (
        _legacy_override(setting, runtime_paths, room_id)
        if known.observed_at is None
        else cast("T | _Malformed | None", known.value)
    )
    return _as_read(value, ok=False)


def _legacy_override[T: _SettingValue](
    setting: RoomSetting[T],
    runtime_paths: RuntimePaths,
    room_id: str,
    *,
    must_read: bool = False,
) -> T | None:
    """Return the override an older runtime stored; with ``must_read``, OSError when its file cannot be read."""
    if setting.legacy_filename is None or setting.legacy_field is None:
        return None
    return setting.parse(
        legacy_room_override(
            runtime_paths,
            room_id,
            setting.legacy_filename,
            setting.legacy_field,
            must_read=must_read,
        ),
    )


def _drop_legacy_override(setting: RoomSetting[Any], runtime_paths: RuntimePaths, room_id: str) -> None:
    """Remove the override the room's state replaced; a file that cannot be rewritten keeps it for a later read."""
    if setting.legacy_filename is None or setting.legacy_field is None:
        return
    try:
        drop_legacy_room_override(runtime_paths, room_id, setting.legacy_filename, setting.legacy_field)
    except OSError:
        logger.warning("room_setting_legacy_override_kept", room_id=room_id, setting=setting.key, exc_info=True)


async def _state_event_content(response: object) -> dict[str, Any] | None:
    """Return the content of the state event a read found, None unless the homeserver answered with the event.

    Only a 200 carries the event. nio decodes a body that is no JSON, such as a proxy's page, as `{}`, which a cleared
    setting is too, so for no content the body itself decides.
    """
    import aiohttp  # noqa: PLC0415 - config reads the copy below without loading the Matrix client
    import nio  # noqa: PLC0415

    if not isinstance(response, nio.RoomGetStateEventResponse):
        return None
    content, transport = response.content, response.transport_response
    if isinstance(transport, aiohttp.ClientResponse):
        if transport.status != 200:
            return None
        if not content:
            try:
                content = json.loads(await transport.text())
            except ValueError:
                return None
    return content if isinstance(content, dict) else None


async def read_room_text_setting(
    client: nio.AsyncClient,
    room_id: str,
    key: str,
    *,
    max_length: int | None = None,
) -> str | None:
    """Read one free-text ``io.mindroom.room_settings`` key from the room; unset or unreadable is None."""
    import nio  # noqa: PLC0415 - config reads the copy above without loading the Matrix client

    try:
        async with asyncio.timeout(_REQUEST_TIMEOUT_SECONDS):
            response = await client.room_get_state_event(room_id, ROOM_SETTINGS_EVENT_TYPE, key)
            content = await _state_event_content(response)
    except Exception:
        logger.warning("room_setting_read_failed", room_id=room_id, setting=key, exc_info=True)
        return None
    if content is not None:
        value = content.get("value")
        if not isinstance(value, str):
            return None
        stripped = value.strip()
        if not stripped:
            return None
        return stripped[:max_length] if max_length is not None else stripped
    if not isinstance(response, nio.RoomGetStateEventError) or state_failure(response) is not StateFailure.MISSING:
        logger.warning("room_setting_read_failed", room_id=room_id, setting=key, error=str(response))
    return None


async def room_instructions_item(
    client: nio.AsyncClient,
    room_id: str,
    config: Config,
) -> EnrichmentItem | None:
    """Build system room instructions when the room sets ``agent_instructions``."""
    from mindroom.hooks.types import EnrichmentItem  # noqa: PLC0415 - config imports this module directly

    instructions = await read_room_text_setting(
        client,
        room_id,
        "agent_instructions",
        max_length=ROOM_TEXT_SETTING_MAX_LENGTH,
    )
    if instructions is None:
        return None
    return EnrichmentItem(
        key="room_instructions",
        minimal_required=True,
        text=config.render_prompt("ROOM_INSTRUCTIONS_TEMPLATE", instructions=instructions),
        cache_policy="stable",
        persist=False,
    )


def on_thread_mode_change(runtime_paths: RuntimePaths, changed: Callable[[str], object]) -> None:
    """Have ``changed`` called with each room whose `thread_mode` a read finds changed, whoever reads it.

    That is a change no bot's sync showed, so nothing republished the mode clients see. A room's first read calls
    nothing: its steward publishes the mode when it starts or joins.
    """
    _thread_mode_changed[runtime_paths.storage_root] = changed


def request_thread_mode_republish(runtime_paths: RuntimePaths, room_id: str) -> None:
    """Have the room's steward republish the thread mode clients see, the way the runtime registered."""
    if (changed := _thread_mode_changed.get(runtime_paths.storage_root)) is not None:
        changed(room_id)


def resolve_room_setting[T: str](setting: RoomSetting[T], runtime_paths: RuntimePaths, room_id: str | None) -> T | None:
    """Return a room's setting as the runtime last knew it, None while unset.

    A room the runtime has not read yet uses the override an older runtime stored for it, if any.
    """
    if room_id is None:
        return None
    known = _known.get(_key(setting, runtime_paths, room_id))
    return _legacy_override(setting, runtime_paths, room_id) if known is None else cast("T | None", known.value)


def classify_room_model(model: str | None, configured_models: Container[str]) -> _RoomModelOverride:
    """Split a room's `model` setting by whether ``configured_models`` has the model it names."""
    return (
        _RoomModelOverride(None, model)
        if model is not None and model not in configured_models
        else _RoomModelOverride(model, None)
    )


def resolve_room_model_override(
    runtime_paths: RuntimePaths,
    room_id: str | None,
    *,
    configured_models: Container[str],
) -> _RoomModelOverride:
    """Classify a room's `model` setting as the runtime last knew it; a model this runtime lacks is ignored."""
    override = classify_room_model(resolve_room_setting(MODEL, runtime_paths, room_id), configured_models)
    if override.stale is not None and room_id is not None:
        seen = (runtime_paths.storage_root, room_id, override.stale)
        if seen not in _stale_models_logged:
            _stale_models_logged.add(seen)
            logger.warning("room_model_setting_ignored", room_id=room_id, model=override.stale)
    return override


def observe_room_settings_event(
    runtime_paths: RuntimePaths,
    room_id: str,
    source: Mapping[str, object],
) -> RoomSetting[Any] | None:
    """Take a live setting event's value, unconfirmed; return the setting it was, which the caller reads again."""
    setting = _setting_of(source)
    if setting is not None:
        value = _value_from_content(setting, source.get("content"))
        _take(_key(setting, runtime_paths, room_id), value, next(_order), runtime_paths=runtime_paths, confirmed=False)
    return setting


async def read_room_state_with_model_lock(
    client: nio.AsyncClient,
    runtime_paths: RuntimePaths,
    room_id: str,
) -> nio.RoomGetStateResponse | nio.RoomGetStateError:
    """Read full state and confirm its lock, without replacing a sync event seen during the read."""
    import nio  # noqa: PLC0415 - config reads the copy without loading the Matrix client

    order = next(_order)
    response = await client.room_get_state(room_id)
    if isinstance(response, nio.RoomGetStateResponse):
        content = next((event.get("content") for event in response.events if _setting_of(event) is ALLOWED_MODELS), {})
        _take(
            _key(ALLOWED_MODELS, runtime_paths, room_id),
            _value_from_content(ALLOWED_MODELS, content),
            order,
            runtime_paths=runtime_paths,
            confirmed=True,
        )
    return response


def seed_room_settings(runtime_paths: RuntimePaths, room_id: str, events: Iterable[Mapping[str, object]]) -> None:
    """Take each setting from a full read of the room's state made for something else, unless it is known already.

    A room without a setting keeps no copy of it, so its first turn reads it and moves any override an older runtime
    stored, which applies until then. A setting the room has replaces that override, which leaves the file.
    """
    for source in events:
        setting = _setting_of(source)
        if setting is None:
            continue
        key = _key(setting, runtime_paths, room_id)
        if _known.get(key, _NEVER_READ).observed_at is None:
            _take(
                key,
                _value_from_content(setting, source.get("content")),
                next(_order),
                runtime_paths=runtime_paths,
                confirmed=True,
            )
        _drop_legacy_override(setting, runtime_paths, room_id)


def _noting_no_writer(put_state: _PutState, no_writer: list[bool]) -> _PutState:
    """Return ``put_state`` noting each None it answers: no steward to write as yet, not the room refusing the write."""

    async def put(*args: Any, **kwargs: Any) -> nio.RoomPutStateResponse | nio.RoomPutStateError | None:  # noqa: ANN401
        response = await put_state(*args, **kwargs)
        no_writer.append(response is None)
        return response

    return put


async def refresh_room_setting[T: _SettingValue](  # noqa: PLR0911 - one outcome per answer the room and the file give
    setting: RoomSetting[T],
    client: nio.AsyncClient,
    runtime_paths: RuntimePaths,
    room_id: str,
    *,
    force: bool = False,
    put_state: _PutState | None,
) -> SettingRead[T]:
    """Read one of the room's settings unless a read confirmed the copy recently, and return what it found.

    ``force`` reads it whatever the copy's age. A caller deciding now uses the result, not the copy, which a later
    event may already have changed. A failed read keeps the copy. ``put_state``, the room steward's, writes an older
    runtime's override into a room without the setting; the read a write ends with passes None and moves nothing.
    ``client`` must be in the room: one that left is answered with the room's state as it left it.

    The move is a read, then a write, and the room has no way to refuse the write over a newer setting: one that a
    client other than this runtime sets between the two is overwritten.
    """
    import nio  # noqa: PLC0415 - config reads the copy above without loading the Matrix client

    key = _key(setting, runtime_paths, room_id)
    known = _known.get(key)
    if not force and known is not None and known.confirmed and known.recent:
        return _as_read(cast("T | _Malformed | None", known.value))
    # Whether an older runtime's override is there for this read to move, should the room have no setting.
    moves = put_state is not None and _legacy_override(setting, runtime_paths, room_id) is not None
    no_writer: list[bool] = []
    started = next(_order)
    try:
        async with asyncio.timeout(_REQUEST_TIMEOUT_SECONDS):
            response = await client.room_get_state_event(room_id, ROOM_SETTINGS_EVENT_TYPE, setting.key)
            content = await _state_event_content(response)
    except Exception:
        logger.warning("room_setting_read_failed", room_id=room_id, setting=setting.key, exc_info=True)
        return _failed_read(setting, runtime_paths, room_id, started)
    # Only a read the homeserver answered with the event counts: a failed one keeps the copy and the override.
    if content is not None:
        value = _value_from_content(setting, content)
    elif isinstance(response, nio.RoomGetStateEventError) and state_failure(response) is StateFailure.MISSING:
        # A room without the setting takes the override an older runtime stored on disk, which then leaves the file.
        # While the room refuses the write, the stored override still applies and the next read tries again.
        try:
            value = _legacy_override(setting, runtime_paths, room_id, must_read=True)
        except OSError:
            # A file that cannot be read is not a room without an override: the copy stays, and the next read retries.
            logger.warning("room_setting_legacy_override_unread", room_id=room_id, setting=setting.key, exc_info=True)
            return _failed_read(setting, runtime_paths, room_id, started)
        move = None if value is None or put_state is None else write_room_setting
        put = put_state and _noting_no_writer(put_state, no_writer)
        if move and await move(setting, client, runtime_paths, room_id, value, put_state=put, moves_read=started):
            return SettingRead(ok=True, value=value)
        # A write or another read's move that the room took meanwhile is its setting, not the override this read had
        # to move. With none to move, the caller decides by what its own read found, and the copy keeps the newer.
        newer = _known.get(key, _NEVER_READ)
        if (move or moves) and newer.order > started:
            return _as_read(cast("T | _Malformed | None", newer.value))
    else:
        logger.warning("room_setting_read_failed", room_id=room_id, setting=setting.key, error=str(response))
        return _failed_read(setting, runtime_paths, room_id, started)
    held = _known.get(key)
    # An override this read could not try to move, for want of a writer, is not the room's setting: the next read
    # that has a writer moves it.
    has_writer = put_state is not None and not any(no_writer)
    _take(
        key,
        value,
        started,
        runtime_paths=runtime_paths,
        confirmed=content is not None or value is None or has_writer,
    )
    if content is not None:
        # The room's own event, even an empty one, decides over the override an older runtime stored.
        _drop_legacy_override(setting, runtime_paths, room_id)
    if setting is THREAD_MODE and held is not None and held.order < started and held.value != value:
        request_thread_mode_republish(runtime_paths, room_id)
    return _as_read(value)


def cached_allowed_models_state(runtime_paths: RuntimePaths, room_id: str) -> AllowedModelsState:
    """Return the cached lock state without mistaking stale, unreadable or malformed state for an unlock."""
    known = _known.get(_key(ALLOWED_MODELS, runtime_paths, room_id), _NEVER_READ)
    return AllowedModelsState(
        known.value if isinstance(known.value, tuple) else None,
        isinstance(known.value, _Malformed),
        known.read_failed and not known.recent,
    )


def allowed_models_state_recent(runtime_paths: RuntimePaths, room_id: str) -> bool:
    """Whether a recent observation is safe for shared readers, which never trust an unlock after a failed read."""
    known = _known.get(_key(ALLOWED_MODELS, runtime_paths, room_id), _NEVER_READ)
    return known.recent and not (known.read_failed and known.value is None)


async def refresh_allowed_models(
    client: nio.AsyncClient,
    runtime_paths: RuntimePaths,
    room_id: str,
    *,
    force: bool = False,
) -> AllowedModelsState:
    """Refresh the allowlist and return the current copy, including newer live events that won the race."""
    await refresh_room_setting(ALLOWED_MODELS, client, runtime_paths, room_id, force=force, put_state=None)
    return cached_allowed_models_state(runtime_paths, room_id)


async def refresh_room_settings(
    client: nio.AsyncClient,
    runtime_paths: RuntimePaths,
    room_id: str,
    *,
    put_state: _PutState | None,
) -> SettingRead[RoomReplyMode]:
    """Refresh every setting a turn uses, at once, and return what the reply mode's read found.

    Every event of a room that uses a setting is dispatched after this, so nothing it decides by the runtime's copy,
    such as its conversation, an edit's scope or its model, is decided before the room was read: not after a restart,
    when the runtime has no copy, and not by a copy no read confirmed recently. Each read gives up after a few
    seconds, and the event then goes on by what the runtime knew. Its turn does not wait for such a room again.
    """

    async def reply_mode() -> SettingRead[RoomReplyMode]:
        read = await refresh_room_setting(REPLY_MODE, client, runtime_paths, room_id, put_state=put_state)
        if not read.ok:
            # Numbered as it fails, not when the other settings are read, so what arrives meanwhile counts as newer.
            _event_reads_failed[runtime_paths.storage_root, room_id] = next(_order)
        return read

    found, *_ = await asyncio.gather(
        reply_mode(),
        *(
            refresh_room_setting(setting, client, runtime_paths, room_id, put_state=put_state)
            for setting in _SETTINGS
            if setting is not REPLY_MODE
        ),
    )
    return found


def event_read_failed(runtime_paths: RuntimePaths, room_id: str) -> bool:
    """Return whether the read before the room's latest event failed and the copy holds no newer reply mode.

    The turn of such an event decides by the copy and does not wait for the room again. Any other turn reads the
    reply mode, which costs nothing while the copy is confirmed, so it never decides by a result older than the copy.
    """
    failed = _event_reads_failed.get((runtime_paths.storage_root, room_id), 0)
    return _known.get(_key(REPLY_MODE, runtime_paths, room_id), _NEVER_READ).order < failed


async def write_room_setting[T: _SettingValue](
    setting: RoomSetting[T],
    client: nio.AsyncClient,
    runtime_paths: RuntimePaths,
    room_id: str,
    value: T | None,
    *,
    put_state: _PutState | None = None,
    moves_read: int | None = None,
) -> bool | None:
    """Set one of the room's settings, or clear it given None, and return whether the room took it.

    It is written as ``client``, or through ``put_state``, the room steward's, for a client that only answers. None
    means refused: no steward, or the writer lacks the power, which only moderator rights can fix.
    The room's acknowledgement is the newest the runtime knows, unconfirmed, unless something arrived while the write
    was pending: then which is newer is unknown, so reads started before the acknowledgement change nothing and the
    room is read again. ``moves_read`` numbers the read that moves an older runtime's override: once its turn comes,
    it writes nothing if the override left the file or the runtime knows a newer result.
    """
    import nio  # noqa: PLC0415 - config reads the copy above without loading the Matrix client

    key = _key(setting, runtime_paths, room_id)
    async with _writes.setdefault(key, asyncio.Lock()):
        if moves_read is not None and (
            _legacy_override(setting, runtime_paths, room_id) != value
            or _known.get(key, _NEVER_READ).order > moves_read
        ):
            return False
        started = next(_order)
        content = {} if value is None else {"value": list(value) if isinstance(value, tuple) else value}
        try:
            async with asyncio.timeout(_REQUEST_TIMEOUT_SECONDS):
                write = put_state or client.room_put_state
                response = await write(room_id, ROOM_SETTINGS_EVENT_TYPE, content, state_key=setting.key)
        except Exception:
            logger.warning("room_setting_write_failed", room_id=room_id, setting=setting.key, exc_info=True)
            return False
        if not isinstance(response, nio.RoomPutStateResponse):
            refused = response is None or (
                isinstance(response, nio.RoomPutStateError) and state_failure(response) is StateFailure.REFUSED
            )
            # A refusal is the room's rule, which a command's answer names; any other failure is worth a warning.
            log = logger.debug if refused else logger.warning
            log("room_setting_write_failed", room_id=room_id, setting=setting.key, error=str(response))
            return None if refused else False
        known = _known.get(key)
        if known is None or known.order < started:
            _take(
                key,
                _value_from_content(setting, content),
                next(_order),
                runtime_paths=runtime_paths,
                confirmed=False,
            )
        else:
            _known[key] = known._replace(order=next(_order), confirmed=False)
            await refresh_room_setting(setting, client, runtime_paths, room_id, force=True, put_state=None)
        # The room now has the setting, so the override an older runtime stored never applies again.
        _drop_legacy_override(setting, runtime_paths, room_id)
        return True
