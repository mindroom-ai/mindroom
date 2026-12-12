"""Use real SQLite and Matrix delivery helpers against a small homeserver double."""

from __future__ import annotations

from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import AsyncMock

import nio
import pytest

from mindroom.config.main import Config
from mindroom.constants import resolve_runtime_paths
from mindroom.contacts.store import ContactParty, ContactRecord, ContactSide, update_contacts
from mindroom.matrix.client_session import MatrixRoomSendAbortedError, MindRoomAsyncClient
from mindroom.matrix.room_reconciliation import room_state_snapshot_from_events
from mindroom.room_steward import room_poster
from mindroom.sharing import service, store
from mindroom.sharing.matrix_access import MatrixSharingAccess
from mindroom.sharing.models import ItemCreate, ShareRequest, SourceKind
from mindroom.sharing.service import SharingService

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Iterator
    from pathlib import Path
    from typing import Literal

    from mindroom.bot import AgentBot
    from mindroom.constants import RuntimePaths
    from mindroom.matrix.room_reconciliation import RoomStateSnapshot

OWNER = "@alice:localhost"
ALIAS = "@alice_bridge:localhost"
OTHER = "@bob:localhost"
BOT = "@queuebot:localhost"
SOURCE = "!source:localhost"
TARGET = "!target:localhost"
OTHER_TARGET = "!other:localhost"
THREAD = "$thread"
DRAFT = ItemCreate(
    title="Draft @room",
    content_markdown="## Notes\n\nPrivate @bob:localhost",
    source_kind=SourceKind.NOTE,
)
DESTINATION = ShareRequest(target_room_id=TARGET)


@dataclass
class Clock:
    """Control the lease clock without changing the process-wide time module."""

    now: float = 1_800_000_000

    def time(self) -> float:
        """Return the current test timestamp."""
        return self.now


@dataclass
class Matrix:
    """A Matrix bot and homeserver that can lose a response after accepting a transaction."""

    config: Config
    paths: RuntimePaths
    client: Any = field(default_factory=lambda: AsyncMock(spec=MindRoomAsyncClient))
    roster: dict[str, str | None] | None = field(default_factory=lambda: {OWNER: None, BOT: None})
    invitees: tuple[str, ...] = ()
    join_rule: str = "invite"
    history_visibility: str | None = "invited"
    powers: dict[str, object] = field(default_factory=dict)
    creators: tuple[str, ...] = ()
    encryption: dict[str, tuple[str, int] | bool] = field(default_factory=dict)
    state_down: bool = False
    lost_response: bool = False
    refused_status: int | None = None
    running: bool = True
    attempts: list[dict[str, Any]] = field(default_factory=list)
    events: dict[tuple[str, str, str], str] = field(default_factory=dict)
    in_fence: bool = False
    at_admission: Callable[[], None] | None = None
    _authorize_put: Callable[[], bool] | None = None

    def __post_init__(self) -> None:
        """Provide cached joins and explicit live queries, not cached plaintext authority."""
        self.client.rooms = {room: nio.MatrixRoom(room, BOT) for room in (SOURCE, TARGET, OTHER_TARGET)}
        self.client.access_token = "test-login"  # noqa: S105 - simulated Matrix session
        self.client.user_id = BOT
        self.client.device_id = "TESTDEVICE"
        self.client.olm = None
        self.client.scoped_room_send.side_effect = self._scoped_room_send
        self.client.room_get_state_event.side_effect = self._encryption_state_event
        self.client.room_get_state.side_effect = self._room_state
        self.client.joined_members.side_effect = self._joined_members
        self.client.room_send.side_effect = self._room_send

    @property
    def bots(self) -> dict[str, AgentBot]:
        """Publish the bot with the same shape the real poster selector reads."""
        return {
            "queue": cast(
                "AgentBot",
                SimpleNamespace(
                    client=self.client,
                    running=self.running,
                    new_work_admission_fence=self.fence,
                ),
            ),
        }

    def poster(self, room_id: str, sender: tuple[str | None, str] | None = None) -> AgentBot | None:
        """Select only an actual joined bot, matching the sender/device on replay."""
        return room_poster(self.bots, room_id, sender)

    def sharing(self, requester: str = OWNER) -> SharingService:
        """Bind a fresh service so retries prove they reconstruct from the database."""
        return SharingService(
            requester,
            self.config,
            self.paths,
            MatrixSharingAccess(self.paths, self.poster, self.members, self.state),
            current_config=lambda: self.config,
        )

    @asynccontextmanager
    async def fence(self) -> AsyncIterator[None]:
        """Track that deliberate shares never use a poster outside its admission fence."""
        if self.at_admission is not None:
            self.at_admission()
        self.in_fence = True
        try:
            yield
        finally:
            self.in_fence = False

    async def members(self, _room_id: str) -> dict[str, str | None] | None:
        """Return the current roster, possibly unavailable."""
        return self.roster

    def _state_events(self, room_id: str) -> list[dict[str, Any]]:
        events = [
            {
                "type": "m.room.create",
                "state_key": "",
                "sender": BOT,
                "content": {"room_version": "12", "additional_creators": list(self.creators)},
            },
            {"type": "m.room.power_levels", "state_key": "", "content": self.powers},
            {"type": "m.room.join_rules", "state_key": "", "content": {"join_rule": self.join_rule}},
        ]
        if self.history_visibility is not None:
            events.append(
                {
                    "type": "m.room.history_visibility",
                    "state_key": "",
                    "content": {"history_visibility": self.history_visibility},
                },
            )
        for membership, users in (("invite", self.invitees), ("join", self.roster or {})):
            events.extend(
                {"type": "m.room.member", "state_key": user, "content": {"membership": membership}} for user in users
            )
        if self.encryption.get(room_id) is True:
            events.append({"type": "m.room.encryption", "state_key": "", "content": {}})
        return events

    async def state(self, room_id: str) -> RoomStateSnapshot | None:
        """Return a genuine complete-state snapshot, including derived privileged creators."""
        return None if self.state_down else room_state_snapshot_from_events(room_id, self._state_events(room_id))

    async def _room_state(self, room_id: str) -> nio.RoomGetStateResponse | nio.RoomGetStateError:
        if self.state_down or self.roster is None:
            return nio.RoomGetStateError("Could not read room state", "M_FORBIDDEN", room_id=room_id)
        return nio.RoomGetStateResponse(self._state_events(room_id), room_id)

    async def _joined_members(self, room_id: str) -> nio.JoinedMembersResponse | nio.JoinedMembersError:
        if self.roster is None:
            return nio.JoinedMembersError("Could not read room", "M_FORBIDDEN", room_id=room_id)
        return nio.JoinedMembersResponse(
            [nio.RoomMember(user, name, None) for user, name in self.roster.items()],
            room_id,
        )

    async def _encryption_state_event(
        self,
        room_id: str,
        event_type: str,
    ) -> nio.RoomGetStateEventResponse | nio.RoomGetStateEventError:
        assert event_type == "m.room.encryption"
        result = self.encryption.get(room_id, False)
        if result is True:
            return nio.RoomGetStateEventResponse({}, event_type, "", room_id)
        errcode, status = result if isinstance(result, tuple) else ("M_NOT_FOUND", 404)
        error = nio.RoomGetStateEventError("Matrix state read failed", errcode, room_id=room_id)
        error.http_status = status
        return error

    async def _room_send(self, **kwargs: Any) -> nio.RoomSendResponse | nio.RoomSendError:  # noqa: ANN401
        assert self.in_fence
        assert self._authorize_put is not None
        if not self._authorize_put():
            raise MatrixRoomSendAbortedError
        self.attempts.append(kwargs)
        room_id = kwargs["room_id"]
        if self.refused_status is not None:
            error = nio.RoomSendError("Matrix refused send", "M_FORBIDDEN", room_id=room_id)
            error.http_status = self.refused_status
            return error
        identity = (self.client.user_id, self.client.device_id, kwargs["tx_id"])
        event = self.events.setdefault(identity, f"$event_{len(self.events)}")
        if self.lost_response:
            self.lost_response = False
            msg = "Matrix accepted a send but the response was lost"
            raise TimeoutError(msg)
        return nio.RoomSendResponse(event, room_id)

    @contextmanager
    def _scoped_room_send(
        self,
        room_id: str,
        tx_id: str,
        authorize: Callable[[], bool],
        *,
        wire_event_type: str,
    ) -> Iterator[None]:
        assert room_id in self.client.rooms
        assert tx_id
        assert wire_event_type in {"m.room.message", "m.room.encrypted"}
        self._authorize_put = authorize
        try:
            yield
        finally:
            self._authorize_put = None

    def contact_room(self, room_id: str, *, inbound_status: Literal["pending", "active"] | None = None) -> None:
        """Record a room as a contact rather than mocking the sharing guard."""
        record = ContactRecord(
            id="contact",
            status=inbound_status or "active",
            room_id=room_id,
            requester=(
                ContactParty(kind="agent", id="queue", owner=OWNER)
                if inbound_status is None
                else ContactParty(kind="remote_agent", id="@contact:remote.example", owner=None)
            ),
            target=(
                ContactParty(kind="person", id=OTHER, owner=OTHER)
                if inbound_status is None
                else ContactParty(kind="agent", id="other_agent", owner=OTHER)
            ),
            reason="Test contact",
            requester_side=ContactSide(),
            target_side=ContactSide(),
            origin_room_id=SOURCE if inbound_status is None else None,
            origin_thread_id=None,
        )
        update_contacts(self.paths, lambda book: book.contacts.append(record))


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Clock:
    """Use one deterministic clock for the durable lease and delivery deadlines."""
    clock = Clock()
    monkeypatch.setattr(store, "time", clock)
    monkeypatch.setattr(service, "time", clock)
    return clock


@pytest.fixture
def matrix(tmp_path: Path) -> Matrix:
    """Provide a human owner, a bridge alias, another human and a known non-human account."""
    paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        process_env={"MINDROOM_MATRIX_HOMESERVER": "http://localhost"},
    )
    config = Config.model_validate({"authorization": {"aliases": {OWNER: [ALIAS]}}, "bot_accounts": [BOT]})
    return Matrix(config, paths)
