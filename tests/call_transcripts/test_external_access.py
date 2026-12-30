"""External destination checks with a synthetic room and durable call snapshot."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import pytest

from mindroom.call_transcripts.access import CallRefusedError, ExternalRoom
from mindroom.call_transcripts.external_access import ExternalAccess
from mindroom.call_transcripts.store import StoredCall

ROOM = "!room:example.org"
RECORDER = "@alice:example.org"
ASSISTANT = "@assistant:example.org"


@dataclass
class AccessState:
    """Room proof and durable state can change independently of a caller's snapshot."""

    call: StoredCall
    snapshot: ExternalRoom | None = field(default_factory=lambda: ExternalRoom(joined=True, personal=True))
    assistant: str = ASSISTANT
    reads: int = 0
    revocations: int = 0

    async def external_room(self, room_id: str, user_id: str, *, viewer_id: str | None = None) -> ExternalRoom | None:
        """Read synthetic room state for the pinned recorder."""
        assert (room_id, user_id, viewer_id) == (ROOM, RECORDER, None)
        return self.snapshot

    async def private_assistant(self, room_id: str, owner_user_id: str, _expected_assistant: str | None, /) -> str:
        """Read the current verified assistant."""
        assert (room_id, owner_user_id) == (ROOM, RECORDER)
        return self.assistant

    async def fresh(self, call_id: str) -> StoredCall:
        """Return the durable call, not its earlier snapshot."""
        assert call_id == self.call.id
        self.reads += 1
        return self.call

    async def revoke(self, call: StoredCall) -> None:
        """Record confirmed access loss."""
        assert call == self.call
        self.revocations += 1
        self.call = replace(self.call, privacy_revoked=True)


@pytest.fixture
def stopped_call() -> StoredCall:
    """An ended private capture whose transcript still needs to be sent."""
    return StoredCall(
        id="call",
        room_id=ROOM,
        started_at=1,
        ended_at=10,
        row_event_id="$row",
        retry_at=None,
        notes_failures=0,
        transcript_done_at=None,
        transcript_event_id=None,
        row_edit="ended",
        paused_since=None,
        paused_by=None,
        source_kind="external",
        owner_user_id=RECORDER,
        private_assistant_user_id=ASSISTANT,
    )


@pytest.mark.asyncio
async def test_unavailable_does_not_revoke(stopped_call: StoredCall) -> None:
    """An unreadable room fails closed without undoing consent durably."""
    state = AccessState(stopped_call, snapshot=None)
    access = ExternalAccess(state, fresh=state.fresh, revoke=state.revoke)
    with pytest.raises(CallRefusedError) as refused:
        await access.require(stopped_call)
    assert refused.value.code == "unavailable"
    assert state.revocations == 0


@pytest.mark.asyncio
async def test_changed_audience_revokes_and_refuses(stopped_call: StoredCall) -> None:
    """A replacement assistant cannot inherit consent, even after Stop."""
    state = AccessState(stopped_call, assistant="@other:example.org")
    access = ExternalAccess(state, fresh=state.fresh, revoke=state.revoke)
    with pytest.raises(CallRefusedError) as refused:
        await access.require(stopped_call)
    assert refused.value.code == "forbidden"
    assert state.revocations == 1
    assert state.call.privacy_revoked


@pytest.mark.asyncio
async def test_send_check_reloads_and_refuses_after_revoke(stopped_call: StoredCall) -> None:
    """The same send callback must not trust its old snapshot at either boundary."""
    state = AccessState(stopped_call)
    access = ExternalAccess(state, fresh=state.fresh, revoke=state.revoke)
    validate_send = access.send_check(stopped_call, transcript=True)
    assert validate_send is not None
    await validate_send()
    state.call = replace(stopped_call, privacy_revoked=True)
    with pytest.raises(CallRefusedError) as refused:
        await validate_send()
    assert refused.value.code == "not-found"
    assert state.reads == 2
