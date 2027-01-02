"""External recording eligibility and fresh, durable revocation checks."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Protocol

from mindroom.call_transcripts import access
from mindroom.call_transcripts.access import CallRefusedError

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from mindroom.call_transcripts.access import ExternalRoom
    from mindroom.call_transcripts.store import StoredCall

__all__ = ["ExternalAccess", "ExternalRoomReader"]


class ExternalRoomReader(Protocol):
    """Read only the state needed to verify an external recording destination."""

    async def external_room(self, room_id: str, user_id: str, *, viewer_id: str | None = None) -> ExternalRoom | None:
        """Read fresh admission state; None when the room cannot be checked."""
        ...

    def private_assistant(
        self,
        room_id: str,
        owner_user_id: str,
        expected_assistant: str | None,
        /,
    ) -> Awaitable[str | None]:
        """Verify private access; only an admitted call supplies its previously verified assistant."""
        ...


class ExternalAccess:
    """Check pinned consent and durable access; leave state changes to the call lifecycle owner."""

    def __init__(
        self,
        room: ExternalRoomReader,
        *,
        fresh: Callable[[str], Awaitable[StoredCall]],
        revoke: Callable[[StoredCall], Awaitable[None]],
    ) -> None:
        self._room = room
        self._fresh = fresh
        self._revoke = revoke

    async def verify(
        self,
        room_id: str,
        user_id: str,
        *,
        personal_only: bool | None = None,
    ) -> str | None:
        """Verify an explicit destination and return its assistant only for a private audience."""
        evidence = await self._room.external_room(room_id, user_id)
        return await self._verify(room_id, user_id, evidence, personal_only=personal_only)

    async def _verify(
        self,
        room_id: str,
        user_id: str,
        evidence: ExternalRoom | None,
        *,
        personal_only: bool | None,
        expected_assistant: str | None = None,
    ) -> str | None:
        if evidence is None:
            raise CallRefusedError(code="unavailable", message=access.UNREADABLE)
        if not evidence.joined:
            raise CallRefusedError(code="not-found", message=access.NOT_IN_ROOM)
        if evidence.encrypted:
            raise CallRefusedError(
                code="forbidden",
                message="External transcription is not available in encrypted rooms.",
            )
        if evidence.personal or personal_only:
            if personal_only is False:
                raise CallRefusedError(code="forbidden", message="This destination requires private consent.")
            assistant = await self._room.private_assistant(room_id, user_id, expected_assistant)
            if assistant is None or (expected_assistant is not None and assistant != expected_assistant):
                raise CallRefusedError(
                    code="forbidden",
                    message="The destination is no longer your private assistant room.",
                )
            return assistant
        access.require_poster(evidence.may_post)
        access.require_poster(evidence.poster_may_post, message="MindRoom cannot post messages in this room.")
        return None

    async def require(
        self,
        call: StoredCall,
        *,
        viewer_id: str | None = None,
        deadline: float | None = None,
    ) -> StoredCall:
        """Verify the pinned recorder and consent mode; confirmed loss ends capture, even after Stop."""
        assert call.owner_user_id is not None
        async with asyncio.timeout_at(deadline) as budget:
            if not call.privacy_revoked:
                evidence = await self._room.external_room(call.room_id, call.owner_user_id, viewer_id=viewer_id)
                # A viewer's departure refuses that read, not the recorder's capture.
                if viewer_id is not None and evidence is not None and not evidence.viewer_joined:
                    raise CallRefusedError(code="not-found", message=access.NOT_IN_ROOM)
                try:
                    await self._verify(
                        call.room_id,
                        call.owner_user_id,
                        evidence,
                        personal_only=call.private_assistant_user_id is not None,
                        expected_assistant=call.private_assistant_user_id,
                    )
                except CallRefusedError as refusal:
                    if refusal.code in {"forbidden", "not-found"}:
                        # A known revocation is mandatory, not optional work that can time out into a send.
                        budget.reschedule(None)
                        await self._revoke(call)
                    raise
            return await self.require_unrevoked(call)

    async def require_unrevoked(self, call: StoredCall) -> StoredCall:
        """Recheck the durable external decision before handing off more content, without a Matrix read."""
        if call.source_kind == "external" and not call.privacy_revoked:
            call = await self._fresh(call.id)
        if call.privacy_revoked:
            raise CallRefusedError(code="not-found", message=access.NO_SUCH_CALL)
        return call

    def send_check(self, call: StoredCall, *, transcript: bool = False) -> Callable[[], Awaitable[None]] | None:
        """Return the fresh eligibility and durable revocation check for an external write."""
        if call.source_kind != "external":
            return None

        async def validate_send() -> None:
            fresh = await self.require(call)
            if transcript and fresh.transcript_done_at is not None:
                raise CallRefusedError(code="forbidden", message=access.TOO_LATE)

        return validate_send
