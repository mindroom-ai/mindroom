"""The member read every joined-members reader shares."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import nio
import pytest
from nio.durable import open_durable_sync

from mindroom.matrix import joined_members
from mindroom.matrix.joined_members import read_joined_members, read_plain_joined_members
from tests.access_schema_support import joined_members_response

if TYPE_CHECKING:
    from pathlib import Path

ROOM = "!room:example.org"


@pytest.mark.asyncio
async def test_plain_member_read_requires_a_durable_session() -> None:
    """A logged-in client without a durable session cannot fetch a plain roster."""
    client = nio.AsyncClient("https://example.org", "@bot:example.org", device_id="DEVICE")
    client.restore_login("@bot:example.org", "DEVICE", "test-token")
    with (
        patch.object(client, "send", new_callable=AsyncMock) as send,
        pytest.raises(nio.LocalProtocolError, match="require a durable sync session"),
    ):
        await read_plain_joined_members(client, ROOM)
    send.assert_not_awaited()


@pytest.mark.asyncio
async def test_the_durable_clients_refusal_for_a_membership_change_is_read_again(tmp_path: Path) -> None:
    """The durable client's own refusal, for a member change its sync applied during the read, makes one more read.

    This runs mindroom-nio's real member read, so a reworded refusal fails here instead of ending every re-read.
    """
    client = nio.AsyncClient("https://example.org", "@bot:example.org", device_id="DEVICE")
    client.restore_login("@bot:example.org", "DEVICE", "test-token")
    session = open_durable_sync(client, consumer_id=uuid4(), store_path=tmp_path)
    requests: list[tuple[str, str]] = []

    async def request(method: str, path: str) -> bytes:
        requests.append((method, path))
        if len(requests) == 1:
            # A sync applies a member change while the first read is in flight.
            session._outbound.member_cache.pop(ROOM, None)
        return b'{"joined": {"@alice:example.org": {"display_name": "Alice", "avatar_url": null}}}'

    try:
        with (
            patch.object(session._transport, "request", new=request),
            patch("mindroom.matrix.joined_members.asyncio.sleep", new=AsyncMock()) as mock_sleep,
        ):
            response = await read_joined_members(client, ROOM)
    finally:
        await session.close()
        await client.close()

    assert isinstance(response, nio.JoinedMembersResponse)
    assert [member.user_id for member in response.members] == ["@alice:example.org"]
    assert requests == [nio.Api.joined_members("", ROOM)] * 2
    mock_sleep.assert_awaited_once_with(joined_members._RETRY_DELAYS_SECONDS[0])


@pytest.mark.asyncio
@pytest.mark.parametrize("refusals", [0, 1, 2, 3, 4])
async def test_a_member_read_refused_for_a_membership_change_backs_off_and_retries_4_times_at_most(
    refusals: int,
) -> None:
    """Each refusal for a membership change sleeps with increasing backoff before retrying, up to 4 reads total."""
    answer = joined_members_response(ROOM, "@alice:example.org")
    client = MagicMock(spec=nio.AsyncClient)
    client.joined_members = AsyncMock(
        side_effect=[
            *(nio.LocalProtocolError("room membership changed during lookup") for _ in range(refusals)),
            answer,
        ],
    )
    with patch("mindroom.matrix.joined_members.asyncio.sleep", new=AsyncMock()) as mock_sleep:
        if refusals < 4:
            assert await read_joined_members(client, ROOM) is answer
        else:
            with pytest.raises(nio.LocalProtocolError, match="room membership changed during lookup"):
                await read_joined_members(client, ROOM)
    assert client.joined_members.await_count == min(refusals + 1, 4)
    assert [call.args[0] for call in mock_sleep.await_args_list] == list(
        joined_members._RETRY_DELAYS_SECONDS[: min(refusals, len(joined_members._RETRY_DELAYS_SECONDS))],
    )


@pytest.mark.asyncio
async def test_any_other_member_read_failure_raises_without_reading_again() -> None:
    """Only the refusal for a membership change is read again; another refusal raises at once without sleeping."""
    client = MagicMock(spec=nio.AsyncClient)
    client.joined_members = AsyncMock(side_effect=nio.LocalProtocolError("durable sync session is closed"))
    with (
        patch("mindroom.matrix.joined_members.asyncio.sleep", new=AsyncMock()) as mock_sleep,
        pytest.raises(nio.LocalProtocolError, match="durable sync session is closed"),
    ):
        await read_joined_members(client, ROOM)
    client.joined_members.assert_awaited_once_with(ROOM)
    mock_sleep.assert_not_awaited()
