"""The receiver assembly attaches the real callbacks in startup order."""

from __future__ import annotations

from types import MethodType
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock, patch, sentinel

import nio
import pytest
from nio.durable import DurableSync

from mindroom.bot import AgentBot
from mindroom.config.runtime import validate_config_with_runtime
from mindroom.constants import resolve_runtime_paths
from mindroom.email_invites import store
from mindroom.matrix.client_session import MindRoomAsyncClient
from mindroom.matrix.http_protocol import HTTP_HELLO_REQUEST_TYPE, HTTP_REQUEST_TYPE
from mindroom.matrix.http_receiver import MatrixHttpReceiver
from mindroom.matrix.users import AgentMatrixUser
from mindroom.orchestration.bot_receivers import register_bot_receivers
from mindroom.orchestrator import _MultiAgentOrchestrator
from tests.support.config_reload import orchestrator_runtime_paths

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.asyncio
async def test_register_bot_receivers_revokes_abandoned_sends_before_registering_claims(tmp_path: Path) -> None:
    """Attach auxiliary receivers and revoke links left sending before email claims can arrive."""
    paths = orchestrator_runtime_paths(tmp_path)
    config = validate_config_with_runtime(
        {
            "agents": {"code": {"display_name": "Code"}},
            "models": {"default": {"provider": "openai", "id": "test-model"}},
        },
        paths,
    )
    orchestrator = _MultiAgentOrchestrator(runtime_paths=paths, config=config)
    bot = AgentBot(
        AgentMatrixUser("code", "@mindroom_code:localhost", "Code", None),
        rooms=[],
        orchestrator=orchestrator,
    )
    client = MagicMock(spec=MindRoomAsyncClient)
    registrations: list[object] = []
    client.add_to_device_callback.side_effect = lambda _callback, event_type: registrations.append(event_type)

    def abandon_sending(*_args: object, **_kwargs: object) -> list[object]:
        registrations.append(sentinel.revoked_sends)
        return [sentinel.abandoned]

    with patch.object(store, "abandon_sending", side_effect=abandon_sending) as revoke:
        await register_bot_receivers(bot, client, callback_wrapper=lambda _callback: AsyncMock())

    revoke.assert_called_once_with(paths, agent_name="code")

    http_callback = client.on_matrix_http_event
    assert isinstance(http_callback, MethodType)
    assert http_callback.__func__ is MatrixHttpReceiver.receive
    assert http_callback.__self__.client is client
    assert registrations == [
        *([nio.AuthenticatedToDeviceEvent] * 4),  # pairing, model catalog, command catalog and provider usage
        sentinel.revoked_sends,
        nio.UnknownToDeviceEvent,
    ]


@pytest.mark.asyncio
async def test_register_bot_receivers_leaves_matrix_http_unanswered_when_disabled(tmp_path: Path) -> None:
    """With Matrix HTTP turned off, the bot registers no handler, so its requests and hellos are dropped."""
    paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path,
        process_env={"MINDROOM_MATRIX_HTTP_ENABLED": "false"},
    )
    config = validate_config_with_runtime(
        {
            "agents": {"code": {"display_name": "Code"}},
            "models": {"default": {"provider": "openai", "id": "test-model"}},
        },
        paths,
    )
    bot = AgentBot(
        AgentMatrixUser("code", "@mindroom_code:localhost", "Code", None),
        rooms=[],
        orchestrator=_MultiAgentOrchestrator(runtime_paths=paths, config=config),
    )
    sender = "@alice:localhost"
    device = nio.AuthenticatedDevice(sender, "CHAT", "curve-key", "signing-key")
    request, hello, ordinary = (
        nio.AuthenticatedToDeviceEvent(
            source={"sender": sender, "type": event_type, "content": {}},
            sender=sender,
            type=event_type,
            authenticated_sender=device,
        )
        for event_type in (HTTP_REQUEST_TYPE, HTTP_HELLO_REQUEST_TYPE, "io.mindroom.test")
    )
    response = nio.SyncResponse.from_dict({"next_batch": "s1"})
    assert isinstance(response, nio.SyncResponse)
    response.to_device_events.extend((request, hello, ordinary))

    client = MindRoomAsyncClient("https://example.org", bot.agent_user.user_id)
    try:
        await register_bot_receivers(bot, client, callback_wrapper=lambda _callback: AsyncMock())

        assert client.on_matrix_http_event is None
        # Exercise durable ingress with already-decrypted events, without opening a store or starting sync.
        with patch.object(client, "_durable_session", MagicMock(spec=DurableSync)):
            assert [item.event for item in client._iter_to_device(response)] == [ordinary]
            assert client._matrix_http_pending is None
            assert client._matrix_http_delivery is None
    finally:
        await client.close()
