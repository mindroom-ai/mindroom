"""The receiver assembly attaches the real callbacks and waits for email-invite recovery."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import MagicMock, patch, sentinel

import nio
import pytest

from mindroom.bot import AgentBot
from mindroom.config.runtime import validate_config_with_runtime
from mindroom.email_invites import store
from mindroom.matrix.client_session import MindRoomAsyncClient
from mindroom.matrix.users import AgentMatrixUser
from mindroom.orchestration.bot_receivers import register_bot_receivers
from mindroom.orchestrator import _MultiAgentOrchestrator
from tests.support.config_reload import orchestrator_runtime_paths

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from pathlib import Path


@pytest.mark.asyncio
async def test_register_bot_receivers_finishes_email_recovery_before_registering_claims(tmp_path: Path) -> None:
    """All auxiliary receivers attach, and abandoned sends are handled before email claims can arrive."""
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

    def wrap(_callback: Callable[..., Awaitable[None]]) -> Callable[..., Awaitable[None]]:
        async def record_recovery(abandoned: object) -> None:
            registrations.append(abandoned)

        return record_recovery

    with patch.object(store, "abandon_sending", return_value=sentinel.abandoned):
        await register_bot_receivers(bot, client, callback_wrapper=wrap)

    assert callable(client.on_matrix_http_event)
    assert registrations == [
        *([nio.AuthenticatedToDeviceEvent] * 4),  # pairing, model catalog, command catalog and provider usage
        sentinel.abandoned,
        nio.UnknownToDeviceEvent,
    ]
