"""Hooks and tools can name a message's exact mentions, so agents its text only quotes are not mentioned and form no team."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Literal
from unittest.mock import AsyncMock, MagicMock, patch

import nio
import pytest

from mindroom.coalescing.batch import build_prepared_turn, requester_coalescing_key
from mindroom.config.agent import AgentConfig
from mindroom.config.main import Config
from mindroom.constants import EXACT_MENTIONS_KEY, ROUTER_AGENT_NAME, WAKE_MENTIONED_KEY
from mindroom.dispatch_source import HOOK_SOURCE_KIND
from mindroom.hooks.context import HookContext, HookContextSupport, ScheduleFiredContext
from mindroom.hooks.registry import HookRegistry, HookRegistryState
from mindroom.hooks.sender import build_hook_message_sender
from mindroom.hooks.types import EVENT_AGENT_STARTED, EVENT_SCHEDULE_FIRED
from mindroom.logging_config import get_logger
from mindroom.matrix.identity import MatrixID
from mindroom.matrix.large_messages import prepare_large_message
from mindroom.matrix.users import AgentMatrixUser
from mindroom.scheduling.tasks import ScheduledWorkflow
from mindroom.thread_utils import analyze_message_mentions, history_mentioned_user_ids
from tests.bot_helpers import make_test_agent_bot
from tests.runtime_fixture_helpers import (
    bind_runtime_paths,
    make_conversation_reader_mock,
    make_matrix_client_mock,
    runtime_paths_for,
    test_runtime_paths,
)
from tests.support.common import TEST_PASSWORD
from tests.support.delivery import delivered_matrix_side_effect
from tests.support.turn_deps import sync_bot_runtime_state
from tests.support.turn_inputs import make_pending_event

if TYPE_CHECKING:
    from pathlib import Path

ALPHA = "@mindroom_alpha:localhost"
BETA = "@mindroom_beta:localhost"
ROUTER = "@mindroom_router:localhost"
ALICE = "@alice:localhost"
CARD = "Review card: @alpha and @beta signed off"

# The bot's own sender, which tools also get as `context.hooks.message_sender`, and the scheduler's.
_Route = Literal["bot", "schedule"]


@pytest.fixture
def config(tmp_path: Path) -> Config:
    """Return a config with two agents in one room."""
    return bind_runtime_paths(
        Config(
            agents={
                "alpha": AgentConfig(display_name="Alpha", rooms=["!room:localhost"]),
                "beta": AgentConfig(display_name="Beta", rooms=["!room:localhost"]),
            },
        ),
        test_runtime_paths(tmp_path),
    )


def _hook_context(config: Config, route: _Route, client: AsyncMock) -> HookContext:
    """Return a hook context whose sender is the bot's own, or a schedule hook's whose sender is the scheduler's."""
    runtime_paths = runtime_paths_for(config)
    reader = make_conversation_reader_mock()
    base: dict[str, Any] = {"config": config, "runtime_paths": runtime_paths, "correlation_id": "corr"}
    if route == "bot":
        support = HookContextSupport(
            runtime=SimpleNamespace(client=client, config=config),
            runtime_paths=runtime_paths,
            agent_name=ROUTER_AGENT_NAME,
            hook_registry_state=HookRegistryState(HookRegistry.empty()),
            conversation_reader=reader,
            logger=get_logger("tests.exact_mentions"),
        )
        return HookContext(event_name=EVENT_AGENT_STARTED, message_sender=support.send_message, **base)
    return ScheduleFiredContext(
        event_name=EVENT_SCHEDULE_FIRED,
        message_sender=build_hook_message_sender(client, config, runtime_paths, conversation_reader=reader),
        task_id="task",
        workflow=ScheduledWorkflow(schedule_type="once", message="check in", description="check in"),
        room_id="!room:localhost",
        thread_id=None,
        created_by=None,
        message_text="check in",
        **base,
    )


async def _sent_card(
    config: Config,
    route: _Route,
    mentions: list[str] | None,
    *,
    wake_mentioned: bool = True,
    text: str = CARD,
) -> dict[str, Any]:
    """Send ``text`` from a hook with ``mentions`` and ``wake_mentioned`` and return the Matrix content it sent."""
    client = make_matrix_client_mock(user_id=ROUTER)
    room = _room_with(ALPHA, BETA)
    client.rooms = {room.room_id: room}
    transport = AsyncMock(side_effect=delivered_matrix_side_effect("$card"))
    with patch("mindroom.hooks.sender.send_matrix_message", new=transport):
        event_id = await _hook_context(config, route, client).send_message(
            "!room:localhost",
            text,
            mentions=mentions,
            wake_mentioned=wake_mentioned,
        )
    assert event_id == "$card"
    sent_client, room_id, content = transport.await_args.args
    assert (sent_client, room_id) == (client, "!room:localhost")
    return content


def _mentioned(config: Config, content: dict[str, Any]) -> list[str]:
    """Return whom an agent reading ``content`` takes it to mention."""
    mentions = analyze_message_mentions(
        {"content": content},
        None,
        config,
        runtime_paths_for(config),
        room=_room_with(ALPHA, BETA),
    )
    return [agent.full_id for agent in mentions.mentioned_agents]


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["bot", "schedule"])
@pytest.mark.parametrize(
    ("mentions", "expected"),
    [(None, [ALPHA, BETA]), ([], []), ([ALPHA], [ALPHA])],
    ids=["parsed", "nobody", "one"],
)
async def test_hook_card_mentions_only_whom_the_hook_names(
    config: Config,
    route: _Route,
    mentions: list[str] | None,
    expected: list[str],
) -> None:
    """Agents a card only quotes are mentioned neither in its message nor when the message is copied."""
    content = await _sent_card(config, route, mentions)

    # The quoted names still render as pills.
    assert f"https://matrix.to/#/{ALPHA}" in content["formatted_body"]
    assert f"https://matrix.to/#/{BETA}" in content["formatted_body"]
    assert _mentioned(config, content) == expected
    assert history_mentioned_user_ids(content, config, runtime_paths_for(config)) == expected


def _room_with(*user_ids: str) -> nio.MatrixRoom:
    """Return a room whose complete membership is ``user_ids``."""
    room = nio.MatrixRoom("!room:localhost", ROUTER)
    for user_id in user_ids:
        room.add_member(user_id, None, None)
    room.members_synced = True
    return room


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["bot", "schedule"])
@pytest.mark.parametrize("wake_mentioned", [True, False])
@pytest.mark.parametrize(
    "mentions",
    [None, [ALICE, ALPHA], [BETA]],
    ids=["parsed", "person-and-agent", "other-agent"],
)
async def test_card_that_wakes_no_one_keeps_its_mentions_but_activates_no_agent(
    config: Config,
    route: _Route,
    wake_mentioned: bool,
    mentions: list[str] | None,
) -> None:
    """A card sent with wake_mentioned=False mentions the same people, but no agent counts as mentioned, now or later.

    A mentioned person still keeps agents from answering, and an agent the card names does not stop another one
    from continuing, so only the agents' activation by mention changes.
    """
    content = await _sent_card(config, route, mentions, wake_mentioned=wake_mentioned)

    listed = [ALPHA, BETA] if mentions is None else mentions
    assert content["m.mentions"] == {"user_ids": listed}
    analysis = analyze_message_mentions(
        {"content": content},
        MatrixID.parse(ALPHA),
        config,
        runtime_paths_for(config),
        room=_room_with(ALICE, ALPHA, BETA, ROUTER),
    )
    woken = [user_id for user_id in listed if user_id != ALICE] if wake_mentioned else []
    assert [agent.full_id for agent in analysis.mentioned_agents] == woken
    assert analysis.am_i_mentioned is (ALPHA in woken)
    assert analysis.has_non_agent_mentions is (ALICE in listed)
    expected_history = listed if wake_mentioned else [user_id for user_id in listed if user_id == ALICE]
    assert history_mentioned_user_ids(content, config, runtime_paths_for(config)) == expected_history


@pytest.mark.asyncio
@pytest.mark.parametrize("wake_mentioned", [True, False])
async def test_card_that_wakes_no_one_still_mentions_a_person_it_only_links(
    config: Config,
    wake_mentioned: bool,
) -> None:
    """A person mentioned only by a link in the text is still mentioned, whether or not the send wakes agents."""
    content = await _sent_card(
        config,
        "bot",
        None,
        wake_mentioned=wake_mentioned,
        text=f"Please review, [Alice](https://matrix.to/#/{ALICE})",
    )

    analysis = analyze_message_mentions(
        {"content": content},
        MatrixID.parse(ALPHA),
        config,
        runtime_paths_for(config),
        room=_room_with(ALICE, ALPHA, BETA, ROUTER),
    )
    assert analysis.has_non_agent_mentions is True


@pytest.mark.asyncio
@pytest.mark.parametrize("wake_mentioned", [True, False])
async def test_agent_reading_a_card_that_wakes_no_one_is_not_mentioned_but_sees_the_person(
    config: Config,
    wake_mentioned: bool,
) -> None:
    """The agent dispatching the card is not mentioned by it and still sees the person the card mentions."""
    content = await _sent_card(config, "bot", [ALICE, ALPHA], wake_mentioned=wake_mentioned)
    runtime_paths = runtime_paths_for(config)
    bot = make_test_agent_bot(
        AgentMatrixUser(agent_name="alpha", user_id=ALPHA, display_name="Alpha", password=TEST_PASSWORD),
        config=config,
        runtime_paths=runtime_paths,
    )
    bot.client = AsyncMock()
    bot.client.user_id = ALPHA
    sync_bot_runtime_state(bot)
    room = _room_with(ALICE, ALPHA, BETA, ROUTER)
    event = nio.RoomMessageText.from_dict(
        {
            "content": content,
            "sender": ROUTER,
            "event_id": "$card",
            "room_id": "!room:localhost",
            "origin_server_ts": 1,
        },
    )
    # The turn the gate builds for the card, whose payload is what dispatch reads the card's mentions from.
    turn = build_prepared_turn(
        requester_coalescing_key(room.room_id, None, ROUTER),
        [make_pending_event(event, room, source_kind=HOOK_SOURCE_KIND, payload_trusted=True)],
        queues_other_run=lambda _run_identity: False,
    )

    context = await bot._conversation_resolver.extract_dispatch_context(
        room,
        turn.event,
        thread_id=None,
        payload_metadata=turn.payload,
    )

    assert context.am_i_mentioned is wake_mentioned
    assert [agent.full_id for agent in context.mentioned_agents] == ([ALPHA] if wake_mentioned else [])
    assert context.has_non_agent_mentions is True


@pytest.mark.asyncio
async def test_long_card_keeps_its_exact_mentions_on_the_preview(config: Config) -> None:
    """A card too long for one event shows a preview that still mentions only whom the hook named."""
    client = MagicMock(spec=nio.AsyncClient)
    client.user_id = ROUTER
    client.upload.return_value = (nio.UploadResponse("mxc://server/sidecar"), None)
    content = {
        "msgtype": "m.text",
        "body": CARD * 3000,
        "m.mentions": {"user_ids": []},
        EXACT_MENTIONS_KEY: True,
        WAKE_MENTIONED_KEY: False,
    }

    preview = await prepare_large_message(client, "!room:localhost", content, room_encrypted=False)

    assert preview["body"] != content["body"]
    assert preview[EXACT_MENTIONS_KEY] is True
    assert preview[WAKE_MENTIONED_KEY] is False
    assert _mentioned(config, preview) == []
