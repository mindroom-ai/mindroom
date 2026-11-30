"""Test-only constructors for detached authorization-aware runtimes."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import nullcontext
from functools import partial
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import DEFAULT, AsyncMock, MagicMock, Mock

import nio

from mindroom.matrix.event_types import ROOM_SETTINGS_EVENT_TYPE

if TYPE_CHECKING:
    from mindroom.agent_reply_membership import AgentReplyMembershipIndex
    from mindroom.bot import AgentBot
    from mindroom.commands.handler import CommandHandlerContext
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.matrix.identity import MatrixID
    from mindroom.matrix.users import AgentMatrixUser
    from mindroom.tool_system.runtime_context import ToolRuntimeContext
    from mindroom.turn_policy import TurnPolicyDeps


def isolated_membership_index() -> AgentReplyMembershipIndex:
    """Return a fresh real index for one detached unit-test runtime."""
    from mindroom.agent_reply_membership import AgentReplyMembershipIndex  # noqa: PLC0415

    return AgentReplyMembershipIndex()


def _add_default_responder_candidate_resolver(kwargs: dict[str, Any]) -> None:
    """Give detached test runtimes the production authoritative fallback."""
    from mindroom.authorization import responder_candidate_entities_with_membership_refresh  # noqa: PLC0415

    membership_index = kwargs.setdefault("agent_reply_memberships", isolated_membership_index())
    if "responder_candidates_for_room" in kwargs:
        return
    client = kwargs["client"]
    config = kwargs["config"]
    runtime_paths = kwargs["runtime_paths"]

    async def resolve_responder_candidates(room: nio.MatrixRoom, sender_id: str) -> list[MatrixID]:
        return await responder_candidate_entities_with_membership_refresh(
            client,
            room,
            sender_id,
            config,
            runtime_paths,
            membership_index,
        )

    kwargs["responder_candidates_for_room"] = resolve_responder_candidates


def serve_unlocked_room_model_state(client: Any, owning_room_id: str) -> None:  # noqa: ANN401 - accommodates unit-test client doubles
    """Give an unscripted client an unlocked state response for its own room without replacing scripted reads."""
    read = getattr(client, "room_get_state_event", None)
    if read is not None and not (
        isinstance(read, Mock) and read.side_effect is None and read._mock_return_value is DEFAULT
    ):
        return
    if not hasattr(client, "__dict__"):
        return

    async def get_state(room_id: str, event_type: str, state_key: str = "") -> object:
        if (room_id, event_type, state_key) == (owning_room_id, ROOM_SETTINGS_EVENT_TYPE, "allowed_models"):
            return nio.RoomGetStateEventResponse({}, event_type, state_key, room_id)
        return DEFAULT

    client.room_get_state_event = AsyncMock(side_effect=get_state)
    if not isinstance(getattr(client, "rooms", None), Mapping):
        client.rooms = {owning_room_id: nio.MatrixRoom(owning_room_id, "@agent:example.test")}


def make_test_tool_runtime_context(*args: Any, **kwargs: Any) -> ToolRuntimeContext:  # noqa: ANN401
    """Build a detached tool context with an explicit isolated membership index.

    Without ``plugins`` the context captures its config's view of the published plugin generation, as a turn does.
    """
    from mindroom.tool_system.plugins import config_plugins  # noqa: PLC0415
    from mindroom.tool_system.runtime_context import ToolRuntimeContext  # noqa: PLC0415

    kwargs.setdefault("agent_reply_memberships", isolated_membership_index())
    if "plugins" not in kwargs:
        kwargs["plugins"] = config_plugins(kwargs["config"], kwargs["runtime_paths"])
    context = ToolRuntimeContext(*args, **kwargs)
    serve_unlocked_room_model_state(context.client, context.room_id)
    return context


def make_test_turn_policy_deps(*args: Any, **kwargs: Any) -> TurnPolicyDeps:  # noqa: ANN401
    """Build detached turn-policy dependencies with an explicit isolated index."""
    from mindroom.turn_policy import TurnPolicyDeps  # noqa: PLC0415

    kwargs.setdefault("agent_reply_memberships", isolated_membership_index())
    return TurnPolicyDeps(*args, **kwargs)


def make_test_command_handler_context(*args: Any, **kwargs: Any) -> CommandHandlerContext:  # noqa: ANN401
    """Build a detached command context with an explicit isolated index and runtime stand-ins a test may replace."""
    from mindroom.commands.handler import CommandHandlerContext  # noqa: PLC0415
    from mindroom.scheduling.runtime import ScheduledTaskRuntime  # noqa: PLC0415
    from mindroom.steward_duties import put_room_state_as_steward, room_state_response_as_steward  # noqa: PLC0415

    _add_default_responder_candidate_resolver(kwargs)
    kwargs.setdefault(
        "reload_plugins",
        AsyncMock(side_effect=AssertionError("the test did not expect a plugin reload")),
    )
    kwargs.setdefault(
        "controller_identity",
        MagicMock(side_effect=AssertionError("the test did not expect a Desktop controller lookup")),
    )
    # A detached context's bot is the only bot of its room, so it is the room's steward.
    steward = SimpleNamespace(client=kwargs.get("client"))
    scheduled_tasks = MagicMock(spec=ScheduledTaskRuntime)
    scheduled_tasks.lend_client.side_effect = lambda _room_id, _own: nullcontext(steward.client)
    kwargs.setdefault("scheduled_tasks", scheduled_tasks)
    kwargs.setdefault(
        "put_room_state",
        partial(put_room_state_as_steward, lambda _room_id: steward),
    )
    kwargs.setdefault(
        "room_state_response",
        partial(room_state_response_as_steward, lambda _room_id: steward),
    )
    kwargs.setdefault("steward_may_write_state", lambda _room_id, _event_type: True)
    return CommandHandlerContext(*args, **kwargs)


def make_test_bot_for_entity(
    entity_name: str,
    agent_user: AgentMatrixUser,
    config: Config,
    runtime_paths: RuntimePaths,
) -> AgentBot:
    """Build one configured entity's bot through the production factory, in a ready test runtime of its own."""
    from mindroom.bot import create_bot_for_entity  # noqa: PLC0415
    from tests.runtime_fakes import ready_runtime  # noqa: PLC0415

    runtime = ready_runtime(config, runtime_paths)
    bot = create_bot_for_entity(entity_name, agent_user, runtime)
    runtime.fleet.add(entity_name, bot)
    return bot
