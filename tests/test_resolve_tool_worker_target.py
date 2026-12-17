"""Tests for the public tool-runtime worker-target resolution API."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import pytest

from mindroom.config.main import Config
from mindroom.constants import ROUTER_AGENT_NAME, resolve_primary_runtime_paths
from mindroom.message_target import MessageTarget
from tests.authorization_helpers import (
    make_test_tool_runtime_context,
)
from tests.runtime_fixture_helpers import make_conversation_reader_mock, make_relation_lookup

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.tool_system.runtime_context import ToolRuntimeContext


def _context(config: Config, agent_name: str, tmp_path: Path) -> ToolRuntimeContext:
    return make_test_tool_runtime_context(
        agent_name=agent_name,
        target=MessageTarget.resolve(
            room_id="!room:localhost",
            thread_id="$thread",
            reply_to_event_id=None,
        ),
        requester_id="@user:localhost",
        client=AsyncMock(),
        config=config,
        runtime_paths=resolve_primary_runtime_paths(config_path=tmp_path / "config.yaml"),
        relations=make_relation_lookup(),
        conversation_reader=make_conversation_reader_mock(),
    )


def test_private_user_agent_scope_resolves_requester_scoped_target(tmp_path: Path) -> None:
    """A private user_agent-scoped agent resolves a requester-scoped target isolating itself."""
    config = Config(
        agents={
            "mind": {
                "display_name": "Mind",
                "private": {"per": "user_agent", "root": "workspace/mind_data"},
            },
        },
    )
    context = _context(config, "mind", tmp_path)

    target = context.resolve_worker_target()

    assert target.worker_scope == "user_agent"
    assert target.routing_agent_name == "mind"
    assert target.worker_key
    assert target.private_agent_names == frozenset({"mind"})


def test_authored_user_agent_scope_resolves_without_private_isolation(tmp_path: Path) -> None:
    """A shared agent with authored worker_scope=user_agent gets a requester-scoped key and no private set."""
    config = Config(agents={"scoped": {"display_name": "Scoped", "worker_scope": "user_agent"}})
    context = _context(config, "scoped", tmp_path)

    target = context.resolve_worker_target()

    assert target.worker_scope == "user_agent"
    assert target.routing_agent_name == "scoped"
    assert target.worker_key
    assert target.private_agent_names == frozenset()


def test_unscoped_agent_resolves_shared_target(tmp_path: Path) -> None:
    """An agent without any worker scope resolves an unscoped target."""
    config = Config(agents={"helper": {"display_name": "Helper"}})
    context = _context(config, "helper", tmp_path)

    target = context.resolve_worker_target()

    assert target.worker_scope is None
    assert target.routing_agent_name == "helper"
    assert target.worker_key is None
    assert target.private_agent_names is None


def test_team_dispatch_raises_a_purposeful_error(tmp_path: Path) -> None:
    """A team-named dispatch context fails loudly instead of resolving a wrong scope."""
    config = Config(
        agents={"code": {"display_name": "Code"}},
        teams={
            "super_team": {
                "display_name": "Super Team",
                "role": "Collaborative engineering assistant",
                "agents": ["code"],
                "mode": "collaborate",
            },
        },
    )
    context = _context(config, "super_team", tmp_path)

    with pytest.raises(ValueError, match="requires an agent dispatch"):
        context.resolve_worker_target()


def test_router_dispatch_raises_a_purposeful_error(tmp_path: Path) -> None:
    """A router-named dispatch context fails loudly like any non-agent dispatch."""
    config = Config(agents={"code": {"display_name": "Code"}})
    context = _context(config, ROUTER_AGENT_NAME, tmp_path)

    with pytest.raises(ValueError, match="requires an agent dispatch"):
        context.resolve_worker_target()


def test_self_copies_share_thread_compute_and_other_agents_follow_their_own_policy(tmp_path: Path) -> None:
    """Copies share by room and resolved root, not delegation session, and don't lend another agent their policy."""
    config = Config(
        agents={
            "coder": {"display_name": "Coder", "private": {"per": "user"}, "thread_workers": True},
            "helper": {"display_name": "Helper", "private": {"per": "user_agent"}},
        },
    )
    parent = _context(config, "coder", tmp_path)
    parent = replace(
        parent,
        turn_id="original",
        runtime_paths=replace(parent.runtime_paths, process_env={"MINDROOM_WORKER_BACKEND": "docker"}),
    )
    child = replace(parent, turn_id="child", target=replace(parent.target, session_id="delegated-session"))

    parent_target, child_target = parent.worker_target(), child.worker_target()
    assert parent_target.worker_key == child_target.worker_key
    assert parent_target.placement is not None
    assert child_target.placement == parent_target.placement
    helper = replace(child, agent_name="helper").worker_target()
    assert helper.worker_key != parent_target.worker_key
    assert helper.placement is None
    assert replace(parent, turn_id=None).worker_target().placement is None  # Script gateway owner, not a turn.
