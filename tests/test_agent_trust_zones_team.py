"""Multi-agent turns enforce their participants' shared AI ceiling."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest

from mindroom.ai_policy import AIPolicyError, current_ai_policy_scope
from mindroom.config.main import Config
from mindroom.providers import registry as provider_registry
from mindroom.response_turn import TurnSinks
from mindroom.teams.envelope import TeamTurnSpec, team_response_stream
from mindroom.teams.formation import select_ad_hoc_team_mode
from mindroom.teams.spec import TeamMode
from mindroom.tool_system.events import FailedReply
from tests.ai_user_id_helpers import team_orchestrator
from tests.runtime_fixture_helpers import bind_runtime_paths, runtime_paths_for, test_runtime_paths
from tests.support.turn_mocks import make_turn_context

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def team_config(tmp_path: Path) -> Config:
    """The destination matches each member individually but not their intersection."""
    config = Config.model_validate(
        {
            "models": {"default": {"provider": "openai", "id": "test", "tags": ["local", "zdr"]}},
            "agents": {
                "writer": {"display_name": "Writer", "allow_ai_tags": ["local"]},
                "checker": {"display_name": "Checker", "allow_ai_tags": ["zdr"]},
            },
            "teams": {"pair": {"display_name": "Pair", "role": "Work together", "agents": ["writer", "checker"]}},
            "memory": "none",
        },
    )
    return bind_runtime_paths(config, test_runtime_paths(tmp_path))


@pytest.mark.asyncio
@pytest.mark.parametrize("team_name", [None, "pair"], ids=["ad-hoc", "configured"])
async def test_team_reply_refuses_coordinator_outside_member_intersection(
    team_config: Config,
    team_name: str | None,
) -> None:
    """The coordinator cannot build a provider the team cannot send to."""
    paths = runtime_paths_for(team_config)
    spec = TeamTurnSpec(
        agent_names=("writer", "checker"),
        mode=TeamMode.COORDINATE,
        orchestrator=team_orchestrator(team_config, paths),
        member_model_names={"writer": "default", "checker": "default"},
        configured_team_name=team_name,
    )
    ctx = make_turn_context(team_name or "writer")
    with patch.object(
        provider_registry,
        "_build_adapter",
        side_effect=AssertionError("unexpected provider build"),
    ) as build:
        chunks = [chunk async for chunk in team_response_stream(spec, ctx, sinks=TurnSinks())]
    [failed] = [chunk for chunk in chunks if isinstance(chunk, FailedReply)]
    assert isinstance(failed.error, AIPolicyError)
    build.assert_not_called()
    assert current_ai_policy_scope() is None


@pytest.mark.asyncio
async def test_ad_hoc_mode_selection_keeps_provisional_mode_when_intersection_is_empty(team_config: Config) -> None:
    """The team-mode prompt cannot escape through the router's otherwise-allowed model."""
    with patch.object(
        provider_registry,
        "_build_adapter",
        side_effect=AssertionError("unexpected provider build"),
    ) as build:
        mode = await select_ad_hoc_team_mode(
            "Draft and review a plan",
            ("writer", "checker"),
            team_config,
            runtime_paths_for(team_config),
            fallback_mode=TeamMode.COORDINATE,
        )
    assert mode is TeamMode.COORDINATE
    build.assert_not_called()
