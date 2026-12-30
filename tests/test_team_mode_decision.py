"""Tests for team-mode decision functionality.

Team formation is pure and assigns a heuristic provisional mode; the AI-powered
mode selection runs separately at execution time via ``select_ad_hoc_team_mode``.
"""
# ruff: noqa: ANN001, ANN201

from __future__ import annotations

import json
from dataclasses import replace
from typing import TYPE_CHECKING
from unittest.mock import patch

import nio
import pytest
from structlog.testing import capture_logs

from mindroom.authorization import get_available_responders_in_room
from mindroom.config.agent import AgentConfig
from mindroom.config.judgment import LLMJudgmentConfig
from mindroom.config.main import Config
from mindroom.config.models import DefaultsConfig, ModelConfig, RouterConfig
from mindroom.judgment.typesafe import _PINNED_MODEL
from mindroom.llm.errors import ProviderError
from mindroom.llm.request_context import bind_logging_config
from mindroom.matrix.identity import MatrixID
from mindroom.teams.formation import (
    TeamOutcome,
    TeamResolution,
    _TeamModeDecision,
    decide_team_formation,
    select_ad_hoc_team_mode,
)
from mindroom.teams.spec import TeamMode
from mindroom.usage.stats import collect_admin_usage
from tests.fakes.scripted_model import Await, ScriptedModel, answer, usage
from tests.identity_helpers import actual_entity_usernames, entity_ids, entity_name_for_id, persist_entity_accounts
from tests.judgment_helpers import install_judgment_post
from tests.runtime_fixture_helpers import bind_runtime_paths, runtime_paths_for, test_runtime_paths
from tests.support.turn_mocks import install_model_providers

if TYPE_CHECKING:
    from mindroom.judgment.client import JudgmentClient
    from mindroom.llm.usage import MessageMetrics


def _mode_model(mode: str, reasoning: str, *, metrics: MessageMetrics | None = None) -> ScriptedModel:
    """Return a model that answers the team-mode choice with ``mode``."""
    return ScriptedModel([answer(json.dumps({"mode": mode, "reasoning": reasoning}), metrics)])


def _add_room_users(room: nio.MatrixRoom, user_ids: list[str]) -> None:
    room.members_synced = True
    for user_id in user_ids:
        room.add_member(user_id, None, None)


def _matrix_room(config: Config, room_id: str = "!room:localhost", user_ids: list[str] | None = None) -> nio.MatrixRoom:
    room = nio.MatrixRoom(room_id, "@test-user:localhost")
    if user_ids is None:
        runtime_paths = runtime_paths_for(config)
        user_ids = [agent_id.full_id for agent_id in entity_ids(config, runtime_paths).values() if agent_id is not None]
    _add_room_users(room, user_ids)
    return room


async def _select_team_mode_for_test(message: str, agent_names: list[str], config: Config) -> TeamMode:
    return await select_ad_hoc_team_mode(message, agent_names, config, runtime_paths_for(config))


def decide_team_formation_for_test(*, config: Config, room: nio.MatrixRoom, **kwargs: object) -> TeamResolution:
    """Run team-formation logic for a main-timeline message in a group room, with the options a test names.

    The sender sees every responder in ``room`` unless a test names ``available_responders_in_room``.
    """
    runtime_paths = runtime_paths_for(config)
    if not room.users:
        # Team-formation tests should default to all configured agents being visible in the room.
        _add_room_users(
            room,
            [agent_id.full_id for agent_id in entity_ids(config, runtime_paths).values() if agent_id is not None],
        )
    turn_context: dict[str, object] = {
        "is_dm_room": False,
        "is_thread": False,
        "available_responders_in_room": get_available_responders_in_room(room, config, runtime_paths),
        "materializable_agent_names": None,
    }
    return decide_team_formation(config=config, runtime_paths=runtime_paths, **(turn_context | kwargs))


def _agent_names(ids: list[object], config: Config) -> list[str]:
    runtime_paths = runtime_paths_for(config)
    return [entity_name_for_id(mid, config, runtime_paths) for mid in ids]


@pytest.fixture
def mock_config(tmp_path):
    """Create a mock config for testing."""
    runtime_paths = test_runtime_paths(tmp_path)
    config = bind_runtime_paths(
        Config(
            defaults=DefaultsConfig(),
            agents={
                "email": AgentConfig(
                    display_name="EmailAgent",
                    role="Send emails",
                    tools=["email"],
                    instructions=[],
                    rooms=[],
                    model="default",
                ),
                "phone": AgentConfig(
                    display_name="PhoneAgent",
                    role="Make phone calls",
                    tools=["twilio"],
                    instructions=[],
                    rooms=[],
                    model="default",
                ),
                "research": AgentConfig(
                    display_name="ResearchAgent",
                    role="Research information",
                    tools=["duckduckgo"],
                    instructions=[],
                    rooms=[],
                    model="default",
                ),
                "analyst": AgentConfig(
                    display_name="AnalystAgent",
                    role="Analyze data",
                    tools=["calculator"],
                    instructions=[],
                    rooms=[],
                    model="default",
                ),
            },
        ),
        runtime_paths,
    )
    persist_entity_accounts(
        config,
        runtime_paths,
        usernames=actual_entity_usernames(config),
    )
    return config


class TestTeamModeDecision:
    """Test the _TeamModeDecision model."""

    def test_team_mode_decision_coordinate(self):
        """Test creating a coordinate mode decision."""
        decision = _TeamModeDecision(
            mode="coordinate",
            reasoning="Tasks must be done sequentially",
        )
        assert decision.mode == "coordinate"
        assert decision.reasoning == "Tasks must be done sequentially"

    def test_team_mode_decision_collaborate(self):
        """Test creating a collaborate mode decision."""
        decision = _TeamModeDecision(
            mode="collaborate",
            reasoning="Tasks can be done in parallel",
        )
        assert decision.mode == "collaborate"
        assert decision.reasoning == "Tasks can be done in parallel"


class TestSelectAdHocTeamMode:
    """Test the AI-powered execution-time team mode selection."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("opt_in", [False, True])
    async def test_select_team_mode_coordinate(self, mock_config, monkeypatch: pytest.MonkeyPatch, opt_in: bool):
        """The ad hoc decision is unchanged, but its reasoning is available only with published opt-in."""
        reasoning = "Invented mode explanation api_key=mode-secret"
        mock_config.debug.log_llm_requests = opt_in
        model = _mode_model("coordinate", reasoning)
        install_model_providers(monkeypatch, {"default": model})
        with bind_logging_config(lambda: mock_config), capture_logs() as logs:
            result = await _select_team_mode_for_test(
                "Send me an email then call me",
                ["email", "phone"],
                mock_config,
            )

        assert result == TeamMode.COORDINATE
        assert len(model.requests) == 1
        [decision] = [log for log in logs if log["event"] == "team_mode_decided"]
        assert "mode-secret" not in repr(decision)
        if opt_in:
            assert decision["reasoning_text"] == "Invented mode explanation api_key=***redacted***"
            assert "reasoning_shape" not in decision
        else:
            assert decision["reasoning_shape"] == {
                "chars": len(reasoning),
                "lines": 1,
                "triple_backticks": 0,
                "ascii": True,
            }
            assert "Invented mode explanation" not in repr(decision)

    @pytest.mark.asyncio
    async def test_select_team_mode_collaborate(self, mock_config, monkeypatch: pytest.MonkeyPatch):
        """Test AI correctly identifies collaboration tasks (same task for all)."""
        model = _mode_model("collaborate", "All agents work on the same brainstorming task")
        install_model_providers(monkeypatch, {"default": model})
        result = await _select_team_mode_for_test(
            "What do you think about this idea?",
            ["research", "analyst"],
            mock_config,
        )

        assert result == TeamMode.COLLABORATE
        assert len(model.requests) == 1

    @pytest.mark.asyncio
    async def test_select_team_mode_fallback_on_error(self, mock_config, monkeypatch: pytest.MonkeyPatch):
        """Test fallback to collaborate mode on AI error."""

        async def fail() -> None:
            msg = "AI service unavailable"
            raise ProviderError(msg, provider="Synthetic")

        install_model_providers(monkeypatch, {"default": ScriptedModel([[Await(fail)]])})
        with patch("mindroom.teams.formation.logger") as mock_logger:
            result = await _select_team_mode_for_test(
                "Do something",
                ["email", "phone"],
                mock_config,
            )

        # Should fallback to COLLABORATE on error
        assert result == TeamMode.COLLABORATE
        mock_logger.exception.assert_not_called()
        mock_logger.warning.assert_called_once()

    @pytest.mark.asyncio
    async def test_select_team_mode_unexpected_response(self, mock_config, monkeypatch: pytest.MonkeyPatch):
        """Test fallback when AI returns unexpected response type."""
        model = ScriptedModel([answer("Just a string, not _TeamModeDecision")])
        install_model_providers(monkeypatch, {"default": model})
        result = await _select_team_mode_for_test(
            "Do something",
            ["email", "phone"],
            mock_config,
        )

        # Should fallback to COLLABORATE on unexpected response
        assert result == TeamMode.COLLABORATE

    @pytest.mark.asyncio
    async def test_team_mode_choice_is_counted_as_internal_usage(self, mock_config, monkeypatch: pytest.MonkeyPatch):
        """The mode choice is a paid model call, so organization usage reports it under system:internal."""
        model = _mode_model("coordinate", "Different subtasks", metrics=usage(600, 20))
        install_model_providers(monkeypatch, {"default": model})
        result = await _select_team_mode_for_test("Send me an email then call me", ["email", "phone"], mock_config)

        assert result == TeamMode.COORDINATE
        report = collect_admin_usage(config=mock_config, runtime_paths=runtime_paths_for(mock_config))
        assert report.totals.total_tokens == 620
        assert [(row.key, row.totals.total_tokens) for row in report.breakdown] == [("system:internal", 620)]


class TestShouldFormTeam:
    """Test the pure decide_team_formation function."""

    def test_decide_team_formation_never_calls_ai(self, mock_config):
        """Formation is pure: it must never reach for the AI mode selector."""
        with patch(
            "mindroom.teams.formation.select_ad_hoc_team_mode",
            side_effect=AssertionError("formation must not call AI"),
        ):
            result = decide_team_formation_for_test(
                tagged_agents=[
                    entity_ids(mock_config, runtime_paths_for(mock_config))["email"],
                    entity_ids(mock_config, runtime_paths_for(mock_config))["phone"],
                ],
                room=_matrix_room(mock_config),
                config=mock_config,
            )

        assert result.outcome is TeamOutcome.TEAM
        assert _agent_names(result.eligible_members, mock_config) == ["email", "phone"]
        # Provisional heuristic: multiple tagged agents = COORDINATE
        assert result.mode == TeamMode.COORDINATE

    def test_decide_team_formation_no_team_needed(self, mock_config):
        """Test when no team formation is needed."""
        result = decide_team_formation_for_test(
            tagged_agents=[entity_ids(mock_config, runtime_paths_for(mock_config))["email"]],  # Only one agent
            room=_matrix_room(mock_config),
            config=mock_config,
        )

        assert result.outcome is TeamOutcome.NONE
        assert result.eligible_members == []
        assert result.mode is None

    def test_a_thread_without_teamable_tags_does_not_form_a_team(self, mock_config):
        """Tags that name no configured agent do not create an ad hoc team."""
        result = decide_team_formation(
            tagged_agents=[MatrixID.parse("@unknown:localhost"), MatrixID.parse("@alice:localhost")],
            config=mock_config,
            runtime_paths=runtime_paths_for(mock_config),
            is_dm_room=False,
            is_thread=True,
            available_responders_in_room=list(entity_ids(mock_config, runtime_paths_for(mock_config)).values()),
            materializable_agent_names=None,
        )
        assert result.outcome is TeamOutcome.NONE

    @pytest.mark.asyncio
    async def test_email_then_call_scenario(self, mock_config, monkeypatch: pytest.MonkeyPatch):
        """Test the email-then-call scenario - coordinate mode for different tasks."""
        result = decide_team_formation_for_test(
            tagged_agents=[
                entity_ids(mock_config, runtime_paths_for(mock_config))["email"],
                entity_ids(mock_config, runtime_paths_for(mock_config))["phone"],
            ],
            room=_matrix_room(mock_config),
            config=mock_config,
        )
        assert result.outcome is TeamOutcome.TEAM
        assert set(_agent_names(result.eligible_members, mock_config)) == {"email", "phone"}

        model = _mode_model("coordinate", "Different tasks: email agent sends email, phone agent makes call")
        install_model_providers(monkeypatch, {"default": model})
        mode = await select_ad_hoc_team_mode(
            "Email me the details, then call me to discuss",
            result.eligible_member_names,
            mock_config,
            runtime_paths_for(mock_config),
        )

        assert mode == TeamMode.COORDINATE

    @pytest.mark.asyncio
    async def test_brainstorming_scenario(self, mock_config, monkeypatch: pytest.MonkeyPatch):
        """Test brainstorming scenario - collaborate mode for same task."""
        result = decide_team_formation_for_test(
            tagged_agents=[
                entity_ids(mock_config, runtime_paths_for(mock_config))["research"],
                entity_ids(mock_config, runtime_paths_for(mock_config))["analyst"],
            ],
            room=_matrix_room(mock_config),
            config=mock_config,
        )
        assert result.outcome is TeamOutcome.TEAM
        assert set(_agent_names(result.eligible_members, mock_config)) == {"research", "analyst"}

        model = _mode_model("collaborate", "All agents provide their perspective on the same question")
        install_model_providers(monkeypatch, {"default": model})
        mode = await select_ad_hoc_team_mode(
            "What are your thoughts on this approach?",
            result.eligible_member_names,
            mock_config,
            runtime_paths_for(mock_config),
        )

        assert mode == TeamMode.COLLABORATE


@pytest.mark.asyncio
@pytest.mark.parametrize(("choice", "expected"), [("collaborate", TeamMode.COLLABORATE), (None, TeamMode.COORDINATE)])
async def test_team_mode_uses_choice_judgment_or_keeps_provisional_mode(
    tmp_path,
    monkeypatch,
    choice,
    expected,
):
    """The dedicated judge can refine the team mode; abstention keeps the action's mode."""
    config = Config(
        models={"default": ModelConfig(provider="openai", id="routing")},
        judgments={"team-mode": LLMJudgmentConfig(provider="llm", model="default")},
        router=RouterConfig(judgment="team-mode"),
    )
    model = ScriptedModel([answer(json.dumps({"choice": choice}))])
    install_model_providers(monkeypatch, {"default": model})
    assert (
        await select_ad_hoc_team_mode(
            "Compare the two sketches",
            ["maya", "fin"],
            config,
            test_runtime_paths(tmp_path),
            fallback_mode=TeamMode.COORDINATE,
        )
        is expected
    )
    body = json.loads(model.requests[0].messages[-1].get_content_string())
    assert body["question"]["id"] == "team_mode"
    assert set(body["question"]["criteria"]) == {"coordinate", "collaborate"}


@pytest.mark.asyncio
@pytest.mark.parametrize(("threshold", "expected"), [(0.7, TeamMode.COLLABORATE), (0.71, TeamMode.COORDINATE)])
async def test_team_mode_uses_the_router_threshold(tmp_path, monkeypatch, threshold: float, expected: TeamMode) -> None:
    """A low-confidence judgment keeps the provisional mode; accepted choices can change it."""
    config = Config.model_validate(
        {"judgments": {"default": {"provider": "typesafe"}}, "router": {"threshold": threshold}},
    )
    paths = replace(test_runtime_paths(tmp_path), process_env={"TYPESAFE_API_KEY": "synthetic"})

    async def post(_self: JudgmentClient, body: bytes) -> bytes:
        assert tuple(json.loads(body)["questions"]) == ("team_mode",)
        return json.dumps(
            {
                "model": _PINNED_MODEL,
                "answers": {
                    "team_mode": {
                        "type": "choice",
                        "choice": "collaborate",
                        "confidence": 0.7,
                        "probabilities": {"collaborate": 0.9, "coordinate": 0.1},
                    },
                },
                "usage": {"input_tokens": 20, "output_tokens": 1},
            },
        ).encode()

    install_judgment_post(monkeypatch, post)
    assert (
        await select_ad_hoc_team_mode(
            "Compare the two sketches",
            ["maya", "fin"],
            config,
            paths,
            fallback_mode=TeamMode.COORDINATE,
        )
        is expected
    )


@pytest.mark.asyncio
async def test_team_mode_uses_router_model_and_falls_back_on_timeout(tmp_path, monkeypatch):
    """An otherwise hung router-model call is cancelled at the mode decision's bound."""
    config = Config(
        models={
            "default": ModelConfig(provider="openai", id="reply"),
            "router_only": ModelConfig(provider="openai", id="routing"),
        },
        router=RouterConfig(model="router_only"),
    )
    model = _mode_model("collaborate", "joint feedback")
    install_model_providers(monkeypatch, {"router_only": model})

    async def time_out(call, **kwargs: float) -> None:
        assert kwargs == {"timeout": 5.0}
        # Complete the fake model call to prove the alias used, then simulate expiry without five seconds of wall time.
        await call
        raise TimeoutError

    monkeypatch.setattr("mindroom.teams.formation.asyncio.wait_for", time_out)
    assert (
        await select_ad_hoc_team_mode(
            "Compare the two sketches",
            ["maya", "fin"],
            config,
            test_runtime_paths(tmp_path),
            fallback_mode=TeamMode.COORDINATE,
        )
        is TeamMode.COORDINATE
    )
    assert len(model.requests) == 1
