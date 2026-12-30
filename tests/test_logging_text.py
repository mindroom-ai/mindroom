"""Check the application log text decision independently of log formatting."""

from contextlib import nullcontext

import pytest

from mindroom.ai_policy import (
    agent_ai_policy_scope,
    current_ai_policy_scope,
    rebind_ai_policy_scope,
    team_ai_policy_scope,
)
from mindroom.config.agent import AgentConfig, TeamConfig
from mindroom.config.main import Config
from mindroom.llm.request_context import bind_logging_config
from mindroom.logging_config import text_shape
from mindroom.logging_text import text_log_field
from mindroom.tool_system.call_record import recording_tool_call_summaries
from mindroom.tool_system.worker_routing import ToolExecutionIdentity, bind_detached_execution_identity

_PAYLOAD = "Synthetic single-agent test query"
_SHAPE = {"query_shape": text_shape(_PAYLOAD)}
_TEXT = {"query_text": _PAYLOAD}


@pytest.fixture
def text_config() -> Config:
    """An invented logging policy shared by an ordinary agent and a two-agent team."""
    return Config(
        agents={"first": AgentConfig(display_name="First"), "other": AgentConfig(display_name="Other")},
        teams={"crew": TeamConfig(display_name="Crew", role="Answer.", agents=["first", "other"])},
        debug={"log_llm_requests": True},
    )


def test_ordinary_payload_checks_publication_again_at_each_event(text_config: Config) -> None:
    """Config captured at scope entry is not a permission to log later events."""
    live = text_config.model_copy(deep=True)
    reads = 0

    def publish() -> Config:
        nonlocal reads
        reads += 1
        return live

    with agent_ai_policy_scope(text_config, "first"), bind_logging_config(publish):
        assert text_log_field("query", _PAYLOAD) == _TEXT
        live.agents["first"].log_llm_requests = False
        assert text_log_field("query", _PAYLOAD) == _SHAPE
        live.agents["first"].log_llm_requests = True
        assert text_log_field("query", _PAYLOAD) == _TEXT
        del live.agents["first"]
        assert text_log_field("query", _PAYLOAD) == _SHAPE
    assert reads == 4


def test_configured_team_roster_cannot_become_less_restrictive_through_rebind(text_config: Config) -> None:
    """Retained work does not infer a new team from old members or a matching display label."""
    with team_ai_policy_scope(text_config, ("first", "other"), team_name="crew"):
        captured = current_ai_policy_scope()
    assert captured is not None
    live = text_config.model_copy(deep=True)
    with agent_ai_policy_scope(live, "first"), rebind_ai_policy_scope(captured), bind_logging_config(lambda: live):
        assert text_log_field("query", _PAYLOAD) == _TEXT
        live.teams["crew"].agents = ["first"]
        assert text_log_field("query", _PAYLOAD) == _SHAPE
        del live.teams["crew"]
        assert text_log_field("query", _PAYLOAD) == _SHAPE


@pytest.mark.parametrize("case", ["no-publication", "ambiguous", "identity-conflict", "code-mode", "worker"])
def test_unattributed_and_summary_tool_payloads_stay_shape_only(text_config: Config, case: str) -> None:
    """None of a live config, a detached worker identity or a nested agent can independently authorize text."""
    identity = ToolExecutionIdentity(
        "matrix",
        "other" if case == "identity-conflict" else "first",
        None,
        None,
        None,
        None,
        None,
    )
    with (
        nullcontext() if case == "worker" else agent_ai_policy_scope(text_config, "first"),
        agent_ai_policy_scope(text_config, "other") if case == "ambiguous" else nullcontext(),
        bind_logging_config(lambda: text_config) if case != "no-publication" else nullcontext(),
        bind_detached_execution_identity(identity),
        recording_tool_call_summaries("Code Mode") if case == "code-mode" else nullcontext(),
    ):
        assert text_log_field("query", _PAYLOAD) == _SHAPE
