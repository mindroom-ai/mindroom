"""Check the application log text decision independently of log formatting."""

from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from mindroom.ai_policy import (
    agent_ai_policy_scope,
    current_ai_policy_scope,
    rebind_ai_policy_scope,
    subagent_ai_policy_scope,
    team_ai_policy_scope,
)
from mindroom.api.openai_compat import api_execution_identity
from mindroom.config.agent import AgentConfig, TeamConfig
from mindroom.config.main import Config
from mindroom.constants import TEAM_MODEL_PREFIX
from mindroom.delegation.lifecycle import ChildRunObservation, bind_child_run, child_tool_runtime_context
from mindroom.llm.request_context import bind_logging_config
from mindroom.logging_config import text_shape
from mindroom.tool_system.call_record import recording_tool_call_summaries
from mindroom.tool_system.logging_text import text_log_field
from mindroom.tool_system.runtime_context import ToolRuntimeSupport, member_tool_scope, tool_execution_scope
from mindroom.tool_system.worker_routing import (
    ExecutionChannel,
    ToolExecutionIdentity,
    bind_detached_execution_identity,
)
from tests.delegation_helpers import turn_tool_context
from tests.runtime_fixture_helpers import test_runtime_paths
from tests.tool_job_helpers import job_child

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

    identity = ToolExecutionIdentity("matrix", "first", None, None, None, None, None)
    with (
        agent_ai_policy_scope(text_config, "first"),
        bind_logging_config(publish),
        bind_detached_execution_identity(identity),
    ):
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


@pytest.mark.parametrize("kind", ["direct", "rebuilt", "self-copy"])
def test_matrix_background_attribution(text_config: Config, tmp_path: Path, kind: str) -> None:
    """The host and actor can be the same even when the original turn was a team with a veto."""
    text_config.agents["other"].log_llm_requests = False
    identity = ToolExecutionIdentity(
        "matrix",
        "first",
        requester_id="@alice:example.org",
        room_id="!room:example.org",
        thread_id=None,
        resolved_thread_id=None,
        session_id="session",
    )
    direct = turn_tool_context(text_config, test_runtime_paths(tmp_path), identity)
    with (
        tool_execution_scope(direct),
        team_ai_policy_scope(text_config, ("first", "other")),
        bind_logging_config(lambda: text_config),
    ):
        assert text_log_field("query", _PAYLOAD) == _SHAPE

    context = direct
    if kind != "direct":
        support = MagicMock(spec=ToolRuntimeSupport)
        support.build_context.return_value = direct
        context = ToolRuntimeSupport.context_for_identity(support, direct.execution_identity)
        assert context is not None
    if kind == "self-copy":
        child = replace(job_child(), caller_agent_name="first", child_agent_name="first", workflow_run_id="workflow")
        with bind_child_run(ChildRunObservation(child, MagicMock())):
            context = child_tool_runtime_context(context, child, config=text_config)

    assert context.execution_identity.agent_name == context.execution_identity.recipient == "first"
    with (
        tool_execution_scope(context),
        agent_ai_policy_scope(text_config, "first"),
        bind_logging_config(lambda: text_config),
    ):
        assert text_log_field("query", _PAYLOAD) == (_TEXT if kind == "direct" else _SHAPE)


@pytest.mark.parametrize(
    ("channel", "recipient", "configured_team", "attributed"),
    [
        ("matrix", "other", None, True),
        ("matrix", "crew", "crew", True),
        ("openai_compat", f"{TEAM_MODEL_PREFIX}crew", "crew", True),
        ("matrix", f"{TEAM_MODEL_PREFIX}crew", "crew", False),
    ],
)
@pytest.mark.parametrize("removed", [False, True])
def test_member_logging_requires_attribution_for_its_transport(
    text_config: Config,
    tmp_path: Path,
    channel: ExecutionChannel,
    recipient: str,
    configured_team: str | None,
    *,
    attributed: bool,
    removed: bool,
) -> None:
    """A fresh member or child scope does not stand in for the team or parent that answers for it."""
    live = text_config.model_copy(deep=True)
    if removed:
        if configured_team:
            del live.teams[configured_team]
        else:
            del live.agents[recipient]
    identity = (
        api_execution_identity(recipient, None, "synthetic-session", test_runtime_paths(tmp_path))
        if channel == "openai_compat"
        else ToolExecutionIdentity(channel, recipient, None, None, None, None, None)
    )
    with (
        bind_detached_execution_identity(identity),
        member_tool_scope("first", "default"),
        bind_logging_config(lambda: live),
    ):
        with team_ai_policy_scope(text_config, ("first", "other"), team_name=configured_team):
            assert text_log_field("query", _PAYLOAD) == (_TEXT if attributed and not removed else _SHAPE)
            if attributed and not removed:
                live.agents["other"].log_llm_requests = False
                assert text_log_field("query", _PAYLOAD) == _SHAPE
        scope = (
            agent_ai_policy_scope(text_config, "first")
            if configured_team
            else subagent_ai_policy_scope(text_config, recipient, "first")
        )
        with scope:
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
