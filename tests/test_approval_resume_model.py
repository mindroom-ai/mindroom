"""A saved approval's resume runs its tool calls on the model its run uses.

A saved approval may name no runtime model, and then its run uses the entity's configured model. The resumed calls
carry that model, so a tool that follows the reply's model, such as ``claude_agent``, sees the one the run uses.
Each test pauses a real reply on the gated ``write_report`` and resumes it through the production approval
execution under a tool context that names no model.
"""

from __future__ import annotations

from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING

import pytest

from mindroom.config.agent import AgentConfig, TeamConfig
from mindroom.config.main import Config
from mindroom.config.models import BackgroundToolJobsConfig, DefaultsConfig, ModelConfig
from mindroom.hooks.decorators import hook
from mindroom.llm.errors import QUOTA_EXHAUSTED, ProviderError
from mindroom.providers.pipeline.fallback import ChainModel, fallback_stream
from mindroom.providers.pipeline.wrapped import WrappedProvider
from mindroom.response_turn import CompletedApprovalRun, PausedAttempt
from mindroom.run_metadata_keys import AI_RUN_METADATA_KEY, PREPARED_HISTORY_MODEL_RUN_METADATA_KEY
from mindroom.tool_system.context_scope import current_tool_call, get_tool_runtime_context
from mindroom.tool_system.worker_routing import ToolExecutionIdentity
from tests.access_schema_support import with_responder_access
from tests.delegation_helpers import (
    ReportTools,
    ScriptedAgents,
    _runtime_paths,
    approval_calls_for,
    approval_executor,
    registered_report_tool,
    respond,
    respond_team,
    resume,
    resume_team,
    stored_run,
)
from tests.fakes.scripted_model import Await, ScriptedModel, answer, calls, tool_call
from tests.identity_helpers import entity_ids
from tests.support.plugins import publish_hook_plugin

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.hooks.context import AfterAnswerContext, BeforeRequestContext, RequestMessage

pytestmark = pytest.mark.asyncio

REQUESTER = "@alice:example.org"
ROOM = "!room:example.org"
THREAD = "$thread:example.org"


def _config(tmp_path: Path) -> Config:
    """Return ``code`` on the ``writer`` model, alone and as the only member of ``squad`` on the ``lead`` model."""
    paths = _runtime_paths(tmp_path)
    config = with_responder_access(
        Config(
            agents={"code": AgentConfig(display_name="Code", model="writer", tools=["report"])},
            teams={
                "squad": TeamConfig(
                    display_name="Squad",
                    role="Writes reports.",
                    agents=["code"],
                    mode="coordinate",
                    model="lead",
                ),
            },
            models={
                "default": ModelConfig(provider="openai", id="default-model"),
                "writer": ModelConfig(provider="openai", id="writer-model"),
                "lead": ModelConfig(provider="openai", id="lead-model"),
            },
            defaults=DefaultsConfig(tools=[]),
            memory={"backend": "none"},
            tool_approval={"rules": [{"match": "write_report", "action": "require_approval"}]},
            # These replies pause for approval and resume from the stored pause.
            background_tool_jobs=BackgroundToolJobsConfig(enabled=False),
        ),
        "code",
        users=[REQUESTER],
    )
    entity_ids(config, paths)
    return config


@pytest.fixture
def seen_models(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str | None, str | None]]:
    """Record, for each ``write_report`` run, the tool context's model and the model its call carries."""
    seen: list[tuple[str | None, str | None]] = []

    async def write_report(self: ReportTools) -> str:
        del self
        context = get_tool_runtime_context()
        call = current_tool_call()
        seen.append(
            (
                None if context is None else context.active_model_name,
                None if call is None else call.context.model_name,
            ),
        )
        return "report written"

    monkeypatch.setattr(ReportTools, "write_report", write_report)
    return seen


async def test_an_agent_approval_resume_runs_its_tools_on_the_agent_s_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    seen_models: list[tuple[str | None, str | None]],
) -> None:
    """A resume saved without a runtime model runs on the agent's configured model, and so do its tool calls."""
    config = _config(tmp_path)
    paths = _runtime_paths(tmp_path)
    identity = ToolExecutionIdentity("matrix", "code", REQUESTER, ROOM, THREAD, THREAD, "session")
    code = ScriptedModel([calls(tool_call("write_report", "call-1")), answer("Report written.")])
    ScriptedAgents({"code": code}).install(monkeypatch)
    options = {"config": config, "runtime_paths": paths, "identity": identity}

    with registered_report_tool():
        paused = await respond("code", "Write the report", **options)
        assert isinstance(paused, PausedAttempt)
        approvals = approval_calls_for(paused, default_agent="code", toolkit_names={"write_report": "report"})
        result = await resume(
            approval_executor(config, paths),
            # The approval names no runtime model, so the resume runs on the agent's configured one.
            replace(paused, runtime_model_name=None),
            approvals,
            agent_name="code",
            **options,
            decisions={call.tool_call_id: True for call in approvals},
        )

    assert isinstance(result, CompletedApprovalRun)
    assert seen_models == [("writer", "writer")]


async def test_a_team_approval_resume_carries_the_team_s_model_on_its_calls(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    seen_models: list[tuple[str | None, str | None]],
) -> None:
    """A team's resumed member call carries the team's model, as a live turn's does, and shows the member its own."""
    config = _config(tmp_path)
    paths = _runtime_paths(tmp_path)
    identity = ToolExecutionIdentity("matrix", "squad", REQUESTER, ROOM, THREAD, THREAD, "session")
    code = ScriptedModel([calls(tool_call("write_report", "call-1")), answer("Report written.")])
    leader = ScriptedModel(
        [calls(tool_call("delegate_task_to_member", "member", member_id="code", task="Write it")), answer("Done.")],
    )
    ScriptedAgents({"code": code}, team=leader).install(monkeypatch)
    options = {"config": config, "runtime_paths": paths, "identity": identity}

    with registered_report_tool():
        paused = await respond_team("squad", "Write the report", **options)
        assert isinstance(paused, PausedAttempt)
        assert paused.runtime_model_name == "lead"
        approvals = approval_calls_for(paused, default_agent="code", toolkit_names={"write_report": "report"})
        result = await resume_team(
            "squad",
            paused,
            approvals,
            **options,
            decisions={call.tool_call_id: True for call in approvals},
        )

    assert isinstance(result, CompletedApprovalRun)
    assert seen_models == [("writer", "lead")]


@pytest.mark.parametrize("entity", ["code", "squad"])
async def test_approval_resume_fallback_preserves_the_prepared_alias(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    entity: str,
) -> None:
    """A resumed fallback answers the saved request but didn't prepare or measure its replay."""
    config = _config(tmp_path)
    paths = _runtime_paths(tmp_path)
    identity = ToolExecutionIdentity("matrix", entity, REQUESTER, ROOM, THREAD, THREAD, "session")
    prepared = "writer" if entity == "code" else "lead"
    fallback = ScriptedModel([answer("Fallback completed the report.")])
    config.models["overflow"] = ModelConfig(provider="openai", id="overflow-model")

    async def reject() -> None:
        msg = "Synthetic quota rejection after approval"
        raise ProviderError(msg, provider="openai", code=QUOTA_EXHAUSTED)

    code = ScriptedModel([calls(tool_call("write_report", "call-1"))])
    leader = ScriptedModel([calls(tool_call("delegate_task_to_member", "member", member_id="code", task="Write it"))])
    primary = code if entity == "code" else leader
    wrapped = WrappedProvider(
        primary,
        partial(
            fallback_stream,
            model_name=prepared,
            chain=[ChainModel("overflow", 64_000, lambda: fallback, entity)],
            cooldown_key=f"approval-prepared-{entity}",
        ),
    )
    ScriptedAgents({"code": wrapped if entity == "code" else code}, team=wrapped).install(monkeypatch)
    options = {"config": config, "runtime_paths": paths, "identity": identity}

    with registered_report_tool():
        start = respond if entity == "code" else respond_team
        paused = await start(entity, "Write the report", **options)
        assert isinstance(paused, PausedAttempt)
        before = stored_run(entity, paused.run_id, **options)
        assert before.model_name == prepared
        assert before.metadata is not None
        assert AI_RUN_METADATA_KEY in before.metadata
        assert PREPARED_HISTORY_MODEL_RUN_METADATA_KEY not in before.metadata
        approvals = approval_calls_for(paused, default_agent="code", toolkit_names={"write_report": "report"})
        decisions = {call.tool_call_id: True for call in approvals}
        primary.turns[:] = [[Await(reject)]]
        if entity == "code":
            result = await resume(
                approval_executor(config, paths),
                paused,
                approvals,
                agent_name=entity,
                **options,
                decisions=decisions,
            )
        else:
            code.turns[:] = [answer("The member wrote the report.")]
            result = await resume_team(entity, paused, approvals, **options, decisions=decisions)

    assert isinstance(result, CompletedApprovalRun)
    assert len(fallback.requests) == 1
    after = stored_run(entity, paused.run_id, **options)
    assert after.model_name == "overflow"
    assert after.metadata is not None
    assert after.metadata[AI_RUN_METADATA_KEY] == before.metadata[AI_RUN_METADATA_KEY]
    assert after.metadata[PREPARED_HISTORY_MODEL_RUN_METADATA_KEY] == prepared


async def test_resume_rewrites_original_messages_and_keeps_the_continuation_count(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A folded request does not become the source of truth across a durable approval pause."""
    config = _config(tmp_path)
    paths = _runtime_paths(tmp_path)
    identity = ToolExecutionIdentity("matrix", "code", REQUESTER, ROOM, THREAD, THREAD, "session")
    model = ScriptedModel([answer("Progress"), calls(tool_call("write_report", "call-1")), answer("Written")])
    ScriptedAgents({"code": model}).install(monkeypatch)
    seen: list[tuple[str, ...]] = []
    counts: list[int] = []

    @hook("turn:before_request", agents=["code"], rooms=[ROOM])
    async def fold(ctx: BeforeRequestContext) -> tuple[RequestMessage, ...]:
        seen.append(tuple(m.text for m in ctx.messages))
        return tuple(replace(m, text="Folded") if "Write the report" in m.text else m for m in ctx.messages)

    @hook("turn:after_answer", agents=["code"])
    async def continue_once(ctx: AfterAnswerContext) -> None:
        counts.append(ctx.continuations)
        if ctx.continuations == 0:
            ctx.continue_with("Finish the report")
        else:
            ctx.stop()

    plugins = publish_hook_plugin(config, paths, "fold", [fold, continue_once])
    options = {"config": config, "runtime_paths": paths, "identity": identity, "hook_registry": plugins.hooks}
    with registered_report_tool():
        paused = await respond("code", "Write the report", **options)
        assert isinstance(paused, PausedAttempt)
        approvals = approval_calls_for(paused, default_agent="code", toolkit_names={"write_report": "report"})
        result = await resume(
            approval_executor(config, paths),
            paused,
            approvals,
            agent_name="code",
            **options,
            decisions={"call-1": True},
        )
    assert isinstance(result, CompletedApprovalRun)
    assert counts == [0, 1]
    assert len(seen) == len(model.requests) == 3
    assert all(any("Write the report" in text for text in original) for original in seen), seen
    assert all("Folded" in [m.authored_text() for m in request.messages] for request in model.requests)
