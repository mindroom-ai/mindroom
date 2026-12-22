"""Saved workflow discovery is optional even when a turn can take a model plan."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest

from mindroom.agent_modes import set_agent_mode
from mindroom.hooks.decorators import hook
from mindroom.hooks.types import EVENT_TURN_RESOLVE_PLAN, TurnPlan, WorkflowPlan
from mindroom.participation import ParticipationGate
from mindroom.runtime_resolution import resolve_agent_storage
from mindroom.script_runs import manager
from mindroom.turn_model import TurnModel
from mindroom.turn_plan import resolve_turn_plan
from mindroom.turn_record import SourceDisposition
from mindroom.workflow_runs.saved import list_saved, save_source
from tests.response_runner_helpers import _plain_request, _target
from tests.test_direct_workflow_reply import _draft_request
from tests.test_reply_endings_characterization import _silent_schedule, _turn
from tests.test_workflow_direct_accounting import _SOURCE, _planner

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.hooks.context import TurnPlanContext

pytestmark = pytest.mark.asyncio
_MODEL_PLAN = TurnPlan(
    model_name="default",
    agent_mode="standard",
    routing_metadata={"turn-events": {"route": "model"}},
)


async def _resolve(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    gate: str,
) -> tuple[TurnPlanContext, TurnPlan | None]:
    monkeypatch.setattr(manager, "background_script_supervision_supported", lambda: True)
    turn = await _turn(tmp_path, monkeypatch, streaming=False, scripts={}, tools=("workflow",))
    config, paths = turn.bot.config, turn.bot.runtime_paths
    config.defaults.allow_shell_without_worker = True
    config.background_tool_jobs.enabled = True

    @hook(EVENT_TURN_RESOLVE_PLAN, priority=200)
    async def fallback(_ctx: TurnPlanContext) -> TurnPlan:
        return TurnPlan(model_name="default", agent_mode="standard", routing_metadata={"route": "model"})

    contexts, _ = _planner(turn, fallback)
    runtime = turn.runner.deps.tool_runtime
    target = _target()
    request = _plain_request(target)
    identity = runtime.build_execution_identity(target=target, user_id=request.user_id)
    storage = resolve_agent_storage("general", config, paths, identity)
    save_source(storage.workspace(config, paths, create=True).root, "report", _SOURCE)
    participation = ParticipationGate() if gate in {"pending", "approved"} else None
    if gate == "approved":
        assert participation is not None
        participation.approve_existing_response()
    elif gate == "mode-pin":
        set_agent_mode(paths, storage.state_root, "general", target.session_id, "standard")
    elif gate == "model-loop":
        request = replace(request, disposition=SourceDisposition.GOAL)
    elif gate == "media":
        request = replace(request, attachment_ids=("attachment",))
    elif gate == "regeneration":
        request = replace(request, edit_regeneration=True)
    elif gate == "rerun":
        request = replace(request, rerun_of_event_id="$earlier")
    elif gate == "no-report":
        request = _silent_schedule(request)
    elif gate == "no-tools":
        request = _draft_request(request)
        monkeypatch.setattr("mindroom.turn_plan.resolve_agent_tools", lambda *_: pytest.fail("resolved tools"))
        monkeypatch.setattr("mindroom.turn_plan.minimal_mode_problems", lambda *_: pytest.fail("ran preflight"))

    model = TurnModel("default", "default", None, gate == "model-pin")
    plan = await resolve_turn_plan(
        runtime,
        request,
        model,
        identity,
        participation=participation,
        replay=gate == "replay",
    )
    [context] = contexts
    return context, plan


@pytest.mark.parametrize(
    ("gate", "reads"),
    [
        ("ordinary", 1),
        ("approved", 1),
        ("replay", 0),
        ("pending", 0),
        ("model-loop", 0),
        ("model-pin", 0),
        ("mode-pin", 0),
        ("media", 0),
        ("regeneration", 0),
        ("rerun", 0),
        ("no-report", 0),
        ("no-tools", 0),
    ],
)
async def test_workflow_discovery_is_lazy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    gate: str,
    reads: int,
) -> None:
    """A rejected workflow must neither read saved files nor claim the fallback planner's metadata."""
    with patch("mindroom.turn_plan.list_saved", wraps=list_saved) as listing:
        context, plan = await _resolve(tmp_path, monkeypatch, gate)
    assert listing.call_count == reads
    assert context.available_workflows == (("report",) if reads else ())
    if reads:
        assert plan == TurnPlan(
            workflow=WorkflowPlan(name="report", args={"text": "Saved answer"}),
            routing_metadata={"turn-events": {}},
        )
    else:
        assert plan == replace(
            _MODEL_PLAN,
            model_name=None if gate == "model-pin" else "default",
            agent_mode=None if gate == "mode-pin" else "standard",
        )
    if gate == "no-tools":
        assert context.available_tools == ()
        assert not context.minimal_mode_available


@pytest.mark.parametrize(("step", "error"), [("require_workflow_placement", ValueError), ("list_saved", OSError)])
async def test_discovery_error_preserves_model_plan(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    step: str,
    error: type[Exception],
) -> None:
    """Unavailable placement or storage removes workflows, not ordinary proposals."""
    with patch(f"mindroom.turn_plan.{step}", side_effect=error) as failed:
        context, plan = await _resolve(tmp_path, monkeypatch, "ordinary")
    failed.assert_called_once()
    assert context.available_workflows == ()
    assert plan == _MODEL_PLAN
