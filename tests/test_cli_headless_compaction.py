"""Regression tests for compaction policy in ad-hoc headless CLI runs."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from mindroom import execution_preparation
from mindroom.history.policy import resolve_history_preparation_inputs
from tests.budget_helpers import priced_model
from tests.fakes.scripted_model import ScriptedModel, answer, calls, tool_call
from tests.headless_cli_helpers import cli_fixture, configured_agent, run_state  # noqa: F401 - pytest fixture.
from tests.support.turn_mocks import install_model_providers

if TYPE_CHECKING:
    from mindroom.config.main import Config
    from mindroom.history.types import HistoryPreparationInputs, ResolvedHistorySettings
    from tests.headless_cli_helpers import Cli


@pytest.mark.parametrize("model", ["default", "default@high"])
def test_ad_hoc_lead_keeps_workflow_child_compaction(cli: Cli, monkeypatch: pytest.MonkeyPatch, model: str) -> None:
    """An unwindowed lead stays quiet without disabling a windowed workflow child's compaction."""
    data = configured_agent()
    data["models"]["default"]["reasoning"] = {"levels": ["low", "high"], "default": "low"}
    data["models"]["windowed"] = priced_model("windowed") | {"context_window": 200_000}
    cli.config(data)
    source = 'from mindroom.workflow import agent\ndef main(args): return agent("Answer", model="windowed")'
    start = tool_call("workflow_write", "start", action="start", source=source, background_after=30)
    lead = ScriptedModel([calls(start), answer("Done")])
    child = ScriptedModel([answer("Workflow answer")])
    install_model_providers(monkeypatch, {model: lead, "windowed": child})
    child_history = []

    def capture(
        *,
        config: Config,
        history_settings: ResolvedHistorySettings,
        active_model_name: str,
        active_context_window: int | None,
    ) -> HistoryPreparationInputs:
        inputs = resolve_history_preparation_inputs(
            config=config,
            history_settings=history_settings,
            active_model_name=active_model_name,
            active_context_window=active_context_window,
        )
        if active_model_name == "windowed":
            child_history.append((inputs.execution_plan, config.defaults.compaction))
        return inputs

    monkeypatch.setattr(execution_preparation, "resolve_history_preparation_inputs", capture)
    result = cli.invoke("run", "Run a workflow", "-m", model, "-T", "workflow", "--local-tools")
    assert run_state(result)["text"] == "Done"
    assert "Compaction unavailable for this run" not in result.stderr
    ((plan, defaults),) = child_history
    assert plan.automatic_compaction
    assert plan.text_compaction_available
    assert plan.active_context_window == 200_000
    assert defaults is not None
    assert defaults.enabled
