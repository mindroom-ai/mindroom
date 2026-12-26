"""The owned path reproduces the prompt goldens: every request of each helper call, Matrix reply, and voice call.

Helper call sites, Matrix replies, and voice calls send their requests through the owned provider layer, so one
recorder compares every request they send, byte for byte, with the golden, beside whatever a voice call exports to
the realtime model. The team goldens are compared in ``tests/teams/test_prompt_parity.py``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from mindroom.agent_loop.build import prompt_for_turn
from mindroom.agent_loop.prompt import (
    _MATRIX_MARKDOWN_OUTPUT_FORMAT,
    _MATRIX_TOOL_FOLDING_FORMAT,
    MARKDOWN_OUTPUT_FORMAT,
    PromptSpec,
    _render_instructions,
    render_system_messages,
)
from mindroom.agents import create_agent
from mindroom.config.agent import AgentConfig
from mindroom.config.main import Config
from mindroom.config.models import DefaultsConfig, ModelConfig
from mindroom.llm.messages import Message, system_text
from mindroom.prompts import AGENT_IDENTITY_CONTEXT_TEMPLATE
from mindroom.tool_system.plugins import config_plugins
from mindroom.tool_system.worker_routing import ToolExecutionIdentity
from tests.agno_parity import prompt_scenarios
from tests.agno_parity.golden_files import render
from tests.agno_parity.prompt_scenarios import (
    FIXTURE_DIR,
    SCENARIOS,
    golden_path,
    load_golden,
    record_scenario,
    regenerated_golden,
)
from tests.fakes.scripted_model import ScriptedModel
from tests.runtime_fixture_helpers import bind_runtime_paths, test_runtime_paths
from tests.support.turn_mocks import install_model_providers
from tests.turn_model_helpers import turn_model

if TYPE_CHECKING:
    from pathlib import Path

_METER = "`[meter]` lines are runtime telemetry for your use, not messages; never reply to them."

GOLDENS = sorted(path.stem for path in FIXTURE_DIR.glob("*.json"))
TEAM = [name for name in GOLDENS if name.startswith("team_")]
RECORDED = [name for name in GOLDENS if name not in TEAM]


def test_every_golden_is_compared_here_or_by_the_team_prompt_tests() -> None:
    """Each prompt golden is compared by this module or by ``tests/teams/test_prompt_parity.py``."""
    assert set(GOLDENS) == set(SCENARIOS)
    assert sorted({*RECORDED, *TEAM}) == GOLDENS


@pytest.mark.asyncio
@pytest.mark.parametrize("name", RECORDED)
async def test_recorded_requests_equal_the_goldens(name: str, tmp_path: Path) -> None:
    """Each entry point sends its golden requests byte for byte, through the owned provider layer.

    The golden also holds what a scenario hands a model outside MindRoom's loop, such as a realtime call's
    instructions and tools; the realtime call's model is LiveKit's, so its golden pins only what the call exports.
    """
    recorded = await record_scenario(name, tmp_path)

    regenerated = regenerated_golden(name, recorded, tmp_path)
    assert regenerated == load_golden(name)
    assert render(regenerated) == golden_path(name).read_text(encoding="utf-8")
    assert recorded.calls or recorded.output.exported is not None
    # Every request, the compaction summary included, went through the provider registry rather than an Agno model.
    assert all(isinstance(message, Message) for call in recorded.calls for message in call.messages)


@pytest.mark.asyncio
async def test_subagent_gets_automatic_compaction_guidance(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The named subagent gets the instructions through the real delegation path."""
    monkeypatch.setitem(prompt_scenarios._ANTHROPIC, "context_window", 200_000)
    run = await record_scenario("delegated_child_run", tmp_path)
    child_prompts = [
        call.messages[0].get_content_string()
        for call in run.calls
        if "You are Researcher" in call.messages[0].get_content_string()
    ]
    assert child_prompts
    for stable in child_prompts:
        assert (
            "automatically once it passes 160k tokens (the second number after `ctx`), and no later than 184k" in stable
        )
        assert "compact sooner" not in stable


@pytest.mark.asyncio
async def test_cascaded_voice_prompt_is_unchanged_when_compaction_is_available(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A cascaded voice call goes through the reply code but keeps its existing prompt."""
    monkeypatch.setitem(prompt_scenarios._ANTHROPIC, "context_window", 200_000)
    run = await record_scenario("voice_call_cascaded", tmp_path)
    [call] = run.calls
    stable = call.messages[0].get_content_string()
    assert _METER in stable
    assert "MindRoom compacts your context" not in stable


def test_instructions_render_as_bullets_unless_one_is_a_block() -> None:
    """One instruction stays verbatim, single-line ones become bullets, and a multi-line one keeps its own layout.

    Each is stripped, so a block that ends with a newline is still one blank line from the next.
    """
    assert _render_instructions(["Answer briefly.\n"]) == "Answer briefly.\n"
    assert _render_instructions(["Answer briefly.", " Cite sources. "]) == "- Answer briefly.\n- Cite sources."
    assert _render_instructions(["Answer briefly.", "When unsure:\n- say so\n"]) == (
        "- Answer briefly.\n\nWhen unsure:\n- say so"
    )
    assert _render_instructions(["When unsure:\n- say so\n", "Then:\n- stop\n"]) == (
        "When unsure:\n- say so\n\nThen:\n- stop"
    )


def test_sections_render_as_a_stable_part_and_a_turn_part() -> None:
    """Each input lands in its section, one blank line apart; the turn context is its own system message, last."""
    spec = PromptSpec(
        persona="Persona.\n",
        role="Role.",
        instructions=("One.", "Two."),
        markdown=True,
        meter_instructions=_METER,
        tool_instructions=("Toolkit guidance.\n", "More guidance."),
        turn_context="<context>\n",
        skills_block="<skills_system>\n</skills_system>",
        knowledge_block="<knowledge_base>\n</knowledge_base>",
    )

    stable, turn = render_system_messages(spec)
    assert stable.content == (
        f"Persona.\n\n<your_role>\nRole.\n</your_role>\n\n{MARKDOWN_OUTPUT_FORMAT}\n\n- One.\n- Two.\n\n"
        f"{_METER}\n\nToolkit guidance.\n\nMore guidance.\n\n<skills_system>\n</skills_system>\n\n"
        "<knowledge_base>\n</knowledge_base>"
    )
    assert (stable.role, turn.role, turn.content) == ("system", "system", "<context>")


def test_a_changed_turn_context_leaves_the_stable_part_byte_identical() -> None:
    """Only the turn part carries the turn's context, so the cacheable stable part is the same every turn."""
    spec = PromptSpec(role="Role.", instructions=("One.",), turn_context="Monday.")

    monday = render_system_messages(spec)
    tuesday = render_system_messages(PromptSpec(role="Role.", instructions=("One.",), turn_context="Tuesday."))

    assert monday[0].content == tuesday[0].content == "<your_role>\nRole.\n</your_role>\n\nOne."
    assert (monday[1].content, tuesday[1].content) == ("Monday.", "Tuesday.")


def test_empty_sections_and_parts_add_nothing() -> None:
    """An empty skills block or a blank role adds no section, and a prompt without turn context sends one message."""
    [stable] = render_system_messages(PromptSpec(role="Role.", skills_block="", instructions=()))
    assert stable.content == "<your_role>\nRole.\n</your_role>"
    [turn] = render_system_messages(PromptSpec(role=" ", instructions=(), turn_context="Today."))
    assert turn.content == "Today."


def test_matrix_prompt_examples_are_unbackticked() -> None:
    """Show links, math, and mentions the way models should emit them, not as inline code."""
    examples = (
        "<https://matrix.to/#/!room_id>",
        "[label](https://matrix.to/#/!room_id/$event_id)",
        "<https://matrix.to/#/!room_id/$event_id>",
        "[label](url)",
        "<url>",
        "$inline$",
        "$$display$$",
    )
    for example in examples:
        assert example in _MATRIX_MARKDOWN_OUTPUT_FORMAT
        assert f"`{example}`" not in _MATRIX_MARKDOWN_OUTPUT_FORMAT

    assert "@alice:example.org" in AGENT_IDENTITY_CONTEXT_TEMPLATE
    assert "`@alice:example.org`" not in AGENT_IDENTITY_CONTEXT_TEMPLATE


def test_agent_markdown_format_uses_matrix_rules_only_inside_matrix(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Matrix agents receive Matrix Markdown rules; outside-Matrix agents receive generic Markdown guidance."""
    runtime_paths = test_runtime_paths(tmp_path)
    config = bind_runtime_paths(
        Config(
            agents={
                "general": AgentConfig(
                    display_name="GeneralAgent",
                    role="General assistant",
                    rooms=[],
                    include_default_tools=False,
                    markdown=True,
                ),
                "plain": AgentConfig(
                    display_name="PlainAgent",
                    role="Plain assistant",
                    rooms=[],
                    include_default_tools=False,
                    markdown=False,
                ),
            },
            defaults=DefaultsConfig(tools=[]),
            models={"default": ModelConfig(provider="openai", id="gpt-6-astra")},
        ),
        runtime_paths,
    )
    install_model_providers(monkeypatch, {"default": ScriptedModel([])})
    plugins = config_plugins(config, runtime_paths)

    matrix_build = create_agent(
        "general",
        config,
        runtime_paths,
        execution_identity=None,
        model=turn_model(config, runtime_paths, "general"),
        knowledge=None,
        plugins=plugins,
    )
    outside_build = create_agent(
        "general",
        config,
        runtime_paths,
        execution_identity=ToolExecutionIdentity("openai_compat", "general", None, None, None, None, None),
        model=turn_model(config, runtime_paths, "general"),
        knowledge=None,
        plugins=plugins,
    )
    plain_build = create_agent(
        "plain",
        config,
        runtime_paths,
        execution_identity=None,
        model=turn_model(config, runtime_paths, "plain"),
        knowledge=None,
        plugins=plugins,
    )

    matrix_text = system_text(prompt_for_turn(matrix_build))
    outside_text = system_text(prompt_for_turn(outside_build))
    plain_text = system_text(prompt_for_turn(plain_build))

    assert _MATRIX_MARKDOWN_OUTPUT_FORMAT in matrix_text
    assert "add a language tag to fenced code blocks" in matrix_text
    assert "GFM tables" in matrix_text
    assert "Mermaid fences (```mermaid)" in matrix_text
    assert "GitHub callouts (`> [!NOTE]`, `> [!TIP]`, `> [!IMPORTANT]`, `> [!WARNING]`, `> [!CAUTION]`)" in matrix_text
    assert "footnotes (`[^1]` / `[^1]: ...`)" in matrix_text
    assert (
        "External image URLs (`![](https://...)`) are not rendered; link to them with [label](url) or <url> instead."
        in matrix_text
    )
    assert "blank lines around inner Markdown" in matrix_text
    assert "<span data-mx-spoiler>...</span>" in matrix_text
    assert "<https://matrix.to/#/!room_id>" in matrix_text
    assert "<https://matrix.to/#/!room_id/$event_id>" in matrix_text
    assert r"(not `\(...\)`/`\[...\]`)." in matrix_text
    # Tool-less Matrix agents omit the tool-folding rule.
    assert _MATRIX_TOOL_FOLDING_FORMAT not in matrix_text
    assert MARKDOWN_OUTPUT_FORMAT in outside_text
    assert _MATRIX_MARKDOWN_OUTPUT_FORMAT not in outside_text
    assert "Mermaid fences" not in outside_text
    assert "<span data-mx-spoiler>" not in outside_text
    assert "<https://matrix.to/#/!room_id>" not in outside_text
    assert _MATRIX_TOOL_FOLDING_FORMAT not in outside_text
    assert MARKDOWN_OUTPUT_FORMAT not in plain_text
    assert _MATRIX_TOOL_FOLDING_FORMAT not in plain_text

    config.agents["general"].tools = ["calculator"]
    tool_build = create_agent(
        "general",
        config,
        runtime_paths,
        execution_identity=None,
        model=turn_model(config, runtime_paths, "general"),
        knowledge=None,
        plugins=plugins,
    )
    tool_text = system_text(prompt_for_turn(tool_build))
    assert _MATRIX_MARKDOWN_OUTPUT_FORMAT in tool_text
    assert _MATRIX_TOOL_FOLDING_FORMAT in tool_text
    assert "self-contained final answer after your last tool call" not in plain_text
