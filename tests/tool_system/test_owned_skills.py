"""The owned skills toolkit offers the skill functions and prompt block the prompt goldens pin, and only reads skills."""

from __future__ import annotations

import json
import os
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import pytest

import mindroom.tool_system.skills as skills_module
from mindroom.config.agent import AgentConfig
from mindroom.config.main import Config
from mindroom.tool_system.invocation import ToolArgumentError, ToolCallContext, execute_tool_call, parse_tool_arguments
from mindroom.tool_system.output_files import ToolOutputFilePolicy
from mindroom.tool_system.skills import (
    SKILL_FUNCTION_NAMES,
    SkillsToolkit,
    build_skills_toolkit,
)
from mindroom.tool_system.tool_access import tool_definition
from mindroom.tool_system.tool_function import OUTPUT_PATH_ARGUMENT
from mindroom.tool_system.toolkits import adapt_toolkit
from mindroom.tool_system.worker_routing import agent_workspace_root_path
from tests.agno_parity.prompt_scenarios import FIXTURE_DIR

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.tool_system.tool_function import ToolFunction

AGENT_NAME = "assistant"


def _golden(name: str) -> dict[str, Any]:
    return json.loads((FIXTURE_DIR / f"{name}.json").read_text(encoding="utf-8"))


def _write_skill(root: Path, name: str, description: str, *, body: str = "Follow the steps.") -> Path:
    skill_dir = root / name
    skill_dir.mkdir(parents=True, exist_ok=True)
    (skill_dir / "SKILL.md").write_text(f"---\nname: {name}\ndescription: {description}\n---\n\n{body}\n", "utf-8")
    return skill_dir


def _write_file(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _build(
    tmp_path: Path,
    *,
    configured: list[str] | None = None,
    output_files: bool = False,
) -> SkillsToolkit:
    config = Config(agents={AGENT_NAME: AgentConfig(display_name="Assistant", role="", skills=configured or [])})
    with patch.object(skills_module, "default_skill_roots", return_value=[tmp_path / "global"]):
        toolkit = build_skills_toolkit(
            AGENT_NAME,
            config,
            workspace_root=_workspace(tmp_path),
            output_file_policy=ToolOutputFilePolicy(workspace_root=_workspace(tmp_path)) if output_files else None,
            plugin_skill_roots=(),
        )
    assert toolkit is not None
    return toolkit


def _workspace(tmp_path: Path) -> Path:
    return agent_workspace_root_path(tmp_path / "storage", AGENT_NAME)


def _write_golden_workspace(tmp_path: Path, golden: dict[str, Any]) -> None:
    for relative_path, text in golden["input"]["workspace_files"].items():
        _write_file(_workspace(tmp_path) / relative_path, text)


def _golden_skill_tools(golden: dict[str, Any], *, output_files: bool) -> list[dict[str, Any]]:
    """Return the golden's skill tools, without the output-path argument when output files are off."""
    tools = [tool for tool in golden["requests"][0]["tools"] if tool["name"] in SKILL_FUNCTION_NAMES]
    if output_files:
        return tools
    plain = json.loads(json.dumps(tools))
    for tool in plain:
        del tool["parameters"]["properties"][OUTPUT_PATH_ARGUMENT]
    return plain


@pytest.mark.parametrize("output_files", [False, True], ids=["plain", "output-files"])
def test_skill_functions_equal_the_prompt_goldens(tmp_path: Path, output_files: bool) -> None:
    """The adapted skill functions are the golden's request tools, with and without output-file wrapping."""
    golden = _golden("agent_anthropic")
    _write_golden_workspace(tmp_path, golden)

    functions = adapt_toolkit(_build(tmp_path, output_files=output_files)).functions

    assert [tool_definition(function.definition()) for function in functions] == _golden_skill_tools(
        golden,
        output_files=output_files,
    )


def test_the_prompt_block_equals_the_prompt_golden(tmp_path: Path) -> None:
    """The skills catalog section matches the prompt golden without duplicating skill tool instructions."""
    golden = _golden("agent_anthropic")
    _write_golden_workspace(tmp_path, golden)
    system_message = golden["requests"][0]["messages"][0]["content"]
    start = system_message.index("<skills_system>")
    end = system_message.index("</skills_system>") + len("</skills_system>")

    block = _build(tmp_path).prompt_block()

    assert block == system_message[start:end]
    assert "Available skills (load via skill tool, not callable directly):" in block
    assert "get_skill_instructions" not in block
    assert "execute" not in block


def test_the_prompt_block_names_no_scripts_or_references(tmp_path: Path) -> None:
    """A skill's files are listed by ``skill(name=...)``, so a new file leaves the system prompt unchanged."""
    skills_root = _workspace(tmp_path) / "skills"
    tooling = _write_skill(skills_root, "tooling", "Uses scripts.")
    _write_file(tooling / "scripts" / "run.sh", "#!/bin/sh\n")
    _write_file(tooling / "scripts" / "build.py", "print()\n")
    _write_file(tooling / "references" / "guide.md", "guide\n")
    _write_skill(skills_root, "plain", "Has nothing else.")

    block = _build(tmp_path).prompt_block()

    assert (
        "<skill>\n  <name>plain</name>\n  <description>Has nothing else.</description>\n</skill>\n"
        "<skill>\n  <name>tooling</name>\n  <description>Uses scripts.</description>\n</skill>\n</skills_system>"
    ) in block


def test_an_agent_without_skills_has_no_prompt_block(tmp_path: Path) -> None:
    """Configured skills that do not load leave a toolkit with no skills and no prompt section."""
    toolkit = _build(tmp_path, configured=["missing"])

    assert toolkit.skills == ()
    assert toolkit.prompt_block() == ""


async def _call(function: ToolFunction, arguments: dict[str, object]) -> tuple[bool, dict[str, Any]]:
    parsed = parse_tool_arguments(json.dumps(arguments), function)
    assert not isinstance(parsed, ToolArgumentError)
    outcome = await execute_tool_call(
        function,
        parsed,
        ToolCallContext(run_id="run-1", session_id="session-1", user_id=None),
        middleware=(),
    )
    return outcome.is_error, json.loads(outcome.content) if not outcome.is_error else {"text": outcome.content}


def _functions(toolkit: SkillsToolkit) -> dict[str, ToolFunction]:
    return {function.name: function for function in adapt_toolkit(toolkit).functions}


@pytest.mark.asyncio
@pytest.mark.parametrize("workspace_skill", [True, False], ids=["workspace", "configured"])
async def test_scripts_are_read_and_never_run(tmp_path: Path, workspace_skill: bool) -> None:
    """skill(name, path) returns a script's text, and a call that asks to run it fails without running it."""
    root = _workspace(tmp_path) / "skills" if workspace_skill else tmp_path / "global"
    skill_dir = _write_skill(root, "scripted", "Scripted skill")
    marker = tmp_path / "script-ran"
    script = f"#!/bin/sh\ntouch {marker}\n"
    _write_file(skill_dir / "scripts" / "hello.sh", script)
    (skill_dir / "scripts" / "hello.sh").chmod(0o755)
    function = _functions(_build(tmp_path, configured=None if workspace_skill else ["scripted"]))["skill"]

    assert set(function.parameters["properties"]) == {"name", "path"}
    assert await _call(function, {"name": "scripted", "path": "scripts/hello.sh"}) == (
        False,
        {"skill_name": "scripted", "path": "scripts/hello.sh", "content": script},
    )
    failed, _ = await _call(
        function,
        {"name": "scripted", "path": "scripts/hello.sh", "execute": True},
    )
    assert failed
    assert not marker.exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("workspace_skill", [True, False], ids=["workspace", "configured-linked-root"])
async def test_no_follow_reads_and_lazy_listing(tmp_path: Path, workspace_skill: bool) -> None:
    """Allow a linked operator root, but never follow a symlink at a support file or directory."""
    root = _workspace(tmp_path) / "skills" if workspace_skill else tmp_path / "elsewhere"
    skill_dir = _write_skill(root, "docs", "Docs skill")
    if not workspace_skill:
        (tmp_path / "global").mkdir()
        (tmp_path / "global/docs").symlink_to(skill_dir, target_is_directory=True)
    files = {
        "notes.md": "Own notes.",
        "references/deep/guide.md": "Own guide.",
        "assets/template.json": "{}",
        "references/swapped.md": "Replace me.",
    }
    for path, text in files.items():
        _write_file(skill_dir / path, text)
    _write_file(skill_dir / ".hidden/notes.md", "Hidden.")
    _write_file(skill_dir / "__pycache__/notes.md", "Cache.")
    function = _functions(_build(tmp_path, configured=None if workspace_skill else ["docs"]))["skill"]
    _, first = await _call(function, {"name": "docs"})
    assert first["files"] == sorted(files)
    (skill_dir / "references/swapped.md").unlink()
    _write_file(tmp_path / "victim.md", "Victim-only note.")
    (skill_dir / "references/swapped.md").symlink_to(tmp_path / "victim.md")
    (skill_dir / "linked-dir").symlink_to(tmp_path, target_is_directory=True)
    (skill_dir / "internal.md").symlink_to(skill_dir / "notes.md")
    os.mkfifo(skill_dir / "pipe")
    del files["references/swapped.md"]

    _, instructions = await _call(function, {"name": "docs", "path": "./SKILL.md"})
    assert instructions["content"] == (skill_dir / "SKILL.md").read_text()
    assert instructions["files"] == sorted(files)
    assert "files_truncated" not in instructions
    for path, text in files.items():
        assert await _call(function, {"name": "docs", "path": f"./{path}"}) == (
            False,
            {"skill_name": "docs", "path": path, "content": text},
        )
    for path in ("references/swapped.md", "linked-dir/victim.md", "internal.md", "pipe"):
        _, refused = await _call(function, {"name": "docs", "path": path})
        assert "error" in refused
        assert "content" not in refused


@pytest.mark.parametrize(
    "path",
    [
        "./",
        "../notes.md",
        "refs/../notes.md",
        "/notes.md",
        "C:/notes.md",
        "C:notes.md",
        "\\\\host\\path",
        "refs\\notes.md",
        "refs/CON",
        "refs/CONIN$",
        "nul.txt",
        "guide\x00.md",
        "line\nbreak.md",
        "   ",
        ".hidden/notes.md",
        "refs/__pycache__/notes.md",
        "refs//notes.md",
        "refs/notes.md/",
    ],
)
def test_skill_paths_refuse_unsafe_segments(tmp_path: Path, path: str) -> None:
    """Reject unsafe paths before attempting to open them, even when they could resolve safely."""
    _write_skill(_workspace(tmp_path) / "skills", "docs", "Docs skill")
    error = json.loads(_build(tmp_path).skill("docs", path))["error"]
    assert "safe POSIX path segments" in error


@pytest.mark.asyncio
async def test_workspace_loads_record_usage_and_configured_skills_do_not(tmp_path: Path) -> None:
    """Loading a workspace skill or one of its files feeds the learner's inactivity clock; configured skills do not."""
    workspace_skills = _workspace(tmp_path) / "skills"
    _write_file(_write_skill(workspace_skills, "local", "Workspace skill") / "references" / "notes.md", "notes")
    _write_skill(tmp_path / "global", "shared", "Configured skill")
    functions = _functions(_build(tmp_path, configured=["shared"]))
    usage_path = workspace_skills / ".usage.json"

    await _call(functions["skill"], {"name": "local", "path": "references/notes.md"})
    read = json.loads(usage_path.read_text(encoding="utf-8"))["local"]["last_used_at"]
    await _call(functions["skill"], {"name": "local"})
    await _call(functions["skill"], {"name": "shared"})

    usage = json.loads(usage_path.read_text(encoding="utf-8"))
    assert usage["local"]["last_used_at"] > read
    assert "shared" not in usage
    assert not (tmp_path / "global" / ".usage.json").exists()
