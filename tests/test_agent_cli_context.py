"""Full context remains available without bloating the actual provider prompt."""

from __future__ import annotations

import json
import shlex
from dataclasses import replace
from typing import TYPE_CHECKING

import pytest

import mindroom.tool_system.skills as skills_module
from mindroom import agents
from mindroom.agent_cli.context import PYTHON_CLI_NOTE, minimal_system_message
from mindroom.agent_cli.minimal_agent import minimal_context_documents, minimal_turn, prepare_minimal_catalog
from mindroom.agent_cli.protocol import ContextListOperation, ContextReadOperation
from mindroom.agent_cli.response_owner import tool_catalog
from mindroom.agent_cli.session import CliTurnOwner
from mindroom.agent_loop.build import prompt_for_turn
from mindroom.agent_loop.spec import RunContext
from mindroom.config.agent import AgentConfig
from mindroom.config.approval import ApprovalRuleConfig, ToolApprovalConfig
from mindroom.error_handling import MinimalModeUnavailableError
from mindroom.hooks.types import EnrichmentItem
from mindroom.knowledge.search import KnowledgeSourceDescription
from mindroom.llm.messages import system_text
from mindroom.run_storage import RunStorage
from mindroom.session_storage.types import ConversationSession
from mindroom.tool_system.agent_tool_calls import PreparedAgentToolCatalog
from mindroom.tool_system.plugins import config_plugins
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.tool_system.worker_routing import agent_workspace_root_path
from tests.agent_tool_helpers import call_entrypoint, offered_function
from tests.support.turn_inputs import live_turn_tools_for_test
from tests.test_agent_cli_authority import _runtime_context
from tests.turn_model_helpers import turn_model

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.agent_loop.build import AgentBuild
    from mindroom.tool_system.runtime_context import ToolRuntimeContext


def _minimal_build(
    runtime: ToolRuntimeContext,
    *,
    tools: tuple[str, ...] = ("shell",),
    skills: tuple[str, ...] = (),
    worker_tools: list[str] | None = None,
) -> AgentBuild:
    runtime.config.agents["helper"] = AgentConfig(
        display_name="Helper",
        role="Keep the build machine healthy.",
        instructions=["Check the disk before cleaning."],
        tools=list(tools),
        worker_tools=worker_tools,
        skills=list(skills),
        memory_backend="file",
    )
    return agents.create_agent(
        "helper",
        runtime.config,
        runtime.runtime_paths,
        runtime.execution_identity,
        agent_mode="minimal",
        knowledge=None,
        model=turn_model(runtime.config, runtime.runtime_paths, "helper"),
        plugins=config_plugins(runtime.config, runtime.runtime_paths),
    )


def test_only_the_bootstrap_and_required_context_reach_the_provider(tmp_path: Path) -> None:
    """The full prompt, memory, and optional enrichment are documents; required enrichment stays inline."""
    build = _minimal_build(_runtime_context(tmp_path))
    turn = minimal_turn(
        build,
        meter_instructions="",
        session_preamble="Earlier the disk was nearly full.",
        transient_memory="The user prefers short answers.",
        system_enrichment=(
            EnrichmentItem(key="required_system", text="Assigned task: rotate the logs.", minimal_required=True),
            EnrichmentItem(key="optional_system", text="The weather is sunny."),
        ),
        transient_enrichment=(
            EnrichmentItem(key="required_turn", text="Reply in the thread.", minimal_required=True),
            EnrichmentItem(key="optional_turn", text="A colleague mentioned lunch."),
        ),
    )

    system = system_text(turn.system_messages)
    assert system.startswith("You are Helper (helper) in minimal mode.\nBash starts in your workspace.")
    assert (
        "Other tools and full agent context: `mindroom-agent --help`; "
        "call a tool with `mindroom-agent tools call TOOLKIT.FUNCTION '<json>'`."
    ) in system.splitlines()
    assert PYTHON_CLI_NOTE in system.splitlines()
    assert "`foreach(items, fn)`, `parallel([fn1, fn2])` (zero-arg callables" in system
    assert 'mindroom-agent python -c \'print(tool("toolkit.function", arg="value"))\'' in system
    assert "Copy the exact toolkit and function names from discovery." in system
    assert "See `mindroom-agent python --help` for more." in system
    assert "Assigned task: rotate the logs." in system
    assert build.prompt.turn_context
    assert build.prompt.turn_context not in system
    assert build.prompt.turn_context in turn.transient_context
    for hidden in ("Keep the build machine healthy.", "Check the disk", "nearly full", "sunny", "lunch"):
        assert hidden not in system
    assert "Reply in the thread." in turn.transient_context
    assert "lunch" not in turn.transient_context
    documents = turn.context_documents
    assert "Keep the build machine healthy." in documents["agent-context"]
    assert "Check the disk before cleaning." in documents["instructions"]
    assert "nearly full" in documents["memory"]
    assert "short answers" in documents["memory"]
    assert "sunny" in documents["enrichment"]
    assert "lunch" in documents["enrichment"]


def test_a_toolkit_s_instructions_are_a_context_document_not_part_of_the_bootstrap(tmp_path: Path) -> None:
    """Minimal mode leaves a toolkit's instructions out of the provider prompt and offers them as a document."""
    build = _minimal_build(_runtime_context(tmp_path), tools=("shell", "chat_ui"))
    turn = minimal_turn(
        build,
        meter_instructions="",
        session_preamble="",
        transient_memory="",
        system_enrichment=(),
        transient_enrichment=(),
    )

    [guidance] = [toolkit.guidance for toolkit in build.spec.toolkits if toolkit.name == "chat_ui"]
    assert guidance is not None
    assert "chat_ui only affects MindRoom Chat" in guidance
    assert guidance in turn.context_documents.values()
    assert guidance not in system_text(turn.system_messages)
    assert "memory" not in turn.context_documents


def test_the_knowledge_document_lists_each_base_the_agent_s_search_reaches(tmp_path: Path) -> None:
    """`mindroom-agent context` describes each knowledge base the agent can search, one per line."""
    build = _minimal_build(_runtime_context(tmp_path))
    sources = (
        KnowledgeSourceDescription(base_id="handbook", description="The team handbook."),
        KnowledgeSourceDescription(base_id="runbooks", description="Operations runbooks."),
    )
    build = replace(build, surface=replace(build.surface, knowledge_sources=sources))

    documents = minimal_context_documents(build)

    assert documents["knowledge"] == "handbook: The team handbook.\nrunbooks: Operations runbooks."


def _build_with_skill_placement(runtime: ToolRuntimeContext, placement: str) -> AgentBuild:
    """Offer local Bash or use a static worker, with or without the workspace mounted."""
    process_env = {
        "MINDROOM_WORKER_BACKEND": "static_runner",
        "MINDROOM_SANDBOX_EXECUTION_MODE": "all" if placement in {"worker", "scratch"} else "local",
    }
    if placement == "worker":
        process_env["MINDROOM_STATIC_RUNNER_AGENT_STORAGE"] = "true"
    if placement == "mixed":
        process_env["MINDROOM_SANDBOX_PROXY_URL"] = "http://runner.invalid"
    runtime = replace(runtime, runtime_paths=replace(runtime.runtime_paths, process_env=process_env))
    return _minimal_build(
        runtime,
        tools=("shell", "filesystem") if placement == "mixed" else ("shell",),
        skills=("tdd",),
        worker_tools=["filesystem"] if placement == "mixed" else None,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("placement", ["local", "worker", "scratch", "mixed"])
async def test_live_context_reads_workspace_and_operator_skills(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    placement: str,
) -> None:
    """The CLI lists without opening skills, reads current files, and exposes only paths usable by Bash."""
    runtime = _runtime_context(tmp_path)
    workspace = agent_workspace_root_path(runtime.runtime_paths.storage_root, "helper")
    review = workspace / "skills/code-review"
    tdd = tmp_path / "primary-only-skills/tdd"
    for folder, content in ((review, "Read the whole diff first."), (tdd, "Write the failing test.")):
        folder.mkdir(parents=True)
        (folder / "SKILL.md").write_text(content)
    monkeypatch.setattr(skills_module, "default_skill_roots", lambda _roots: [tdd])
    build = _build_with_skill_placement(runtime, placement)
    worker_isolated = placement in {"worker", "scratch"}
    assert build.surface.output_file_policy is not None
    assert not build.surface.output_file_policy.tools_use_workdir
    turn = minimal_turn(
        build,
        meter_instructions="",
        session_preamble="",
        transient_memory="",
        system_enrichment=(),
        transient_enrichment=(),
    )
    system = system_text(turn.system_messages)
    assert "Skills: `tdd`, `code-review`; read one with `mindroom-agent context read skill:<name>`." in system
    assert "Read the whole diff first." not in system
    session = ConversationSession(session_id="session", kind="agent", owner_id="helper")
    run = RunContext(run_id="run", user_id=runtime.requester_id, session=session)
    catalog = tool_catalog(build, run=run, authority=runtime, storage=RunStorage(None, session, None))

    async def allow(*_args: object) -> None:
        pass

    owner = live_turn_tools_for_test(
        CliTurnOwner(runtime.execution_identity, "turn", "run"),
        catalog=catalog,
        authorize=allow,
        context=turn.context_documents,
        output_file_policy=build.surface.output_file_policy,
    )
    usage = workspace / "skills/.usage.json"
    async with owner._window("bash-parent") as window:
        listed = await owner.operation(ContextListOperation(operation="context.list"), window=window)
        assert {item["name"] for item in listed["items"] if item["name"].startswith("skill:")} == {
            "skill:tdd",
            "skill:code-review",
        }
        assert not usage.exists()
        # The following files did not exist when the agent build and context list were rendered.
        (review / "checklist.md").write_text("Checks.")
        (tdd / "templates").mkdir()
        (tdd / "templates/unit.txt").write_text("Template.")
        review_doc = await owner.operation(
            ContextReadOperation(operation="context.read", name="skill:code-review"),
            window=window,
        )
        operator_doc = await owner.operation(
            ContextReadOperation(operation="context.read", name="skill:tdd"),
            window=window,
        )
    await owner.close()
    assert "last_used_at" in json.loads(usage.read_text())["code-review"]
    directory_line = {"worker": "Directory: skills/code-review\n", "scratch": ""}.get(
        placement,
        f"Directory: {review.as_posix()}\n",
    )
    assert review_doc["text"].startswith(f"code-review\n{directory_line}Files: 'checklist.md'")
    assert review_doc["text"].endswith("Read the whole diff first.")
    if worker_isolated:
        assert operator_doc["text"].startswith("tdd\nFiles: 'templates/unit.txt'")
        assert str(tdd) not in operator_doc["text"]
    else:
        assert operator_doc["text"].startswith(f"tdd\nDirectory: {tdd.as_posix()}\nFiles: 'templates/unit.txt'")
    _assert_skill_file_hint(review_doc["text"])
    toolkit = build.surface.skill_toolkit
    assert toolkit is not None
    assert json.loads(toolkit.skill("tdd")).get("directory") == (None if worker_isolated else tdd.as_posix())


def _assert_skill_file_hint(document: str) -> None:
    hint = next(line for line in document.splitlines() if line.startswith("Read with `"))
    argv = shlex.split(hint.removeprefix("Read with `").removesuffix("`."))
    assert argv[:-1] == ["mindroom-agent", "tools", "call", "agent.skill", "--json"]
    assert json.loads(argv[-1]) == {"name": "code-review", "path": "<file>"}


@pytest.mark.asyncio
@pytest.mark.parametrize("mounts_workspace", [False, True], ids=["scratch-only", "workspace-mounted"])
async def test_skills_use_worker_filesystem_paths_without_shell(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mounts_workspace: bool,
) -> None:
    """Worker tools can read skill content through the reader even if their filesystem mounts only scratch."""
    runtime = _runtime_context(tmp_path)
    paths = replace(
        runtime.runtime_paths,
        process_env={
            "MINDROOM_WORKER_BACKEND": "static_runner",
            "MINDROOM_SANDBOX_PROXY_URL": "http://runner.invalid",
            "MINDROOM_STATIC_RUNNER_AGENT_STORAGE": "true" if mounts_workspace else "false",
        },
    )
    runtime.config.agents["helper"] = AgentConfig(
        display_name="Helper",
        tools=["filesystem"],
        worker_tools=["filesystem"],
        skills=["tdd"],
    )
    workspace = agent_workspace_root_path(paths.storage_root, "helper")
    tdd = tmp_path / "primary-only-skills/tdd"
    review = workspace / "skills/code-review"
    for folder in (tdd, review):
        folder.mkdir(parents=True)
        (folder / "SKILL.md").write_text("Read the checklist.\n")
        (folder / "checklist.bin").write_bytes(b"\x00")
    monkeypatch.setattr(skills_module, "default_skill_roots", lambda _roots: [tdd])
    build = agents.create_agent(
        "helper",
        runtime.config,
        paths,
        runtime.execution_identity,
        knowledge=None,
        model=turn_model(runtime.config, paths, "helper"),
        plugins=config_plugins(runtime.config, paths),
    )
    assert "Worker-routed tools: `filesystem`." in system_text(prompt_for_turn(build))
    assert not build.surface.cli_shell
    skill = offered_function(build, "skill")
    instructions = await call_entrypoint(skill, name="tdd")
    assert isinstance(instructions, str)
    assert "directory" not in json.loads(instructions)
    binary = await call_entrypoint(skill, name="tdd", path="checklist.bin")
    assert isinstance(binary, str)
    assert "runnable_path" not in json.loads(binary)

    instructions = await call_entrypoint(skill, name="code-review")
    assert isinstance(instructions, str)
    binary = await call_entrypoint(skill, name="code-review", path="checklist.bin")
    assert isinstance(binary, str)
    workspace_skill, binary_file = json.loads(instructions), json.loads(binary)
    assert workspace_skill["content"] == "Read the checklist.\n"
    assert binary_file["binary"] is True
    if mounts_workspace:
        assert workspace_skill["directory"] == "skills/code-review"
        assert binary_file["runnable_path"] == "skills/code-review/checklist.bin"
    else:
        assert "directory" not in workspace_skill
        assert "runnable_path" not in binary_file


def test_minimal_mode_does_not_offer_approval_hidden_skills(tmp_path: Path) -> None:
    """A hidden skill is absent from both the bootstrap and every CLI context document."""
    runtime = _runtime_context(tmp_path)
    workspace = agent_workspace_root_path(runtime.runtime_paths.storage_root, "helper")
    skill = workspace / "skills/private-guide"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text("Not offered without approval.")
    runtime.config.tool_approval = ToolApprovalConfig(
        rules=[ApprovalRuleConfig(match="skill", action="require_approval")],
    )
    build = _minimal_build(runtime)
    turn = minimal_turn(
        build,
        meter_instructions="",
        session_preamble="",
        transient_memory="",
        system_enrichment=(),
        transient_enrichment=(),
    )
    assert "Skills:" not in system_text(turn.system_messages)
    assert not any(name.startswith("skill:") for name in turn.context_documents)
    assert "private-guide" not in turn.context_documents["agent-context"]
    assert "skill" not in build.spec.functions


def test_skill_index_keeps_names_and_a_count_of_omitted_skills() -> None:
    """Crossing the prompt budget keeps useful names and both context CLI commands."""
    names = [f"skill-{index:03}-" + "x" * 40 for index in range(100)]
    system = minimal_system_message(
        agent_name="helper",
        display_name="Helper",
        toolkit_names=(),
        instructions=(),
        skill_names=names,
    )
    index = next(line for line in system.splitlines() if line.startswith("Skills: "))
    visible = sum(f"`{name}`" in index for name in names)
    assert len(index) <= 2000
    assert 20 < visible < len(names)
    assert f"`{names[0]}`" in index
    assert f"`{names[-1]}`" not in index
    assert f"... (+{len(names) - visible} more; use `mindroom-agent context list`)" in index
    assert "read one with `mindroom-agent context read skill:<name>`." in index


def test_a_catalog_runs_under_its_own_agent_s_runtime_context(tmp_path: Path) -> None:
    """An agent's generated functions run under its catalog's runtime context, so that context must be the agent's."""
    runtime = _runtime_context(tmp_path)
    build = _minimal_build(runtime)
    session = ConversationSession(session_id="session", kind="agent", owner_id="helper")
    run = RunContext(run_id="run", user_id=runtime.requester_id, session=session)
    storage = RunStorage(None, session, None)
    with pytest.raises(ValueError, match="needs its runtime context, not 'other'"):
        tool_catalog(build, run=run, authority=replace(runtime, agent_name="other"), storage=storage)
    assert tool_catalog(build, run=run, authority=runtime, storage=storage).runtime_context is runtime


@pytest.mark.asyncio
async def test_a_catalog_for_another_requester_names_the_recovery_command(tmp_path: Path) -> None:
    """Minimal Bash is refused for anyone but the turn's own requester, with the way back to standard mode."""
    runtime = _runtime_context(tmp_path)
    build = _minimal_build(runtime)
    session = ConversationSession(session_id="session", kind="agent", owner_id="helper")
    with tool_runtime_context(runtime), pytest.raises(MinimalModeUnavailableError, match="/mode helper standard"):
        await prepare_minimal_catalog(
            build,
            run=RunContext(run_id="run", user_id="@mallory:example.test", session=session),
            storage=RunStorage(None, session, None),
            delegation_depth=0,
        )
    with (
        tool_runtime_context(runtime),
        pytest.raises(MinimalModeUnavailableError, match="Start a new subagent without minimal"),
    ):
        await prepare_minimal_catalog(
            replace(build, spec=replace(build.spec, toolkits=())),
            run=RunContext(run_id="run", user_id=runtime.requester_id, session=session),
            storage=RunStorage(None, session, None),
            delegation_depth=1,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "text"),
    [(RuntimeError("toolkit unavailable"), "toolkit unavailable"), (TimeoutError(), "TimeoutError")],
    ids=["with_text", "without_text"],
)
async def test_a_catalog_whose_toolkits_fail_names_why_before_the_recovery_command(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
    text: str,
) -> None:
    """A failure while preparing the tools names its exception's text, or its type name when it has none."""
    runtime = _runtime_context(tmp_path)
    build = _minimal_build(runtime)
    session = ConversationSession(session_id="session", kind="agent", owner_id="helper")

    async def fail(*_arguments: object, **_options: object) -> None:
        raise error

    monkeypatch.setattr(PreparedAgentToolCatalog, "prepare", fail)
    with tool_runtime_context(runtime), pytest.raises(MinimalModeUnavailableError) as raised:
        await prepare_minimal_catalog(
            build,
            run=RunContext(run_id="run", user_id=runtime.requester_id, session=session),
            storage=RunStorage(None, session, None),
            delegation_depth=0,
        )
    assert str(raised.value) == f"{text}. Return to standard mode with `/mode helper standard`."
