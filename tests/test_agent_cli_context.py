"""Full context remains available without bloating the actual provider prompt."""

from __future__ import annotations

from contextlib import asynccontextmanager
from dataclasses import replace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import nio
import pytest

from mindroom import agents
from mindroom.agent_cli.context import PYTHON_CLI_NOTE
from mindroom.agent_cli.json_io import canonical_json
from mindroom.agent_cli.lifetime import response_cli_lifetime
from mindroom.agent_cli.minimal_agent import (
    bind_minimal_owner,
    minimal_context_documents,
    minimal_turn,
    prepare_minimal_catalog,
)
from mindroom.agent_cli.protocol import ContextReadOperation
from mindroom.agent_cli.response_owner import tool_catalog
from mindroom.agent_cli.session import CONFIG_RELOAD_CALL, CliCatalogReloadedError, CliOperationError, TurnToolRegistry
from mindroom.agent_loop.spec import RunContext
from mindroom.config.agent import AgentConfig
from mindroom.config.approval import ApprovalRuleConfig
from mindroom.delegation.state import SubagentPersona
from mindroom.error_handling import MinimalModeUnavailableError
from mindroom.hooks import EnrichmentItem
from mindroom.knowledge.search import KnowledgeSourceDescription
from mindroom.llm.messages import system_text
from mindroom.run_storage import RunStorage
from mindroom.session_storage.types import ConversationSession
from mindroom.tool_system.agent_tool_calls import PreparedAgentToolCatalog
from mindroom.tool_system.plugins import config_plugins
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.tool_system.skills import MAX_WORKSPACE_SKILL_FILE_BYTES, Skill, SkillsToolkit
from mindroom.tool_system.toolkits import adapt_toolkit
from tests.access_schema_support import (
    OBSERVER_USER_ID,
    joined_members_response,
    member_event,
    refresh_memberships,
    with_responder_access,
)
from tests.minimal_agent_fixtures import agent_cli_api  # noqa: F401 - pytest fixture
from tests.test_agent_cli_authority import _catalog, _runtime_context, _turn_context
from tests.turn_model_helpers import turn_model

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from mindroom.agent_cli.turn import LiveTurnTools
    from mindroom.agent_loop.build import AgentBuild
    from mindroom.tool_system.runtime_context import ToolRuntimeContext


def _minimal_build(
    runtime: ToolRuntimeContext,
    *,
    tools: tuple[str, ...] = ("shell",),
    persona: SubagentPersona | None = None,
    skills: tuple[str, ...] = (),
) -> AgentBuild:
    runtime.config.agents["helper"] = AgentConfig(
        display_name="Helper",
        role="Keep the build machine healthy.",
        instructions=["Check the disk before cleaning."],
        tools=list(tools),
        skills=list(skills),
        memory_backend="file",
    )
    return agents.create_agent(
        "helper",
        runtime.config,
        runtime.runtime_paths,
        runtime.execution_identity,
        agent_mode="minimal",
        persona=persona,
        knowledge=None,
        model=turn_model(runtime.config, runtime.runtime_paths, "helper"),
        plugins=config_plugins(runtime.config, runtime.runtime_paths),
    )


def test_only_the_bootstrap_and_required_context_reach_the_provider(tmp_path: Path) -> None:
    """The full prompt, memory, and optional enrichment are documents; required enrichment stays inline."""
    build = _minimal_build(_runtime_context(tmp_path))
    turn = minimal_turn(
        build,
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
    # The build's turn context, such as the current date, stays inline.
    assert build.prompt.turn_context
    assert build.prompt.turn_context in system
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


def test_the_bootstrap_names_each_skill_and_its_document_says_where_its_files_live(tmp_path: Path) -> None:
    """A minimal agent learns its skills by name from the prompt and reads each as `skill:<name>`.

    A workspace skill's directory is relative to the workspace, where Bash starts, so a worker's mount finds it.
    """
    build = _minimal_build(_runtime_context(tmp_path))
    review = build.surface.output_file_policy.workspace_root / "skills" / "code-review"
    tdd = tmp_path / "configured" / "tdd"
    skills = (
        Skill(
            name="code-review",
            description="Review a diff.",
            instructions="Read the whole diff first.",
            source_path=review,
            references=("rubric.md", "strange\udcff.md"),
            scripts=("check.py",),
        ),
        Skill(
            name="tdd",
            description="Test first.",
            instructions="Write the failing test.",
            source_path=tdd,
        ),
    )
    toolkit = SkillsToolkit({skill.name: skill for skill in skills}, workspace_roots={})
    build = replace(
        build,
        spec=replace(build.spec, toolkits=(*build.spec.toolkits, adapt_toolkit(toolkit))),
        surface=replace(build.surface, skill_toolkit=toolkit),
    )

    turn = minimal_turn(build, session_preamble="", transient_memory="", system_enrichment=(), transient_enrichment=())

    system = system_text(turn.system_messages)
    assert "Skills: `code-review`, `tdd`; read one with `mindroom-agent context read skill:<name>`." in system
    assert "Read the whole diff first." not in system
    review_document = turn.context_documents["skill:code-review"]
    assert review_document.startswith("code-review\nDirectory: skills/code-review\n")
    assert "References: 'rubric.md', 'strange\\udcff.md'" in review_document
    assert "Scripts: 'check.py'" in review_document
    assert "mindroom-agent context read skill:code-review/references/<file>" in review_document
    assert "mindroom-agent context read skill:code-review/scripts/<file>" in review_document
    assert review_document.endswith("Read the whole diff first.")
    assert turn.context_documents["skill:tdd"].startswith(f"tdd\nDirectory: {tdd.as_posix()}\n")
    assert turn.context_documents["skill:tdd"].endswith("Write the failing test.")
    assert not any(name.startswith("skill-") for name in turn.context_documents)


@pytest.mark.asyncio
@pytest.mark.usefixtures("agent_cli_api")
async def test_context_reads_only_the_authored_builds_listed_skill_files_on_demand(tmp_path: Path) -> None:
    """Support files are read at request time under the workspace cap, even if replaced after the build."""
    runtime = _runtime_context(tmp_path, cli_registry=TurnToolRegistry())
    base = _minimal_build(runtime)
    assert base.surface.output_file_policy is not None
    roots = base.surface.output_file_policy.workspace_root / "skills"
    for skill in ("kept", "hidden"):
        (roots / skill / "references").mkdir(parents=True)
        (roots / skill / "SKILL.md").write_text(f"---\nname: {skill}\ndescription: notes\n---\nInstructions.")
        (roots / skill / "references" / "notes.md").write_text("Original notes.")
    kept = roots / "kept"
    (kept / "scripts").mkdir()
    (kept / "scripts" / "notes.md").write_text("Script text.")
    long_name = "long-" + "a" * 140 + ".md"
    reference = kept / "references" / long_name
    reference.touch()
    persona = SubagentPersona("inline", "limited", "Check the notes.", skills=("kept",))
    build = _minimal_build(runtime, persona=persona)
    documents = minimal_context_documents(build)
    assert "skill:hidden" not in documents
    text = "😀" * 20000
    reference.write_text(text)
    (kept / "references" / "unlisted.md").touch()

    async with _skill_window(build, runtime, delegation_depth=1) as (owner, window):

        async def read(name: str, offset: int = 0) -> dict[str, object]:
            return await owner.operation(
                ContextReadOperation(operation="context.read", name=f"skill:{name}", offset=offset, limit=65536),
                window=window,
            )

        first = await read(f"kept/{long_name}")
        assert len(canonical_json(first).encode()) <= 65536
        offset = first["next_offset"]
        assert isinstance(offset, int)
        last = await read(f"kept/references/{long_name}", offset)
        assert f"{first['text']}{last['text']}" == text
        assert last["next_offset"] is None
        assert (await read("kept/references/notes.md"))["text"] == "Original notes."
        assert (await read("kept/scripts/notes.md"))["text"] == "Script text."
        with pytest.raises(CliOperationError, match=r"ambiguous.*references/notes\.md or scripts/notes\.md"):
            await read("kept/notes.md")
        with pytest.raises(CliOperationError, match="Context document is unavailable"):
            await read("hidden/notes.md")
        for path in ("references/unlisted.md", "references/../scripts/notes.md"):
            with pytest.raises(CliOperationError, match="no listed reference or script"):
                await read(f"kept/{path}")

        reference.write_bytes(b"x" * (MAX_WORKSPACE_SKILL_FILE_BYTES + 1))
        with pytest.raises(CliOperationError, match="Error reading workspace skill file"):
            await read(f"kept/{long_name}")
        reference.unlink()
        reference.symlink_to(roots / "hidden" / "references" / "notes.md")
        with pytest.raises(CliOperationError, match="Error reading workspace skill file"):
            await read(f"kept/{long_name}")


@asynccontextmanager
async def _skill_window(
    build: AgentBuild,
    runtime: ToolRuntimeContext,
    *,
    delegation_depth: int = 0,
) -> AsyncIterator[tuple[LiveTurnTools, str]]:
    catalog = _catalog(runtime)
    await catalog.prepare(build.spec.toolkits)
    async with response_cli_lifetime():
        owner = bind_minimal_owner(
            build,
            catalog,
            response_context=_turn_context(),
            context_documents=minimal_context_documents(build),
            delegation_depth=delegation_depth,
            refresh_scheduler=None,
        )
        async with owner._window("bash") as window:
            yield owner, window


@pytest.fixture
def configured_reference(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Offer a configured skill, whose files may not exist in a worker's workspace."""
    root = tmp_path / "configured"
    skill = root / "runbook"
    (skill / "references").mkdir(parents=True)
    (skill / "SKILL.md").write_text("---\nname: runbook\ndescription: Runbook\n---\nInstructions.")
    reference = skill / "references" / "notes.md"
    reference.write_text("Original notes.")
    monkeypatch.setattr("mindroom.tool_system.skills.default_skill_roots", lambda _plugins: [root])
    return reference


@pytest.mark.asyncio
@pytest.mark.usefixtures("agent_cli_api")
async def test_reload_blocks_fresh_reads_of_removed_configured_skills(
    tmp_path: Path,
    configured_reference: Path,
) -> None:
    """An existing Bash window can read its snapshot, but a reload fences new skill-file reads."""
    runtime = _runtime_context(tmp_path, cli_registry=TurnToolRegistry())
    current = runtime.config
    runtime = replace(runtime, config_provider=lambda: current)
    build = _minimal_build(runtime, skills=("runbook",))
    doc = ContextReadOperation(operation="context.read", name="skill:runbook")
    support_file = ContextReadOperation(operation="context.read", name="skill:runbook/references/notes.md")
    async with _skill_window(build, runtime) as (owner, window):
        assert (await owner.operation(support_file, window=window))["text"] == "Original notes."

        current = runtime.config.model_copy(deep=True)
        current.agents["helper"].role = "An unrelated live edit."
        configured_reference.write_text("Updated notes.")
        assert (await owner.operation(support_file, window=window))["text"] == "Updated notes."

        current = current.model_copy(deep=True)
        current.agents["helper"].skills = []
        configured_reference.write_text("Notes added after removal.")
        assert (await owner.operation(doc, window=window))["text"] == minimal_context_documents(build)["skill:runbook"]
        with pytest.raises(CliCatalogReloadedError, match="configuration was reloaded"):
            await owner.operation(support_file, window=window)
        assert [call.tool_name for call in owner.control_calls] == [CONFIG_RELOAD_CALL]


@pytest.mark.asyncio
@pytest.mark.usefixtures("agent_cli_api", "configured_reference")
async def test_approval_hidden_skill_reader_does_not_read_fresh_files(tmp_path: Path) -> None:
    """An approval rule hides the reader, not the minimal turn's instruction snapshot."""
    runtime = _runtime_context(tmp_path, cli_registry=TurnToolRegistry())
    runtime.config.tool_approval.rules = [ApprovalRuleConfig(match="skill", action="require_approval")]
    build = _minimal_build(runtime, skills=("runbook",))
    assert "skill" not in build.spec.functions
    async with _skill_window(build, runtime) as (owner, window):
        support_file = ContextReadOperation(operation="context.read", name="skill:runbook/notes.md")
        with pytest.raises(CliOperationError, match="Skill file reader is unavailable"):
            await owner.operation(support_file, window=window)
        doc = ContextReadOperation(operation="context.read", name="skill:runbook")
        text = (await owner.operation(doc, window=window))["text"]
        assert isinstance(text, str)
        assert text.endswith("Instructions.")
        assert "mindroom-agent context read skill:runbook/" not in text


@pytest.mark.asyncio
@pytest.mark.usefixtures("agent_cli_api", "configured_reference", "enforce_turn_authorization")
async def test_membership_revocation_blocks_fresh_skill_file_reads_in_an_open_window(tmp_path: Path) -> None:
    """Live membership is rechecked even after this window has successfully read a support file."""
    runtime = _runtime_context(tmp_path, cli_registry=TurnToolRegistry())
    build = _minimal_build(runtime, skills=("runbook",))
    config = with_responder_access(runtime.config, "helper", current_room_members=True)
    memberships = runtime.require_agent_reply_memberships()
    client = AsyncMock()
    client.joined_rooms.return_value = nio.JoinedRoomsResponse(rooms=[runtime.room_id])
    client.joined_members.return_value = joined_members_response(runtime.room_id, runtime.requester_id)
    await refresh_memberships(memberships, config, runtime.runtime_paths, client)

    async with _skill_window(build, runtime) as (owner, window):
        support_file = ContextReadOperation(operation="context.read", name="skill:runbook/notes.md")
        assert (await owner.operation(support_file, window=window))["text"] == "Original notes."
        assert memberships.apply_member_event(
            config,
            runtime.room_id,
            member_event(runtime.requester_id, "leave", previous="join"),
            control_user_id=OBSERVER_USER_ID,
        )
        with pytest.raises(CliOperationError, match="Skill file reader is unavailable"):
            await owner.operation(support_file, window=window)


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
