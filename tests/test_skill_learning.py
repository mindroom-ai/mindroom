"""Automatic skill learning through real persistence, evidence gating, workspace files, and the owned tool loop."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from functools import partial
from threading import Event
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, MagicMock, patch

import nio
import pytest
import structlog

import mindroom.tool_system.skills as skills_module
from mindroom.agent_loop.output_limit import _CUT_OFF_TOOL_CALL_RESULT
from mindroom.agents import create_agent
from mindroom.ai_policy import AIPolicyError
from mindroom.ai_runtime import queued_message_signal_context
from mindroom.background_tasks import wait_for_background_tasks
from mindroom.config.agent import AgentConfig, AgentPrivateConfig
from mindroom.config.ai_policy import AIPolicyConfig
from mindroom.config.approval import ApprovalRuleConfig, ToolApprovalConfig
from mindroom.config.main import Config
from mindroom.config.models import ModelConfig
from mindroom.config.runtime import validate_config_with_runtime
from mindroom.constants import resolve_runtime_paths
from mindroom.custom_tools.skill_manage import SkillManageTools
from mindroom.entity_resolution import entity_identity_registry, persist_offline_entity_accounts
from mindroom.history.interrupted_replay import InterruptedReplaySnapshot, _build_interrupted_replay_run
from mindroom.llm.errors import TOKENS_PER_MINUTE, ContextWindowExceeded
from mindroom.llm.messages import Message
from mindroom.llm.provider import (
    Capabilities,
    ModelIdentity,
    ModelRequest,
    TokenCounter,
    TurnCompleted,
    UsageReported,
)
from mindroom.llm.request_context import current_llm_request_log_context
from mindroom.llm.runs import RunRecord, RunStatus, TeamRunRecord, ToolExecution
from mindroom.llm.usage import MessageMetrics, TokenCounts
from mindroom.matrix import client_delivery
from mindroom.matrix.large_messages import calculate_event_size
from mindroom.path_confinement import open_directory_within_root
from mindroom.prompt_message_tags import render_msg_tag
from mindroom.providers import registry as provider_registry
from mindroom.providers.assistant_turn import _stamp_model
from mindroom.providers.registry import build_model_provider
from mindroom.providers.tool_policy import disables_tools
from mindroom.reply_turn.request import ResponseRequest
from mindroom.requester_identity import is_human_requester_id
from mindroom.response_sources import ResponseSources
from mindroom.run_metadata_keys import (
    AUTOMATION_ORIGIN_RUN_METADATA_KEY,
    HOOK_SOURCE_RUN_METADATA_KEY,
    TURN_INTENT_RUN_METADATA_KEY,
)
from mindroom.runtime_resolution import resolve_agent_runtime
from mindroom.session_storage import summary_rows
from mindroom.session_storage.agent_storage import create_session_storage
from mindroom.session_storage.store import ConversationStore
from mindroom.session_storage.types import ConversationSession
from mindroom.skill_learning import auto_compact, library
from mindroom.skill_learning import runner as runner_module
from mindroom.skill_learning.auto_compact import AUTO_COMPACTION_COOLDOWN_SECONDS, AutoCompactionOutcome
from mindroom.skill_learning.compact import CompactedSkill
from mindroom.skill_learning.reviewer import review_conversation
from mindroom.skill_learning.runner import SkillReviewRunner, _notice_files
from mindroom.skill_learning.tools import (
    ReviewFile,
    ReviewProgress,
    SkillChange,
    SkillTools,
    load_skill_catalog,
    manage_skill_in_chat,
)
from mindroom.skill_learning.transcript import (
    build_session_digest,
    build_standing_context_index,
    p3_signals,
    run_called_skill_manage,
    turn_p3_evidence,
    unreviewed_runs,
)
from mindroom.skill_learning.validation import MAX_SKILL_FILE_CHARS, SkillEditError, validate_installed_skill_update
from mindroom.thread_models import set_thread_model_override
from mindroom.tool_system.agent_tools import resolve_agent_tools
from mindroom.tool_system.plugins import config_plugins
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.skill_usage import load_skill_usage, record_skill_use, update_skill_usages
from mindroom.tool_system.skills import agent_workspace_skills_root
from mindroom.tool_system.worker_routing import ToolExecutionIdentity
from mindroom.turn_origin import TurnIntent
from mindroom.usage.stats import collect_admin_usage
from tests.fakes.request_sizing import PlainRequestSizing
from tests.fakes.scripted_model import Await, ScriptedModel, answer, calls, tool_call, usage
from tests.fakes.token_counter import fake_token_counter
from tests.reply_turn_helpers import runner_for
from tests.runtime_fakes import ready_runtime
from tests.runtime_fixture_helpers import bind_runtime_paths
from tests.support.sessions import delete_runs, seed_session
from tests.support.turn_inputs import request_envelope
from tests.support.turn_mocks import install_model_providers
from tests.tool_job_helpers import NewerMessageWaits
from tests.turn_model_helpers import turn_model

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Iterator
    from pathlib import Path

    from mindroom.agent_loop.build import AgentBuild
    from mindroom.config.ai_policy import AIPurpose
    from mindroom.constants import RuntimePaths
    from mindroom.llm.provider import ModelProvider, StreamEvent
    from mindroom.tool_system.tool_function import ToolFunction

LEARNED = (
    "---\nname: deploy-checks\ndescription: Use when deploying the web service\n"
    "metadata:\n  mindroom:\n    learned: true\n---\n1. Run the smoke test.\n"
)
HANDWRITTEN = "---\nname: handwritten\ndescription: Mine\n---\nBody\n"
ALICE = ToolExecutionIdentity(
    channel="matrix",
    agent_name="mind",
    requester_id="@alice:example.test",
    room_id="!room:example.test",
    thread_id="$thread",
    resolved_thread_id="$thread",
    session_id="session",
)
BOB = replace(ALICE, requester_id="@bob:example.test")


_Call = tuple[str, dict[str, object]]
_SCRIPTED = ModelIdentity(id="scripted", provider="test")


@dataclass
class _ScriptedModel(PlainRequestSizing):
    """Provider double that plays a fixed tool-call script, then answers, recording what each request sent.

    Like every adapter, it stamps each turn it finishes with its model.
    """

    script: list[_Call | list[_Call]] = field(default_factory=list)
    identity: ModelIdentity = _SCRIPTED
    capabilities: Capabilities = field(default_factory=Capabilities)
    native_history_route: None = None
    token_counter: TokenCounter = field(default_factory=fake_token_counter)
    model_params: dict[str, Any] = field(default_factory=dict)
    received: list[ModelRequest] = field(default_factory=list)
    requests: list[list[str]] = field(default_factory=list)
    input_tokens: list[int] = field(default_factory=list)
    reports_usage: bool = True
    # The structured-log and LLM-request-log fields bound while each request was sent.
    log_contexts: list[dict[str, object]] = field(default_factory=list)
    request_log_contexts: list[dict[str, object]] = field(default_factory=list)
    release: asyncio.Event | None = None
    # Requests after this many wait for ``release``, announcing themselves in ``blocked`` first.
    released_requests: int = 0
    blocked: asyncio.Queue[None] = field(default_factory=asyncio.Queue)
    # The requests, counted from 1, whose tool calls the output limit cuts off.
    cut_off_requests: frozenset[int] = frozenset()

    async def stream(self, request: ModelRequest) -> AsyncIterator[StreamEvent]:
        """Answer with the script's next tool calls, or with "Done." once it ran out."""
        contents = [message.get_content_string() for message in request.messages]
        self.received.append(request)
        self.requests.append(contents)
        self.log_contexts.append(structlog.contextvars.get_contextvars())
        self.request_log_contexts.append(current_llm_request_log_context())
        if self.release is not None and len(self.requests) > self.released_requests:
            self.blocked.put_nowait(None)
            await self.release.wait()
        # Like a provider, usage reports what the request sent, so input budgets see real sizes.
        input_tokens = sum(map(len, contents)) // 4
        self.input_tokens.append(input_tokens)
        usage = (
            MessageMetrics(
                tokens=TokenCounts(input_tokens=input_tokens, output_tokens=3, total_tokens=input_tokens + 3),
            )
            if self.reports_usage
            else MessageMetrics()
        )
        yield UsageReported(usage)
        if not self.script:
            done = Message(role="assistant", content="Done.", metrics=usage)
            _stamp_model(done, self.identity)
            yield TurnCompleted(message=done, stop_reason="end")
            return
        step = self.script.pop(0)
        calls = [
            {
                "id": f"call-{len(self.requests)}-{index}",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(arguments)},
            }
            for index, (name, arguments) in enumerate(step if isinstance(step, list) else [step])
        ]
        message = Message(role="assistant", content="", tool_calls=calls, metrics=usage)
        _stamp_model(message, self.identity)
        cut_off = len(self.requests) in self.cut_off_requests
        yield TurnCompleted(message=message, stop_reason="output_limit" if cut_off else "tool_use")

    @property
    def offered_tools(self) -> list[set[str]]:
        """The names of the tools each request offered."""
        return [{tool.name for tool in request.tools} for request in self.received]

    @property
    def tool_parameters(self) -> dict[str, Any]:
        """The parameter schemas of the tools the last request offered."""
        return {tool.name: tool.parameters for tool in self.received[-1].tools}


def _model(*script: _Call | list[_Call]) -> _ScriptedModel:
    return _ScriptedModel(script=list(script))


def _learner(
    tmp_path: Path,
    *,
    private: bool = False,
    context_window: int | None = None,
) -> tuple[Config, RuntimePaths]:
    agent = AgentConfig(display_name="Mind", role="")
    agent.skill_learning.enabled = True
    if private:
        agent.private = AgentPrivateConfig(per="user")
    config = Config(
        agents={"mind": agent},
        models={"default": ModelConfig(provider="openai", id="gpt-6-astra", context_window=context_window)},
    )
    return config, resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path)


def _run(run_id: str, *messages: Message) -> RunRecord:
    return RunRecord(run_id=run_id, agent_id="mind", session_id="session", messages=list(messages))


def _answered(
    content: str = "",
    *,
    tool_calls: list[dict[str, Any]] | None = None,
    from_history: bool = False,
) -> Message:
    """Return an assistant message a model answered, stamped with its model as an adapter stamps every turn."""
    message = Message(role="assistant", content=content, tool_calls=tool_calls, from_history=from_history)
    _stamp_model(message, _SCRIPTED)
    return message


def _tool_turn(run_id: str, result: str = "tests passed") -> RunRecord:
    """One run with two model replies: a tool-calling step and the final answer."""
    return _run(
        run_id,
        Message(role="user", content="Deploy the web service"),
        _answered(tool_calls=[{"function": {"name": "shell", "arguments": "{}"}}]),
        Message(role="tool", content=result, tool_name="shell", tool_call_id="call"),
        _answered("Deployed."),
    )


def _correction(run_id: str) -> RunRecord:
    run = _tool_turn(run_id)
    run.messages[0].content = "Always use the canary mode."
    return run


def _seed(
    config: Config,
    paths: RuntimePaths,
    *runs: RunRecord,
    identity: ToolExecutionIdentity | None = None,
    session_id: str = "session",
    agent_name: str = "mind",
) -> None:
    for run in runs:
        run.session_id = session_id
        run.agent_id = agent_name
    storage = create_session_storage(agent_name, config, paths, execution_identity=identity)
    seed_session(storage, replace(_stored(session_id, *runs), owner_id=agent_name))


def _stored(session_id: str, *runs: RunRecord | TeamRunRecord) -> ConversationSession:
    """Return the agent session that holds ``runs``."""
    return ConversationSession(session_id=session_id, kind="agent", owner_id="mind", runs=list(runs))


def _skills_root(config: Config, paths: RuntimePaths, identity: ToolExecutionIdentity | None = None) -> Path:
    runtime = resolve_agent_runtime("mind", config, paths, identity)
    return agent_workspace_skills_root(runtime.workspace.root)


@contextmanager
def open_skills_root(root: Path) -> Iterator[int]:
    """Pin a test's skills directory the way the library does."""
    with open_directory_within_root(root.parent, root.name) as root_fd:
        yield root_fd


def _write_skill(root: Path, name: str, content: str) -> Path:
    path = root / name / "SKILL.md"
    path.parent.mkdir(parents=True)
    path.write_text(content)
    return path


async def _finish_turn(
    runner: SkillReviewRunner,
    config: Config,
    session_id: str = "session",
    *,
    identity: ToolExecutionIdentity | None = None,
    agent_name: str = "mind",
    run_id: str = "r1",
    correlation_id: str = "$event",
) -> asyncio.Task[None] | None:
    """Hand off a completed turn and return the running review, if any."""
    await runner.maybe_review(
        config,
        agent_name=agent_name,
        session_id=session_id,
        identity=identity,
        run_id=run_id,
        correlation_id=correlation_id,
    )
    key = runner_module._ReviewScope(agent_name, session_id, identity).key(config, runner.runtime_paths)
    return runner._reviews.get(key)


@dataclass
class _NoticeBot:
    """A running agent bot whose thread projection knows the newest thread event."""

    client: object | None
    running: bool = True

    async def latest_thread_event_id_if_needed(self, _room_id: str, thread_id: str) -> str | None:
        return f"{thread_id}-latest"


def _runner(paths: RuntimePaths, client: object | None = None) -> SkillReviewRunner:
    bot = _NoticeBot(client)
    return SkillReviewRunner(paths, bot_provider=lambda _agent: bot)


async def _review_due(
    config: Config,
    paths: RuntimePaths,
    client: object | None = None,
    *,
    identity: ToolExecutionIdentity | None = None,
) -> None:
    """Hand off a turn with a learning signal and wait for its review."""
    task = await _finish_turn(_runner(paths, client), config, identity=identity)
    assert task is not None, "the turn should have triggered a review"
    await task


async def _review(
    config: Config,
    paths: RuntimePaths,
    *,
    after_run_id: str | None = None,
    progress: ReviewProgress | None = None,
) -> bool:
    """Exercise the editor directly with the seeded conversation, bypassing the scheduling gate."""
    session = create_session_storage("mind", config, paths, execution_identity=None).load_session("session")
    assert session is not None
    return await review_conversation(
        config=config,
        runtime_paths=paths,
        agent_name="mind",
        session_id="session",
        identity=None,
        skills_root=_skills_root(config, paths),
        progress=progress or ReviewProgress(),
        transcript=build_session_digest(unreviewed_runs(session, after_run_id=after_run_id)),
    )


@pytest.mark.parametrize(
    ("name", "content", "error"),
    [
        ("Deploy", LEARNED, "Invalid skill name"),
        ("deploy-checks", LEARNED.replace("name: deploy-checks", "name: other"), "Frontmatter name"),
        ("deploy-checks", LEARNED.replace("Use when deploying the web service", "x" * 61), "Description exceeds 60"),
        ("deploy-checks", LEARNED.replace("learned: true", "learned: false"), "learned: true"),
        ("deploy-checks", LEARNED.replace("---\n1. Run the smoke test.\n", "---\n"), "instructions"),
        ("deploy-checks", LEARNED + "Log in with sk-abcdefghij0123456789.\n", "literal credential"),
        ("deploy-checks", LEARNED + "-----BEGIN RSA PRIVATE KEY-----\nMIIabc\n", "literal credential"),
        ("deploy-checks", LEARNED + '```yaml\npassword: "Zq8vN3pL7wX2kR9mT4yB6c"\n```\n', "Line 10 of SKILL.md"),
        ("mindroom-docs", LEARNED.replace("deploy-checks", "mindroom-docs"), "already exists"),
    ],
)
def test_create_rejects_invalid_or_shadowing_skills(tmp_path: Path, name: str, content: str, error: str) -> None:
    """New learned skills need Hermes' frontmatter shape, the marker, no secrets, and an unused name."""
    with pytest.raises(SkillEditError, match=error):
        library.create_skill(
            tmp_path / "skills",
            name,
            content,
            reserved_names=frozenset({"mindroom-docs"}),
            learner=True,
        )
    assert not (tmp_path / "skills" / name).exists()


def test_setup_instructions_with_placeholders_are_not_credentials(tmp_path: Path) -> None:
    """Hermes tells the reviewer to capture setup fixes, so placeholder assignments stay writable."""
    root = tmp_path / "skills"
    content = LEARNED + (
        "2. Set `OPENAI_API_KEY=<your key>` or `OPENAI_API_KEY=sk-...` in `.env`.\n"
        "3. Send `Authorization: Bearer $TOKEN` and clone `ssh://git@github.com/org/repo.git`.\n"
        "4. Install `sk-learn` only in the analysis environment.\n"
    )
    library.create_skill(root, "deploy-checks", content, reserved_names=frozenset(), learner=True)
    assert (root / "deploy-checks/SKILL.md").read_text() == content


def test_new_skill_files_are_readable_like_handwritten_skills(tmp_path: Path) -> None:
    """New skills, support files, and history snapshots get 0644, like a hand-written skill, not a private temp mode."""
    root = tmp_path / "skills"
    library.create_skill(root, "deploy-checks", LEARNED, reserved_names=frozenset(), learner=True)
    current = library.read_skill_file(root, "deploy-checks")
    assert current is not None
    library.write_skill_file(
        root,
        "deploy-checks",
        "references/rollback.md",
        "Roll back with the previous image.\n",
        expected_digest=None,
        learner=True,
    )
    library.write_skill_file(
        root,
        "deploy-checks",
        "SKILL.md",
        LEARNED + "2. More.\n",
        expected_digest=current.digest,
        learner=True,
    )
    (snapshot,) = (root / ".history/deploy-checks").iterdir()
    for path in (root / "deploy-checks/SKILL.md", root / "deploy-checks/references/rollback.md", snapshot):
        assert path.stat().st_mode & 0o777 == 0o644, path


def test_rewrites_keep_the_owner_file_mode(tmp_path: Path) -> None:
    """An adopted skill keeps the permissions its owner gave it when the learner rewrites it."""
    root = tmp_path / "skills"
    path = _write_skill(root, "deploy-checks", LEARNED)
    path.chmod(0o644)
    current = library.read_skill_file(root, "deploy-checks")
    assert current is not None
    library.write_skill_file(
        root,
        "deploy-checks",
        "SKILL.md",
        LEARNED + "2. More.\n",
        expected_digest=current.digest,
        learner=True,
    )
    assert path.stat().st_mode & 0o777 == 0o644


def test_writes_require_a_current_read_and_learner_ownership(tmp_path: Path) -> None:
    """Edits need the digest of the last load, never touch user skills, and keep restorable history."""
    root = tmp_path / "skills"
    library.create_skill(root, "deploy-checks", LEARNED, reserved_names=frozenset(), learner=True)
    changed = LEARNED + "2. Check the logs.\n"
    with pytest.raises(SkillEditError, match="not the version this change is based on"):
        library.write_skill_file(root, "deploy-checks", "SKILL.md", changed, expected_digest=None, learner=True)
    current = library.read_skill_file(root, "deploy-checks")
    assert current is not None
    assert current.learned
    library.write_skill_file(root, "deploy-checks", "SKILL.md", changed, expected_digest=current.digest, learner=True)
    (root / "deploy-checks/SKILL.md").write_text(changed + "User note.\n")
    with pytest.raises(SkillEditError, match="not the version this change is based on"):
        library.write_skill_file(
            root,
            "deploy-checks",
            "SKILL.md",
            changed,
            expected_digest=current.digest,
            learner=True,
        )
    assert [path.read_text() for path in sorted((root / ".history/deploy-checks").iterdir())] == [LEARNED]

    manual = _write_skill(root, "handwritten", HANDWRITTEN)
    loaded = library.read_skill_file(root, "handwritten")
    assert loaded is not None
    assert not loaded.learned
    with pytest.raises(SkillEditError, match="not learner-owned"):
        library.write_skill_file(
            root,
            "handwritten",
            "references/notes.md",
            "notes",
            expected_digest=None,
            learner=True,
        )
    assert not (manual.parent / "references").exists()


@pytest.mark.parametrize("link", [False, True])
def test_a_new_skill_can_be_created_with_a_stray_root_skill_file(tmp_path: Path, link: bool) -> None:
    """A stray root SKILL.md does not block creating a skill in its own directory."""
    root = tmp_path / "skills"
    root.mkdir()
    if link:
        (root / "SKILL.md").symlink_to(tmp_path / "elsewhere.md")
    else:
        (root / "SKILL.md").write_text(LEARNED.replace("deploy-checks", "skills"), encoding="utf-8")
    library.create_skill(root, "deploy-checks", LEARNED, reserved_names=frozenset(), learner=True)
    assert (root / "deploy-checks/SKILL.md").read_text() == LEARNED


def test_a_write_that_changes_nothing_is_refused(tmp_path: Path) -> None:
    """Like Hermes, an identical rewrite is no update: no notice, history snapshot, or reset of the skill's age."""
    root = tmp_path / "skills"
    library.create_skill(root, "deploy-checks", LEARNED, reserved_names=frozenset(), learner=True)
    current = library.read_skill_file(root, "deploy-checks")
    assert current is not None
    with pytest.raises(SkillEditError, match="No change was made"):
        library.write_skill_file(
            root,
            "deploy-checks",
            "SKILL.md",
            LEARNED,
            expected_digest=current.digest,
            learner=True,
        )
    assert not (root / ".history").exists()
    usage = json.loads((root / ".usage.json").read_text())["deploy-checks"]
    assert "last_patched_at" not in usage


def test_support_files_can_be_nested_or_at_the_root(tmp_path: Path) -> None:
    """Reads, writes, and removals use arbitrary safe paths and history keeps similarly named paths distinct."""
    root = tmp_path / "skills"
    library.create_skill(root, "deploy-checks", LEARNED, reserved_names=frozenset(), learner=True)
    for bad in ("../escape.md", "references/../x.md", "references/.hidden", "./", "assets/NUL.txt"):
        with pytest.raises(ValueError, match="safe POSIX path"):
            library.write_skill_file(root, "deploy-checks", bad, "x", expected_digest=None, learner=True)
    paths = ("notes--rollback.md", "notes/rollback.md", "assets/nested/template.json", "templates/prompt.txt")
    for path in paths:
        library.write_skill_file(root, "deploy-checks", path, path, expected_digest=None, learner=True)
    assert library.support_file_paths(root, "deploy-checks") == (tuple(sorted(paths)), False)
    for path in paths:
        loaded = library.read_skill_file(root, "deploy-checks", f"./{path}")
        assert loaded is not None
        assert loaded.content == path
        library.remove_skill_file(root, "deploy-checks", path, expected_digest=loaded.digest, learner=True)
    assert library.support_file_paths(root, "deploy-checks") == ((), False)
    history = {path.name.split("--", 1)[1]: path.read_text() for path in (root / ".history/deploy-checks").iterdir()}
    assert set(history.values()) == set(paths)
    assert history["notes--rollback.md"] == "notes--rollback.md"
    assert history["notes%2Frollback.md"] == "notes/rollback.md"


@pytest.mark.parametrize("planted", ["skill-link", "file-link", "support-link", "fifo"])
def test_learner_never_follows_links_planted_in_the_workspace(tmp_path: Path, planted: str) -> None:
    """Worker code shares the workspace, so learner reads and writes refuse links and special files."""
    root = tmp_path / "workspace/skills"
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "SKILL.md").write_text(LEARNED)
    if planted == "skill-link":
        root.mkdir(parents=True)
        (root / "deploy-checks").symlink_to(outside)
    else:
        path = _write_skill(root, "deploy-checks", LEARNED)
        if planted == "file-link":
            path.unlink()
            path.symlink_to(outside / "SKILL.md")
        elif planted == "support-link":
            (path.parent / "references").symlink_to(outside)
        else:
            path.unlink()
            os.mkfifo(path)
    operation = (
        partial(
            library.write_skill_file,
            root,
            "deploy-checks",
            "references/x.md",
            "x",
            expected_digest=None,
            learner=True,
        )
        if planted == "support-link"
        else partial(library.read_skill_file, root, "deploy-checks")
    )
    with pytest.raises((OSError, ValueError)):
        operation()
    assert (outside / "SKILL.md").read_text() == LEARNED
    assert not (outside / "x.md").exists()


def test_learner_markdown_cap_and_legacy_non_growth(tmp_path: Path) -> None:
    """New skills must fit the cap, but an oversized file can shrink."""
    root = tmp_path / "skills"
    cap = library.MAX_LEARNED_SKILL_MD_CHARS
    at_cap = LEARNED.ljust(cap, "x")
    with pytest.raises(SkillEditError, match="Prune"):
        library.create_skill(root, "deploy-checks", at_cap + "x", reserved_names=frozenset(), learner=True)
    library.create_skill(root, "deploy-checks", at_cap, reserved_names=frozenset(), learner=True)
    path = root / "deploy-checks/SKILL.md"
    legacy = at_cap + "yy"
    path.write_text(legacy)
    with pytest.raises(SkillEditError, match="characters"):
        library.write_skill_file(
            root,
            "deploy-checks",
            "SKILL.md",
            legacy + "y",
            expected_digest=library.content_digest(legacy),
            learner=True,
        )
    library.write_skill_file(
        root,
        "deploy-checks",
        "SKILL.md",
        legacy[:-1],
        expected_digest=library.content_digest(legacy),
        learner=True,
    )
    assert path.read_text() == legacy[:-1]


def test_learner_support_caps_and_legacy_tree_non_growth(tmp_path: Path) -> None:
    """The learner cannot bypass file budgets using extra files or multibyte text."""
    root = tmp_path / "skills"
    markdown = _write_skill(root, "deploy-checks", LEARNED)

    def write(path: str, text: str) -> None:
        current = library.read_skill_file(root, "deploy-checks", path)
        library.write_skill_file(
            root,
            "deploy-checks",
            path,
            text,
            expected_digest=current.digest if current else None,
            learner=True,
        )

    cap = library.MAX_LEARNED_SUPPORT_FILE_CHARS
    with pytest.raises(SkillEditError, match="characters"):
        write("notes.md", "x" * (cap + 1))
    write("notes.md", "x" * cap)
    with pytest.raises(SkillEditError, match="bytes"):
        write("notes.md", "😀" * cap)
    notes = markdown.parent / "notes.md"
    notes.write_text("😀" * (cap + 1))  # Oversized legacy file and tree; bytes, not characters, count.
    with pytest.raises(SkillEditError, match="bytes"):
        write("SKILL.md", LEARNED + "More.")
    with pytest.raises(SkillEditError, match="Cannot add a support file"):
        write("another.md", "short")
    write("notes.md", "😀" * cap)
    write("notes.md", "short")
    for index in range(library.MAX_LEARNED_SUPPORT_FILES - 1):
        write(f"references/note-{index}.md", "short")
    (markdown.parent / ".hidden").write_text("ignored")
    (markdown.parent / "link.md").symlink_to(notes)
    with pytest.raises(SkillEditError, match="support file limit"):
        write("extra.md", "short")
    assert library.skill_tree_stats(root, "deploy-checks") == (
        library.MAX_LEARNED_SUPPORT_FILES,
        len(LEARNED.encode()) + 5 * library.MAX_LEARNED_SUPPORT_FILES,
    )


def test_learner_workspace_ceiling_counts_adopted_skills_but_not_human_skills(tmp_path: Path) -> None:
    """Only active learner-owned skills count toward the creation ceiling."""
    root = tmp_path / "skills"
    _write_skill(root, "handwritten", HANDWRITTEN)
    for index in range(library.MAX_LEARNED_SKILLS_PER_WORKSPACE - 1):
        name = f"learned-{index}"
        _write_skill(root, name, LEARNED.replace("deploy-checks", name))
    library.create_skill(root, "deploy-checks", LEARNED, reserved_names=frozenset(), learner=True)
    with pytest.raises(SkillEditError, match="update an existing skill"):
        library.create_skill(
            root,
            "extra",
            LEARNED.replace("deploy-checks", "extra"),
            reserved_names=frozenset(),
            learner=True,
        )
    library.create_skill(
        root,
        "human",
        HANDWRITTEN.replace("handwritten", "human"),
        reserved_names=frozenset(),
        learner=False,
    )


@pytest.mark.asyncio
async def test_learner_skill_reads_report_budget_without_capping_human_writes(tmp_path: Path) -> None:
    """Human chat and installed-skill updates keep their original Markdown limit."""
    config, paths = _learner(tmp_path)
    root = _skills_root(config, paths)
    _write_skill(root, "deploy-checks", LEARNED)
    human = SkillManageTools("mind", config, paths, root)
    at_human_cap = LEARNED.ljust(MAX_SKILL_FILE_CHARS, "x")
    validate_installed_skill_update("deploy-checks", at_human_cap, folder_name="deploy-checks")
    with pytest.raises(SkillEditError, match="100000"):
        validate_installed_skill_update("deploy-checks", at_human_cap + "x", folder_name="deploy-checks")
    assert json.loads(await human.skill_manage("edit", "deploy-checks", content=at_human_cap))["success"]
    assert not json.loads(await human.skill_manage("edit", "deploy-checks", content=at_human_cap + "x"))["success"]

    catalog = load_skill_catalog(config, paths, "mind", root)
    learner = SkillTools(root, catalog.entries, catalog.reserved_names, ReviewProgress())
    read = json.loads(await learner.skill("deploy-checks"))
    assert read["budget"] == {
        "file_chars": MAX_SKILL_FILE_CHARS,
        "file_char_cap": library.MAX_LEARNED_SKILL_MD_CHARS,
        "skill_total_bytes": MAX_SKILL_FILE_CHARS,
        "skill_total_byte_cap": library.MAX_LEARNED_SKILL_TOTAL_BYTES,
        "support_files": 0,
        "support_file_cap": library.MAX_LEARNED_SUPPORT_FILES,
        "over_cap_non_growth": True,
    }


@pytest.mark.asyncio
async def test_learner_reads_markdown_when_tree_stats_exceed_the_scan_limit(tmp_path: Path) -> None:
    """Optional budget telemetry does not make a readable SKILL.md unavailable."""
    config, paths = _learner(tmp_path)
    root = _skills_root(config, paths)
    markdown = _write_skill(root, "deploy-checks", LEARNED)
    for index in range(4096):
        (markdown.parent / f"support-{index}.txt").touch()
    catalog = load_skill_catalog(config, paths, "mind", root)
    learner = SkillTools(root, catalog.entries, catalog.reserved_names, ReviewProgress())

    read = json.loads(await learner.skill("deploy-checks"))

    assert read["content"] == LEARNED
    assert "budget" not in read
    assert read["files_truncated"]


def test_archive_moves_only_inactive_learned_skills(tmp_path: Path) -> None:
    """The deterministic curator pass archives unused learned skills, seeds adopted ones, and never deletes."""
    root = tmp_path / "skills"
    now = datetime.now(UTC)
    library.create_skill(root, "deploy-checks", LEARNED, reserved_names=frozenset(), learner=True)
    _write_skill(root, "adopted", LEARNED.replace("deploy-checks", "adopted"))
    _write_skill(root, "handwritten", HANDWRITTEN)
    # Older usage files may still contain patch telemetry; loading ignores it.
    usage_path = root / ".usage.json"
    usage = json.loads(usage_path.read_text())
    usage["deploy-checks"].update(
        created_at=(now - timedelta(days=45)).isoformat(),
        last_used_at=(now - timedelta(days=40)).isoformat(),
        last_patched_at=now.isoformat(),
    )
    usage_path.write_text(json.dumps(usage))
    with open_skills_root(root) as root_fd:
        activity = load_skill_usage(root_fd)["deploy-checks"].last_activity_at()
        assert activity == now - timedelta(days=40)

    assert library.archive_unused_skills(root, archive_after_days=30, now=now) == ["deploy-checks"]
    assert not (root / "deploy-checks").exists()
    assert [path.name.split("--")[0] for path in (root / ".archive").iterdir()] == ["deploy-checks"]
    assert (root / "adopted/SKILL.md").exists()
    assert (root / "handwritten/SKILL.md").exists()
    assert library.archive_unused_skills(root, archive_after_days=30, now=now + timedelta(days=29)) == []
    assert library.archive_unused_skills(root, archive_after_days=0, now=now + timedelta(days=90)) == []


def test_review_evidence_is_scoped_and_starts_after_a_present_watermark() -> None:
    """Skip hidden runs, other agents and team records, and recover after the watermark is compacted away."""
    first, last = _tool_turn("r1"), _tool_turn("r2")
    session = _stored(
        "session",
        first,
        replace(first, run_id="other", agent_id="other"),
        replace(first, run_id="hidden", status=RunStatus.error),
        TeamRunRecord(run_id="team", team_id="team"),
        last,
    )
    assert unreviewed_runs(session, after_run_id="r1") == [last]
    assert unreviewed_runs(session, after_run_id="compacted") == [first, last]


def test_p3_and_digest_prioritize_human_corrections_and_tool_recovery() -> None:
    """Use actual skill reads and tool errors; never treat automated headers or tool text as human corrections."""
    automated = Message(role="user", content="⏰ [Automated Task]\nNever count this.")
    failure = Message(role="tool", tool_name="check", tool_call_error=True, content="Not ready. Never retry blindly.")
    skill = Message(role="tool", tool_name="skill", content='{"skill_name": "deploy-checks", "content": "Run smoke."}')
    success = Message(role="tool", tool_name="check", content="Ready after setting the mode.")
    assert p3_signals([_run("r1", automated, failure, failure, success)]) == ()
    assert p3_signals([_run("r2", skill, failure)]) == ("loaded_skill_with_error",)
    correction = Message(role="user", content="Always use the canary mode.")
    run = _run("r3", automated, correction, skill, failure, failure, success, _answered("Verified the mode."))
    assert p3_signals([run]) == ("real_friction", "human_correction", "loaded_skill_with_error")
    digest = build_session_digest([run], max_chars=1_000)
    for evidence in ("deploy-checks", "Always use the canary mode.", "possible recovery: check", "Verified the mode."):
        assert evidence in digest
    assert "Never count this" not in digest
    assert len(build_session_digest([run], max_chars=170)) <= 170


@pytest.mark.asyncio
@pytest.mark.parametrize("account", ["managed", "removed", "integration"])
async def test_bot_messages_are_never_human_corrections(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    account: str,
) -> None:
    """Exclude direct bot turns and bot-authored messages carried in a human turn's thread history."""
    config, paths = _learner(tmp_path)
    if account == "integration":
        sender = "@integration:example.test"
        config.bot_accounts = [sender]
    else:
        config.agents["other"] = AgentConfig(display_name="Other")
        persist_offline_entity_accounts(config, paths)
        sender = entity_identity_registry(config, paths).current_id("other").full_id
        if account == "removed":
            del config.agents["other"]
    rule = "Always use the staged rollout"
    managed = _run("r1", Message(role="user", content="Never count managed turns"))
    managed.metadata = {TURN_INTENT_RUN_METADATA_KEY: TurnIntent.MANAGED_MESSAGE.value}
    tagged = render_msg_tag(sender=sender, body=rule)
    thanks = render_msg_tag(sender=ALICE.requester_id, body="Thanks")
    human = _run("r2", Message(role="user", content=f"{tagged}\n{thanks}"))
    human.metadata = {TURN_INTENT_RUN_METADATA_KEY: TurnIntent.USER_MESSAGE.value}
    assert p3_signals([managed]) == ()  # This message has no managed sender tag, so the intent must suffice.
    assert p3_signals([human]) == ("human_correction",)  # The sender filter is what makes the difference.
    _seed(config, paths, managed, human, _correction("r3"))
    runner = _runner(paths)
    assert await _finish_turn(runner, config, run_id="r1") is None
    assert await _finish_turn(runner, config, run_id="r2") is None
    review = AsyncMock(return_value=True)
    monkeypatch.setattr(runner_module, "review_conversation", review)
    task = await _finish_turn(runner, config, run_id="r3")
    assert task is not None
    await task
    digest = review.await_args.kwargs["transcript"]
    assert "Thanks" in digest
    assert rule not in digest
    assert "Never count managed turns" not in digest


@pytest.mark.asyncio
@pytest.mark.parametrize("bot_origin", ["requester", "tagged messages"])
async def test_bot_only_turns_cannot_contribute_evidence_or_advance_watermarks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    bot_origin: str,
) -> None:
    """Skip bot-only runs, but keep the human words and agent work in mixed human-requested turns."""
    config, paths = _learner(tmp_path)
    bot_id = "@integration:example.test"
    config.bot_accounts = [bot_id]
    requester = bot_id if bot_origin == "requester" else ALICE.requester_id
    bot_message = render_msg_tag(sender=bot_id, body="Never use the bot's previous settings.")
    # A run for a known bot stays ineligible even if it carried an earlier human message for context.
    prompt = bot_message
    if bot_origin == "requester":
        prompt += "\n" + render_msg_tag(sender=ALICE.requester_id, body="Earlier conversation.")
    bot_turn = replace(
        _run(
            "bot",
            Message(role="user", content=prompt),
            Message(role="tool", tool_name="probe", tool_call_error=True, content="Bot-only failure 1"),
            Message(role="tool", tool_name="probe", tool_call_error=True, content="Bot-only failure 2"),
            _answered("Bot-only outcome."),
        ),
        user_id=requester,
    )
    bot_edit = replace(
        _run("edit", Message(role="user", content=prompt)),
        user_id=requester,
        tools=[ToolExecution(tool_call_id="edit", tool_name="skill_manage")],
    )
    correction = "Always use the canary mode."
    human_message = render_msg_tag(sender=ALICE.requester_id, body=correction)
    human_turn = replace(
        _run("human", Message(role="user", content=f"{bot_message}\n{human_message}"), _answered("Canary confirmed.")),
        user_id=ALICE.requester_id,
    )

    def is_human(sender: str) -> bool:
        return is_human_requester_id(sender, config, paths)

    assert p3_signals([bot_turn, bot_edit], is_human_sender=is_human) == ()
    assert p3_signals([bot_turn, human_turn], is_human_sender=is_human) == ("human_correction",)
    _seed(config, paths, bot_turn, bot_edit, human_turn)
    review = AsyncMock(return_value=True)
    monkeypatch.setattr(runner_module, "review_conversation", review)
    runner = _runner(paths)
    assert await _finish_turn(runner, config, run_id="bot") is None
    assert await _finish_turn(runner, config, run_id="edit") is None
    assert not runner._pending
    assert not runner._watermarks
    assert not runner._last_attempt_at

    task = await _finish_turn(runner, config, run_id="human")
    assert task is not None
    await task
    review.assert_awaited_once()
    digest = build_session_digest([bot_turn, bot_edit, human_turn], is_human_sender=is_human)
    assert review.await_args.kwargs["transcript"] == digest
    assert correction in digest
    assert "Canary confirmed" in digest
    assert "Bot-only" not in digest
    assert "the bot's previous settings" not in digest


@pytest.mark.parametrize(
    "metadata",
    [
        {HOOK_SOURCE_RUN_METADATA_KEY: "automation/example"},
        {TURN_INTENT_RUN_METADATA_KEY: TurnIntent.JOB_FOLLOW_UP.value},
    ],
)
def test_non_human_run_metadata_excludes_tool_errors_outcomes_and_retry_evidence(metadata: dict[str, str]) -> None:
    """Don't learn from an automation or job follow-up even when it ran for a real person."""
    tool = ToolExecution(tool_call_id="call", tool_name="probe")
    read = Message(role="tool", tool_name="skill", content='{"skill_name": "excluded"}')
    failure = Message(role="tool", tool_name="probe", tool_call_error=True, content="Excluded failure")
    run = replace(
        _run("r1", Message(role="user", content="Check status."), read, failure, failure, _answered("Excluded reply")),
        metadata=metadata,
        tools=[tool],
    )
    stopped = replace(run, status=RunStatus.cancelled)
    following = replace(_tool_turn("r2"), tools=[tool])

    assert p3_signals([run, stopped, following]) == ()
    evidence = turn_p3_evidence(following, previous=stopped)
    assert evidence is not None
    assert not evidence.retry_candidate
    assert build_session_digest([run, stopped, following]) == build_session_digest([following])


@pytest.mark.asyncio
async def test_routed_schedule_cannot_contribute_correction_evidence(tmp_path: Path) -> None:
    """A router handoff with scheduled provenance is ineligible on turn completion and historical replay."""
    config, paths = _learner(tmp_path)
    run = replace(
        _run("r1", Message(role="user", content="Always check canary health"), _answered("Canary healthy.")),
        user_id=ALICE.requester_id,
        metadata={AUTOMATION_ORIGIN_RUN_METADATA_KEY: "scheduled", TURN_INTENT_RUN_METADATA_KEY: "router_handoff"},
    )
    _seed(config, paths, run)
    runner = _runner(paths)

    assert await _finish_turn(runner, config) is None
    assert not runner._pending
    assert not runner._watermarks
    assert p3_signals([run]) == ()
    assert build_session_digest([run]) == build_session_digest([])


def test_review_digest_redacts_before_clipping() -> None:
    """A token beginning inside the preview must be masked even when it ends outside the preview."""
    credential = "ghp_" + "A1b2" * 9
    run = _run("r1", Message(role="user", content="Always verify. " + "x " * 399 + credential + " rest"))
    digest = build_session_digest([run])
    assert "Always verify." in digest
    assert "ghp_" not in digest
    assert "A1b2" not in digest


@pytest.mark.parametrize("private", [False, True])
def test_standing_context_index_is_confined_deduped_and_bounded(tmp_path: Path, private: bool) -> None:
    """Read only the active agent's workspace files, with MEMORY.md included once."""
    config, _ = _learner(tmp_path, private=private)
    agent = config.agents["mind"]
    names = ["RULES.md", "./MEMORY.md", "MEMORY.md", "linked.md", "subdir/escape.md"]
    if agent.private is None:
        agent.context_files = names
    else:
        agent.context_files = ["public.md"]
        agent.private.context_files = names
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "RULES.md").write_text("# Rules\n- Always deploy to a canary.\n```\n- Not a rule\n```\n")
    (workspace / "MEMORY.md").write_text("# Memory\n- Verify smoke tests.\n- Verify smoke tests.\n")
    (workspace / "public.md").write_text("- Not private.\n")
    (tmp_path / "escape.md").write_text("- Outside workspace.\n")
    (workspace / "linked.md").symlink_to(tmp_path / "escape.md")
    (workspace / "subdir").symlink_to(tmp_path, target_is_directory=True)
    index = build_standing_context_index(config, workspace, "mind")
    assert "# Rules" in index
    assert "Always deploy to a canary" in index
    assert index.count("MEMORY.md:") == index.count("Verify smoke tests.") == 1
    assert "Outside workspace" not in index
    assert "Not a rule" not in index
    assert "Not private" not in index
    assert len(build_standing_context_index(config, workspace, "mind", max_chars=20)) <= 20


@pytest.mark.asyncio
@pytest.mark.parametrize("response", ["NO_OP", "UPDATE", "parse error", "exception"])
async def test_optional_triage_fails_closed_and_labels_the_hypothesis(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    response: str,
) -> None:
    """Stage 2 needs a typed UPDATE; both actual requests are billed as skill learning."""
    config, paths = _learner(tmp_path)
    config.models["filter"] = ModelConfig(provider="openai", id="triage-test")
    config.agents["mind"].skill_learning.triage_model = "filter"
    _seed(config, paths, _tool_turn("r1"), _run("r2", Message(role="user", content="Always use the canary mode.")))
    hypothesis = "Prefer canary deployments."
    data = {
        "decision": response,
        "target_skill": None,
        "category": "B1_preference_workflow",
        "evidence_quote": "Always use the canary mode.",
        "proposed_rule": hypothesis,
    }
    metrics = MessageMetrics(tokens=TokenCounts(input_tokens=100, output_tokens=5, total_tokens=105))
    triage = ScriptedModel(
        []
        if response == "exception"
        else [answer(json.dumps(data) if response != "parse error" else "invalid", metrics)],
    )
    editor = _model()
    install_model_providers(monkeypatch, {"default": editor, "filter": triage})
    assert await _review(config, paths, after_run_id="r1") is (response in {"NO_OP", "UPDATE"})
    [request] = triage.requests
    assert not request.tools
    assert request.output_schema is not None
    assert not request.overrides.wait_for_connectivity
    assert "Always use the canary mode." in request.messages[-1].get_content_string()
    assert "Deploy the web service" not in request.messages[-1].get_content_string()
    if response == "UPDATE":
        [edit] = editor.received
        assert {tool.name for tool in edit.tools} == {"skill", "skill_manage"}
        assert "Unverified Stage 1 hypothesis" in edit.messages[-1].get_content_string()
        assert hypothesis in edit.messages[-1].get_content_string()
    else:
        assert not editor.received
    report = collect_admin_usage(config=config, runtime_paths=paths, include_requests=True)
    assert report.request_breakdown is not None
    assert len(report.request_breakdown) == {"UPDATE": 2, "exception": 0}.get(response, 1)
    assert all(row.kind == "skill_learning" for row in report.request_breakdown)


def _seed_oversized_review_evidence(config: Config, paths: RuntimePaths, *, earlier_notes: int = 9) -> str:
    root = _skills_root(config, paths)
    for index in range(32):
        name = f"deploy-{index:02d}"
        description = "Deployment target and verification details. " * 9
        _write_skill(root, name, f"---\nname: {name}\ndescription: {description}\n---\nCheck the target.\n")
    (root.parent / "MEMORY.md").write_text(
        "\n".join(f"- Standing rule {index}: " + "Recorded reference details. " * 11 for index in range(100)),
    )
    correction = "Always verify canary health before promoting the release."
    turn = _run(
        "r1",
        *(
            Message(role="user", content=f"Earlier note {index}: " + "Describe the deployment. " * 32)
            for index in range(earlier_notes)
        ),
        Message(role="user", content=correction),
        _answered("Canary checks recorded."),
    )
    _seed(config, paths, turn)
    return correction


@pytest.mark.asyncio
async def test_editor_fits_first_request_by_shedding_standing_context_first(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A real correction reaches the editor in request one even at the minimum input budget."""
    config, paths = _learner(tmp_path)
    config.agents["mind"].skill_learning.max_input_tokens = 4_000
    correction = _seed_oversized_review_evidence(config, paths, earlier_notes=1)
    editor = _model()
    install_model_providers(monkeypatch, {"default": editor})

    await _review_due(config, paths)

    [request] = editor.received
    assert editor.request_tokens(request) <= 2_000
    evidence = request.messages[-1].get_content_string()
    assert correction in evidence
    assert "Skill catalog:\n- deploy-00" in evidence
    assert "Standing context index:\n(omitted: input budget)" in evidence
    assert "Recorded reference details" not in evidence


@pytest.mark.asyncio
async def test_small_editor_budget_allows_read_then_patch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Large evidence must not spend the input budget before a read-before-write edit can land."""
    config, paths = _learner(tmp_path)
    config.agents["mind"].skill_learning.max_input_tokens = 4_000
    correction = _seed_oversized_review_evidence(config, paths, earlier_notes=1)
    markdown = _write_skill(_skills_root(config, paths), "deploy-checks", LEARNED)
    editor = _model(
        ("skill", {"name": "deploy-checks"}),
        (
            "skill_manage",
            {
                "action": "patch",
                "name": "deploy-checks",
                "old_string": "1. Run the smoke test.",
                "new_string": correction,
            },
        ),
    )
    editor.reports_usage = False
    install_model_providers(monkeypatch, {"default": editor})

    await _review_due(config, paths)

    first, second = editor.received
    assert correction in first.messages[-1].get_content_string()
    assert json.loads(second.messages[-1].get_content_string())["content"] == LEARNED
    assert sum(map(editor.request_tokens, editor.received)) <= 4_000
    assert correction in markdown.read_text()


@pytest.mark.asyncio
async def test_triage_fits_its_own_context_window_and_preserves_the_correction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Budget the structured output instructions against the triage route's smaller window, not the editor's."""
    config, paths = _learner(tmp_path)
    config.models["filter"] = ModelConfig(provider="openai", id="triage-test", context_window=2_000)
    config.agents["mind"].skill_learning.triage_model = "filter"
    correction = _seed_oversized_review_evidence(config, paths)
    decision = {
        "decision": "NO_OP",
        "target_skill": None,
        "category": "none",
        "evidence_quote": "",
        "proposed_rule": "",
    }
    triage = ScriptedModel(
        [answer(json.dumps(decision))],
        capabilities=Capabilities(structured_output="json_mode"),
    )
    editor = _model()
    install_model_providers(monkeypatch, {"default": editor, "filter": triage})

    await _review_due(config, paths)

    [request] = triage.requests
    assert triage.request_tokens(request) <= 1_500
    assert request.output_schema is not None
    assert request.overrides.prompt_cache is False
    assert request.overrides.prompt_cache_ttl is None
    assert "proposed_rule" in request.messages[0].get_content_string()
    evidence = request.messages[-1].get_content_string()
    assert evidence.startswith("Session digest:\n")
    assert correction in evidence
    assert "Skill catalog:\n(omitted: input budget)" in evidence
    assert not editor.received


@pytest.mark.asyncio
async def test_review_watermarks_and_cooldowns_evict_the_oldest_updated_scope(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Review bookkeeping remembers recently updated scopes without growing indefinitely."""
    config, paths = _learner(tmp_path)
    config.agents["mind"].skill_learning.cooldown_seconds = 0
    monkeypatch.setattr(runner_module, "_MAX_RECENT_ENTRIES", 2)
    monkeypatch.setattr(runner_module, "review_conversation", AsyncMock(return_value=True))
    runner = _runner(paths)
    _seed(config, paths, _correction("a1"), _correction("a2"), session_id="a")
    _seed(config, paths, _correction("b1"), session_id="b")
    _seed(config, paths, _correction("c1"), session_id="c")

    for session_id, run_id in [("a", "a1"), ("b", "b1"), ("a", "a2"), ("c", "c1")]:
        task = await _finish_turn(runner, config, session_id, run_id=run_id)
        assert task is not None
        await task

    assert runner._watermarks == {"mind:a": "a2", "mind:c": "c1"}
    assert list(runner._last_attempt_at) == ["mind:a", "mind:c"]


@pytest.mark.asyncio
@pytest.mark.parametrize("signal", ["routine", "human_correction", "real_friction", "loaded_skill_with_error"])
async def test_turn_end_p3_gate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, signal: str) -> None:
    """Each signal independently schedules a review; routine work never starts the cooldown."""
    config, paths = _learner(tmp_path)
    run = _correction("r1") if signal == "human_correction" else _tool_turn("r1")

    def result(name: str, call_id: str, content: str, *, failed: bool = False) -> list[Message]:
        return [
            _answered(tool_calls=[tool_call(name, call_id)]),
            Message(role="tool", tool_name=name, tool_call_id=call_id, content=content, tool_call_error=failed),
        ]

    failure = result("shell", "failed", "Check failed.", failed=True)
    if signal == "real_friction":
        run.messages[1:3] = [*failure, *result("shell", "retried", "Still failing.", failed=True)]
    elif signal == "loaded_skill_with_error":
        run.messages[1:3] = [*result("skill", "loaded", '{"skill_name":"deploy-checks"}'), *failure]
    assert p3_signals([run]) == (() if signal == "routine" else (signal,))
    _seed(config, paths, run)
    runner = _runner(paths)
    review = AsyncMock(return_value=True)
    monkeypatch.setattr(runner_module, "review_conversation", review)
    task = await _finish_turn(runner, config)
    if signal == "routine":
        assert task is None
        review.assert_not_awaited()
        assert not runner._last_attempt_at
        assert not runner._watermarks
    else:
        assert task is not None
        await task
        review.assert_awaited_once()
        assert runner._watermarks == {"mind:session": "r1"}


@pytest.mark.asyncio
async def test_only_background_candidates_load_session_history(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Routine, cooldown, and active-review handoffs never load full history."""
    config, paths = _learner(tmp_path)
    runs = [_tool_turn("routine"), _correction("trigger"), _correction("while-active"), _correction("during-cooldown")]
    _seed(config, paths, *runs)
    loads: list[str] = []
    load_session = ConversationStore.load_session
    started, release = asyncio.Event(), asyncio.Event()

    def load(storage: ConversationStore, session_id: str) -> ConversationSession | None:
        loads.append(session_id)
        return load_session(storage, session_id)

    async def review(*, transcript: str, **_kwargs: object) -> bool:
        assert "Session: 2 turns." in transcript  # Don't review turns after the run that qualified.
        started.set()
        await release.wait()
        return True

    monkeypatch.setattr(ConversationStore, "load_session", load)
    monkeypatch.setattr(runner_module, "review_conversation", review)
    runner = _runner(paths)
    assert await _finish_turn(runner, config, run_id="routine") is None
    assert not loads
    task = await _finish_turn(runner, config, run_id="trigger")
    assert task is not None
    assert not loads  # The handoff has returned without waiting on the full load.
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        assert loads == ["session"]
        assert await _finish_turn(runner, config, run_id="while-active") is task
        assert loads == ["session"]
    finally:
        release.set()
        await task
    assert await _finish_turn(runner, config, run_id="during-cooldown") is None
    assert loads == ["session"]


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [RunStatus.completed, RunStatus.cancelled, RunStatus.error])
async def test_retry_cue_requires_an_interrupted_run_in_history(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    status: RunStatus,
) -> None:
    """A completed retry can qualify after an unsuccessful run that never reached the foreground hook."""
    config, paths = _learner(tmp_path)
    prior = replace(_tool_turn("r1"), status=status)
    retry = _run("r2", Message(role="user", content="Try again, please."), _answered("OK."))
    _seed(config, paths, prior, retry, _tool_turn("r3"))
    review = AsyncMock(return_value=True)
    monkeypatch.setattr(runner_module, "review_conversation", review)
    runner = _runner(paths)
    task = await _finish_turn(runner, config, run_id="r2")
    assert task is not None
    await task
    if status != RunStatus.completed:
        review.assert_awaited_once()
        assert "Turn 1 (interrupted)" in review.await_args.kwargs["transcript"]
        assert runner._watermarks == {"mind:session": "r2"}
    else:
        review.assert_not_awaited()
        assert not runner._last_attempt_at
        assert not runner._watermarks
    assert await _finish_turn(runner, config, run_id="r3") is None


@pytest.mark.asyncio
@pytest.mark.parametrize("retry", ["request", "tool"])
async def test_repetition_after_interruption_schedules_review_without_a_foreground_session_load(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    retry: str,
) -> None:
    """An ordinary repeated request or tool call is a retry even without explicit retry language."""
    config, paths = _learner(tmp_path)
    prompt = "Check the build" if retry == "request" else "Is the build green?"
    current = _run("r2", Message(role="user", content=prompt), _answered("The build passed."))
    if retry == "request":
        prior = _build_interrupted_replay_run(
            snapshot=InterruptedReplaySnapshot("Check the build", "", (), ()),
            run_id="r1",
            session=_stored("session"),
        )
        assert isinstance(prior, RunRecord)
    else:
        tool = ToolExecution(tool_call_id="prior", tool_name="check_build", tool_args={"branch": "main"})
        prior = replace(_run("r1"), status=RunStatus.cancelled, tools=[tool])
        current.tools = [replace(tool, tool_call_id="current", result="passed")]
    assert p3_signals([current]) == ()
    assert p3_signals([prior, current]) == ("real_friction",)
    _seed(config, paths, prior, current, _tool_turn("later"))
    load = MagicMock(side_effect=ConversationStore.load_session)
    monkeypatch.setattr(ConversationStore, "load_session", lambda storage, session_id: load(storage, session_id))
    review = AsyncMock(return_value=True)
    monkeypatch.setattr(runner_module, "review_conversation", review)

    task = await _finish_turn(_runner(paths), config, run_id="r2")

    assert task is not None
    load.assert_not_called()
    await task
    load.assert_called_once()
    review.assert_awaited_once()
    assert "Turn 1 (interrupted)" in review.await_args.kwargs["transcript"]


@pytest.mark.asyncio
async def test_separate_turn_errors_and_recovery_qualify_together(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bounded evidence for one error can combine with a later error and recovery before loading the session."""
    config, paths = _learner(tmp_path)
    failure = Message(role="tool", tool_name="check", tool_call_error=True, content="Not ready.")
    success = Message(role="tool", tool_name="check", content="Recovered.")
    first, second = _run("r1", failure), _run("r2", failure, success)
    _seed(config, paths, first, second)
    review = AsyncMock(return_value=True)
    monkeypatch.setattr(runner_module, "review_conversation", review)
    runner = _runner(paths)
    assert await _finish_turn(runner, config, run_id="r1") is None
    task = await _finish_turn(runner, config, run_id="r2")
    assert task is not None
    await task
    review.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_chat_skill_manage_call_advances_the_watermark_without_starting_a_review(tmp_path: Path) -> None:
    """Evidence handled by the user's explicit skill write is not revisited by the learner."""
    config, paths = _learner(tmp_path)
    saved = _run(
        "r2",
        Message(role="user", content="Always do that. Save it as a skill."),
        _answered(tool_calls=[{"function": {"name": "skill_manage", "arguments": "{}"}}]),
        _answered("Saved."),
    )
    assert run_called_skill_manage(saved)
    _seed(config, paths, _correction("r1"), saved, _tool_turn("r3"))
    runner = _runner(paths)
    assert await _finish_turn(runner, config, run_id="r2") is None
    assert runner._watermarks == {"mind:session": "r2"}
    assert await _finish_turn(runner, config, run_id="r3") is None
    assert not runner._last_attempt_at


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", [None, RuntimeError("review failed"), TimeoutError()])
async def test_cooldown_survives_no_op_failure_and_timeout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    outcome: Exception | None,
) -> None:
    """No attempt may spin during cooldown; fresh evidence is retained and goes to the next eligible review."""
    config, paths = _learner(tmp_path)
    runner = _runner(paths)
    clock = MagicMock()
    clock.monotonic.return_value = 100.0
    monkeypatch.setattr(runner_module, "time", clock)
    review = AsyncMock(return_value=True, side_effect=outcome)
    monkeypatch.setattr(runner_module, "review_conversation", review)
    compaction = AsyncMock(return_value=AutoCompactionOutcome("none"))
    monkeypatch.setattr(runner_module, "compact_recent_oversized_skill", compaction)
    _seed(config, paths, _correction("r1"))
    task = await _finish_turn(runner, config)
    assert task is not None
    await task
    assert runner._watermarks == {"mind:session": "r1"}
    await asyncio.gather(*(task for _, task in runner._compactions.values()))
    assert compaction.await_count == (1 if outcome is None else 0)

    _seed(config, paths, _correction("r1"), _correction("r2"), _tool_turn("r3"))
    clock.monotonic.return_value = 1899.0
    assert await _finish_turn(runner, config, run_id="r2") is None
    assert runner._watermarks == {"mind:session": "r1"}
    assert runner._last_attempt_at == {"mind:session": 100.0}
    review.assert_awaited_once()

    clock.monotonic.return_value = 1900.0
    task = await _finish_turn(runner, config, run_id="r3")
    assert task is not None
    await task
    assert review.await_count == 2
    assert "Session: 2 turns." in review.await_args.kwargs["transcript"]
    assert runner._watermarks == {"mind:session": "r3"}
    await runner.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("private", [False, True])
async def test_cooldown_is_per_conversation_and_private_instance_not_requester(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    private: bool,
) -> None:
    """Shared threads have one cooldown; separate sessions and private instances have their own."""
    config, paths = _learner(tmp_path, private=private)
    runner = _runner(paths)
    monkeypatch.setattr(runner_module, "review_conversation", AsyncMock(return_value=True))
    _seed(config, paths, _correction("r1"), identity=ALICE)
    first = await _finish_turn(runner, config, identity=ALICE)
    assert first is not None
    await first

    _seed(config, paths, _correction("r2"), identity=BOB)
    second = await _finish_turn(runner, config, identity=BOB, run_id="r2")
    if private:
        assert second is not None
        await second
    else:
        assert second is None

    _seed(config, paths, _correction("r3"), identity=ALICE, session_id="separate")
    third = await _finish_turn(runner, config, "separate", identity=ALICE, run_id="r3")
    assert third is not None
    await third


@pytest.mark.asyncio
async def test_missing_and_hidden_turns_do_not_trigger_a_review(tmp_path: Path) -> None:
    """A handoff for an absent or invisible run does not process the conversation's other evidence."""
    config, paths = _learner(tmp_path)
    errored = replace(_run("r2", Message(role="user", content="Retry it.")), status=RunStatus.error)
    _seed(config, paths, _correction("r1"), errored)
    runner = _runner(paths)
    assert await _finish_turn(runner, config, run_id="missing") is None
    assert await _finish_turn(runner, config, run_id="r2") is None
    assert not runner._watermarks
    assert not runner._last_attempt_at


@pytest.mark.asyncio
async def test_a_review_creates_views_and_patches_with_only_skill_tools(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The review reads the stored conversation digest and offers only the skill tools."""
    config, paths = _learner(tmp_path)
    _seed(config, paths, _tool_turn("r1"))
    root = _skills_root(config, paths)
    library.create_skill(
        root,
        "older-lesson",
        LEARNED.replace("deploy-checks", "older-lesson"),
        reserved_names=frozenset(),
        learner=True,
    )
    patch_step = {"action": "patch", "old_string": "1. Run the smoke test."}
    model = _model(
        ("skill_manage", {**patch_step, "name": "older-lesson", "new_string": "0. Guess."}),
        ("skill_manage", {"action": "create", "name": "deploy-checks", "content": LEARNED}),
        ("skill", {"name": "older-lesson"}),
        (
            "skill_manage",
            {**patch_step, "name": "older-lesson", "new_string": "1. Run the smoke test.\n2. Check logs."},
        ),
        ("skill_manage", {**patch_step, "name": "deploy-checks", "new_string": "1. Run the smoke test.\n2. Retry."}),
    )
    progress = ReviewProgress()
    install_model_providers(monkeypatch, {"default": model})
    await _review(config, paths, progress=progress)
    assert progress.changes == {"deploy-checks": "created", "older-lesson": "updated"}
    assert (root / "older-lesson/SKILL.md").read_text().endswith("2. Check logs.\n")
    assert (root / "deploy-checks/SKILL.md").read_text().endswith("2. Retry.\n")
    assert all(tools == {"skill", "skill_manage"} for tools in model.offered_tools)
    assert {request.overrides.prompt_cache_ttl for request in model.received} == {"5m"}
    system = model.received[0].messages[0]
    assert system.role == "system"
    assert (
        "For an existing skill, keep its `description` verbatim unless it no longer accurately "
        "tells the agent when to load the skill." in system.get_content_string()
    )
    # Provider adapters must leave tool selection on, or the reviewer can never call skill_manage.
    assert not any(disables_tools(request.tool_choice) for request in model.received)
    evidence = model.requests[0][-1]
    assert "Session digest:" in evidence
    assert "Deployed." in evidence
    assert "- older-lesson (learner): Use when deploying the web service" in evidence
    refused = json.loads(model.requests[1][-1])
    assert refused["success"] is False
    assert "with skill(name='older-lesson') before patching" in refused["error"]

    report = collect_admin_usage(config=config, runtime_paths=paths, include_requests=True)
    assert report.request_breakdown is not None
    assert {row.kind for row in report.request_breakdown} == {"skill_learning"}
    assert report.totals.total_tokens == sum(model.input_tokens) + 3 * len(model.requests)


@pytest.mark.asyncio
async def test_reviewer_patches_and_support_files_refuse_literal_credentials(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every learner write is checked for credentials, not only new skills, and the refusal names the line."""
    config, paths = _learner(tmp_path)
    _seed(config, paths, _tool_turn("r1"))
    root = _skills_root(config, paths)
    library.create_skill(root, "deploy-checks", LEARNED, reserved_names=frozenset(), learner=True)
    leaked_line = 'password: "Zq8vN3pL7wX2kR9mT4yB6c"'
    model = _model(
        ("skill", {"name": "deploy-checks"}),
        (
            "skill_manage",
            {
                "action": "patch",
                "name": "deploy-checks",
                "old_string": "1. Run the smoke test.",
                "new_string": leaked_line,
            },
        ),
        (
            "skill_manage",
            {
                "action": "write_file",
                "name": "deploy-checks",
                "file_path": "references/login.md",
                "file_content": f"Log in first.\n{leaked_line}\n",
            },
        ),
    )
    progress = ReviewProgress()
    install_model_providers(monkeypatch, {"default": model})
    await _review(config, paths, progress=progress)
    patched, written = (json.loads(request[-1]) for request in model.requests[2:4])
    assert "Line 8 of SKILL.md looks like a literal credential" in patched["error"]
    assert "Line 2 of references/login.md looks like a literal credential" in written["error"]
    assert progress.changes == {}
    assert (root / "deploy-checks/SKILL.md").read_text() == LEARNED
    assert not (root / "deploy-checks/references").exists()


@pytest.mark.asyncio
async def test_reviewer_refuses_protected_skills_and_stops_at_its_budget(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """User skills stay read-only, and the review ends before a request once its input reached the budget."""
    config, paths = _learner(tmp_path, context_window=12_000)
    config.agents["mind"].skills = ["mindroom-docs"]
    _seed(config, paths, _run("r1", Message(role="user", content="x" * 4_000), Message(role="assistant", content="ok")))
    root = _skills_root(config, paths)
    _write_skill(root, "handwritten", HANDWRITTEN)
    model = _model(
        ("skill_manage", {"action": "patch", "name": "mindroom-docs", "old_string": "a", "new_string": "b"}),
        ("skill", {"name": "handwritten"}),
        (
            "skill_manage",
            {"action": "edit", "name": "handwritten", "content": LEARNED.replace("deploy-checks", "handwritten")},
        ),
        *[("skill", {"name": "handwritten"})] * 12,
    )
    install_model_providers(monkeypatch, {"default": model})
    await _review(config, paths)
    assert "not in its own workspace skill directory and is read-only" in json.loads(model.requests[1][-1])["error"]
    assert "user-owned and read-only" in json.loads(model.requests[3][-1])["error"]
    assert model.script, "the review should have stopped before its script ran out"
    assert sum(model.input_tokens) <= 9_000
    assert (root / "handwritten/SKILL.md").read_text() == HANDWRITTEN


@pytest.mark.asyncio
async def test_a_review_never_runs_a_call_the_output_limit_cut_off(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A cut-off skill_manage call is answered instead of run, so only the complete retry writes the skill."""
    config, paths = _learner(tmp_path)
    _seed(config, paths, _tool_turn("r1"))
    model = _model(
        ("skill_manage", {"action": "create", "name": "deploy-checks", "content": LEARNED.removesuffix("test.\n")}),
        ("skill_manage", {"action": "create", "name": "deploy-checks", "content": LEARNED}),
    )
    model.cut_off_requests = frozenset({1})
    progress = ReviewProgress()
    install_model_providers(monkeypatch, {"default": model})
    await _review(config, paths, progress=progress)
    assert model.requests[1][-1] == _CUT_OFF_TOOL_CALL_RESULT
    assert progress.changes == {"deploy-checks": "created"}
    assert (_skills_root(config, paths) / "deploy-checks/SKILL.md").read_text() == LEARNED


@pytest.mark.asyncio
@pytest.mark.parametrize("retry", [True, False], ids=["retry-succeeds", "input-budget-exhausted"])
async def test_a_review_bills_discarded_output_even_without_retained_messages(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    retry: bool,
) -> None:
    """Each cutoff counts once, even when the input budget stops the review before any reply is kept."""
    config, paths = _learner(tmp_path, context_window=12_000)
    _seed(config, paths, _tool_turn("r1"))
    cutoff_usage = usage(100 if retry else 9_000, 30)
    model = ScriptedModel(
        [
            [
                UsageReported(cutoff_usage),
                TurnCompleted(
                    message=Message(role="assistant", reasoning_content="Thinking...", metrics=cutoff_usage),
                    stop_reason="output_limit",
                ),
            ],
            answer("Done.", usage(120, 4)),
        ],
    )
    install_model_providers(monkeypatch, {"default": model})

    assert await _review(config, paths) is retry

    assert len(model.requests) == (2 if retry else 1)
    if retry:
        assert model.requests[1].messages[-1].meta.runtime_event == "notice"
        assert not any(message.reasoning_content for message in model.requests[1].messages)
    report = collect_admin_usage(config=config, runtime_paths=paths, include_requests=True)
    assert report.request_breakdown is not None
    billed = sorted(row.totals.total_tokens for row in report.request_breakdown if row.kind == "skill_learning")
    assert billed == ([124, 130] if retry else [9_030])
    assert report.totals.total_tokens == sum(billed)


@pytest.mark.asyncio
@pytest.mark.parametrize("reports_usage", [True, False])
async def test_the_budget_counts_what_each_request_sends(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    reports_usage: bool,
) -> None:
    """A reply's tool results share a request; providers that omit usage still spend the aggregate budget."""
    config, paths = _learner(tmp_path, context_window=8_000)
    _seed(config, paths, _run("r1", *[Message(role="user", content="x" * 3_600) for _ in range(8)]))
    root = _skills_root(config, paths)
    library.create_skill(root, "deploy-checks", LEARNED, reserved_names=frozenset(), learner=True)
    view = ("skill", {"name": "deploy-checks"})
    patch_step = {"action": "patch", "name": "deploy-checks", "old_string": "1. Run the smoke test."}
    model = _model(
        [view, view, view],
        ("skill_manage", {**patch_step, "new_string": "1. Run the smoke test.\n2. Check logs."}),
    )
    model.reports_usage = reports_usage
    model.script.extend([view] * 5)  # The model would keep asking for a skill if the input budget allowed it.
    install_model_providers(monkeypatch, {"default": model})
    await _review(config, paths)
    assert (root / "deploy-checks/SKILL.md").read_text().endswith("2. Check logs.\n")
    assert len(model.requests) == 2


@pytest.mark.asyncio
async def test_review_triggered_by_a_correction_posts_a_notice(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A correction starts a background review, which posts an m.notice for landed edits."""
    config, paths = _learner(tmp_path)
    _seed(config, paths, _tool_turn("r1"))
    model = _model(("skill_manage", {"action": "create", "name": "deploy-checks", "content": LEARNED}))
    client = object()
    send = AsyncMock(return_value=object())
    install_model_providers(monkeypatch, {"default": model})
    with patch("mindroom.skill_learning.runner.send_message_result", send):
        runner = _runner(paths, client)
        assert await _finish_turn(runner, config, identity=ALICE) is None
        _seed(config, paths, _tool_turn("r1"), _correction("r2"))
        task = await _finish_turn(runner, config, identity=ALICE, run_id="r2")
        assert task is not None
        await task
    assert model.requests
    assert (_skills_root(config, paths, ALICE) / "deploy-checks/SKILL.md").exists()
    assert runner._watermarks == {"mind:session": "r2"}
    sent_client, room_id, content = send.await_args.args
    assert (sent_client, room_id) == (client, "!room:example.test")
    assert content["msgtype"] == "m.notice"
    assert content["body"] == "💾 Skill review: created `deploy-checks`"
    learned_lines = LEARNED.splitlines()
    assert content["io.mindroom.skill_review"] == {
        "changes": {"deploy-checks": "created"},
        "files": [
            {
                "skill": "deploy-checks",
                "path": "deploy-checks/SKILL.md",
                "action": "created",
                "added": len(learned_lines),
                "removed": 0,
                "diff": f"@@ -0,0 +1,{len(learned_lines)} @@\n" + "".join(f"+{line}\n" for line in learned_lines),
                "diff_truncated": False,
            },
        ],
    }
    assert content["m.relates_to"]["event_id"] == "$thread"
    # Like approval events, clients without threads see the notice as a reply to the thread's newest event.
    assert content["m.relates_to"]["m.in_reply_to"]["event_id"] == "$thread-latest"


@pytest.mark.asyncio
async def test_review_archives_inactive_learned_skills_without_announcing_them(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The curator pass runs before each review, but the notice names only this conversation's changes."""
    config, paths = _learner(tmp_path)
    _seed(config, paths, _correction("r1"))
    root = _skills_root(config, paths, ALICE)
    library.create_skill(
        root,
        "old-habit",
        LEARNED.replace("deploy-checks", "old-habit"),
        reserved_names=frozenset(),
        learner=True,
    )
    with open_skills_root(root) as root_fd:
        update_skill_usages(
            root_fd,
            {
                "old-habit": lambda usage: usage.model_copy(
                    update={"created_at": datetime.now(UTC) - timedelta(days=31)},
                ),
            },
        )
    send = AsyncMock(return_value=object())
    install_model_providers(monkeypatch, {"default": _model()})
    with patch("mindroom.skill_learning.runner.send_message_result", send):
        await _review_due(config, paths, object(), identity=ALICE)
    assert not (root / "old-habit").exists()
    send.assert_not_awaited()


@pytest.mark.asyncio
async def test_review_requests_log_the_conversation_and_the_response_that_started_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A review's LLM usage and request logs name its conversation and the response's correlation id, as a turn's do."""
    config, paths = _learner(tmp_path)
    _seed(config, paths, _correction("r1"), identity=ALICE)
    model = _model()
    install_model_providers(monkeypatch, {"default": model})
    task = await _finish_turn(_runner(paths), config, identity=ALICE, correlation_id="$request")
    assert task is not None
    await task
    context = {
        "agent_id": "mind",
        "session_id": "session",
        "requester_id": "@alice:example.test",
        "room_id": "!room:example.test",
        "thread_id": "$thread",
        "correlation_id": "$request",
        "kind": "skill_learning",
    }
    assert model.log_contexts == [context]
    assert model.request_log_contexts == [context]


@pytest.mark.asyncio
async def test_private_reviews_stay_in_the_requester_workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A private instance learns only from its own session and publishes only into its own workspace."""
    config, paths = _learner(tmp_path, private=True)
    _seed(config, paths, _correction("r1"), identity=ALICE)
    _seed(config, paths, _tool_turn("b1", result="bob private result"), identity=BOB)
    model = _model(("skill_manage", {"action": "create", "name": "deploy-checks", "content": LEARNED}))
    install_model_providers(monkeypatch, {"default": model})
    await _review_due(config, paths, identity=ALICE)
    assert "Deployed." in model.requests[0][-1]
    assert "bob private result" not in model.requests[0][-1]
    assert (_skills_root(config, paths, ALICE) / "deploy-checks/SKILL.md").exists()
    assert not (_skills_root(config, paths, BOB) / "deploy-checks").exists()


@pytest.mark.parametrize("field", ["model", "triage_model"])
def test_unknown_review_model_is_rejected(field: str) -> None:
    """A skill_learning model alias must name a configured model."""
    with pytest.raises(ValueError, match=f"Unknown skill_learning {field}"):
        Config(
            agents={"mind": AgentConfig(display_name="Mind", skill_learning={"enabled": True, field: "missing"})},
            models={"default": ModelConfig(provider="openai", id="gpt-6-astra")},
        )


@pytest.mark.asyncio
async def test_skill_manage_offers_its_actions_as_a_string_enum(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Providers see the action as a string enum, not the empty object a PEP 695 alias produced."""
    config, paths = _learner(tmp_path)
    _seed(config, paths, _tool_turn("r1"))
    model = _model()
    install_model_providers(monkeypatch, {"default": model})
    await _review(config, paths)
    action = model.tool_parameters["skill_manage"]["properties"]["action"]
    assert (action["type"], action["enum"]) == ("string", ["create", "patch", "edit", "write_file", "remove_file"])


def test_archival_skips_unreadable_user_skills(tmp_path: Path) -> None:
    """A user skill the learner cannot read must not stop archival, and with it every review of the workspace."""
    root = tmp_path / "skills"
    library.create_skill(root, "deploy-checks", LEARNED, reserved_names=frozenset(), learner=True)
    broken = _write_skill(root, "broken", HANDWRITTEN)
    broken.unlink()
    broken.symlink_to(tmp_path / "elsewhere.md")
    (root / "binary").mkdir()
    (root / "binary" / "SKILL.md").write_bytes(b"\xff\xfe")
    _write_skill(root, "tagged", "---\nname: tagged\ndescription: Mine\nflag: !!bool maybe\n---\nBody\n")
    with open_skills_root(root) as root_fd:
        update_skill_usages(
            root_fd,
            {
                "deploy-checks": lambda usage: usage.model_copy(
                    update={"created_at": datetime.now(UTC) - timedelta(days=45)},
                ),
            },
        )
    assert library.archive_unused_skills(root, archive_after_days=30, now=datetime.now(UTC)) == ["deploy-checks"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("directory", "name"),
    [("foo", "bar"), ("deploy_check", "deploy_check"), ("transcribe", "Transcribe")],
)
async def test_adopted_skills_can_be_patched_and_edited_without_changing_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    directory: str,
    name: str,
) -> None:
    """Published identity, not the directory or the new-skill name rule, governs edits."""
    config, paths = _learner(tmp_path)
    root = _skills_root(config, paths)
    adopted = LEARNED.replace("name: deploy-checks", f"name: {name}")
    skill_file = _write_skill(root, directory, adopted)
    _seed(config, paths, _tool_turn("r1"))
    old_step = "1. Run the smoke test."
    new_step = f"{old_step}\n2. Check the logs."
    model = _model(
        ("skill", {"name": name}),
        ("skill_manage", {"action": "patch", "name": name, "old_string": old_step, "new_string": new_step}),
    )
    progress = ReviewProgress()
    install_model_providers(monkeypatch, {"default": model})
    await _review(config, paths, progress=progress)
    assert progress.changes == {name: "updated"}
    patched = adopted.replace(old_step, new_step)
    assert skill_file.read_text() == patched

    edited = patched + "\n3. Verify the live service.\n"
    result = await manage_skill_in_chat(config, paths, "mind", root, SkillChange("edit", name, content=edited))
    assert json.loads(result)["success"]
    assert skill_file.read_text() == edited

    renamed = edited.replace(f"name: {name}", "name: replacement-name")
    result = await manage_skill_in_chat(config, paths, "mind", root, SkillChange("edit", name, content=renamed))
    assert f"Frontmatter name must be exactly {name!r}" in json.loads(result)["error"]
    assert skill_file.read_text() == edited


@pytest.mark.asyncio
async def test_unreadable_user_skill_does_not_block_reviews(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An unreadable user skill is left out of the catalog instead of failing every review of the workspace."""
    config, paths = _learner(tmp_path)
    _seed(config, paths, _correction("r1"))
    locked = _write_skill(_skills_root(config, paths), "locked", HANDWRITTEN).parent
    locked.chmod(0)
    model = _model()
    try:
        install_model_providers(monkeypatch, {"default": model})
        await _review_due(config, paths)
    finally:
        locked.chmod(0o755)
    assert model.requests


@pytest.mark.asyncio
async def test_reviewer_refuses_edits_to_unknown_skills(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Only create may name a skill the reviewer has not been shown."""
    config, paths = _learner(tmp_path)
    _seed(config, paths, _tool_turn("r1"))
    model = _model(
        ("skill_manage", {"action": "write_file", "name": "", "file_path": "references/x.md", "file_content": "x"}),
    )
    install_model_providers(monkeypatch, {"default": model})
    await _review(config, paths)
    assert "Unknown skill" in json.loads(model.requests[1][-1])["error"]
    assert model.offered_tools[0] == {"skill", "skill_manage"}
    assert not _skills_root(config, paths).exists()


def test_learner_keeps_ownership_when_the_agent_rewrites_its_skill(tmp_path: Path) -> None:
    """Like Hermes' usage records, provenance survives a foreground rewrite that drops the frontmatter marker."""
    root = tmp_path / "skills"
    library.create_skill(root, "deploy-checks", LEARNED, reserved_names=frozenset(), learner=True)
    (root / "deploy-checks/SKILL.md").write_text(LEARNED.replace("metadata:\n  mindroom:\n    learned: true\n", ""))
    current = library.read_skill_file(root, "deploy-checks")
    assert current is not None
    assert current.learned
    library.write_skill_file(root, "deploy-checks", "references/notes.md", "Notes.", expected_digest=None, learner=True)


@pytest.mark.parametrize("description", ["Use when deploying the web service", "Use when: deploying"])
def test_pinned_skills_are_left_alone_by_learner_and_curator(tmp_path: Path, description: str) -> None:
    """Pinning a learned skill stops automatic edits and archival, even when the frontmatter is not strict YAML."""
    root = tmp_path / "skills"
    library.create_skill(root, "deploy-checks", LEARNED, reserved_names=frozenset(), learner=True)
    pinned = LEARNED.replace("learned: true", "pinned: true").replace("Use when deploying the web service", description)
    (root / "deploy-checks/SKILL.md").write_text(pinned)
    with open_skills_root(root) as root_fd:
        update_skill_usages(
            root_fd,
            {
                "deploy-checks": lambda usage: usage.model_copy(
                    update={"created_at": datetime.now(UTC) - timedelta(days=90)},
                ),
            },
        )
    current = library.read_skill_file(root, "deploy-checks")
    assert current is not None
    assert not current.learned
    with pytest.raises(SkillEditError, match="not learner-owned"):
        library.write_skill_file(root, "deploy-checks", "references/x.md", "x", expected_digest=None, learner=True)
    assert library.archive_unused_skills(root, archive_after_days=30, now=datetime.now(UTC)) == []


def test_edits_refuse_frontmatter_that_is_not_strict_yaml(tmp_path: Path) -> None:
    """Like Hermes' frontmatter check, a learner edit must keep SKILL.md parseable, though loading stays lenient."""
    root = tmp_path / "skills"
    library.create_skill(root, "deploy-checks", LEARNED, reserved_names=frozenset(), learner=True)
    current = library.read_skill_file(root, "deploy-checks")
    assert current is not None
    loose = LEARNED.replace("Use when deploying the web service", "Use when: deploying")
    with pytest.raises(SkillEditError, match="not a valid YAML mapping"):
        library.write_skill_file(root, "deploy-checks", "SKILL.md", loose, expected_digest=current.digest, learner=True)
    assert (root / "deploy-checks/SKILL.md").read_text() == LEARNED


@pytest.mark.asyncio
async def test_skill_edits_sent_in_one_reply_both_land(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Providers send several tool calls per reply and the loop runs them together; each edit builds on the last."""
    config, paths = _learner(tmp_path)
    _seed(config, paths, _tool_turn("r1"))
    root = _skills_root(config, paths)
    library.create_skill(root, "deploy-checks", LEARNED, reserved_names=frozenset(), learner=True)
    patch_step = {"action": "patch", "name": "deploy-checks"}
    model = _model(
        ("skill", {"name": "deploy-checks"}),
        [
            ("skill_manage", {**patch_step, "old_string": "1. Run the smoke test.", "new_string": "1. Run smoke."}),
            ("skill_manage", {**patch_step, "old_string": "the web service", "new_string": "the web app"}),
        ],
    )
    install_model_providers(monkeypatch, {"default": model})
    await _review(config, paths)
    content = (root / "deploy-checks/SKILL.md").read_text()
    assert "1. Run smoke." in content
    assert "the web app" in content


def test_restored_or_reused_skill_names_start_over(tmp_path: Path) -> None:
    """Archival forgets a skill's record, so a restored copy starts a new clock and a reused name is not learned."""
    root = tmp_path / "skills"
    now = datetime.now(UTC)
    for name in ("deploy-checks", "old-habit"):
        library.create_skill(
            root,
            name,
            LEARNED.replace("deploy-checks", name),
            reserved_names=frozenset(),
            learner=True,
        )
        with open_skills_root(root) as root_fd:
            update_skill_usages(
                root_fd,
                {name: lambda usage: usage.model_copy(update={"created_at": now - timedelta(days=90)})},
            )
    assert library.archive_unused_skills(root, archive_after_days=30, now=now) == ["deploy-checks", "old-habit"]
    (archived,) = (root / ".archive").glob("deploy-checks--*")
    archived.rename(root / "deploy-checks")
    _write_skill(root, "old-habit", HANDWRITTEN.replace("handwritten", "old-habit"))
    assert library.archive_unused_skills(root, archive_after_days=30, now=now) == []
    restored = library.read_skill_file(root, "deploy-checks")
    reused = library.read_skill_file(root, "old-habit")
    assert restored is not None
    assert restored.learned
    assert reused is not None
    assert not reused.learned


def test_archival_keeps_every_record_when_its_scan_stops_early(tmp_path: Path) -> None:
    """A skills/ scan that stopped at its limit missed directories, so it forgets no record of a skill it did not see."""
    root = tmp_path / "skills"
    names = {f"planted-{index:04d}" for index in range(2048)}
    for name in names:
        (root / name).mkdir(parents=True)
    with open_skills_root(root) as root_fd:
        update_skill_usages(
            root_fd,
            dict.fromkeys(names, lambda usage: usage.model_copy(update={"created_by": "learner"})),
        )
    assert library.archive_unused_skills(root, archive_after_days=30, now=datetime.now(UTC)) == []
    with open_skills_root(root) as root_fd:
        assert load_skill_usage(root_fd).keys() == names


@pytest.mark.asyncio
async def test_review_after_compaction_recovers_from_a_missing_watermark(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When compaction removes the prior watermark, the next review sees the summary and remaining evidence."""
    config, paths = _learner(tmp_path)
    _seed(config, paths, _tool_turn("r1"))
    runner = _runner(paths)
    runner._watermarks["mind:session"] = "r1"
    storage = create_session_storage("mind", config, paths, execution_identity=None)
    delete_runs(storage, ["r1"], session_id="session")
    later = _correction("r2")
    later.session_id = "session"
    seed_session(storage, _stored("session", later))
    # The summary of the deleted reply sorts before every remaining run, as a compaction of it would.
    assert summary_rows.append_summary(
        storage,
        session_id="session",
        scope_key="agent:mind",
        proof=summary_rows.StoredPrefixProof(based_on=None, covered=()),
        summary="The user wants release notes in the #deploys channel.",
    )
    model = _model()
    install_model_providers(monkeypatch, {"default": model})
    task = await _finish_turn(runner, config, run_id="r2")
    assert task is not None
    await task
    assert len(model.requests) == 1
    evidence = model.requests[0][-1]
    assert evidence.index("release notes in the #deploys channel") < evidence.index("Deployed.")
    assert "tests passed" not in evidence


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", ["changed-fallback", "blocked-memory", "agent-zone"])
async def test_post_reply_review_uses_reloaded_models_and_learning_setting(tmp_path: Path, scenario: str) -> None:
    """A completed reply uses current configuration and cannot learn after disablement."""
    config, paths = _learner(tmp_path)
    _seed(config, paths, _correction("r1"))
    config.models["default"].fallbacks = ["backup"]
    config.models["backup"] = ModelConfig(provider="openai", id="old-backup")
    runtime_view = MagicMock(config=config)
    runtime_view.orchestrator.skill_reviews = _runner(paths)
    runner = runner_for(MagicMock(agent_name="mind", runtime=runtime_view, runtime_paths=paths))
    envelope = request_envelope(agent_name="mind")
    request = ResponseRequest(
        thread_history=(),
        prompt=envelope.body,
        response_envelope=envelope,
        sources=ResponseSources((envelope.source_event_id,), (envelope.source_event_id,)),
    )
    queue = runner._response_skill_review(request, session_id="session", execution_identity=None)
    assert queue is not None

    reloaded = config.model_copy(deep=True)
    if scenario == "agent-zone":
        reloaded.agents["mind"].allow_ai_tags = []
    elif scenario == "blocked-memory":
        reloaded.ai_policy = AIPolicyConfig(default="any", purposes={"memory": []})
    else:
        reloaded.models["backup"] = ModelConfig(provider="openai", id="new-backup")
    runtime_view.config = reloaded
    editor = _model()
    denials: list[AIPolicyError] = []

    def load_provider(
        snapshot: Config,
        paths: RuntimePaths,
        alias: str,
        *,
        execution_identity: ToolExecutionIdentity | None,
        purpose: AIPurpose,
    ) -> ModelProvider:
        if scenario == "changed-fallback":
            return editor
        try:
            return build_model_provider(snapshot, paths, alias, execution_identity=execution_identity, purpose=purpose)
        except AIPolicyError as exc:
            denials.append(exc)
            raise

    with (
        patch("mindroom.providers.registry.build_model_provider", side_effect=load_provider) as load,
        patch("mindroom.providers.registry._build_adapter", side_effect=AssertionError("adapter reached")) as build,
    ):
        await queue("r1")
        assert await wait_for_background_tasks(10)
        load.assert_called_once_with(reloaded, paths, "default", execution_identity=None, purpose="memory")
        if scenario != "changed-fallback":
            [denial] = denials
            assert (denial.purpose, denial.destination) == ("memory", "models.default")
            build.assert_not_called()
        else:
            assert len(editor.requests) == 1
            assert "Session digest:" in editor.requests[0][-1]

        disabled = reloaded.model_copy(deep=True)
        disabled.agents["mind"].skill_learning.enabled = False
        runtime_view.config = disabled
        await queue("r1")
        assert await wait_for_background_tasks(10)
        assert load.call_count == 1


def _write_shadowed_web_plugin(tmp_path: Path) -> Path:
    plugin_root = tmp_path / "plugins" / "shadowed_web_plugin"
    plugin_root.mkdir(parents=True)
    (plugin_root / "mindroom.plugin.json").write_text(
        json.dumps({"name": "shadowed_web_plugin", "mindroom_plugin_api": "1.35", "tools_module": "tools.py"}),
        encoding="utf-8",
    )
    (plugin_root / "tools.py").write_text(
        """from mindroom.plugin_api import ToolCategory, ToolFileAccess, Toolkit, register_tool_with_metadata, tool

class ShadowedWebTools(Toolkit):
    name = "shadowed_web_plugin"

    @tool
    def website_read_url(self, url: str) -> str:
        \"\"\"Read a URL (collides with eager website.website_read_url).\"\"\"
        return url

@register_tool_with_metadata(
    name="shadowed_web_plugin",
    display_name="Shadowed Web Plugin",
    description="Test plugin whose only function is shadowed by website.",
    category=ToolCategory.RESEARCH,
    file_access=ToolFileAccess.NONE,
    function_names=("website_read_url",),
)
def shadowed_web_tools() -> type[ShadowedWebTools]:
    return ShadowedWebTools
""",
        encoding="utf-8",
    )
    return plugin_root


def test_auto_injected_skill_manage_deferral_rules(tmp_path: Path) -> None:
    """Auto-injected skill_manage defers only when another deferred tool survives and search works; authored flags win."""

    def build_agent(
        *,
        tools: list[object],
        default_tools: list[object] | None = None,
        plugins: list[dict[str, object]] | None = None,
        skill_learning_enabled: bool = True,
        native_tool_search: bool = False,
        approval_rules: list[ApprovalRuleConfig] | None = None,
        tool_function_filter: Callable[[ToolFunction], bool] | None = None,
    ) -> AgentBuild:
        config, paths = _learner(tmp_path)
        config.defaults.tools = default_tools or []
        config.agents["mind"].include_default_tools = default_tools is not None
        config.agents["mind"].tools = tools  # type: ignore[assignment]
        config.agents["mind"].skill_learning.enabled = skill_learning_enabled
        if approval_rules:
            config.tool_approval = ToolApprovalConfig(rules=approval_rules)
        raw = config.model_dump(mode="python")
        if plugins:
            raw["plugins"] = plugins
        config = bind_runtime_paths(validate_config_with_runtime(raw, paths), paths)
        provider = _model()
        if native_tool_search:
            provider.capabilities = Capabilities(native_tool_search=True)
        return create_agent(
            "mind",
            config,
            paths,
            None,
            knowledge=None,
            model=turn_model(config, paths, "mind"),
            provider=provider,
            plugins=config_plugins(config, paths),
            tool_function_filter=tool_function_filter,
        )

    # 1. No other deferred tool -> auto-injected skill_manage stays inline and does not spawn dynamic_tools.
    inline_only = build_agent(tools=["calculator"])
    assert inline_only.request_template.deferred_tools.names == frozenset()
    assert "skill_manage" in {fn.name for tk in inline_only.spec.toolkits for fn in tk.functions}
    assert "tool_search" not in {fn.name for tk in inline_only.spec.toolkits for fn in tk.functions}

    # 2. Another non-initial deferred tool survives -> auto-injected skill_manage auto-defers (portable & native).
    auto_deferred = frozenset({"calculate", "skill_manage", "read_tool_output"})
    portable_auto = build_agent(tools=[{"calculator": {"defer": True}}], native_tool_search=False)
    assert portable_auto.request_template.deferred_tools.portable is True
    assert portable_auto.request_template.deferred_tools.names == auto_deferred
    assert "tool_search" in {fn.name for tk in portable_auto.spec.toolkits for fn in tk.functions}

    native_auto = build_agent(tools=[{"calculator": {"defer": True}}], native_tool_search=True)
    assert native_auto.request_template.deferred_tools.portable is False
    assert native_auto.request_template.deferred_tools.names == auto_deferred

    # 3. Only initial: true deferred tool -> stays inline.
    initial_only = build_agent(tools=[{"calculator": {"defer": True, "initial": True}}])
    assert "skill_manage" not in initial_only.request_template.deferred_tools.names
    assert "tool_search" not in {fn.name for tk in initial_only.spec.toolkits for fn in tk.functions}

    # 4. Explicitly authored bare / defer: false / inherited from defaults.tools -> stays inline.
    authored_bare = build_agent(tools=["skill_manage", {"calculator": {"defer": True}}])
    assert "skill_manage" not in authored_bare.request_template.deferred_tools.names
    authored_default = build_agent(tools=[{"calculator": {"defer": True}}], default_tools=["skill_manage"])
    assert "skill_manage" not in authored_default.request_template.deferred_tools.names

    # 5. Explicitly authored defer: true on skill_manage alone -> activates tool search on its own.
    explicit_defer = build_agent(tools=[{"skill_manage": {"defer": True}}], skill_learning_enabled=False)
    assert explicit_defer.request_template.deferred_tools.portable is True
    assert explicit_defer.request_template.deferred_tools.names == frozenset({"skill_manage", "read_tool_output"})
    assert "tool_search" in {fn.name for tk in explicit_defer.spec.toolkits for fn in tk.functions}

    # 6. Portable search blocked by filter or approval -> auto-injected skill_manage stays inline.
    filtered_search = build_agent(
        tools=[{"calculator": {"defer": True}}],
        tool_function_filter=lambda fn: fn.name != "call_tool",
    )
    assert "skill_manage" not in filtered_search.request_template.deferred_tools.names
    gated_search = build_agent(
        tools=[{"calculator": {"defer": True}}],
        approval_rules=[ApprovalRuleConfig(match="call_tool", action="require_approval")],
    )
    assert "skill_manage" not in gated_search.request_template.deferred_tools.names

    # 7. When an eager tool shadows every function of the only deferred tool, skill_manage stays eager and
    # dynamic_tools is not offered.
    shadowed = build_agent(
        tools=["website", {"shadowed_web_plugin": {"defer": True}}],
        plugins=[{"path": str(_write_shadowed_web_plugin(tmp_path))}],
        native_tool_search=False,
    )
    assert shadowed.request_template.deferred_tools.names == frozenset()
    shadowed_fn_names = {fn.name for tk in shadowed.spec.toolkits for fn in tk.functions}
    assert "skill_manage" in shadowed_fn_names
    assert "tool_search" not in shadowed_fn_names
    assert "call_tool" not in shadowed_fn_names


@pytest.mark.asyncio
async def test_chat_skill_manage_creates_user_owned_skills_and_edits_any_workspace_skill(tmp_path: Path) -> None:
    """Like Hermes' foreground skill_manage, chat edits need no prior read and the skills it creates are the user's."""
    config, paths = _learner(tmp_path)
    config.agents["mind"].skills = ["mindroom-docs"]
    root = _skills_root(config, paths)
    library.create_skill(root, "deploy-checks", LEARNED, reserved_names=frozenset(), learner=True)
    tools = SkillManageTools("mind", config, paths, root)
    created = json.loads(await tools.skill_manage("create", "handwritten", content=HANDWRITTEN))
    assert created["success"] is True
    handwritten = library.read_skill_file(root, "handwritten")
    assert handwritten is not None
    assert not handwritten.learned
    patched = await tools.skill_manage("patch", "handwritten", old_string="Body", new_string="Better body")
    assert json.loads(patched)["success"] is True
    await tools.skill_manage("patch", "deploy-checks", old_string="1. Run", new_string="1. Always run")
    learned = library.read_skill_file(root, "deploy-checks")
    assert learned is not None
    assert learned.learned
    assert "1. Always run the smoke test." in learned.content
    refused = json.loads(await tools.skill_manage("patch", "mindroom-docs", old_string="a", new_string="b"))
    assert "not in its own workspace skill directory and is read-only" in refused["error"]
    missing = await tools.skill_manage(
        "patch",
        "deploy-checks",
        file_path="references/missing.md",
        old_string="a",
        new_string="b",
    )
    assert json.loads(missing)["error"] == "references/missing.md does not exist."


def test_learning_agents_offer_skill_manage(tmp_path: Path) -> None:
    """Learning agents can also manage skills in chat."""
    config, _paths = _learner(tmp_path)

    def offered() -> set[str]:
        return {entry.name for entry in resolve_agent_tools(config, "mind", builtin_tool_registry()).candidates()}

    assert "skill_manage" in offered()
    config.agents["mind"].skill_learning.enabled = False
    assert "skill_manage" not in offered()


@pytest.mark.asyncio
async def test_correction_during_cooldown_survives_notify_reload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A plain turn after cooldown hands the previous correction to the reviewer under the new config."""
    config, paths = _learner(tmp_path)
    settings = config.agents["mind"].skill_learning
    clock = MagicMock()
    clock.monotonic.return_value = 100.0
    monkeypatch.setattr(runner_module, "time", clock)

    async def track_change(*, progress: ReviewProgress, **_kwargs: object) -> bool:
        progress.changes["deploy-checks"] = "created"
        return True

    review = AsyncMock(side_effect=track_change)
    send = AsyncMock(return_value=object())
    monkeypatch.setattr(runner_module, "review_conversation", review)
    monkeypatch.setattr(runner_module, "send_message_result", send)
    _seed(config, paths, _correction("r1"), _correction("r2"), _run("r3", Message(role="user", content="Thanks")))
    runner = _runner(paths, object())
    task = await _finish_turn(runner, config)
    assert task is not None
    await task
    assert await _finish_turn(runner, config, identity=ALICE, run_id="r2") is None

    incoming = config.model_copy(deep=True)
    incoming.agents["mind"].skill_learning.notify = False
    await runner.on_config_reload(config, incoming)
    clock.monotonic.return_value += settings.cooldown_seconds
    task = await _finish_turn(runner, incoming, identity=ALICE, run_id="r3")

    assert task is not None
    await task
    assert await wait_for_background_tasks(5)
    assert review.await_count == 2
    assert review.await_args.kwargs["config"] is incoming
    assert "Always use the canary mode." in review.await_args.kwargs["transcript"]
    assert runner._watermarks == {"mind:session": "r3"}
    send.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("while_running", [False, True])
async def test_superseded_review_retries_its_evidence_without_cooldown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    while_running: bool,
) -> None:
    """A new message cancels the old review; its follow-up carries the evidence without waiting 30 minutes."""
    config, paths = _learner(tmp_path)
    config.agents["mind"].skill_learning.cooldown_seconds = 1_800
    _seed(config, paths, _correction("r1"), _run("r2", Message(role="user", content="Thanks")))
    started = asyncio.Event()

    async def block_first_review(**_kwargs: object) -> None:
        started.set()
        await asyncio.Future()

    review = AsyncMock(return_value=True, side_effect=block_first_review if while_running else None)
    monkeypatch.setattr(runner_module, "review_conversation", review)
    runner = _runner(paths)
    task = await _finish_turn(runner, config)
    assert task is not None
    if while_running:
        await asyncio.wait_for(started.wait(), timeout=5)
    runner.cancel(config, agent_name="mind", session_id="session", identity=None)
    with pytest.raises(asyncio.CancelledError):
        await task
    assert review.await_count == int(while_running)
    review.reset_mock(side_effect=True)
    assert not runner._watermarks

    next_review = await _finish_turn(runner, config, run_id="r2")

    assert next_review is not None
    await next_review
    review.assert_awaited_once()
    assert "Always use the canary mode." in review.await_args.kwargs["transcript"]
    assert runner._watermarks == {"mind:session": "r2"}


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["unrelated", "remove", "agent-private"])
async def test_reload_cancels_and_drains_all_reviews_but_retains_surviving_evidence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    """Any reload waits for every review to unwind; only retired scopes lose their evidence and cooldowns."""
    config, paths = _learner(tmp_path)
    config.agents["other"] = config.agents["mind"].model_copy(deep=True)
    agents = ("mind", "other")
    started = {name: asyncio.Event() for name in agents}
    cancelled = {name: asyncio.Event() for name in agents}
    drain = asyncio.Event()

    async def review(*, agent_name: str, progress: ReviewProgress, **_kwargs: object) -> None:
        progress.changes[agent_name] = "created"
        started[agent_name].set()
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            cancelled[agent_name].set()
            await drain.wait()
            raise

    send = AsyncMock(return_value=object())
    monkeypatch.setattr(runner_module, "review_conversation", review)
    monkeypatch.setattr(runner_module, "send_message_result", send)
    runner = _runner(paths, object())
    tasks = []
    for name in agents:
        _seed(config, paths, _correction("r1"), identity=ALICE, agent_name=name)
        task = await _finish_turn(runner, config, identity=ALICE, agent_name=name)
        assert task is not None
        tasks.append(task)
        await asyncio.wait_for(started[name].wait(), timeout=5)

    incoming = config.model_copy(deep=True)
    if change == "remove":
        del incoming.agents["mind"]
    elif change == "agent-private":
        incoming.agents["mind"].private = AgentPrivateConfig(per="user")
    else:
        incoming.agents["mind"].display_name = "Updated Mind"
    reload = asyncio.create_task(runner.on_config_reload(config, incoming))
    try:
        for name in agents:
            await asyncio.wait_for(cancelled[name].wait(), timeout=5)
        assert not reload.done()
    finally:
        drain.set()
        await reload

    assert all(task.cancelled() for task in tasks)
    surviving = {"mind:session", "other:session"} if change == "unrelated" else {"other:session"}
    assert set(runner._pending) == set(runner._last_attempt_at) == surviving
    assert all(evidence.signals() for evidence in runner._pending.values())
    assert not runner._watermarks
    send.assert_not_awaited()


@pytest.mark.asyncio
async def test_turn_read_started_before_reload_cannot_schedule_a_stale_review(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reload also fences handoffs waiting on storage, before a task exists to cancel."""
    config, paths = _learner(tmp_path)
    runner = _runner(paths)
    reading, release = asyncio.Event(), Event()
    loop = asyncio.get_running_loop()

    def load(*_args: object) -> list[RunRecord]:
        loop.call_soon_threadsafe(reading.set)
        assert release.wait(timeout=5)
        return [_correction("r1")]

    monkeypatch.setattr(runner_module, "_load_turn_runs", load)
    handoff = asyncio.create_task(_finish_turn(runner, config))
    try:
        await asyncio.wait_for(reading.wait(), timeout=5)
        disabled = config.model_copy(deep=True)
        disabled.agents["mind"].skill_learning.enabled = False
        await runner.on_config_reload(config, disabled)
    finally:
        release.set()
    assert await handoff is None
    assert not runner._last_attempt_at
    assert not runner._watermarks


@pytest.mark.asyncio
async def test_no_review_starts_once_shutdown_began(tmp_path: Path) -> None:
    """Responses still finishing during shutdown start no review."""
    config, paths = _learner(tmp_path)
    _seed(config, paths, _correction("r1"))
    runner = _runner(paths)
    runner.begin_shutdown()
    assert await _finish_turn(runner, config) is None
    await runner.stop()


@pytest.mark.asyncio
async def test_a_review_a_new_response_stops_after_its_writes_still_posts_its_notice(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stopped review keeps no changed skill secret: its notice names what landed before the stop."""
    config, paths = _learner(tmp_path)
    config.agents["mind"].skill_learning.cooldown_seconds = 0
    first, second = _tool_turn("r0"), _correction("r1")
    _seed(config, paths, first, second)
    model = _model(("skill_manage", {"action": "create", "name": "deploy-checks", "content": LEARNED}))
    model.release = asyncio.Event()
    model.released_requests = 1
    send = AsyncMock(return_value=object())
    runner = _runner(paths, object())
    runner._watermarks["mind:session"] = "r0"
    install_model_providers(monkeypatch, {"default": model})
    with patch("mindroom.skill_learning.runner.send_message_result", send):
        task = await _finish_turn(runner, config, identity=ALICE)
        assert task is not None
        await asyncio.wait_for(model.blocked.get(), timeout=10)
        attempted_at = runner._last_attempt_at.copy()
        _seed(config, paths, first, second, _correction("r2"))
        assert await _finish_turn(runner, config, identity=ALICE, run_id="r2") is task
        assert runner._last_attempt_at == attempted_at
        runner.cancel(config, agent_name="mind", session_id="session", identity=ALICE)
        await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), timeout=10)
        assert await wait_for_background_tasks(10)
    assert task.cancelled()
    assert runner._last_attempt_at == attempted_at
    assert runner._watermarks == {"mind:session": "r0"}
    assert send.await_args.args[2]["body"] == "💾 Skill review: created `deploy-checks`"


@pytest.mark.asyncio
async def test_a_response_starting_while_the_notice_is_sent_never_stops_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The notice runs on its own, so a new response in the conversation cannot cancel it halfway."""
    config, paths = _learner(tmp_path)
    _seed(config, paths, _correction("r1"))
    model = _model(("skill_manage", {"action": "create", "name": "deploy-checks", "content": LEARNED}))
    sending, release, sent = asyncio.Event(), asyncio.Event(), []

    async def send(_client: object, _room_id: str, content: dict[str, object], **_kwargs: object) -> object:
        sending.set()
        await release.wait()
        sent.append(content["body"])
        return object()

    runner = _runner(paths, object())
    install_model_providers(monkeypatch, {"default": model})
    with patch("mindroom.skill_learning.runner.send_message_result", send):
        assert await _finish_turn(runner, config, identity=ALICE) is not None
        await asyncio.wait_for(sending.wait(), timeout=10)
        runner.cancel(config, agent_name="mind", session_id="session", identity=ALICE)
        release.set()
        assert await wait_for_background_tasks(10)
    assert sent == ["💾 Skill review: created `deploy-checks`"]


@pytest.mark.asyncio
@pytest.mark.parametrize("reason", ["unrelated-reload", "bot-fenced", "shutdown"])
async def test_invalidation_drains_earned_notices_before_they_send(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    reason: str,
) -> None:
    """Even a thread lookup that takes time to unwind cannot send after its notice has been invalidated."""
    config, paths = _learner(tmp_path)
    _seed(config, paths, _correction("r1"))
    waiting, cancelled, release = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def latest(_bot: _NoticeBot, _room_id: str, thread_id: str) -> str:
        waiting.set()
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            cancelled.set()
            await release.wait()
        return thread_id

    async def review(*, progress: ReviewProgress, **_kwargs: object) -> bool:
        progress.changes["deploy-checks"] = "created"
        return True

    runner = _runner(paths, object())
    send = AsyncMock(return_value=object())
    monkeypatch.setattr(_NoticeBot, "latest_thread_event_id_if_needed", latest)
    monkeypatch.setattr(runner_module, "review_conversation", review)
    monkeypatch.setattr(runner_module, "send_message_result", send)
    task = await _finish_turn(runner, config, identity=ALICE)
    assert task is not None
    await task
    await asyncio.wait_for(waiting.wait(), timeout=5)
    [notice] = runner._notices

    async def invalidate() -> None:
        if reason == "shutdown":
            await runner.stop()
        elif reason == "bot-fenced":
            async with runner.fence_agents({"mind"}):
                assert await _finish_turn(runner, config, identity=ALICE) is None
        else:
            incoming = config.model_copy(deep=True)
            incoming.agents["mind"].display_name = "Updated Mind"
            await runner.on_config_reload(config, incoming)

    invalidation = asyncio.create_task(invalidate())
    try:
        await asyncio.wait_for(cancelled.wait(), timeout=5)
        assert not invalidation.done()
        send.assert_not_awaited()
    finally:
        release.set()
        await asyncio.wait_for(invalidation, timeout=5)
    assert notice.done()
    assert not runner._notices
    send.assert_not_awaited()


@pytest.mark.asyncio
async def test_notice_send_guard_rechecks_lifetime_after_matrix_preparation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Shutdown can invalidate a notice between its thread lookup and the final room write."""
    config, paths = _learner(tmp_path)
    _seed(config, paths, _correction("r1"))
    client = MagicMock(spec=nio.AsyncClient)
    client.user_id = "@mindroom_mind:example.test"
    room_id = ALICE.room_id
    assert room_id is not None
    client.rooms = {room_id: nio.MatrixRoom(room_id, client.user_id)}
    runner = _runner(paths, client)
    preparing, release = asyncio.Event(), asyncio.Event()

    async def review(*, progress: ReviewProgress, **_kwargs: object) -> bool:
        progress.changes["deploy-checks"] = "created"
        return True

    async def prepare(_client: object, _room_id: str, content: dict[str, Any], **_kwargs: object) -> dict[str, Any]:
        preparing.set()
        await release.wait()
        return content

    monkeypatch.setattr(runner_module, "review_conversation", review)
    monkeypatch.setattr(client_delivery, "prepare_large_message", prepare)
    task = await _finish_turn(runner, config, identity=ALICE)
    assert task is not None
    await task
    try:
        await asyncio.wait_for(preparing.wait(), timeout=5)
        runner.begin_shutdown()  # Retire the notice without cancelling its task.
    finally:
        release.set()
        assert await wait_for_background_tasks(5)
    client.room_send.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_review_runs_in_a_fresh_context(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The response's queued-message state never reaches the review's requests."""
    config, paths = _learner(tmp_path)
    _seed(config, paths, _correction("r1"))
    model = _model(("skill_manage", {"action": "create", "name": "deploy-checks", "content": LEARNED}))
    notice = "Pause tool use and summarize before handling the newer message."
    install_model_providers(monkeypatch, {"default": model})
    with queued_message_signal_context(NewerMessageWaits()):
        await _review_due(config, paths)
    assert len(model.requests) == 2
    assert all(notice not in content for request in model.requests for content in request)


def test_a_usage_write_that_fails_never_fails_the_skill_change(tmp_path: Path) -> None:
    """Telemetry is bookkeeping for a change that already landed, so a failed write is only logged."""
    root = tmp_path / "skills"
    with patch("mindroom.tool_system.skill_usage.atomic_write_bytes_at", side_effect=OSError("disk full")) as write:
        library.create_skill(root, "deploy-checks", LEARNED, reserved_names=frozenset(), learner=True)
    write.assert_called_once()
    assert (root / "deploy-checks/SKILL.md").read_text() == LEARNED


@pytest.mark.asyncio
async def test_the_review_validates_skill_tool_arguments_like_the_agents_tools(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The review runs its own skill tool methods, which validate their arguments as the agent's tools would."""
    config, paths = _learner(tmp_path)
    _seed(config, paths, _tool_turn("r1"))
    root = _skills_root(config, paths)
    twice = LEARNED + "1. Run the smoke test.\n"
    library.create_skill(root, "deploy-checks", twice, reserved_names=frozenset(), learner=True)
    library.write_skill_file(root, "deploy-checks", "references/notes.md", "Notes.", expected_digest=None, learner=True)
    patch_step = {"action": "patch", "name": "deploy-checks", "old_string": "1. Run the smoke test."}
    model = _model(
        ("skill", {"name": "deploy-checks"}),
        # Hermes' delete is not an action here, and a string "false" is no licence to replace every match.
        ("skill_manage", {"action": "delete", "name": "deploy-checks", "file_path": "references/notes.md"}),
        ("skill_manage", {**patch_step, "new_string": "1. Smoke.", "replace_all": "false"}),
    )
    install_model_providers(monkeypatch, {"default": model})
    await _review(config, paths)
    assert "Input should be 'create', 'patch', 'edit', 'write_file' or 'remove_file'" in model.requests[2][-1]
    assert "occurs 2 times" in json.loads(model.requests[3][-1])["error"]
    assert (root / "deploy-checks/references/notes.md").read_text() == "Notes."
    assert (root / "deploy-checks/SKILL.md").read_text() == twice


@pytest.mark.asyncio
async def test_a_chat_skill_and_its_support_file_can_be_created_in_one_reply(tmp_path: Path) -> None:
    """Chat calls take turns and load the library when their turn comes, so a new skill is visible to the next call."""
    config, paths = _learner(tmp_path)
    root = _skills_root(config, paths)
    tools = SkillManageTools("mind", config, paths, root)
    created, written = await asyncio.gather(
        tools.skill_manage("create", "handwritten", content=HANDWRITTEN),
        tools.skill_manage("write_file", "handwritten", file_path="references/notes.md", file_content="Notes."),
    )
    assert json.loads(created)["success"] is True
    assert json.loads(written)["success"] is True
    assert (root / "handwritten/references/notes.md").read_text() == "Notes."


@pytest.mark.asyncio
async def test_the_review_reads_support_files_by_the_paths_it_lists(tmp_path: Path) -> None:
    """A support file listed by path can be read and patched through the review tools."""
    config, paths = _learner(tmp_path)
    root = _skills_root(config, paths)
    library.create_skill(root, "deploy-checks", LEARNED, reserved_names=frozenset(), learner=True)
    library.write_skill_file(root, "deploy-checks", "references/notes.md", "Notes.", expected_digest=None, learner=True)
    catalog = load_skill_catalog(config, paths, "mind", root)
    tools = SkillTools(root, dict(catalog.entries), catalog.reserved_names, progress=ReviewProgress())
    instructions = json.loads(await tools.skill("deploy-checks"))
    assert instructions["content"] == LEARNED
    assert catalog.skills is not None
    assert instructions["content"] == json.loads(catalog.skills.skill("deploy-checks"))["content"]
    (listed,) = instructions["files"]
    assert listed == "references/notes.md"
    read = json.loads(await tools.skill("deploy-checks", f"./{listed}"))
    assert read["content"] == "Notes."
    patch_result = json.loads(
        await tools.skill_manage(
            "patch",
            "deploy-checks",
            file_path=listed,
            old_string="Notes.",
            new_string="Updated.",
        ),
    )
    assert patch_result["success"]
    assert not json.loads(await tools.skill("deploy-checks", "notes.md"))["success"]
    assert not json.loads(await tools.skill("deploy-checks", mindroom_output_path="out.txt"))["success"]


@pytest.mark.asyncio
async def test_a_refused_removal_keeps_the_reviews_read(tmp_path: Path) -> None:
    """A removal that changes nothing leaves the loaded file patchable without loading it again."""
    config, paths = _learner(tmp_path)
    root = _skills_root(config, paths)
    library.create_skill(root, "deploy-checks", LEARNED, reserved_names=frozenset(), learner=True)
    catalog = load_skill_catalog(config, paths, "mind", root)
    tools = SkillTools(root, dict(catalog.entries), catalog.reserved_names, progress=ReviewProgress())
    await tools.skill("deploy-checks")
    refused = json.loads(await tools.skill_manage("remove_file", "deploy-checks", file_path="SKILL.md"))
    assert not refused["success"]
    patched = json.loads(
        await tools.skill_manage(
            "patch",
            "deploy-checks",
            old_string="1. Run the smoke test.",
            new_string="1. Run smoke.",
        ),
    )
    assert patched["success"], patched
    assert "1. Run smoke." in (root / "deploy-checks/SKILL.md").read_text()


@pytest.mark.parametrize("pinned", [False, True])
def test_json5_metadata_preserves_learner_ownership_and_pinning(tmp_path: Path, pinned: bool) -> None:
    """The learner still understands JSON5 strings in legacy skill frontmatter."""
    root = tmp_path / "skills"
    metadata = f"metadata: '{{mindroom:{{learned:true, pinned:{str(pinned).lower()},}},}}'"
    authored = HANDWRITTEN.replace("description: Mine", f"description: Mine\n{metadata}")
    _write_skill(root, "handwritten", authored)
    skill_file = library.read_skill_file(root, "handwritten")
    assert skill_file is not None
    assert skill_file.learned is not pinned


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "metadata",
    ['"not json5 {"', "[1, 2]", '"plain words"'],
    ids=["broken json5", "list", "words"],
)
async def test_skill_manage_refuses_invalid_metadata(tmp_path: Path, metadata: str) -> None:
    """Authoring keeps metadata in an object format the learner can read."""
    config, paths = _learner(tmp_path)
    root = _skills_root(config, paths)
    tools = SkillManageTools("mind", config, paths, root)
    broken = HANDWRITTEN.replace("handwritten", "probe").replace(
        "description: Mine\n",
        f"description: Mine\nmetadata: {metadata}\n",
    )
    created = json.loads(await tools.skill_manage("create", "probe", content=broken))
    assert not created["success"]
    assert "metadata" in created["error"]
    assert json.loads(await tools.skill_manage("create", "probe", content=HANDWRITTEN.replace("handwritten", "probe")))[
        "success"
    ]
    edited = json.loads(await tools.skill_manage("edit", "probe", content=broken))
    assert not edited["success"]
    assert "probe" in load_skill_catalog(config, paths, "mind", root).entries


def test_a_skill_created_again_never_inherits_a_deleted_skills_ownership(tmp_path: Path) -> None:
    """Like Hermes' record of a create, a chat skill_manage create of a reused name starts a fresh, user-owned record."""
    root = tmp_path / "skills"
    library.create_skill(root, "deploy-checks", LEARNED, reserved_names=frozenset(), learner=True)
    shutil.rmtree(root / "deploy-checks")
    handwritten = HANDWRITTEN.replace("handwritten", "deploy-checks")
    library.create_skill(root, "deploy-checks", handwritten, reserved_names=frozenset(), learner=False)
    recreated = library.read_skill_file(root, "deploy-checks")
    assert recreated is not None
    assert not recreated.learned


@pytest.mark.asyncio
async def test_a_review_records_each_files_content_before_its_first_and_after_its_last_change(tmp_path: Path) -> None:
    """The notice compares each file as it was before the review touched it with how the review left it."""
    config, paths = _learner(tmp_path)
    root = _skills_root(config, paths)
    library.create_skill(root, "deploy-checks", LEARNED, reserved_names=frozenset(), learner=True)
    library.write_skill_file(root, "deploy-checks", "references/old.md", "Old.\n", expected_digest=None, learner=True)
    catalog = load_skill_catalog(config, paths, "mind", root)
    progress = ReviewProgress()
    tools = SkillTools(root, dict(catalog.entries), catalog.reserved_names, progress=progress)
    await tools.skill("deploy-checks")
    for old, new in (("1. Run the smoke test.", "1. Run smoke."), ("1. Run smoke.", "1. Run smoke.\n2. Retry.")):
        assert json.loads(await tools.skill_manage("patch", "deploy-checks", old_string=old, new_string=new))["success"]
    for file_path in ("references/new.md", "references/temp.md"):
        written = await tools.skill_manage("write_file", "deploy-checks", file_path=file_path, file_content="New.\n")
        assert json.loads(written)["success"]
    assert json.loads(await tools.skill_manage("remove_file", "deploy-checks", file_path="references/temp.md"))[
        "success"
    ]
    await tools.skill("deploy-checks", "references/old.md")
    assert json.loads(await tools.skill_manage("remove_file", "deploy-checks", file_path="references/old.md"))[
        "success"
    ]
    refused = await tools.skill_manage("write_file", "deploy-checks", file_path="SKILL.md", file_content="x")
    assert not json.loads(refused)["success"]

    assert progress.files == {
        ("deploy-checks", "SKILL.md"): ReviewFile(
            "deploy-checks",
            LEARNED,
            LEARNED.replace("1. Run the smoke test.", "1. Run smoke.\n2. Retry."),
        ),
        ("deploy-checks", "references/new.md"): ReviewFile("deploy-checks", None, "New.\n"),
        ("deploy-checks", "references/temp.md"): ReviewFile("deploy-checks", None, None),
        ("deploy-checks", "references/old.md"): ReviewFile("deploy-checks", "Old.\n", None),
    }
    assert _notice_files(progress.files) == [
        {
            "skill": "deploy-checks",
            "path": "deploy-checks/SKILL.md",
            "action": "updated",
            "added": 2,
            "removed": 1,
            "diff": "@@ -6,3 +6,4 @@\n     learned: true\n ---\n-1. Run the smoke test.\n+1. Run smoke.\n+2. Retry.\n",
            "diff_truncated": False,
        },
        {
            "skill": "deploy-checks",
            "path": "deploy-checks/references/new.md",
            "action": "created",
            "added": 1,
            "removed": 0,
            "diff": "@@ -0,0 +1 @@\n+New.\n",
            "diff_truncated": False,
        },
        {
            "skill": "deploy-checks",
            "path": "deploy-checks/references/old.md",
            "action": "removed",
            "added": 0,
            "removed": 1,
            "diff": "@@ -1 +0,0 @@\n-Old.\n",
            "diff_truncated": False,
        },
    ]


def test_notice_diffs_stop_at_line_boundaries_within_their_budgets() -> None:
    """Each diff keeps whole lines within 4,000 characters, all diffs share 12,000, and the counts stay exact."""
    big = "".join(f"{line:09d}\n" for line in range(1_000))
    files = {("big", f"references/{index}.md"): ReviewFile("big", None, big) for index in range(5)}
    entries = _notice_files(files)
    full = "@@ -0,0 +1,1000 @@\n" + "".join(f"+{line}\n" for line in big.splitlines())
    diffs = [entry["diff"] for entry in entries if "diff" in entry]
    assert all(full.startswith(diff) and diff.endswith("\n") for diff in diffs)
    # Serialized, the hunk header takes 22 characters and each line 14, so 284 lines fill a file's 4,000 at 3,998; the
    # 6 left of the total after three files fit nothing more.
    assert [len(diff) for diff in diffs] == [19 + 284 * 11] * 3
    assert "diff" not in entries[3]
    assert "diff" not in entries[4]
    assert all(entry["diff_truncated"] for entry in entries)
    assert all((entry["added"], entry["removed"]) == (1_000, 0) for entry in entries)
    assert [entry["path"] for entry in entries] == [f"big/references/{index}.md" for index in range(5)]


def test_notice_diff_budgets_count_what_the_event_serializes() -> None:
    """Characters JSON escapes, like non-ASCII text, quotes, and control characters, count at their escaped size."""
    content = ("漢" * 60 + '"\\\x01\n') * 200
    files = {("big", f"references/{index}.md"): ReviewFile("big", None, content) for index in range(5)}
    entries = _notice_files(files)
    assert "diff" in entries[0]
    assert all(entry["diff_truncated"] for entry in entries)
    notice = {"changes": {"big": "updated"}, "files": entries}
    assert calculate_event_size(notice) < 16_000


def test_notice_diffs_show_a_changed_final_newline_and_other_line_separators() -> None:
    """Lines split on newlines only, so a final newline or a vertical tab becoming a newline is a changed line."""
    files = {
        ("notes", "a.md"): ReviewFile("notes", "text", "text\n"),
        ("notes", "b.md"): ReviewFile("notes", "a\vb\n", "a\nb\n"),
    }
    assert [(entry["added"], entry["removed"], entry["diff"]) for entry in _notice_files(files)] == [
        (1, 1, "@@ -1 +1 @@\n-text\n\\ No newline at end of file\n+text\n"),
        (2, 1, "@@ -1 +1,2 @@\n-a\vb\n+a\n+b\n"),
    ]


@pytest.mark.asyncio
async def test_review_skill_reader_accepts_the_same_instruction_paths_as_chat(tmp_path: Path) -> None:
    """Load the raw SKILL.md, regardless of whether the instruction path is spelled explicitly."""
    config, paths = _learner(tmp_path)
    skills_root = _skills_root(config, paths)
    markdown = "---\nname: demo-skill\ndescription: Demo\n---\n\nStep one.\n"
    _write_skill(skills_root, "demo-skill", markdown)
    catalog = load_skill_catalog(config, paths, "mind", skills_root)
    tools = SkillTools(skills_root, dict(catalog.entries), catalog.reserved_names)
    for path in (None, "", "SKILL.md", "./SKILL.md"):
        assert json.loads(await tools.skill("demo-skill", path))["content"] == markdown
    assert "error" in json.loads(await tools.skill("demo-skill", "./"))


@pytest.mark.asyncio
async def test_skill_manage_rejects_instruction_case_aliases_on_every_filesystem(tmp_path: Path) -> None:
    """An instruction alias cannot turn a patch, support write, or removal into an unvalidated SKILL.md edit."""
    config, paths = _learner(tmp_path)
    root = _skills_root(config, paths)
    skill_file = _write_skill(root, "deploy-checks", LEARNED)
    catalog = load_skill_catalog(config, paths, "mind", root)
    tools = SkillTools(root, dict(catalog.entries), catalog.reserved_names)

    for alias in ("skill.md", "./SkIlL.Md", "\u017fKILL.md"):
        for change in (
            SkillChange("write_file", "deploy-checks", file_path=alias, file_content="No frontmatter."),
            SkillChange("remove_file", "deploy-checks", file_path=alias),
            SkillChange("patch", "deploy-checks", file_path=alias, old_string="smoke test", new_string="checks"),
        ):
            result = json.loads(await manage_skill_in_chat(config, paths, "mind", root, change))
            assert result["success"] is False
            assert "exact spelling SKILL.md" in result["error"]
            assert skill_file.read_text() == LEARNED
        assert "exact spelling SKILL.md" in json.loads(await tools.skill("deploy-checks", alias))["error"]
    assert list(skill_file.parent.iterdir()) == [skill_file]

    for path in ("SKILL.md", "./SKILL.md"):
        result = await tools.skill_manage("write_file", "deploy-checks", file_path=path, file_content=LEARNED)
        assert "Use edit or patch" in json.loads(result)["error"]
    patched = await tools.skill_manage(
        "patch",
        "deploy-checks",
        file_path="./SKILL.md",
        old_string="smoke test",
        new_string="checks",
    )
    assert json.loads(patched)["success"]
    assert skill_file.read_text() == LEARNED.replace("smoke test", "checks")

    wrote = await tools.skill_manage(
        "write_file",
        "deploy-checks",
        file_path="notes/skill.md",
        file_content="Supporting note.",
    )
    assert json.loads(wrote)["success"]
    assert json.loads(await tools.skill("deploy-checks"))["files"] == ["notes/skill.md"]


@pytest.mark.asyncio
async def test_configured_skill_read_errors_are_refusals(tmp_path: Path) -> None:
    """The reviewer cannot mistake a failed configured-skill read for a successful payload with an owner."""
    config, paths = _learner(tmp_path)
    config.agents["mind"].skills = ["mindroom-docs"]
    root = _skills_root(config, paths)
    catalog = load_skill_catalog(config, paths, "mind", root)
    tools = SkillTools(root, dict(catalog.entries), catalog.reserved_names, configured=catalog.skills)
    instructions = json.loads(await tools.skill("mindroom-docs"))
    assert instructions["owner"] == "configured"
    failed = json.loads(await tools.skill("mindroom-docs", "missing.md"))
    assert failed["success"] is False
    assert "Cannot read skill file" in failed["error"]
    assert "owner" not in failed


@pytest.mark.asyncio
async def test_review_caps_inline_configured_support_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Configured support files above the character limit never enter the reviewer prompt."""
    config, paths = _learner(tmp_path)
    config.agents["mind"].skills = ["handwritten"]
    installed = tmp_path / "installed"
    skill_file = _write_skill(installed, "handwritten", HANDWRITTEN)
    monkeypatch.setattr(skills_module, "default_skill_roots", lambda _plugin_skill_roots: [installed])
    root = _skills_root(config, paths)
    catalog = load_skill_catalog(config, paths, "mind", root)
    tools = SkillTools(
        root,
        catalog.entries,
        catalog.reserved_names,
        progress=ReviewProgress(),
        configured=catalog.skills,
    )
    reference = skill_file.with_name("reference.txt")

    content = "é" * MAX_SKILL_FILE_CHARS
    reference.write_text(content, encoding="utf-8")
    assert json.loads(await tools.skill("handwritten", reference.name))["content"] == content

    reference.write_text(content + "!", encoding="utf-8")
    refusal = json.loads(await tools.skill("handwritten", reference.name))
    assert refusal["success"] is False
    assert f"{reference.name} is too large to load inline during skill review" in refusal["error"]
    assert "content" not in refusal


@pytest.mark.asyncio
async def test_review_caps_configured_skill_instructions_but_chat_can_read_them(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An operator's oversized SKILL.md is refused in a review, not in an ordinary skill call."""
    config, paths = _learner(tmp_path)
    config.agents["mind"].skills = ["handwritten"]
    installed = tmp_path / "installed"
    content = HANDWRITTEN.removesuffix("Body\n").ljust(MAX_SKILL_FILE_CHARS + 1, "é")
    _write_skill(installed, "handwritten", content)
    monkeypatch.setattr(skills_module, "default_skill_roots", lambda _plugin_skill_roots: [installed])
    root = _skills_root(config, paths)
    catalog = load_skill_catalog(config, paths, "mind", root)
    assert catalog.skills is not None
    tools = SkillTools(
        root,
        catalog.entries,
        catalog.reserved_names,
        progress=ReviewProgress(),
        configured=catalog.skills,
    )

    ordinary = catalog.skills.skill("handwritten")
    assert isinstance(ordinary, str)
    assert json.loads(ordinary)["content"] == content
    refusal = json.loads(await tools.skill("handwritten"))
    assert refusal["success"] is False
    assert "SKILL.md is too large to load inline during skill review" in refusal["error"]
    assert "content" not in refusal


@pytest.mark.asyncio
@pytest.mark.parametrize("allowlisted", [False, True])
async def test_chat_skill_create_reserves_only_the_agents_configured_skills(tmp_path: Path, allowlisted: bool) -> None:
    """An unconfigured bundled skill does not reserve the workspace's name."""
    config, paths = _learner(tmp_path)
    if allowlisted:
        config.agents["mind"].skills = ["mindroom-docs"]
    name = "mindroom-docs"
    content = LEARNED.replace("deploy-checks", name)
    root = _skills_root(config, paths)
    result = json.loads(await manage_skill_in_chat(config, paths, "mind", root, SkillChange("create", name, content)))
    assert result["success"] is not allowlisted
    assert (root / name / "SKILL.md").exists() is not allowlisted


async def _complete_compaction_review(
    runner: SkillReviewRunner,
    config: Config,
    session: str,
    *,
    identity: ToolExecutionIdentity | None = None,
) -> None:
    _seed(config, runner.runtime_paths, _correction(session), session_id=session, identity=identity)
    review = await _finish_turn(runner, config, session, run_id=session, identity=identity)
    assert review is not None
    await review


def _oversized_recent_skill(root: Path, name: str = "deploy-checks") -> Path:
    markdown = _write_skill(root, name, LEARNED.replace("deploy-checks", name) + "Prior guidance.\n" * 950)
    record_skill_use(markdown.parent)
    return markdown


def _compaction_reply(name: str = "deploy-checks") -> CompactedSkill:
    return CompactedSkill(skill_md=LEARNED.replace("deploy-checks", name), support_files=[], summary="Kept smoke test.")


def _pause_compaction_step[**Args, Result](
    step: Callable[Args, Result],
    entered: asyncio.Event,
    release: Event,
) -> Callable[Args, Result]:
    loop = asyncio.get_running_loop()

    def pause(*args: Args.args, **kwargs: Args.kwargs) -> Result:
        loop.call_soon_threadsafe(entered.set)
        assert release.wait(timeout=5)
        return step(*args, **kwargs)

    return pause


@pytest.mark.asyncio
@pytest.mark.parametrize("triage_result", ["NO_OP", "exception", "invalid output"])
async def test_post_review_compaction_requires_successful_triage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    triage_result: str,
) -> None:
    """Normal NO_OP is a successful review; triage failures never launch another paid model call."""
    config, paths = _learner(tmp_path)
    config.models["triage"] = ModelConfig(provider="openai", id="test-triage")
    config.agents["mind"].skill_learning.triage_model = "triage"
    runner = _runner(paths)
    markdown = _oversized_recent_skill(_skills_root(config, paths))
    before = markdown.read_bytes()
    no_op = json.dumps(
        {
            "decision": "NO_OP",
            "target_skill": None,
            "category": "none",
            "evidence_quote": "",
            "proposed_rule": "",
        },
    )
    triage = ScriptedModel(
        [] if triage_result == "exception" else [answer(no_op if triage_result == "NO_OP" else "invalid")],
    )
    editor = ScriptedModel([answer(_compaction_reply().model_dump_json())])
    install_model_providers(monkeypatch, {"default": editor, "triage": triage})

    await _complete_compaction_review(runner, config, "first")
    await asyncio.gather(*(task for _, task in runner._compactions.values()))

    assert len(triage.requests) == 1
    assert list(runner._watermarks.values()) == ["first"]
    assert len(editor.requests) == (1 if triage_result == "NO_OP" else 0)
    assert markdown.read_bytes() == (LEARNED.encode() if triage_result == "NO_OP" else before)


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["triage", "editor"])
async def test_post_review_compaction_is_not_scheduled_when_review_exceeds_its_budget(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stage: str,
) -> None:
    """If even the fixed review prompt cannot fit, there was no successful review to hand off."""
    config, paths = _learner(tmp_path, context_window=1 if stage == "editor" else None)
    alias = "default"
    if stage == "triage":
        alias = "triage"
        config.models[alias] = ModelConfig(provider="openai", id="test-triage", context_window=1)
        config.agents["mind"].skill_learning.triage_model = alias
    model = ScriptedModel([])
    install_model_providers(monkeypatch, {alias: model})
    compact = AsyncMock(return_value=AutoCompactionOutcome("none"))
    monkeypatch.setattr(runner_module, "compact_recent_oversized_skill", compact)
    runner = _runner(paths)

    await _complete_compaction_review(runner, config, "first")
    await asyncio.gather(*(task for _, task in runner._compactions.values()))

    assert not model.requests
    assert list(runner._watermarks.values()) == ["first"]
    compact.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("landed_edit", [False, True], ids=["no-retained-reply", "landed-edit"])
async def test_post_review_compaction_after_a_budget_hook_stop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    landed_edit: bool,
) -> None:
    """A budget stop only blocks compaction when the review retained neither a reply nor an edit."""
    config, paths = _learner(tmp_path, context_window=12_000)
    metrics = usage(9_000, 30)
    first_turn = (
        calls(
            tool_call("skill_manage", "create", action="create", name="deploy-checks", content=LEARNED),
            metrics=metrics,
        )
        if landed_edit
        else [
            UsageReported(metrics),
            TurnCompleted(
                message=Message(role="assistant", reasoning_content="Thinking...", metrics=metrics),
                stop_reason="output_limit",
            ),
        ]
    )
    model = ScriptedModel([first_turn])
    install_model_providers(monkeypatch, {"default": model})
    compact = AsyncMock(return_value=AutoCompactionOutcome("none"))
    monkeypatch.setattr(runner_module, "compact_recent_oversized_skill", compact)
    runner = _runner(paths)

    await _complete_compaction_review(runner, config, "first")
    await asyncio.gather(*(task for _, task in runner._compactions.values()))

    assert len(model.requests) == 1
    assert (_skills_root(config, paths) / "deploy-checks" / "SKILL.md").is_file() is landed_edit
    assert compact.await_count == int(landed_edit)


@pytest.mark.asyncio
async def test_post_review_compaction_shares_workspace_cooldown_and_clears_backoff_on_reload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Completed reviews in separate conversations share one workspace throttle and editor routing."""
    config, paths = _learner(tmp_path)
    config.models["editor"] = ModelConfig(provider="openai", id="test-editor")
    set_thread_model_override(paths, thread_id="$thread", model_name="editor", entity_names=["mind"], config=config)
    runner = _runner(paths, client=object())
    clock = MagicMock()
    monkeypatch.setattr(runner_module, "time", clock)
    monkeypatch.setattr(runner_module, "review_conversation", AsyncMock(return_value=True))
    notice = AsyncMock()
    monkeypatch.setattr(runner_module, "send_message_result", notice)
    outcomes = iter(
        [
            AutoCompactionOutcome("applied"),
            AutoCompactionOutcome("changed"),
            RuntimeError("Unexpected usage storage error"),
            AutoCompactionOutcome("error"),
            *(AutoCompactionOutcome("error") for _ in range(8)),
            AutoCompactionOutcome("error", directory="deploy-checks"),
            AutoCompactionOutcome("error"),
            AutoCompactionOutcome("none"),
        ],
    )

    async def finish_compaction(
        *_args: object,
        on_applied: Callable[[AutoCompactionOutcome], None],
        **_kwargs: object,
    ) -> AutoCompactionOutcome:
        outcome = next(outcomes)
        if isinstance(outcome, Exception):
            raise outcome
        if outcome.status == "applied":
            on_applied(outcome)
        return outcome

    compact = AsyncMock(side_effect=finish_compaction)
    monkeypatch.setattr(runner_module, "compact_recent_oversized_skill", compact)

    async def review(at: float, session: str) -> None:
        clock.monotonic.return_value = at
        await _complete_compaction_review(runner, config, session, identity=ALICE)
        await asyncio.gather(*(task for _, task in runner._compactions.values()))

    await review(100, "first")
    [state] = runner._compaction_state.values()
    first_due = 100 + AUTO_COMPACTION_COOLDOWN_SECONDS
    assert state.next_at == first_due
    assert compact.await_args.kwargs["model_name"] == "editor"
    await runner.on_config_reload(config, config)
    await review(first_due - 1, "second")
    assert compact.await_count == 1
    await review(first_due, "third")
    second_due = first_due + AUTO_COMPACTION_COOLDOWN_SECONDS
    assert state.next_at == second_due
    await review(second_due, "fourth")
    assert state.next_at == second_due + 300
    await review(second_due + 299, "fifth")
    assert compact.await_count == 3
    await review(second_due + 300, "sixth")
    # Workspace-only failures must not exclude a skill.
    assert (state.failures, state.next_at, state.skill_backoff) == (2, second_due + 900, {})
    for failure in range(3, 11):
        await review(state.next_at, f"failure-{failure}")
    assert state.next_at - clock.monotonic.return_value == AUTO_COMPACTION_COOLDOWN_SECONDS
    await review(state.next_at, "skill-failure")
    assert (state.failures, set(state.skill_backoff)) == (0, {("deploy-checks", None)})
    await review(state.next_at + 1, "workspace-failure")
    await runner.on_config_reload(config, config)
    await review(clock.monotonic.return_value + 1, "after-reload")
    assert compact.await_count == 15
    assert (state.failures, state.skill_backoff) == (0, {})
    notice.assert_not_awaited()


@pytest.mark.asyncio
async def test_post_review_compaction_backoff_gives_other_skills_a_turn(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Failures exclude only their skill, and the next eligible review still remembers the failure count."""
    config, paths = _learner(tmp_path)
    runner = _runner(paths)
    root = _skills_root(config, paths)
    other = _oversized_recent_skill(root, "weekly-checks")
    first = _oversized_recent_skill(root)
    replacement = _compaction_reply()
    model = ScriptedModel([*(answer("invalid") for _ in range(6)), answer(replacement.model_dump_json())])
    install_model_providers(monkeypatch, {"default": model})
    clock = MagicMock()
    monkeypatch.setattr(runner_module, "time", clock)
    monkeypatch.setattr(runner_module, "review_conversation", AsyncMock(return_value=True))

    async def review(at: float) -> None:
        clock.monotonic.return_value = at
        await _complete_compaction_review(runner, config, str(at))
        await asyncio.gather(*(task for _, task in runner._compactions.values()))

    await review(100)
    state = runner._compaction_state[root]
    key = ("deploy-checks", "default")
    assert state.skill_backoff == {key: (1, 3_700)}
    await review(101)
    names = [request.messages[-1].get_content_string().splitlines()[0] for request in model.requests]
    assert names == ["Skill name: 'deploy-checks'"] * 2 + ["Skill name: 'weekly-checks'"] * 2

    other.write_text(_compaction_reply("weekly-checks").skill_md)
    await review(3_699)
    assert len(model.requests) == 4  # The only oversized skill is still excluded.
    spaced_review = 100 + AUTO_COMPACTION_COOLDOWN_SECONDS
    await review(spaced_review)
    due = spaced_review + 7_200
    assert state.skill_backoff[key] == (2, due)
    await review(due - 1)
    assert len(model.requests) == 6
    await review(due)
    assert first.read_text() == replacement.skill_md
    assert key not in state.skill_backoff


@pytest.mark.asyncio
@pytest.mark.parametrize("gap", [1, 2 * AUTO_COMPACTION_COOLDOWN_SECONDS], ids=["active", "expired"])
async def test_post_review_compaction_after_saturated_skill_backoff(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    gap: int,
) -> None:
    """A newer failing skill cannot monopolize compaction, even across two days between reviews."""
    config, paths = _learner(tmp_path)
    runner = _runner(paths)
    root = _skills_root(config, paths)
    other = _oversized_recent_skill(root, "weekly-checks")
    original = other.read_text()
    replacement = _compaction_reply("weekly-checks")
    other.write_text(replacement.skill_md)
    first = _oversized_recent_skill(root)
    initial = first.read_text()
    model = ScriptedModel([*(answer("invalid") for _ in range(12)), answer(replacement.model_dump_json())])
    install_model_providers(monkeypatch, {"default": model})
    clock = MagicMock()
    monkeypatch.setattr(runner_module, "time", clock)
    monkeypatch.setattr(runner_module, "review_conversation", AsyncMock(return_value=True))

    async def review(at: float) -> None:
        clock.monotonic.return_value = at
        await _complete_compaction_review(runner, config, str(at))
        await asyncio.gather(*(task for _, task in runner._compactions.values()))

    at = 100.0
    for attempt in range(6):
        await review(at)
        count, due = runner._compaction_state[root].skill_backoff["deploy-checks", "default"]
        assert count == attempt + 1
        if attempt < 5:
            at = due
    assert due - at == AUTO_COMPACTION_COOLDOWN_SECONDS

    other.write_text(original)
    await review(at + gap)
    assert len(model.requests) == 13
    assert other.read_text() == replacement.skill_md
    assert first.read_text() == initial


@pytest.mark.asyncio
@pytest.mark.parametrize(("configured", "expected"), [(90, 600), (720, 720)])
async def test_post_review_compaction_timeout_floor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    configured: int,
    expected: int,
) -> None:
    """Review timeouts below the compaction floor do not shorten the plan's deadline."""
    config, paths = _learner(tmp_path)
    config.agents["mind"].skill_learning.timeout_seconds = configured
    runner = _runner(paths)
    monkeypatch.setattr(runner_module, "review_conversation", AsyncMock(return_value=True))
    compact = AsyncMock(return_value=AutoCompactionOutcome("none"))
    monkeypatch.setattr(runner_module, "compact_recent_oversized_skill", compact)

    await _complete_compaction_review(runner, config, "first")
    await asyncio.gather(*(task for _, task in runner._compactions.values()))

    assert compact.await_args.kwargs["timeout_seconds"] == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("stop", [False, True], ids=["begin-shutdown", "stop"])
async def test_shutdown_fences_and_drains_compaction_preparation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stop: bool,
) -> None:
    """The fence blocks inference before cancellation, and stop drains the active worker."""
    config, paths = _learner(tmp_path)
    runner = _runner(paths)
    markdown = _oversized_recent_skill(_skills_root(config, paths))
    original = markdown.read_bytes()
    preparing, release = asyncio.Event(), Event()
    builder = MagicMock(side_effect=AssertionError("Built a provider after shutdown began"))
    monkeypatch.setattr(provider_registry, "build_model_provider", builder)
    monkeypatch.setattr(
        auto_compact,
        "_prepare_auto_compaction",
        _pause_compaction_step(auto_compact._prepare_auto_compaction, preparing, release),
    )
    monkeypatch.setattr(runner_module, "review_conversation", AsyncMock(return_value=True))
    await _complete_compaction_review(runner, config, "first")
    [(_, task)] = runner._compactions.values()
    try:
        await asyncio.wait_for(preparing.wait(), timeout=5)
        if stop:
            stopping = asyncio.create_task(runner.stop())
            done, _ = await asyncio.wait({stopping}, timeout=0.05)
            assert not done
            assert task.cancelling()
        else:
            runner.begin_shutdown()
    finally:
        release.set()
    if stop:
        await asyncio.wait_for(stopping, timeout=5)
        assert task.cancelled()
    else:
        await task
        await runner.stop()
    builder.assert_not_called()
    assert markdown.read_bytes() == original


@pytest.mark.asyncio
async def test_shutdown_fences_compaction_dispatch_after_provider_build(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A shutdown that begins during provider construction prevents the first inference request."""
    config, paths = _learner(tmp_path)
    runner = _runner(paths)
    markdown = _oversized_recent_skill(_skills_root(config, paths))
    original = markdown.read_bytes()
    building, release = asyncio.Event(), Event()
    model = ScriptedModel([])
    builder = _pause_compaction_step(MagicMock(return_value=model), building, release)
    monkeypatch.setattr(provider_registry, "build_model_provider", builder)
    monkeypatch.setattr(runner_module, "review_conversation", AsyncMock(return_value=True))

    await _complete_compaction_review(runner, config, "first")
    [(_, task)] = runner._compactions.values()
    try:
        await asyncio.wait_for(building.wait(), timeout=5)
        runner.begin_shutdown()
    finally:
        release.set()
    await task
    await runner.stop()
    assert not model.requests
    assert markdown.read_bytes() == original


@pytest.mark.asyncio
async def test_compaction_reports_cancelled_when_fenced_during_provider_build(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A closed dispatch fence is a normal cancellation outcome, not task cancellation or a planning error."""
    config, paths = _learner(tmp_path)
    skills_root = _skills_root(config, paths)
    _oversized_recent_skill(skills_root)
    fenced = Event()
    model = ScriptedModel([])

    def build(*_args: object, **_kwargs: object) -> ScriptedModel:
        fenced.set()
        return model

    monkeypatch.setattr(provider_registry, "build_model_provider", build)
    outcome = await auto_compact.compact_recent_oversized_skill(
        config,
        paths,
        "mind",
        skills_root=skills_root,
        model_name="default",
        session_id="session",
        identity=None,
        can_apply=lambda: not fenced.is_set(),
        timeout_seconds=5,
    )
    assert outcome.status == "cancelled"
    assert not model.requests


@pytest.mark.asyncio
@pytest.mark.parametrize("opt_out", [True, False], ids=["published-opt-out", "inherited-logging"])
async def test_reload_drains_applied_compaction_and_preserves_workspace_cooldown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    opt_out: bool,
) -> None:
    """The accepted write and its success bookkeeping finish before reload clears old failure backoff."""
    config, paths = _learner(tmp_path)
    config.agents["mind"].skill_learning.cooldown_seconds = 0
    runtime = ready_runtime(config, paths)
    runner = runtime.skill_reviews
    published = config.model_copy(deep=True)
    published.agents["mind"].log_llm_requests = False if opt_out else None
    root = _skills_root(config, paths)
    second = _oversized_recent_skill(root, "weekly-checks")
    first = _oversized_recent_skill(root)
    original_second = second.read_bytes()
    model = ScriptedModel(
        [answer(_compaction_reply(name).model_dump_json()) for name in ("deploy-checks", "weekly-checks")],
    )
    install_model_providers(monkeypatch, {"default": model})
    review = AsyncMock(return_value=True)
    logger = MagicMock()
    clock = MagicMock()
    clock.monotonic.return_value = 100
    monkeypatch.setattr(runner_module, "logger", logger)
    monkeypatch.setattr(runner_module, "time", clock)
    monkeypatch.setattr(runner_module, "review_conversation", review)
    applying, reloading, release = asyncio.Event(), asyncio.Event(), Event()

    async def reload() -> None:
        runtime.config = published  # The orchestrator publishes before awaiting the drain.
        reloading.set()
        await runner.on_config_reload(config, published)

    monkeypatch.setattr(
        auto_compact,
        "_apply_auto_replacement",
        _pause_compaction_step(auto_compact._apply_auto_replacement, applying, release),
    )
    await _complete_compaction_review(runner, config, "first")
    [(_, task)] = runner._compactions.values()
    try:
        await asyncio.wait_for(applying.wait(), timeout=5)
        reload_task = asyncio.create_task(reload())
        await reloading.wait()
        assert task.cancelling()
        assert not reload_task.done()
    finally:
        release.set()
    await reload_task

    assert task.cancelled()
    assert first.read_text() == LEARNED
    assert runner._compaction_state[root].next_at == 100 + AUTO_COMPACTION_COOLDOWN_SECONDS
    [success] = [call for call in logger.info.call_args_list if call.args[0] == "Automatically compacted learned skill"]
    assert success.kwargs["backup_path"].is_dir()
    assert success.kwargs["summary"] == (None if opt_out else "Kept smoke test.")
    clock.monotonic.return_value = 99 + AUTO_COMPACTION_COOLDOWN_SECONDS
    await _complete_compaction_review(runner, published, "second")
    await asyncio.gather(*(task for _, task in runner._compactions.values()))
    assert review.await_count == 2
    assert len(model.requests) == 1
    assert second.read_bytes() == original_second


@pytest.mark.asyncio
async def test_larger_context_thread_retries_a_truncation_skip_in_the_same_workspace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A short-context review's skip doesn't make complete evidence in another thread ineligible."""
    config, paths = _learner(tmp_path, context_window=128_000)
    config.models["short"] = ModelConfig(provider="openai", id="short-context", context_window=4_000)
    set_thread_model_override(paths, thread_id="$thread", model_name="short", entity_names=["mind"], config=config)
    runner = _runner(paths)
    root = _skills_root(config, paths, ALICE)
    markdown = _oversized_recent_skill(root)
    original = markdown.read_bytes()
    short = ScriptedModel([])
    long = ScriptedModel([answer(_compaction_reply().model_dump_json())])
    install_model_providers(monkeypatch, {"short": short, "default": long})
    monkeypatch.setattr(runner_module, "review_conversation", AsyncMock(return_value=True))

    await _complete_compaction_review(runner, config, "short", identity=ALICE)
    await asyncio.gather(*(task for _, task in runner._compactions.values()))
    assert markdown.read_bytes() == original
    assert not short.requests
    assert not long.requests

    other_thread = replace(ALICE, thread_id="$long", resolved_thread_id="$long", session_id="long")
    await _complete_compaction_review(runner, config, "long", identity=other_thread)
    await asyncio.gather(*(task for _, task in runner._compactions.values()))
    assert len(long.requests) == 1
    assert markdown.read_text() == LEARNED


@pytest.mark.asyncio
@pytest.mark.parametrize("gap", [600, 4_000], ids=["active-backoff", "expired-backoff"])
async def test_model_specific_compaction_failure_does_not_affect_another_editor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    gap: int,
) -> None:
    """A thread's smaller per-request allowance shouldn't affect selection in another thread."""
    config, paths = _learner(tmp_path)
    config.models["limited"] = ModelConfig(provider="openai", id="limited-model")
    set_thread_model_override(paths, thread_id="$thread", model_name="limited", entity_names=["mind"], config=config)
    runner = _runner(paths)
    root = _skills_root(config, paths, ALICE)
    other = _oversized_recent_skill(root, "weekly-checks")
    markdown = _oversized_recent_skill(root)
    original = markdown.read_bytes()

    async def reject_large_request() -> None:
        msg = "Request exceeds the model's tokens-per-minute limit"
        raise ContextWindowExceeded(msg, provider="Synthetic", code=TOKENS_PER_MINUTE)

    limited = ScriptedModel([[Await(reject_large_request)]])
    capable = ScriptedModel([answer(_compaction_reply().model_dump_json())])
    install_model_providers(monkeypatch, {"limited": limited, "default": capable})
    clock = MagicMock()
    monkeypatch.setattr(runner_module, "time", clock)
    monkeypatch.setattr(runner_module, "review_conversation", AsyncMock(return_value=True))

    clock.monotonic.return_value = 100
    await _complete_compaction_review(runner, config, "limited", identity=ALICE)
    await asyncio.gather(*(task for _, task in runner._compactions.values()))
    assert len(limited.requests) == 1
    assert markdown.read_bytes() == original

    clock.monotonic.return_value += gap
    other_thread = replace(ALICE, thread_id="$capable", resolved_thread_id="$capable", session_id="capable")
    await _complete_compaction_review(runner, config, "capable", identity=other_thread)
    await asyncio.gather(*(task for _, task in runner._compactions.values()))
    assert len(capable.requests) == 1
    assert markdown.read_text() == LEARNED
    assert "Prior guidance." in other.read_text()
    assert not runner._compaction_state[root].skill_backoff


@pytest.mark.asyncio
@pytest.mark.parametrize("invalidation", ["fence", "reload", "stop"])
async def test_invalidation_cancels_and_drains_compaction_but_a_new_turn_does_not(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    invalidation: str,
) -> None:
    """One task per workspace survives turn cancellation but not the agent lifetime that scheduled it."""
    config, paths = _learner(tmp_path)
    runner = _runner(paths)
    entered, drained = asyncio.Event(), asyncio.Event()

    async def blocked(*_args: object, can_apply: Callable[[], bool], **_kwargs: object) -> AutoCompactionOutcome:
        entered.set()
        try:
            await asyncio.Future()
        finally:
            assert not can_apply()
            await asyncio.sleep(0)
            drained.set()
        pytest.fail("Compaction was not cancelled")

    compact = AsyncMock(side_effect=blocked)
    monkeypatch.setattr(runner_module, "review_conversation", AsyncMock(return_value=True))
    monkeypatch.setattr(runner_module, "compact_recent_oversized_skill", compact)
    for session in ("first", "second"):
        _seed(config, paths, _correction(session), session_id=session)
        review_task = await _finish_turn(runner, config, session, run_id=session)
        assert review_task is not None
        await review_task
        await asyncio.wait_for(entered.wait(), 2)
    [(_, task)] = runner._compactions.values()
    compact.assert_awaited_once()
    runner.cancel(config, agent_name="mind", session_id="first", identity=None)
    assert not task.cancelling()

    if invalidation == "fence":
        async with runner.fence_agents({"mind"}):
            assert drained.is_set()
    elif invalidation == "reload":
        await runner.on_config_reload(config, config)
    else:
        await runner.stop()
    assert task.cancelled()
    assert drained.is_set()
    assert not runner._compactions
