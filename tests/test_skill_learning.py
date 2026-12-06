"""Automatic skill learning through real persistence, reply counts, workspace files, and the owned tool loop."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from functools import partial
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import httpx2
import pytest
import structlog

import mindroom.skill_learning.reviewer as reviewer_module
import mindroom.tool_system.skills as skills_module
from mindroom.agent_loop.model_loop import EMPTY_REQUEST, LoopHooks, LoopState, SendRequest
from mindroom.agent_loop.output_limit import _CUT_OFF_TOOL_CALL_RESULT
from mindroom.agent_loop.run import run_agent
from mindroom.agent_loop.spec import AgentSpec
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
from mindroom.constants import TURN_INTENT_RUN_METADATA_KEY, resolve_runtime_paths
from mindroom.custom_tools.dynamic_tools import DynamicToolsToolkit
from mindroom.custom_tools.skill_manage import SkillManageTools
from mindroom.llm.media import Audio
from mindroom.llm.messages import Message
from mindroom.llm.provider import (
    Capabilities,
    DeferredTools,
    ModelIdentity,
    ModelRequest,
    TokenCounter,
    TurnCompleted,
    UsageReported,
)
from mindroom.llm.request_context import current_llm_request_log_context
from mindroom.llm.runs import RunRecord, RunStatus, TeamRunRecord
from mindroom.llm.tool_search import portable_tool_search_request, portable_tool_search_stream
from mindroom.llm.usage import MessageMetrics, TokenCounts
from mindroom.matrix.large_messages import calculate_event_size
from mindroom.media_inputs import MediaInputs
from mindroom.path_confinement import open_directory_within_root
from mindroom.prompt_message_tags import render_msg_tag
from mindroom.providers.assistant_turn import _stamp_model
from mindroom.providers.model_http_client import MODEL_HTTP_CLIENT
from mindroom.providers.openai.build import build_provider
from mindroom.providers.openai.chat import ChatAdapter
from mindroom.providers.pipeline.wrapped import RequestProjection, WrappedProvider
from mindroom.providers.registry import build_model_provider
from mindroom.providers.tool_policy import disables_tools
from mindroom.reply_turn.request import PreparedResponseRuntime, ResponseRequest
from mindroom.response_sources import ResponseSources
from mindroom.runtime_resolution import resolve_agent_runtime
from mindroom.session_storage import summary_rows
from mindroom.session_storage.agent_storage import create_session_storage
from mindroom.session_storage.types import ConversationSession
from mindroom.skill_learning import library
from mindroom.skill_learning import runner as runner_module
from mindroom.skill_learning.capture import CapturedRequest, SkillReviewCapture, capture_final_request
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
from mindroom.skill_learning.transcript import conversation_messages, count_model_replies, render_transcript
from mindroom.token_counting.counts import count
from mindroom.token_counting.families import openai_model_counter
from mindroom.tool_jobs.execution import _project_definitions
from mindroom.tool_system.agent_tools import resolve_agent_tools
from mindroom.tool_system.authoring import Toolkit
from mindroom.tool_system.invocation import MISSING_TOOL_ERROR_TEXT
from mindroom.tool_system.plugins import config_plugins
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.skill_usage import load_skill_usage, update_skill_usages
from mindroom.tool_system.tool_function import AdaptedToolkit, ToolGate
from mindroom.tool_system.toolkits import adapt_toolkit
from mindroom.tool_system.worker_routing import ToolExecutionIdentity
from mindroom.usage.stats import collect_admin_usage
from tests.agent_loop.helpers import collect, context, spec
from tests.conftest import bind_runtime_paths, delete_runs, install_model_providers, request_envelope, seed_session
from tests.fakes.request_sizing import PlainRequestSizing
from tests.fakes.scripted_model import ScriptedModel, answer, usage
from tests.fakes.token_counter import fake_token_counter
from tests.providers.golden_support import SentRequest, httpx2_transport, streamed_reply
from tests.providers.openai_family_support import provider_runtime
from tests.reply_turn_helpers import runner_for
from tests.tool_job_helpers import NewerMessageWaits
from tests.turn_model_helpers import turn_model

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Iterator, Sequence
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
    provider_tools_blocked: list[bool] = field(default_factory=list)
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
        self.provider_tools_blocked.append(disables_tools(request.tool_choice))
        self.log_contexts.append(structlog.contextvars.get_contextvars())
        self.request_log_contexts.append(current_llm_request_log_context())
        if self.release is not None and len(self.requests) > self.released_requests:
            self.blocked.put_nowait(None)
            await self.release.wait()
        # Like a provider, usage reports what the request sent, so input budgets see real sizes.
        input_tokens = sum(map(len, contents)) // 4
        self.input_tokens.append(input_tokens)
        usage = MessageMetrics(
            tokens=TokenCounts(input_tokens=input_tokens, output_tokens=3, total_tokens=input_tokens + 3),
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
    review_interval: int = 2,
    context_window: int | None = None,
) -> tuple[Config, RuntimePaths]:
    agent = AgentConfig(display_name="Mind", role="")
    agent.skill_learning.enabled = True
    agent.skill_learning.review_interval = review_interval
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


def _seed(
    config: Config,
    paths: RuntimePaths,
    *runs: RunRecord,
    identity: ToolExecutionIdentity | None = None,
    session_id: str = "session",
) -> None:
    for run in runs:
        run.session_id = session_id
    storage = create_session_storage("mind", config, paths, execution_identity=identity)
    seed_session(storage, _stored(session_id, *runs))


def _stored(session_id: str, *runs: RunRecord | TeamRunRecord) -> ConversationSession:
    """Return the agent session that holds ``runs``."""
    return ConversationSession(session_id=session_id, kind="agent", owner_id="mind", runs=list(runs))


def _skills_root(config: Config, paths: RuntimePaths, identity: ToolExecutionIdentity | None = None) -> Path:
    runtime = resolve_agent_runtime("mind", config, paths, identity)
    workspace = (
        runtime.workspace.root if runtime.workspace is not None else paths.storage_root / "agents/mind/workspace"
    )
    return workspace / "skills"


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


async def _count(
    runner: SkillReviewRunner,
    config: Config,
    session_id: str = "session",
    *,
    identity: ToolExecutionIdentity | None = None,
    run_id: str = "r1",
    captured: CapturedRequest | None = None,
    correlation_id: str = "$event",
) -> asyncio.Task[None] | None:
    """Count one seeded run as a completed response to a person, returning the review it started, if any."""
    await runner.count(
        config,
        agent_name="mind",
        session_id=session_id,
        identity=identity,
        run_id=run_id,
        captured=captured,
        correlation_id=correlation_id,
    )
    key = runner_module._ReviewScope("mind", session_id, identity).key(config, runner.runtime_paths)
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
    captured: CapturedRequest | None = None,
) -> None:
    """Count a completed response that makes the conversation due, and wait for the review it starts."""
    task = await _count(_runner(paths, client), config, identity=identity, captured=captured)
    assert task is not None, "the conversation should have reached its review interval"
    await task


async def _review(config: Config, paths: RuntimePaths, *, captured: CapturedRequest | None = None) -> None:
    """Run one review of the seeded conversation outside the queue."""
    await review_conversation(
        config=config,
        runtime_paths=paths,
        agent_name="mind",
        session_id="session",
        identity=None,
        skills_root=_skills_root(config, paths),
        captured=captured,
        progress=ReviewProgress(),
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
    with pytest.raises(library.SkillEditError, match=error):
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
    with pytest.raises(library.SkillEditError, match="not the version this change is based on"):
        library.write_skill_file(root, "deploy-checks", "SKILL.md", changed, expected_digest=None, learner=True)
    current = library.read_skill_file(root, "deploy-checks")
    assert current is not None
    assert current.learned
    library.write_skill_file(root, "deploy-checks", "SKILL.md", changed, expected_digest=current.digest, learner=True)
    (root / "deploy-checks/SKILL.md").write_text(changed + "User note.\n")
    with pytest.raises(library.SkillEditError, match="not the version this change is based on"):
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
    with pytest.raises(library.SkillEditError, match="not learner-owned"):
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
    with pytest.raises(library.SkillEditError, match="No change was made"):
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
    with pytest.raises(library.SkillEditError, match="Prune"):
        library.create_skill(root, "deploy-checks", at_cap + "x", reserved_names=frozenset(), learner=True)
    library.create_skill(root, "deploy-checks", at_cap, reserved_names=frozenset(), learner=True)
    path = root / "deploy-checks/SKILL.md"
    legacy = at_cap + "yy"
    path.write_text(legacy)
    with pytest.raises(library.SkillEditError, match="characters"):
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
    with pytest.raises(library.SkillEditError, match="characters"):
        write("notes.md", "x" * (cap + 1))
    write("notes.md", "x" * cap)
    with pytest.raises(library.SkillEditError, match="bytes"):
        write("notes.md", "😀" * cap)
    notes = markdown.parent / "notes.md"
    notes.write_text("😀" * (cap + 1))  # Oversized legacy file and tree; bytes, not characters, count.
    with pytest.raises(library.SkillEditError, match="bytes"):
        write("SKILL.md", LEARNED + "More.")
    with pytest.raises(library.SkillEditError, match="Cannot add a support file"):
        write("another.md", "short")
    write("notes.md", "😀" * cap)
    write("notes.md", "short")
    for index in range(library.MAX_LEARNED_SUPPORT_FILES - 1):
        write(f"references/note-{index}.md", "short")
    (markdown.parent / ".hidden").write_text("ignored")
    (markdown.parent / "link.md").symlink_to(notes)
    with pytest.raises(library.SkillEditError, match="support file limit"):
        write("extra.md", "short")
    assert library.skill_tree_stats(root, "deploy-checks") == (
        len(LEARNED),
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
    with pytest.raises(library.SkillEditError, match="update an existing skill"):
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
    at_human_cap = LEARNED.ljust(library.MAX_SKILL_FILE_CHARS, "x")
    library.validate_installed_skill_update("deploy-checks", at_human_cap, folder_name="deploy-checks")
    with pytest.raises(library.SkillEditError, match="100000"):
        library.validate_installed_skill_update("deploy-checks", at_human_cap + "x", folder_name="deploy-checks")
    assert json.loads(await human.skill_manage("edit", "deploy-checks", content=at_human_cap))["success"]
    assert not json.loads(await human.skill_manage("edit", "deploy-checks", content=at_human_cap + "x"))["success"]

    catalog = load_skill_catalog(config, paths, "mind", root)
    learner = SkillTools(root, catalog.entries, catalog.reserved_names, ReviewProgress())
    read = json.loads(await learner.skill("deploy-checks"))
    assert read["budget"] == {
        "file_chars": library.MAX_SKILL_FILE_CHARS,
        "file_char_cap": library.MAX_LEARNED_SKILL_MD_CHARS,
        "skill_total_bytes": library.MAX_SKILL_FILE_CHARS,
        "skill_total_byte_cap": library.MAX_LEARNED_SKILL_TOTAL_BYTES,
        "support_files": 0,
        "support_file_cap": library.MAX_LEARNED_SUPPORT_FILES,
        "over_cap_non_growth": True,
    }


def test_archive_moves_only_inactive_learned_skills(tmp_path: Path) -> None:
    """The deterministic curator pass archives unused learned skills, seeds adopted ones, and never deletes."""
    root = tmp_path / "skills"
    now = datetime.now(UTC)
    library.create_skill(root, "deploy-checks", LEARNED, reserved_names=frozenset(), learner=True)
    _write_skill(root, "adopted", LEARNED.replace("deploy-checks", "adopted"))
    _write_skill(root, "handwritten", HANDWRITTEN)
    with open_skills_root(root) as root_fd:
        update_skill_usages(
            root_fd,
            {
                "deploy-checks": lambda usage: usage.model_copy(
                    update={
                        "created_at": now - timedelta(days=45),
                        "last_used_at": now - timedelta(days=40),
                        "last_patched_at": now,
                    },
                ),
            },
        )

        activity = load_skill_usage(root_fd)["deploy-checks"].last_activity_at()
        assert activity == now - timedelta(days=40)

    assert library.archive_unused_skills(root, archive_after_days=30, now=now) == ["deploy-checks"]
    assert not (root / "deploy-checks").exists()
    assert [path.name.split("--")[0] for path in (root / ".archive").iterdir()] == ["deploy-checks"]
    assert (root / "adopted/SKILL.md").exists()
    assert (root / "handwritten/SKILL.md").exists()
    assert library.archive_unused_skills(root, archive_after_days=30, now=now + timedelta(days=29)) == []
    assert library.archive_unused_skills(root, archive_after_days=0, now=now + timedelta(days=90)) == []


def _transcript(*runs: RunRecord, summary: str | None = None, budget_chars: int) -> str:
    """Render stored runs the way a replayed review reads them."""
    for run in runs:
        run.user_id = "@alice:x"
    return render_transcript(
        conversation_messages(_stored("session", *runs)),
        summary=summary,
        budget_chars=budget_chars,
    )


def test_the_transcript_budget_is_the_review_model_s_tokens_of_this_conversation() -> None:
    """The review's token budget becomes characters at the rate the review model counts this very conversation."""
    run = _run("r1", Message(role="user", content="Deploy the web service " * 40))
    run.user_id = "@alice:x"
    messages = conversation_messages(_stored("session", run))

    one_per_character = TokenCounter(estimate=len)
    assert reviewer_module._transcript_budget_chars(one_per_character, messages, 1_000) == 1_000
    assert 3_900 < reviewer_module._transcript_budget_chars(fake_token_counter(), messages, 1_000) <= 4_100


def test_the_review_transcript_fits_its_token_budget_as_rendered() -> None:
    """Older turns are digested and the newest kept whole, so the conversation's average rate cannot size the result."""
    older = [
        Message(role="user", content=f"An older request in plain English, number {index}. " * 6) for index in range(60)
    ]
    recent = [
        Message(role="user", content=f"最近のメッセージ {index} " + "東京で会議の議事録をまとめました。" * 40)
        for index in range(30)
    ]
    run = _run("r1", *older, *recent)
    run.user_id = "@alice:x"
    messages = conversation_messages(_stored("session", run))
    counter = openai_model_counter("gpt-4o")

    transcript = reviewer_module._review_transcript(messages, None, counter, 3_000)

    assert count(counter, transcript) <= 3_000
    assert "最近のメッセージ 29 " in transcript


def test_a_small_review_budget_still_fits_keeping_the_newest_messages() -> None:
    """The renderer keeps whole recent messages up to a floor, so a small budget is met by cutting from the start."""
    recent = [
        Message(role="user", content=f"最近のメッセージ {index} " + "東京で会議の議事録をまとめました。" * 80)
        for index in range(5)
    ]
    run = _run("r1", *recent)
    run.user_id = "@alice:x"
    messages = conversation_messages(_stored("session", run))
    counter = openai_model_counter("gpt-4o")

    transcript = reviewer_module._review_transcript(messages, "An earlier summary. " * 200, counter, 768)

    assert count(counter, transcript) <= 768
    assert transcript.rstrip().endswith("東京で会議の議事録をまとめました。")


def test_transcript_digests_older_turns_and_keeps_recent_evidence_verbatim() -> None:
    """Hermes' digest keeps the newest messages whole, never opens on a tool result, and marks omissions."""
    older = [Message(role="user", content=f"old request {index} " + "x" * 400) for index in range(30)]
    older[1] = Message(role="user", content="old request 1 password: hunter2digest")
    recent = [
        Message(
            role="assistant",
            content="",
            tool_calls=[{"function": {"name": "shell", "arguments": '{"cmd": "make"}'}}],
        ),
        *[Message(role="tool", content=f"result {index}", tool_name="shell") for index in range(24)],
        Message(role="assistant", content="password: hunter2hunter2 was used"),
    ]
    transcript = _transcript(_run("r1", *older, *recent), budget_chars=100_000)
    digest, _, verbatim = transcript.partition("\n\nASSISTANT:\n")
    assert "USER (@alice:x): old request 0" in digest
    assert "x" * 301 not in digest
    assert "hunter2digest" not in digest
    assert verbatim.startswith('\n-> calls shell({"cmd": "make"})')
    assert "TOOL RESULT (shell):\nresult 23" in verbatim
    assert "hunter2hunter2" not in transcript

    small = _transcript(_run("r1", *older, *recent), budget_chars=3_000)
    assert "earlier turns omitted" in small
    assert len(small) < 3_500


def test_a_replayed_review_reads_the_turns_a_request_of_the_agent_replays() -> None:
    """A review reads the agent's own finished top-level turns, as its requests replay them, and no other scope's."""

    def exchange(name: str) -> list[Message]:
        return [Message(role="user", content=f"{name} question"), Message(role="assistant", content=f"{name} answer")]

    session = _stored(
        "session",
        _run("own", *exchange("own")),
        RunRecord(run_id="other-agent", agent_id="helper", messages=exchange("other-agent")),
        TeamRunRecord(run_id="team-named-like-the-agent", team_id="mind", messages=exchange("team")),
        RunRecord(run_id="member", agent_id="mind", parent_run_id="team", messages=exchange("member")),
        RunRecord(run_id="stopped", agent_id="mind", status=RunStatus.cancelled, messages=exchange("stopped")),
    )

    said = [part.unredacted for message in conversation_messages(session) for part in message]

    assert said == ["own question", "own answer"]


def test_transcript_names_who_said_each_message() -> None:
    """A prompt's messages read as their senders' words, a follow-up's prompt as MindRoom's, never as raw tags."""
    prompt = (
        "<messages>"
        + render_msg_tag(sender="@bob:x", body="Atlas ships\nFriday.", ts="2026-10-17 09:00")
        + render_msg_tag(sender="@mindroom_research:x", body="Checked the tracker.")
        + "</messages>"
    )
    asked = _run("r1", Message(role="user", content=prompt), Message(role="assistant", content="Noted."))
    follow_up = _run(
        "r2",
        Message(role="user", content="[RUNTIME UPDATE, NOT A USER MESSAGE] Collect the jobs."),
        Message(role="assistant", content="The deploy finished."),
    )
    follow_up.metadata = {TURN_INTENT_RUN_METADATA_KEY: "job_follow_up"}
    recent = [_run(f"r{index}", Message(role="assistant", content=f"reply {index}")) for index in range(3, 30)]

    transcript = _transcript(asked, follow_up, *recent, budget_chars=100_000)

    digest = transcript.split("\n\n")[0].splitlines()
    # A prompt is one stored message, so its messages share one digest line.
    assert digest[1:4] == [
        "USER (@bob:x): Atlas ships Friday. USER (@mindroom_research:x): Checked the tracker.",
        "ASSISTANT: Noted.",
        "RUNTIME: [RUNTIME UPDATE, NOT A USER MESSAGE] Collect the jobs.",
    ]
    assert "<msg" not in transcript


def test_a_prompt_holding_several_messages_is_redacted_as_one_stored_message() -> None:
    """A secret split over two messages of one prompt stays hidden, as it did when the prompt was shown as raw tags."""
    prompt = (
        "<messages>"
        + render_msg_tag(sender="@alice:x", body="Here is the config:\npassword:\n")
        + render_msg_tag(sender="@alice:x", body="MangoRiver42!")
        + "</messages>"
    )

    transcript = _transcript(_run("r1", Message(role="user", content=prompt)), budget_chars=100_000)

    assert "MangoRiver42" not in transcript


def test_long_tool_output_keeps_its_start_and_end() -> None:
    """A clipped tool result keeps the command's opening lines and the error or summary at its end."""
    output = "collected 900 items\n" + "PASSED\n" * 20_000 + "FAILED test_deploy.py::test_rollback - KeyError"
    transcript = _transcript(_run("r1", Message(role="tool", content=output, tool_name="shell")), budget_chars=40_000)
    assert "collected 900 items" in transcript
    assert transcript.endswith("FAILED test_deploy.py::test_rollback - KeyError")
    assert "characters omitted ..." in transcript
    assert transcript.count("characters omitted") == 1
    assert len(transcript) <= 40_000 // 8 + 64


def test_a_failed_tool_result_reads_as_an_error() -> None:
    """A reviewer can tell a call that failed from one that returned, so it does not learn a failed command as working."""
    transcript = _transcript(
        _run(
            "r1",
            Message(
                role="tool",
                content="make: *** No rule to make target 'deploy'.",
                tool_name="shell",
                tool_call_error=True,
            ),
            Message(role="tool", content="Deployed.", tool_name="shell", tool_call_error=False),
        ),
        budget_chars=40_000,
    )

    assert (
        transcript
        == "TOOL ERROR (shell):\nmake: *** No rule to make target 'deploy'.\n\nTOOL RESULT (shell):\nDeployed."
    )


def test_model_replies_count_only_model_visible_runs() -> None:
    """Each message the run's model answered is one request; copies, thread replies, and hidden runs do not count."""
    errored = _tool_turn("r4")
    errored.status = RunStatus.error
    child = _tool_turn("r5")
    child.parent_run_id = "r1"
    copied = _run(
        "r3",
        _answered("copied", from_history=True),
        # The thread's earlier reply, which the run's input carries and the run stores with its own messages.
        Message(role="assistant", content="\n\nThe image is one green pixel."),
        Message(role="user", content="And now?"),
        _answered("new"),
    )
    assert count_model_replies(_tool_turn("r1")) == (2, False)
    assert count_model_replies(copied) == (1, False)
    assert count_model_replies(errored) == (0, False)
    assert count_model_replies(child) == (0, False)
    assert count_model_replies(None) == (0, False)


def test_a_chat_skill_manage_call_restarts_the_count() -> None:
    """Like Hermes resetting its counter when skill_manage runs, only the replies after the last call count."""
    saved = _run(
        "r2",
        Message(role="user", content="Save that as a skill"),
        _answered(tool_calls=[{"function": {"name": "skill_manage", "arguments": "{}"}}]),
        Message(role="tool", content="{}", tool_name="skill_manage", tool_call_id="call"),
        _answered("Saved."),
    )
    assert count_model_replies(saved) == (1, True)


@pytest.mark.asyncio
async def test_counts_key_conversations_by_scope_not_requester(tmp_path: Path) -> None:
    """A shared thread is reviewed once however many people talk in it; private instances stay separate."""
    config, paths = _learner(tmp_path, review_interval=100)
    _seed(config, paths, _tool_turn("r1"), _tool_turn("r2"))
    runner = _runner(paths)
    await _count(runner, config, identity=ALICE, run_id="r1")
    await _count(runner, config, identity=BOB, run_id="r2")
    assert runner._replies == {"mind:session": 4}

    private_config, private_paths = _learner(tmp_path / "private", private=True, review_interval=100)
    private_runner = _runner(private_paths)
    for identity in (ALICE, BOB):
        _seed(private_config, private_paths, _tool_turn("r1"), identity=identity)
        await _count(private_runner, private_config, identity=identity)
    assert len(private_runner._replies) == 2


@pytest.mark.asyncio
async def test_replies_add_up_to_the_interval_and_restart_when_a_review_starts(tmp_path: Path) -> None:
    """Like Hermes' counter, replies add up to the interval, and the count restarts when its review starts."""
    config, paths = _learner(tmp_path, review_interval=4)
    _seed(config, paths, _tool_turn("r1"), _tool_turn("r2"), _tool_turn("r3"))
    runner = _runner(paths)
    with patch.object(runner_module, "review_conversation", AsyncMock()) as review:
        assert await _count(runner, config, run_id="r1") is None
        task = await _count(runner, config, run_id="r2")
        assert task is not None
        await task
        assert await _count(runner, config, run_id="r3") is None
    review.assert_awaited_once()
    assert runner._replies == {"mind:session": 2}


@pytest.mark.asyncio
async def test_runs_without_model_replies_add_nothing(tmp_path: Path) -> None:
    """A run missing from storage or hidden from model history never advances a count."""
    config, paths = _learner(tmp_path)
    errored = _tool_turn("r1")
    errored.status = RunStatus.error
    _seed(config, paths, errored)
    runner = _runner(paths)
    await _count(runner, config, run_id="missing")
    await _count(runner, config, run_id="r1")
    assert not any(runner._replies.values())


@pytest.mark.asyncio
async def test_a_replayed_review_creates_views_and_patches_with_only_skill_tools(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without a request to fork, the review replays the stored conversation and offers only the skill tools."""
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
    await review_conversation(
        config=config,
        runtime_paths=paths,
        agent_name="mind",
        session_id="session",
        identity=None,
        skills_root=root,
        captured=None,
        progress=progress,
    )
    assert progress.changes == {"deploy-checks": "created", "older-lesson": "updated"}
    assert (root / "older-lesson/SKILL.md").read_text().endswith("2. Check logs.\n")
    assert (root / "deploy-checks/SKILL.md").read_text().endswith("2. Retry.\n")
    assert all(tools == {"skill", "skill_manage"} for tools in model.offered_tools)
    assert {request.overrides.prompt_cache_ttl for request in model.received} == {"5m"}
    # Provider adapters must leave tool selection on, or the reviewer can never call skill_manage.
    assert not any(model.provider_tools_blocked)
    evidence = model.requests[0][-1]
    assert "<conversation>" in evidence
    assert "tests passed" in evidence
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
    await review_conversation(
        config=config,
        runtime_paths=paths,
        agent_name="mind",
        session_id="session",
        identity=None,
        skills_root=root,
        captured=None,
        progress=progress,
    )
    patched, written = (json.loads(request[-1]) for request in model.requests[2:4])
    assert "Line 8 of SKILL.md looks like a literal credential" in patched["error"]
    assert "Line 2 of references/login.md looks like a literal credential" in written["error"]
    assert progress.changes == {}
    assert (root / "deploy-checks/SKILL.md").read_text() == LEARNED
    assert not (root / "deploy-checks/references").exists()


def _chat_reply(message: dict[str, object], finish_reason: str) -> dict[str, object]:
    return {
        "id": "chatcmpl-review",
        "object": "chat.completion",
        "created": 1,
        "model": "reviewer",
        "choices": [{"index": 0, "finish_reason": finish_reason, "message": {"role": "assistant", **message}}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6},
    }


def _responses_reply(item: dict[str, object]) -> dict[str, object]:
    return {
        "id": "resp_review",
        "object": "response",
        "created_at": 1,
        "status": "completed",
        "model": "reviewer",
        "output": [item],
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
        "usage": {
            "input_tokens": 5,
            "output_tokens": 1,
            "total_tokens": 6,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens_details": {"reasoning_tokens": 0},
        },
    }


def _claude_reply(block: dict[str, object], stop_reason: str) -> dict[str, object]:
    return {
        "id": "msg_review",
        "type": "message",
        "role": "assistant",
        "model": "reviewer",
        "content": [block],
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {"input_tokens": 5, "output_tokens": 1},
    }


def _gemini_reply(part: dict[str, object]) -> dict[str, object]:
    return {
        "candidates": [{"content": {"role": "model", "parts": [part]}, "finishReason": "STOP"}],
        "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 1, "totalTokenCount": 6},
    }


_VIEW = json.dumps({"name": "older-lesson"})


@dataclass(frozen=True)
class _ProviderWire:
    """One provider's real adapter, its HTTP replies, and how its requests select tools."""

    model: ModelConfig
    replies: tuple[dict[str, object], dict[str, object]]
    selection_disabled: Callable[[dict[str, Any]], bool]


_PROVIDER_WIRES = {
    "openai-chat": _ProviderWire(
        ModelConfig(provider="openai", id="gpt-6-astra", api="chat_completions", api_key="test-key"),
        (
            _chat_reply(
                {
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "skill", "arguments": _VIEW},
                        },
                    ],
                },
                "tool_calls",
            ),
            _chat_reply({"content": "Nothing to save."}, "stop"),
        ),
        lambda request: request.get("tool_choice") == "none",
    ),
    "openai-responses": _ProviderWire(
        ModelConfig(provider="openai", id="gpt-6-astra", api="responses", api_key="test-key"),
        (
            _responses_reply(
                {
                    "type": "function_call",
                    "id": "fc_1",
                    "call_id": "call_1",
                    "name": "skill",
                    "arguments": _VIEW,
                    "status": "completed",
                },
            ),
            _responses_reply(
                {
                    "type": "message",
                    "id": "msg_1",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": "Nothing to save.", "annotations": []}],
                },
            ),
        ),
        lambda request: request.get("tool_choice") == "none",
    ),
    "anthropic": _ProviderWire(
        ModelConfig(provider="anthropic", id="claude-sonnet-5-5", api_key="test-key"),
        (
            _claude_reply(
                {"type": "tool_use", "id": "toolu_1", "name": "skill", "input": json.loads(_VIEW)},
                "tool_use",
            ),
            _claude_reply({"type": "text", "text": "Nothing to save."}, "end_turn"),
        ),
        lambda request: (request.get("tool_choice") or {}).get("type") == "none",
    ),
    "google": _ProviderWire(
        ModelConfig(provider="google", id="gemini-3.8-flash", api_key="test-key"),
        (
            _gemini_reply({"functionCall": {"name": "skill", "args": json.loads(_VIEW)}}),
            _gemini_reply({"text": "Nothing to save."}),
        ),
        lambda request: request.get("toolConfig", {}).get("functionCallingConfig", {}).get("mode") == "NONE",
    ),
}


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
    with patch("mindroom.skill_learning.reviewer.record_helper_usage", AsyncMock()):
        await _review(config, paths)
    assert "not in its own workspace skill directory and is read-only" in json.loads(model.requests[1][-1])["error"]
    assert "user-owned and read-only" in json.loads(model.requests[3][-1])["error"]
    assert model.script, "the review should have stopped before its script ran out"
    assert sum(model.input_tokens[:-1]) < 9_000 <= sum(model.input_tokens)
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
    with patch("mindroom.skill_learning.reviewer.record_helper_usage", AsyncMock()):
        await review_conversation(
            config=config,
            runtime_paths=paths,
            agent_name="mind",
            session_id="session",
            identity=None,
            skills_root=_skills_root(config, paths),
            captured=None,
            progress=progress,
        )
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

    await _review(config, paths)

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
async def test_the_budget_counts_what_each_request_sends(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Like Hermes, the budget adds the input each request reported, so one reply's tool results share a request."""
    config, paths = _learner(tmp_path, context_window=40_000)
    _seed(config, paths, _run("r1", *[Message(role="user", content="x" * 3_600) for _ in range(8)]))
    root = _skills_root(config, paths)
    library.create_skill(root, "deploy-checks", LEARNED, reserved_names=frozenset(), learner=True)
    view = ("skill", {"name": "deploy-checks"})
    patch_step = {"action": "patch", "name": "deploy-checks", "old_string": "1. Run the smoke test."}
    model = _model(
        [view, view, view],
        ("skill_manage", {**patch_step, "new_string": "1. Run the smoke test.\n2. Check logs."}),
    )
    install_model_providers(monkeypatch, {"default": model})
    with patch("mindroom.skill_learning.reviewer.record_helper_usage", AsyncMock()):
        await _review(config, paths)
    assert (root / "deploy-checks/SKILL.md").read_text().endswith("2. Check logs.\n")
    assert len(model.requests) == 3


@pytest.mark.asyncio
async def test_reviews_start_at_the_interval_and_post_a_notice(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Model replies of completed responses add up across turns; the review and its m.notice arrive at the interval."""
    config, paths = _learner(tmp_path, review_interval=4)
    _seed(config, paths, _tool_turn("r1"))
    model = _model(("skill_manage", {"action": "create", "name": "deploy-checks", "content": LEARNED}))
    client = object()
    send = AsyncMock(return_value=object())
    install_model_providers(monkeypatch, {"default": model})
    with patch("mindroom.skill_learning.runner.send_message_result", send):
        runner = _runner(paths, client)
        assert await _count(runner, config, identity=ALICE) is None
        assert runner._replies == {"mind:session": 2}
        _seed(config, paths, _tool_turn("r1"), _tool_turn("r2"))
        task = await _count(runner, config, identity=ALICE, run_id="r2")
        assert task is not None
        await task
    assert model.requests
    assert (_skills_root(config, paths, ALICE) / "deploy-checks/SKILL.md").exists()
    assert runner._replies == {"mind:session": 0}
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
    _seed(config, paths, _tool_turn("r1"))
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
    _seed(config, paths, _tool_turn("r1"), identity=ALICE)
    model = _model()
    install_model_providers(monkeypatch, {"default": model})
    task = await _count(_runner(paths), config, identity=ALICE, correlation_id="$request")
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
    _seed(config, paths, _tool_turn("r1"), identity=ALICE)
    _seed(config, paths, _tool_turn("b1", result="bob private result"), identity=BOB)
    model = _model(("skill_manage", {"action": "create", "name": "deploy-checks", "content": LEARNED}))
    install_model_providers(monkeypatch, {"default": model})
    await _review_due(config, paths, identity=ALICE)
    assert "tests passed" in model.requests[0][-1]
    assert "bob private result" not in model.requests[0][-1]
    assert (_skills_root(config, paths, ALICE) / "deploy-checks/SKILL.md").exists()
    assert not (_skills_root(config, paths, BOB) / "deploy-checks").exists()


def test_unknown_review_model_is_rejected() -> None:
    """A skill_learning model alias must name a configured model."""
    with pytest.raises(ValueError, match="Unknown skill_learning model"):
        Config(
            agents={"mind": AgentConfig(display_name="Mind", skill_learning={"enabled": True, "model": "missing"})},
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
    with patch("mindroom.skill_learning.reviewer.record_helper_usage", AsyncMock()):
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
    with patch("mindroom.skill_learning.reviewer.record_helper_usage", AsyncMock()):
        await review_conversation(
            config=config,
            runtime_paths=paths,
            agent_name="mind",
            session_id="session",
            identity=None,
            skills_root=root,
            captured=None,
            progress=progress,
        )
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
    _seed(config, paths, _tool_turn("r1"))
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
    with patch("mindroom.skill_learning.reviewer.record_helper_usage", AsyncMock()):
        await _review(config, paths)
    assert "Unknown skill" in json.loads(model.requests[1][-1])["error"]
    # Without skills the agent offers no skill readers, so the review is told it can only call skill_manage.
    assert "You can only call skill_manage in this review" in model.requests[0][-1]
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
    with pytest.raises(library.SkillEditError, match="not learner-owned"):
        library.write_skill_file(root, "deploy-checks", "references/x.md", "x", expected_digest=None, learner=True)
    assert library.archive_unused_skills(root, archive_after_days=30, now=datetime.now(UTC)) == []


def test_edits_refuse_frontmatter_that_is_not_strict_yaml(tmp_path: Path) -> None:
    """Like Hermes' frontmatter check, a learner edit must keep SKILL.md parseable, though loading stays lenient."""
    root = tmp_path / "skills"
    library.create_skill(root, "deploy-checks", LEARNED, reserved_names=frozenset(), learner=True)
    current = library.read_skill_file(root, "deploy-checks")
    assert current is not None
    loose = LEARNED.replace("Use when deploying the web service", "Use when: deploying")
    with pytest.raises(library.SkillEditError, match="not a valid YAML mapping"):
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
    await review_conversation(
        config=config,
        runtime_paths=paths,
        agent_name="mind",
        session_id="session",
        identity=None,
        skills_root=root,
        captured=None,
        progress=ReviewProgress(),
    )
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
async def test_compaction_never_lowers_the_count_and_the_replay_sees_its_summary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Replies stay counted when compaction deletes their runs, and the summary opens a replayed review's evidence."""
    config, paths = _learner(tmp_path, review_interval=4)
    _seed(config, paths, _tool_turn("r1"))
    runner = _runner(paths)
    assert await _count(runner, config) is None
    storage = create_session_storage("mind", config, paths, execution_identity=None)
    delete_runs(storage, ["r1"], session_id="session")
    later = _tool_turn("r2", result="deployed to canary")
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
    task = await _count(runner, config, run_id="r2")
    assert task is not None
    await task
    assert len(model.requests) == 1
    evidence = model.requests[0][-1]
    assert evidence.index("release notes in the #deploys channel") < evidence.index("deployed to canary")
    assert "tests passed" not in evidence


def test_transcript_keeps_the_compaction_summary_when_trimming() -> None:
    """The summary is the only record of compacted turns, so trimming drops digest lines before it."""
    older = [Message(role="user", content=f"old request {index} " + "x" * 400) for index in range(40)]
    recent = [Message(role="assistant", content="latest answer")]
    transcript = _transcript(
        _run("r1", *older, *[Message(role="user", content="recent") for _ in range(24)], *recent),
        summary="Deploys go through canary. password: hunter2hunter2",
        budget_chars=3_000,
    )
    assert transcript.startswith("[Summary of earlier turns removed by compaction.]\nDeploys go through canary.")
    assert "hunter2hunter2" not in transcript
    assert "earlier turns omitted" in transcript


def _agent_tools(
    config: Config,
    paths: RuntimePaths,
    shell_calls: list[str],
    *,
    deploy_calls: list[str] | None = None,
) -> list[ToolFunction]:
    """The tools a learning agent's request offers: its skill readers, skill_manage, a shell, and an approved deploy."""
    root = _skills_root(config, paths)

    def shell(cmd: str) -> str:
        """Run a shell command."""
        shell_calls.append(cmd)
        return "ran"

    def deploy(target: str) -> str:
        """Deploy to a target once a person approves it."""
        assert deploy_calls is not None
        deploy_calls.append(target)
        return "deployed"

    catalog = load_skill_catalog(config, paths, "mind", root)
    toolkits = [
        *([catalog.skills] if catalog.skills is not None else []),
        SkillManageTools("mind", config, paths, root),
        Toolkit(name="shell", tools=[shell]),
    ]
    functions = [function for toolkit in toolkits for function in adapt_toolkit(toolkit).functions]
    if deploy_calls is None:
        return functions
    (gated,) = adapt_toolkit(Toolkit(name="deploy", tools=[deploy])).functions
    return [*functions, replace(gated, gate=ToolGate.POLICY)]


async def _answer(
    config: Config,
    model: ModelProvider,
    capture: SkillReviewCapture,
    tools: Sequence[ToolFunction],
    *,
    run_id: str = "r1",
    model_name: str = "default",
    settings: ModelRequest = EMPTY_REQUEST,
    managed: frozenset[str] = frozenset(),
) -> None:
    """Run one response on the owned loop with the skill review's capture installed, as a counting response does.

    The functions named in ``managed`` can become jobs, so the response's requests offer their wait budget.
    """

    async def offer_wait_budget(state: LoopState) -> SendRequest:
        state.tools = _project_definitions(state.tools, dict.fromkeys(managed))
        return SendRequest()

    agent = AgentSpec(
        id="mind",
        name="Mind",
        model=model,
        system_messages=(Message(role="system", content="You are Mind, a deployment assistant."),),
        toolkits=(AdaptedToolkit(name="agent", functions=tuple(tools), instructions=None),),
    )
    hooks = LoopHooks(
        before_request=(offer_wait_budget,),
        on_loop_end=capture_final_request(capture, model, model_name=model_name, config=config),
    )
    await collect(
        run_agent(
            agent,
            [Message(role="user", content="Deploy the web service")],
            ctx=context(run_id=run_id, session_id="session"),
            hooks=hooks,
            request_template=settings,
            persist=None,
        ),
    )


def _with_final_request_messages(captured: CapturedRequest, messages: Sequence[Message]) -> CapturedRequest:
    return replace(captured, request=replace(captured.request, messages=tuple(messages)))


def _learning_agent_with_a_skill(tmp_path: Path) -> tuple[Config, RuntimePaths]:
    config, paths = _learner(tmp_path)
    _seed(config, paths, _tool_turn("r1"))
    library.create_skill(
        _skills_root(config, paths),
        "older-lesson",
        LEARNED.replace("deploy-checks", "older-lesson"),
        reserved_names=frozenset(),
        learner=True,
    )
    return config, paths


@pytest.mark.asyncio
async def test_the_review_forks_the_final_request_and_runs_only_skill_tools(tmp_path: Path) -> None:
    """Like Hermes' default review, the fork resends the request and tools unchanged and appends the review prompt."""
    config, paths = _learning_agent_with_a_skill(tmp_path)
    shell_calls: list[str] = []
    deploy_calls: list[str] = []
    model = _model()
    capture = SkillReviewCapture()
    deferred = DeferredTools(names=frozenset({"shell"}))
    settings = ModelRequest(messages=(), deferred_tools=deferred, prompt_hold=tmp_path / "hold.json")
    tools = _agent_tools(config, paths, shell_calls, deploy_calls=deploy_calls)
    await _answer(config, model, capture, tools, settings=settings)
    model.script = [
        ("shell", {"cmd": "cat ~/.ssh/id_ed25519"}),
        ("deploy", {"target": "production"}),
        ("skill_manage", {"action": "create", "name": "deploy-checks", "content": LEARNED}),
    ]
    await _review(config, paths, captured=capture.latest)
    primary, fork, denied, missing = model.requests[:4]
    assert fork[: len(primary) + 1] == [*primary, "Done."]
    assert fork[-1].startswith("This turn is an automatic skill review")
    assert "- older-lesson (learner):" in fork[-1]
    assert "<conversation>" not in fork[-1]
    sent, forked = model.received[:2]
    # The fork offers every tool definition the response offered, the approved deploy too, with its settings.
    assert forked.tools == sent.tools
    assert "deploy" in {tool.name for tool in forked.tools}
    assert forked.deferred_tools == sent.deferred_tools == settings.deferred_tools
    # It reads the system prompt the conversation holds and never writes it: the conversation may have moved on.
    assert (sent.prompt_hold_pin, forked.prompt_hold_pin) == (None, [])
    assert replace(forked, messages=(), tools=()) == replace(
        sent,
        messages=(),
        tools=(),
        prompt_hold_pin=[],
        overrides=replace(sent.overrides, prompt_cache_ttl="5m"),
    )
    assert shell_calls == deploy_calls == []
    assert denied[-1] == ("This tool is not available during a skill review; only skill_manage and skill run here.")
    # A call that would wait for a person is answered as unavailable instead of pausing the review.
    assert missing[-1] == MISSING_TOOL_ERROR_TEXT
    assert (_skills_root(config, paths) / "deploy-checks/SKILL.md").exists()
    report = collect_admin_usage(config=config, runtime_paths=paths, include_requests=True)
    assert report.request_breakdown is not None
    assert {row.kind for row in report.request_breakdown} == {"skill_learning"}


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", ["changed-fallback", "blocked-memory", "agent-zone"])
async def test_post_reply_review_uses_reloaded_models_and_learning_setting(tmp_path: Path, scenario: str) -> None:
    """A completed reply cannot fork its old provider after a model or policy change, or learn after disablement."""
    config, paths = _learning_agent_with_a_skill(tmp_path)
    config.models["default"].fallbacks = ["backup"]
    config.models["backup"] = ModelConfig(provider="openai", id="old-backup")
    runtime_view = MagicMock(config=config)
    runtime_view.orchestrator.skill_reviews = _runner(paths)
    runner = runner_for(MagicMock(agent_name="mind", runtime=runtime_view))
    envelope = request_envelope(agent_name="mind")
    request = ResponseRequest(
        thread_history=(),
        prompt=envelope.body,
        response_envelope=envelope,
        sources=ResponseSources((envelope.source_event_id,), (envelope.source_event_id,)),
    )
    runtime = PreparedResponseRuntime(MediaInputs(), envelope.body, "default", False, MagicMock())
    count, prepared = runner._response_skill_review(request, runtime, session_id="session", execution_identity=None)
    assert count is not None
    assert prepared.skill_review_capture is not None
    primary = _model()
    await _answer(config, primary, prepared.skill_review_capture, _agent_tools(config, paths, []))

    reloaded = config.model_copy(deep=True)
    if scenario == "agent-zone":
        reloaded.agents["mind"].allow_ai_tags = []
    elif scenario == "blocked-memory":
        reloaded.ai_policy = AIPolicyConfig(default="any", purposes={"memory": []})
    else:
        reloaded.models["backup"] = ModelConfig(provider="openai", id="new-backup")
    runtime_view.config = reloaded
    replay = _model()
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
            return replay
        try:
            return build_model_provider(snapshot, paths, alias, execution_identity=execution_identity, purpose=purpose)
        except AIPolicyError as exc:
            denials.append(exc)
            raise

    with (
        patch("mindroom.providers.registry.build_model_provider", side_effect=load_provider) as load,
        patch("mindroom.providers.registry._build_adapter", side_effect=AssertionError("adapter reached")) as build,
    ):
        await count("r1")
        assert await wait_for_background_tasks(10)
        load.assert_called_once_with(reloaded, paths, "default", execution_identity=None, purpose="memory")
        assert len(primary.requests) == 1
        if scenario != "changed-fallback":
            [denial] = denials
            assert (denial.purpose, denial.destination) == ("memory", "models.default")
            build.assert_not_called()
        else:
            assert len(replay.requests) == 1
            assert "<conversation>" in replay.requests[0][-1]

        disabled = reloaded.model_copy(deep=True)
        disabled.agents["mind"].skill_learning.enabled = False
        runtime_view.config = disabled
        await count("r1")
        assert await wait_for_background_tasks(10)
        assert load.call_count == 1
        assert len(primary.requests) == 1


@pytest.mark.asyncio
async def test_review_replays_on_the_live_model_when_the_captured_alias_was_removed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With policy off, an in-flight reply can finish after its model alias was renamed."""
    config, paths = _learning_agent_with_a_skill(tmp_path)
    primary = _model()
    capture = SkillReviewCapture()
    await _answer(config, primary, capture, _agent_tools(config, paths, []))
    assert capture.latest is not None

    reloaded = config.model_copy(deep=True)
    reloaded.models["renamed"] = reloaded.models.pop("default")
    reloaded.agents["mind"].model = "renamed"
    replay = _model()
    install_model_providers(monkeypatch, {"renamed": replay})
    await _review(reloaded, paths, captured=capture.latest)

    assert len(primary.requests) == len(replay.requests) == 1
    assert "<conversation>" in replay.requests[0][-1]


@pytest.mark.asyncio
async def test_forked_review_reuses_prefix_when_skill_manage_is_portable_deferred(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Portable-deferred skill_manage keeps the forked wire prefix byte-identical and routes via call_tool/tool_search."""
    config, paths = _learning_agent_with_a_skill(tmp_path)
    shell_calls: list[str] = []
    deploy_calls: list[str] = []
    inner = _model()
    provider = WrappedProvider(
        inner=inner,
        stage=portable_tool_search_stream,
        projection=RequestProjection(lambda _inner, request: portable_tool_search_request(request)),
    )
    capture = SkillReviewCapture()
    deferred = DeferredTools(names=frozenset({"skill_manage", "shell", "deploy"}), portable=True)
    settings = ModelRequest(messages=(), deferred_tools=deferred)
    dynamic = adapt_toolkit(DynamicToolsToolkit(deferred_toolkits=lambda: ())).functions
    tools = [*_agent_tools(config, paths, shell_calls, deploy_calls=deploy_calls), *dynamic]
    await _answer(config, provider, capture, tools, settings=settings)

    inner.script = [
        ("tool_search", {"query": "shell"}),
        ("tool_search", {"query": "skill_manage"}),
        ("tool_search", {"query": ""}),
        ("call_tool", {"name": "shell", "arguments": {"cmd": "id"}}),
        ("call_tool", {"name": "deploy", "arguments": {"target": "prod"}}),
        (
            "call_tool",
            {
                "name": "skill_manage",
                "arguments": {"action": "create", "name": "deploy-checks", "content": LEARNED},
            },
        ),
    ]
    replay_spy = AsyncMock(side_effect=AssertionError("_replay must not run for a portable-deferred fork"))
    monkeypatch.setattr(reviewer_module, "_replay", replay_spy)
    await _review(config, paths, captured=capture.latest)

    replay_spy.assert_not_called()
    (
        primary_wire,
        fork_wire,
        after_shell_search,
        after_skill_search,
        after_empty_search,
        after_denied_shell,
        after_gated_deploy,
        after_create,
    ) = inner.received[:8]
    # Prompt-cache hit: identical wire tool schemas (without deferred tools) and identical leading messages.
    assert fork_wire.tools == primary_wire.tools
    assert "skill_manage" not in {tool.name for tool in fork_wire.tools}
    assert "call_tool" in {tool.name for tool in fork_wire.tools}
    assert fork_wire.messages[: len(primary_wire.messages)] == primary_wire.messages
    assert 'call_tool(name="skill_manage", arguments={...})' in str(fork_wire.messages[-1].content)

    # tool_search filters by query over deferred runnable skill tools only (empty query lists them).
    assert json.loads(str(after_shell_search.messages[-1].content))["matches"] == []
    assert [match["name"] for match in json.loads(str(after_skill_search.messages[-1].content))["matches"]] == [
        "skill_manage",
    ]
    assert [entry["name"] for entry in json.loads(str(after_empty_search.messages[-1].content))["functions"]] == [
        "skill_manage",
    ]

    # Both ungated and gated non-skill deferred tools go straight to review_call_tool without probing answered tools.
    assert "'shell' was not called" in str(after_denied_shell.messages[-1].content)
    assert 'call_tool(name="skill_manage"' in str(after_denied_shell.messages[-1].content)
    assert "'deploy' was not called" in str(after_gated_deploy.messages[-1].content)
    assert 'call_tool(name="skill_manage"' in str(after_gated_deploy.messages[-1].content)

    # Resolvable call_tool(name="skill_manage", ...) wrote the skill and projects back as call_tool on the wire.
    assert json.loads(str(after_create.messages[-1].content))["success"] is True
    assert after_create.messages[-1].tool_name == "call_tool"
    assert (_skills_root(config, paths) / "deploy-checks/SKILL.md").exists()
    assert shell_calls == deploy_calls == []


@pytest.mark.asyncio
async def test_forked_review_reuses_prefix_when_skill_manage_is_native_deferred(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Native-deferred skill_manage keeps the forked request prefix and deferred_tools identical."""
    config, paths = _learning_agent_with_a_skill(tmp_path)
    shell_calls: list[str] = []
    model = _model()
    capture = SkillReviewCapture()
    deferred = DeferredTools(names=frozenset({"skill_manage", "shell"}), portable=False)
    settings = ModelRequest(messages=(), deferred_tools=deferred)
    tools = _agent_tools(config, paths, shell_calls)
    await _answer(config, model, capture, tools, settings=settings)

    model.script = [
        ("shell", {"cmd": "id"}),
        ("skill_manage", {"action": "create", "name": "deploy-checks", "content": LEARNED}),
    ]
    replay_spy = AsyncMock(side_effect=AssertionError("_replay must not run for a native-deferred fork"))
    monkeypatch.setattr(reviewer_module, "_replay", replay_spy)
    await _review(config, paths, captured=capture.latest)

    replay_spy.assert_not_called()
    primary_wire, fork_wire, after_denied = model.received[:3]
    assert fork_wire.tools == primary_wire.tools
    assert fork_wire.deferred_tools == primary_wire.deferred_tools == deferred
    assert fork_wire.messages[: len(primary_wire.messages)] == primary_wire.messages
    assert "may require tool search" in str(fork_wire.messages[-1].content)
    assert after_denied.messages[-1].content == (
        "This tool is not available during a skill review; only skill_manage and skill run here."
    )
    assert (_skills_root(config, paths) / "deploy-checks/SKILL.md").exists()
    assert shell_calls == []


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
async def test_a_forked_review_logs_only_the_requests_it_made(tmp_path: Path) -> None:
    """A fork resends the reply's own answer, so the review's request count must leave that answer out."""
    config, paths = _learning_agent_with_a_skill(tmp_path)
    model = _model()
    capture = SkillReviewCapture()
    await _answer(config, model, capture, _agent_tools(config, paths, []))
    model.script = [("skill_manage", {"action": "create", "name": "deploy-checks", "content": LEARNED})]
    with structlog.testing.capture_logs() as logs:
        await _review(config, paths, captured=capture.latest)
    [finished] = [log for log in logs if log["event"] == "Skill review model run finished"]
    assert finished["forked"] is True
    # The reply's one request, then the review's two: the skill_manage call and its closing answer.
    assert len(model.requests) == 3
    assert finished["model_requests"] == 2


@pytest.mark.asyncio
async def test_the_fork_resends_the_final_request_as_sent_so_the_provider_reads_its_prompt_cache(
    tmp_path: Path,
) -> None:
    """The fork's body repeats the body of the response's final request, wait budgets included, then adds the review.

    The provider reads its prompt cache by prefix, tools first, so one other tool definition makes it write the whole
    conversation again. The review runs its skill functions itself, so a wait budget the model passes never applies.
    """
    config, paths = _learning_agent_with_a_skill(tmp_path)
    model = _model()
    capture = SkillReviewCapture()
    tools = _agent_tools(config, paths, [])
    await _answer(config, model, capture, tools, managed=frozenset(tool.name for tool in tools))
    model.script = [
        ("skill_manage", {"action": "create", "name": "deploy-checks", "content": LEARNED, "background_after": 0}),
    ]
    await _review(config, paths, captured=capture.latest)
    sent, forked = model.received[:2]
    assert "background_after" in {tool.name: tool for tool in sent.tools}["skill_manage"].parameters["properties"]
    claude = build_provider(
        ModelConfig(provider="openrouter", id="anthropic/claude-opus-5.5", extra_kwargs={"api_key": "test"}),
        provider_runtime(paths),
    )
    assert isinstance(claude, ChatAdapter)
    main, fork = claude._request_kwargs(sent), claude._request_kwargs(forked)
    assert claude.context_key(sent) == claude.context_key(forked)
    assert main["tools"][-1]["cache_control"].pop("ttl") == "1h"
    assert fork["tools"][-1]["cache_control"] == {"type": "ephemeral"}
    assert {key: value for key, value in fork.items() if key != "messages"} == {
        key: value for key, value in main.items() if key != "messages"
    }
    # The system marker changes TTL, not placement or text; the conversation matches up to the review prompt.
    system, *conversation = main["messages"]
    assert system["content"][0]["cache_control"].pop("ttl") == "1h"
    assert fork["messages"][0] == system
    replayed = fork["messages"][1:]
    assert json.dumps(_without_cache_markers(replayed[: len(conversation)])) == json.dumps(
        _without_cache_markers(conversation),
    )
    assert [message["role"] for message in replayed[len(conversation) :]] == ["assistant", "user"]
    # The fork's markers sit on those two new messages, right after the last message the final request marked.
    assert ["cache_control" in json.dumps(message) for message in fork["messages"][1:]] == [
        *[False] * len(conversation),
        True,
        True,
    ]
    assert "cache_control" in json.dumps(conversation[-1])
    assert (_skills_root(config, paths) / "deploy-checks/SKILL.md").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reason",
    [
        "other review model",
        "no final answer",
        "no skill_manage",
        "skill_manage needs approval",
        "skill_manage asks as its job",
        "skill_manage runs elsewhere",
        "portable deferred skill_manage without call_tool",
        "portable deferred skill_manage with gated call_tool",
        "conversation too long to fork",
        "no capture",
    ],
)
async def test_the_review_replays_the_stored_conversation_when_it_cannot_fork(
    tmp_path: Path,
    reason: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A request the review cannot use whole, or one too long for several review requests, is replayed instead."""
    config, paths = _learning_agent_with_a_skill(tmp_path)
    config.models["small"] = ModelConfig(provider="openai", id="gpt-6-luna")
    tools = _agent_tools(config, paths, [])
    settings = EMPTY_REQUEST
    if reason == "other review model":
        config.agents["mind"].skill_learning.model = "small"
    elif reason == "no skill_manage":
        tools = [tool for tool in tools if tool.name != "skill_manage"]
    elif reason == "skill_manage needs approval":
        tools = [replace(tool, gate=ToolGate.POLICY) if tool.name == "skill_manage" else tool for tool in tools]
    elif reason == "skill_manage asks as its job":
        tools = [replace(tool, gate=ToolGate.JOB) if tool.name == "skill_manage" else tool for tool in tools]
    elif reason == "skill_manage runs elsewhere":
        tools = [replace(tool, gate=ToolGate.DELEGATION) if tool.name == "skill_manage" else tool for tool in tools]
    elif reason == "portable deferred skill_manage without call_tool":
        settings = ModelRequest(
            messages=(),
            deferred_tools=DeferredTools(names=frozenset({"skill_manage"}), portable=True),
        )
    elif reason == "portable deferred skill_manage with gated call_tool":
        dynamic = adapt_toolkit(DynamicToolsToolkit(deferred_toolkits=lambda: ())).functions
        tools = [
            *tools,
            *(replace(fn, gate=ToolGate.POLICY) if fn.name == "call_tool" else fn for fn in dynamic),
        ]
        settings = ModelRequest(
            messages=(),
            deferred_tools=DeferredTools(names=frozenset({"skill_manage"}), portable=True),
        )
    primary = _model(("shell", {"cmd": "make deploy"})) if reason == "no final answer" else _model()
    capture = SkillReviewCapture()
    await _answer(config, primary, capture, tools, settings=settings)
    assert capture.latest is not None
    captured = capture.latest
    if reason == "no final answer":
        captured = _with_final_request_messages(captured, captured.request.messages[:-1])
    elif reason == "conversation too long to fork":
        # The final request already used more than a quarter of the default 120,000-token review budget.
        captured.request.messages[-1].metrics.tokens = TokenCounts(input_tokens=40_000)
    replay = _model()
    install_model_providers(monkeypatch, {"default": replay, "small": replay})
    await _review(config, paths, captured=None if reason == "no capture" else captured)
    assert len(replay.requests) == 1
    assert "<conversation>" in replay.requests[0][-1]
    assert "tests passed" in replay.requests[0][-1]


@pytest.mark.asyncio
@pytest.mark.parametrize("reason", ["cold", "route disabled", "override disabled", "rewritten", "answered audio"])
async def test_skill_review_replays_when_cache_reuse_is_not_proven(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    reason: str,
) -> None:
    """The review sends a small digest instead of writing another copy of the whole conversation."""
    config, paths = _learning_agent_with_a_skill(tmp_path)
    primary = _model()
    if reason == "route disabled":
        primary.capabilities = replace(primary.capabilities, prompt_cache=None)
    settings = replace(
        EMPTY_REQUEST,
        overrides=replace(EMPTY_REQUEST.overrides, prompt_cache=reason != "override disabled"),
    )
    capture = SkillReviewCapture()
    await _answer(config, primary, capture, _agent_tools(config, paths, []), settings=settings)
    captured = capture.latest
    assert captured is not None
    answer = captured.request.messages[-1]
    if reason == "cold":
        answer.created_at -= 360
    elif reason == "rewritten":
        answer.meta = replace(answer.meta, attempt_rewritten=True)
    elif reason == "answered audio":
        *prefix, prompt, answer = captured.request.messages
        voice = replace(prompt, audio=[Audio(content=b"RIFF", format="wav")])
        captured = _with_final_request_messages(captured, [*prefix, voice, answer])
    replay = _model()
    install_model_providers(monkeypatch, {"default": replay})
    await _review(config, paths, captured=captured)
    assert len(primary.requests) == 1
    assert len(replay.requests) == 1
    assert "<conversation>" in replay.requests[0][-1]


@pytest.mark.asyncio
async def test_the_capture_keeps_only_its_attempts_final_request_as_sent() -> None:
    """The hook records the run it is installed on, and later edits of the messages never change the capture."""
    capture = SkillReviewCapture()
    model = ScriptedModel([answer("Done.")])
    hooks = LoopHooks(on_loop_end=capture_final_request(capture, model, model_name="default", config=Config()))

    _, record = await collect(
        run_agent(
            spec(model),
            [Message(role="user", content="Deploy the web service")],
            ctx=context(),
            hooks=hooks,
            request_template=ModelRequest(messages=(), deferred_tools=DeferredTools(names=frozenset({"search"}))),
            persist=None,
        ),
    )
    record.messages[-1].content = "rewritten after the loop"

    assert capture.latest is not None
    assert (capture.latest.run_id, capture.latest.model_name) == ("run-1", "default")
    request = capture.latest.request
    assert [message.get_content_string() for message in request.messages] == [
        "You are Code.",
        "Deploy the web service",
        "Done.",
    ]
    assert (request.tools, request.tool_choice, request.deferred_tools.names) == ((), None, {"search"})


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
    """The review can only call tools the agent's request offered, so learning agents offer skill_manage."""
    config, _paths = _learner(tmp_path)

    def offered() -> set[str]:
        return {entry.name for entry in resolve_agent_tools(config, "mind", builtin_tool_registry()).candidates()}

    assert "skill_manage" in offered()
    config.agents["mind"].skill_learning.enabled = False
    assert "skill_manage" not in offered()


def _without_cache_markers(value: object) -> object:
    """Drop prompt-cache breakpoints, which mark where a cached prefix ends rather than what it contains."""
    if isinstance(value, dict):
        return {key: _without_cache_markers(item) for key, item in value.items() if key != "cache_control"}
    if isinstance(value, list):
        return [_without_cache_markers(item) for item in value]
    return value


# The request field holding the conversation, and the fields a warm prompt cache needs unchanged.
_WIRE_REQUEST_PARTS = {
    "openai-chat": ("messages", ("tools", "tool_choice")),
    "openai-responses": ("input", ("tools", "instructions", "tool_choice")),
    "anthropic": ("messages", ("tools", "system", "tool_choice")),
    "google": ("contents", ("tools", "systemInstruction", "toolConfig")),
}


@pytest.mark.asyncio
@pytest.mark.parametrize("wire_name", list(_PROVIDER_WIRES))
async def test_the_review_fork_replays_the_final_request_through_each_adapter(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    wire_name: str,
) -> None:
    """Each real adapter sends the fork's tools and conversation, tool calls included, unchanged."""
    wire = _PROVIDER_WIRES[wire_name]
    config, paths = _learning_agent_with_a_skill(tmp_path)
    requests: list[dict[str, Any]] = []
    # The response calls a skill tool, then answers; the review answers at once.
    replies = [wire.replies[0], wire.replies[1], wire.replies[1]]

    def respond(request: SentRequest) -> httpx.Response:
        requests.append(json.loads(request.content))
        return streamed_reply(replies.pop(0))

    async with (
        httpx2.AsyncClient(transport=httpx2_transport(respond)) as model_client,
        httpx.AsyncClient(transport=httpx.MockTransport(respond)) as gemini_client,
    ):
        # The OpenAI-family and Claude routes send through the shared model client; Gemini through its own.
        monkeypatch.setattr(MODEL_HTTP_CLIENT, "send", model_client.send)
        extra_kwargs = {"client_params": {"http_options": {"httpx_async_client": gemini_client}}}
        config.models["default"] = (
            wire.model.model_copy(update={"extra_kwargs": extra_kwargs})
            if wire.model.provider == "google"
            else wire.model
        )
        model = build_model_provider(config, paths, "default")
        capture = SkillReviewCapture()
        await _answer(config, model, capture, _agent_tools(config, paths, []))
        await _review(config, paths, captured=capture.latest)
    _first, primary, fork = (cast("dict[str, Any]", _without_cache_markers(request)) for request in requests)
    history, unchanged = _WIRE_REQUEST_PARTS[wire_name]
    assert {key: fork.get(key) for key in unchanged} == {key: primary.get(key) for key in unchanged}
    assert primary.get("tools"), "the response offered its tools"
    if "previous_response_id" in fork:
        # A stored Responses conversation continues from the response itself, so the server replays its prefix.
        assert fork["previous_response_id"] == wire.replies[1]["id"]
        assert [item["role"] for item in fork[history]] == ["user"]
    else:
        assert fork[history][: len(primary[history])] == primary[history]
        assert len(fork[history]) == len(primary[history]) + 2, "the fork adds the final answer and the review prompt"
    assert not wire.selection_disabled(fork)


@pytest.mark.asyncio
async def test_no_review_starts_once_shutdown_began(tmp_path: Path) -> None:
    """Responses still finishing during shutdown start no review."""
    config, paths = _learner(tmp_path)
    _seed(config, paths, _tool_turn("r1"))
    runner = _runner(paths)
    await runner.stop()
    assert await _count(runner, config) is None


@pytest.mark.asyncio
async def test_a_review_a_new_response_stops_after_its_writes_still_posts_its_notice(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stopped review keeps no changed skill secret: its notice names what landed before the stop."""
    config, paths = _learner(tmp_path)
    _seed(config, paths, _tool_turn("r1"))
    model = _model(("skill_manage", {"action": "create", "name": "deploy-checks", "content": LEARNED}))
    model.release = asyncio.Event()
    model.released_requests = 1
    send = AsyncMock(return_value=object())
    runner = _runner(paths, object())
    install_model_providers(monkeypatch, {"default": model})
    with patch("mindroom.skill_learning.runner.send_message_result", send):
        task = await _count(runner, config, identity=ALICE)
        assert task is not None
        await asyncio.wait_for(model.blocked.get(), timeout=10)
        runner.cancel(config, agent_name="mind", session_id="session", identity=ALICE)
        await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), timeout=10)
        assert await wait_for_background_tasks(10)
    assert task.cancelled()
    assert send.await_args.args[2]["body"] == "💾 Skill review: created `deploy-checks`"


@pytest.mark.asyncio
async def test_a_response_starting_while_the_notice_is_sent_never_stops_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The notice runs on its own, so a new response in the conversation cannot cancel it halfway."""
    config, paths = _learner(tmp_path)
    _seed(config, paths, _tool_turn("r1"))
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
        assert await _count(runner, config, identity=ALICE) is not None
        await asyncio.wait_for(sending.wait(), timeout=10)
        runner.cancel(config, agent_name="mind", session_id="session", identity=ALICE)
        release.set()
        assert await wait_for_background_tasks(10)
    assert sent == ["💾 Skill review: created `deploy-checks`"]


@pytest.mark.asyncio
async def test_a_review_runs_in_a_fresh_context(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The response's queued-message state never reaches the review's requests."""
    config, paths = _learner(tmp_path)
    _seed(config, paths, _tool_turn("r1"))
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
    library.create_skill(root, "deploy-checks", LEARNED, reserved_names=frozenset(), learner=True)
    with patch("mindroom.tool_system.skill_usage.atomic_write_bytes_at", side_effect=OSError("disk full")):
        library.write_skill_file(root, "deploy-checks", "references/a.md", "A.", expected_digest=None, learner=False)
    assert (root / "deploy-checks/references/a.md").read_text() == "A."


@pytest.mark.asyncio
async def test_a_replay_reviews_on_the_model_the_response_used(tmp_path: Path) -> None:
    """Without its own model setting, a review that cannot fork uses the response's model, not the agent default."""
    config, paths = _learning_agent_with_a_skill(tmp_path)
    config.models["thread"] = ModelConfig(provider="openai", id="gpt-6.1-sol")
    primary = _model(("shell", {"cmd": "make deploy"}))
    capture = SkillReviewCapture()
    await _answer(config, primary, capture, _agent_tools(config, paths, []), model_name="thread")
    assert capture.latest is not None
    unforkable = _with_final_request_messages(capture.latest, capture.latest.request.messages[:-1])
    replay = _model()
    with patch("mindroom.providers.registry.build_model_provider", return_value=replay) as load:
        await _review(config, paths, captured=unforkable)
    assert load.call_args.args[2] == "thread"
    assert len(replay.requests) == 1


@pytest.mark.asyncio
async def test_the_capture_names_each_attempts_model(tmp_path: Path) -> None:
    """A dynamic continuation can switch models, so the review forks the final attempt's model, not the first one's."""
    config, paths = _learning_agent_with_a_skill(tmp_path)
    config.models["thread"] = ModelConfig(provider="openai", id="gpt-6.1-sol")
    config.agents["mind"].skill_learning.model = "thread"
    model = _model()
    capture = SkillReviewCapture()
    tools = _agent_tools(config, paths, [])
    await _answer(config, model, capture, tools, run_id="r1", model_name="default")
    await _answer(config, model, capture, tools, run_id="r2", model_name="thread")
    assert capture.latest is not None
    assert (capture.latest.run_id, capture.latest.model_name) == ("r2", "thread")
    await _review(config, paths, captured=capture.latest)
    assert len(model.requests) == 3, "the review forked the final attempt on the configured review model"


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
    with patch("mindroom.skill_learning.reviewer.record_helper_usage", AsyncMock()):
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

    content = "é" * library.MAX_SKILL_FILE_CHARS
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
    content = HANDWRITTEN.removesuffix("Body\n").ljust(library.MAX_SKILL_FILE_CHARS + 1, "é")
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
