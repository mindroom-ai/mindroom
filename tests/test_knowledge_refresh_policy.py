"""Knowledge refresh scheduling, cooldowns, and policy enforcement across config snapshots."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast
from unittest.mock import AsyncMock, Mock

import pytest
from structlog.testing import capture_logs

import mindroom.knowledge.refresh_runner as refresh_runner_module
import mindroom.knowledge.refresh_scheduler as refresh_scheduler_module
from mindroom.ai_policy import AIPolicyError
from mindroom.config.agent import AgentConfig
from mindroom.config.ai_policy import AIPolicyConfig
from mindroom.config.knowledge import KnowledgeBaseConfig, KnowledgeGitConfig
from mindroom.config.main import Config
from mindroom.config.memory import MemorySearchConfig
from mindroom.config.models import ModelConfig
from mindroom.config.plugin import PluginEntryConfig
from mindroom.config.runtime import validate_config_with_runtime
from mindroom.knowledge import utils as knowledge_utils
from mindroom.knowledge.availability import KnowledgeAvailability
from mindroom.knowledge.file_memory_knowledge import resolve_agent_file_memory_knowledge, resolve_file_memory_knowledge
from mindroom.knowledge.index_metadata import Publication, RefreshStatus, save_publication
from mindroom.knowledge.indexing_config import storage_key_for_base
from mindroom.knowledge.refresh_policy import (
    agent_knowledge_refresh_allowed,
    ready_index_effective_availability,
    refresh_cooldown_key,
    refresh_trigger,
)
from mindroom.knowledge.refresh_runner import KnowledgeRefreshResult
from mindroom.knowledge.refresh_scheduler import KnowledgeRefreshScheduler
from mindroom.knowledge.registry import (
    PublishedIndexResolution,
    configured_knowledge_instances,
    index_availability,
    published_index_storage_path,
    refresh_target_for_published_index_key,
    resolve_published_index_key,
)
from mindroom.knowledge.watch import KnowledgeSourceWatcher
from mindroom.orchestrator import _MultiAgentOrchestrator
from mindroom.runtime_resolution import resolve_agent_storage, resolve_knowledge_binding
from mindroom.tool_system.worker_routing import build_requester_execution_identity, build_tool_execution_identity
from tests.knowledge_test_support import patch_vector_store, run_refresh_child_in_process  # noqa: F401
from tests.runtime_fixture_helpers import bind_runtime_paths, test_runtime_paths

if TYPE_CHECKING:
    from typing import Literal

    from mindroom.config.ai_policy import AIPurpose
    from mindroom.constants import RuntimePaths
    from mindroom.knowledge.index_reader import PublishedIndexReader

_WALL_NOW = datetime(2026, 7, 1, 12, 0, 0, tzinfo=UTC)
#: How long ago a test publication was published, unless a test says otherwise: long enough for any poll to be due.
_PUBLISHED_AGE = timedelta(days=365)


def _config(
    tmp_path: Path,
    *,
    git: KnowledgeGitConfig | None = None,
    poll_interval_seconds: int | None = None,
) -> Config:
    docs_path = tmp_path / "docs"
    docs_path.mkdir(exist_ok=True)
    return bind_runtime_paths(
        Config(
            agents={"helper": AgentConfig(display_name="Helper", knowledge_bases=["docs"])},
            knowledge_bases={
                "docs": KnowledgeBaseConfig(path=str(docs_path), git=git, poll_interval_seconds=poll_interval_seconds),
            },
        ),
        test_runtime_paths(tmp_path),
    )


def _resolution(
    config: Config,
    runtime_paths: RuntimePaths,
    *,
    availability: KnowledgeAvailability,
    schedule_refresh_on_access: bool = False,
    last_refresh_age: timedelta | None = None,
    published_age: timedelta = _PUBLISHED_AGE,
    last_error: str | None = None,
) -> PublishedIndexResolution:
    key = resolve_published_index_key("docs", config=config, runtime_paths=runtime_paths)
    publication = Publication(
        settings=key.indexing_settings,
        collection="docs_collection",
        indexed_count=1,
        source_signature="docs-signature",
        published_revision=None,
        last_published_at=(_WALL_NOW - published_age).isoformat(),
    )
    status = RefreshStatus(
        last_error=last_error,
        last_refresh_at=None if last_refresh_age is None else (_WALL_NOW - last_refresh_age).isoformat(),
    )
    return PublishedIndexResolution(
        key=key,
        reader=cast("PublishedIndexReader", object()),
        publication=publication,
        status=status,
        availability=availability,
        schedule_refresh_on_access=schedule_refresh_on_access,
    )


@pytest.fixture
def scheduler_clock(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Drive the scheduler's cooldown clock by hand; only the scheduler module sees it, never the event loop."""
    clock = [0.0]
    monkeypatch.setattr(refresh_scheduler_module, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    return clock


@pytest.fixture
def idle_refreshes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace every refresh child with one that runs until the scheduler shuts down."""

    async def _refresh(_base_id: str, **_kwargs: object) -> KnowledgeRefreshResult:
        await asyncio.Event().wait()
        raise AssertionError

    monkeypatch.setattr(refresh_runner_module, "refresh_knowledge_binding_in_subprocess", _refresh)


def _schedule_after_cooldown(
    scheduler: KnowledgeRefreshScheduler,
    lookup: PublishedIndexResolution,
    config: Config,
    runtime_paths: RuntimePaths,
) -> bool:
    """Schedule the lookup's refresh as a turn does, under the default 300-second cooldown."""
    return scheduler.schedule_refresh_after_cooldown(
        "docs",
        config=config,
        runtime_paths=runtime_paths,
        execution_identity=None,
        cooldown_key=refresh_cooldown_key(lookup, config, runtime_paths, lookup.availability),
        cooldown_seconds=300.0,
    )


def test_ready_index_without_on_access_refresh_wants_nothing(tmp_path: Path) -> None:
    """A READY index not due for an on-access refresh wants nothing, before the caller builds its cooldown key."""
    config = _config(tmp_path)
    runtime_paths = test_runtime_paths(tmp_path)
    lookup = _resolution(config, runtime_paths, availability=KnowledgeAvailability.READY)

    assert (
        refresh_trigger(
            lookup=lookup,
            availability=KnowledgeAvailability.READY,
            config=config,
            wall_now=_WALL_NOW,
        )
        is None
    )


def test_ready_index_due_for_on_access_refresh_reports_stale_while_refreshing(tmp_path: Path) -> None:
    """A due on-access refresh downgrades the turn's view of a READY index to STALE."""
    config = _config(tmp_path)
    runtime_paths = test_runtime_paths(tmp_path)
    lookup = _resolution(
        config,
        runtime_paths,
        availability=KnowledgeAvailability.READY,
        schedule_refresh_on_access=True,
    )

    trigger = refresh_trigger(
        lookup=lookup,
        availability=KnowledgeAvailability.READY,
        config=config,
        wall_now=_WALL_NOW,
    )
    assert trigger is not None
    assert trigger.availability_while_refreshing is KnowledgeAvailability.STALE
    assert trigger.cooldown_seconds == 300.0


@pytest.mark.parametrize(
    "availability",
    [
        KnowledgeAvailability.INITIALIZING,
        KnowledgeAvailability.STALE,
        KnowledgeAvailability.CONFIG_MISMATCH,
        KnowledgeAvailability.REFRESH_FAILED,
    ],
)
def test_unusable_index_wants_a_refresh_without_changing_availability(
    tmp_path: Path,
    availability: KnowledgeAvailability,
) -> None:
    """Every non-READY availability warrants a refresh and is reported to the turn unchanged."""
    config = _config(tmp_path)
    runtime_paths = test_runtime_paths(tmp_path)
    lookup = _resolution(config, runtime_paths, availability=availability)

    trigger = refresh_trigger(lookup=lookup, availability=availability, config=config, wall_now=_WALL_NOW)
    assert trigger is not None
    assert trigger.availability_while_refreshing is availability
    assert trigger.cooldown_seconds == 300.0


@pytest.mark.parametrize(
    ("age_seconds", "expected_due"),
    [(59, False), (60, True), (61, True)],
)
def test_git_poll_interval_boundary_is_exact(tmp_path: Path, age_seconds: int, expected_due: bool) -> None:
    """The poll interval fires exactly at its boundary, not a second early or late."""
    config = _config(tmp_path, git=KnowledgeGitConfig(repo_url="https://example.com/x.git", poll_interval_seconds=60))
    runtime_paths = test_runtime_paths(tmp_path)
    lookup = _resolution(
        config,
        runtime_paths,
        availability=KnowledgeAvailability.READY,
        schedule_refresh_on_access=True,
        last_refresh_age=timedelta(seconds=age_seconds),
    )

    trigger = refresh_trigger(
        lookup=lookup,
        availability=KnowledgeAvailability.READY,
        config=config,
        wall_now=_WALL_NOW,
    )
    assert (trigger is not None) is expected_due
    effective = ready_index_effective_availability(lookup, config, wall_now=_WALL_NOW)
    assert (effective is KnowledgeAvailability.STALE) is expected_due


@pytest.mark.parametrize(
    ("age_seconds", "expected_due"),
    [(59, False), (60, True), (61, True)],
)
def test_local_poll_interval_boundary_is_exact(tmp_path: Path, age_seconds: int, expected_due: bool) -> None:
    """A local base with a poll interval turns STALE exactly at its boundary, like a Git base."""
    config = _config(tmp_path, poll_interval_seconds=60)
    runtime_paths = test_runtime_paths(tmp_path)
    lookup = _resolution(
        config,
        runtime_paths,
        availability=KnowledgeAvailability.READY,
        schedule_refresh_on_access=True,
        last_refresh_age=timedelta(seconds=age_seconds),
    )

    effective = ready_index_effective_availability(lookup, config, wall_now=_WALL_NOW)
    assert (effective is KnowledgeAvailability.STALE) is expected_due


@pytest.mark.parametrize(
    ("age_seconds", "expected_due"),
    [(59, False), (60, True)],
)
def test_poll_age_falls_back_to_the_publication_time(tmp_path: Path, age_seconds: int, expected_due: bool) -> None:
    """A base no refresh has finished for since it published ages from its publication instead."""
    config = _config(tmp_path, poll_interval_seconds=60)
    runtime_paths = test_runtime_paths(tmp_path)
    lookup = _resolution(
        config,
        runtime_paths,
        availability=KnowledgeAvailability.READY,
        schedule_refresh_on_access=True,
        published_age=timedelta(seconds=age_seconds),
    )

    effective = ready_index_effective_availability(lookup, config, wall_now=_WALL_NOW)
    assert (effective is KnowledgeAvailability.STALE) is expected_due


def test_local_base_without_poll_interval_stays_ready(tmp_path: Path) -> None:
    """A local base that sets no poll interval never turns STALE from age alone."""
    config = _config(tmp_path)
    runtime_paths = test_runtime_paths(tmp_path)
    lookup = _resolution(
        config,
        runtime_paths,
        availability=KnowledgeAvailability.READY,
        schedule_refresh_on_access=True,
        last_refresh_age=timedelta(days=30),
    )

    assert ready_index_effective_availability(lookup, config, wall_now=_WALL_NOW) is KnowledgeAvailability.READY


def test_git_poll_interval_replaces_the_default_cooldown(tmp_path: Path) -> None:
    """A Git-backed base throttles on-access refreshes at its own poll interval."""
    config = _config(tmp_path, git=KnowledgeGitConfig(repo_url="https://example.com/x.git", poll_interval_seconds=60))
    runtime_paths = test_runtime_paths(tmp_path)
    lookup = _resolution(
        config,
        runtime_paths,
        availability=KnowledgeAvailability.READY,
        schedule_refresh_on_access=True,
        last_refresh_age=timedelta(seconds=600),
    )

    trigger = refresh_trigger(
        lookup=lookup,
        availability=KnowledgeAvailability.READY,
        config=config,
        wall_now=_WALL_NOW,
    )
    assert trigger is not None
    assert trigger.cooldown_seconds == 60.0


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
async def test_cold_requester_private_knowledge_does_not_schedule_a_cloud_refresh(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    use_async: bool,
) -> None:
    """Neither agent resolution path may schedule cloud indexing of requester-owned files."""
    paths = test_runtime_paths(tmp_path)
    config = bind_runtime_paths(
        Config.model_validate(
            {
                "agents": {
                    "helper": {
                        "display_name": "Helper",
                        "allow_ai_tags": ["local"],
                        "private": {"per": "user", "knowledge": {"path": "docs"}},
                    },
                },
                "memory": {"backend": "none", "embedder": {"provider": "openai", "tags": ["cloud"]}},
            },
        ),
        paths,
    )
    base_id = config.resolve_agent("helper").policy.private_knowledge_base_id
    assert base_id is not None
    identity = build_tool_execution_identity(
        channel="matrix",
        agent_name="helper",
        runtime_paths=paths,
        requester_id="@alice:example.org",
        room_id="!room:example.org",
        thread_id=None,
        resolved_thread_id=None,
        session_id="!room:example.org",
    )
    root = resolve_knowledge_binding(base_id, config, paths, identity, create=True).knowledge_path
    root.mkdir(parents=True, exist_ok=True)
    (root / "note.md").write_text("Requester-only notes", encoding="utf-8")
    schedule = Mock(return_value=True)
    monkeypatch.setattr(KnowledgeRefreshScheduler, "schedule_refresh_after_cooldown", schedule)
    scheduler = KnowledgeRefreshScheduler()

    resolution = (
        await knowledge_utils.resolve_agent_knowledge_access_async("helper", config, paths, scheduler, identity)
        if use_async
        else knowledge_utils._resolve_agent_knowledge_access("helper", config, paths, scheduler, identity)
    )

    assert resolution.unavailable[base_id].availability is KnowledgeAvailability.INITIALIZING
    schedule.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["private", "file-memory"])
@pytest.mark.parametrize("allow_cloud", [False, True], ids=["deny-cloud", "allow-cloud"])
async def test_startup_chroma_refreshes_respect_agent_destination_policy(
    tmp_path: Path,
    kind: str,
    allow_cloud: bool,
) -> None:
    """A detected old private or file-memory index cannot bypass the agent's routes on startup."""
    paths = test_runtime_paths(tmp_path)
    config = bind_runtime_paths(
        Config.model_validate(
            {
                "agents": {
                    "agent_a": {
                        "display_name": "Agent A",
                        "allow_ai_tags": ["local", "cloud"] if allow_cloud else ["local"],
                        "private": {"per": "user", "knowledge": {"path": "docs"}},
                    },
                },
                "memory": {
                    "backend": "file",
                    "search": {"mode": "semantic"},
                    "embedder": {"provider": "openai", "tags": ["cloud"]},
                },
            },
        ),
        paths,
    )
    identity = build_requester_execution_identity(
        agent_name="agent_a",
        runtime_paths=paths,
        requester_id="@owner:example.org",
    )
    base_id = config.resolve_agent("agent_a").policy.private_knowledge_base_id
    assert base_id is not None
    key = resolve_published_index_key(
        base_id,
        config=config,
        runtime_paths=paths,
        execution_identity=identity,
        create=True,
    )
    if kind == "private":
        state_root = resolve_agent_storage("agent_a", config, paths, identity).state_root
        legacy = (
            state_root
            / "knowledge_db"
            / storage_key_for_base(base_id, Path(key.knowledge_path))
            / "indexing_settings.json"
        )
        legacy.parent.mkdir(parents=True)
        legacy.write_bytes(b"untrusted legacy settings")
    else:
        memory = resolve_agent_file_memory_knowledge("agent_a", config, paths, identity)
        assert memory is not None
        base_id = memory.base_id
        key = resolve_published_index_key(
            base_id,
            config=memory.config,
            runtime_paths=paths,
            execution_identity=identity,
        )
        save_publication(
            published_index_storage_path(key),
            Publication(
                settings=replace(key.indexing_settings, vector_store=""),
                collection="legacy",
                indexed_count=1,
                source_signature="legacy",
                published_revision=None,
                last_published_at=_WALL_NOW.isoformat(),
            ),
        )

    scheduler = Mock(spec=KnowledgeRefreshScheduler)
    scheduler.is_refreshing.return_value = False
    with capture_logs() as logs:
        await KnowledgeSourceWatcher(scheduler, paths).schedule_chroma_migrations(config)

    warnings = [
        log for log in logs if log["event"] == "Legacy Chroma refresh blocked by the agent's AI destination policy"
    ]
    if allow_cloud:
        assert [call.args[0] for call in scheduler.schedule_refresh.call_args_list] == [base_id]
        assert not warnings
    else:
        scheduler.schedule_refresh.assert_not_called()
        assert [(log["agent"], log["base_id"], log["log_level"]) for log in warnings] == [
            ("agent_a", base_id, "warning"),
        ]


@pytest.mark.parametrize("fallback_tag", ["local", "cloud"])
def test_agent_knowledge_refresh_policy_checks_chunk_context_fallbacks(tmp_path: Path, fallback_tag: str) -> None:
    """A local context model is not sufficient if its fallback could send text elsewhere."""
    config = Config.model_validate(
        {
            "agents": {"agent_a": {"display_name": "Agent A", "allow_ai_tags": ["local"]}},
            "models": {
                "default": {"provider": "openai", "id": "test-primary", "tags": ["local"], "fallbacks": ["fallback"]},
                "fallback": {"provider": "openai", "id": "test-fallback", "tags": [fallback_tag]},
            },
            "knowledge_bases": {"docs": {"path": str(tmp_path), "chunk_context_model": "default"}},
            "memory": {"embedder": {"provider": "openai", "tags": ["local"]}},
        },
    )
    assert agent_knowledge_refresh_allowed("agent_a", config, "docs") == (fallback_tag == "local")


def test_configured_knowledge_startup_discovery_skips_a_broken_base(tmp_path: Path) -> None:
    """One unexpected enumeration error must not suppress discovery for the other bases."""
    broken = KnowledgeBaseConfig(path="broken")
    healthy = KnowledgeBaseConfig(path="healthy")
    config = Config(knowledge_bases={"broken": broken, "healthy": healthy})

    def include(base: KnowledgeBaseConfig) -> bool:
        if base == broken:
            raise RuntimeError
        return True

    with capture_logs() as logs:
        assert list(configured_knowledge_instances(config, test_runtime_paths(tmp_path), include=include)) == [
            ("healthy", None),
        ]
    assert logs[0]["log_level"] == "warning"
    assert logs[0]["base_id"] == "broken"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("change", "policy_active", "veto"),
    [
        ("speech", True, False),
        ("embedding", False, True),
        ("embedder", True, True),
        ("embedder", False, False),
        ("context", True, False),
        ("context", False, False),
    ],
)
async def test_call_memory_refresh_during_reload_teardown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    change: Literal["speech", "embedding", "embedder", "context"],
    policy_active: bool,
    veto: bool,
) -> None:
    """Only changes to embeddings under an active policy can veto the file-memory overlay."""
    published = _config(tmp_path)
    if policy_active:
        published.ai_policy = AIPolicyConfig(default=["trusted"])
        published.memory.embedder.tags = ["trusted"]
    published.knowledge_bases["docs"].chunk_context_model = "default"
    published.models["other"] = ModelConfig(provider="openai", id="other-context-model")
    incoming = published.model_copy(deep=True)
    if change == "embedder":
        incoming.memory.embedder.config.model = "text-embedding-3-large"
    elif change == "context":
        incoming.knowledge_bases["docs"].chunk_context_model = "other"
    else:
        incoming.ai_policy = AIPolicyConfig(
            default=published.ai_policy.default if published.ai_policy is not None else "any",
            purposes={change: []},
        )
    paths = test_runtime_paths(tmp_path)
    runtime = _MultiAgentOrchestrator(paths, config=published)
    overlay = resolve_file_memory_knowledge(
        scope_user_id="helper",
        root=tmp_path,
        config=published,
        search_config=MemorySearchConfig(mode="semantic", include=["calls/*.md"]),
    )
    ready = KnowledgeRefreshResult(1, True, KnowledgeAvailability.READY)
    refresh = AsyncMock(return_value=ready)
    monkeypatch.setattr(refresh_runner_module, "refresh_knowledge_binding_in_subprocess", refresh)
    scheduler = runtime.knowledge_refresh_scheduler
    with runtime._use_incoming_reload_config(incoming):
        if veto:
            with pytest.raises(AIPolicyError, match="AI destinations or policy changed"):
                await scheduler.refresh_now(overlay.base_id, config=overlay.config, runtime_paths=paths)
            refresh.assert_not_awaited()
        else:
            assert await scheduler.refresh_now(overlay.base_id, config=overlay.config, runtime_paths=paths) is ready
            refresh.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("stale_semantic", [False, True])
async def test_files_refresh_ignores_embedding_policy_during_reload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stale_semantic: bool,
) -> None:
    """A files refresh skips the teardown veto, but a queued semantic refresh does not."""
    published = _config(tmp_path, git=KnowledgeGitConfig(repo_url="https://example.com/docs.git"))
    published.knowledge_bases["docs"].mode = "files"
    saved = published
    if stale_semantic:
        saved = published.model_copy(deep=True)
        saved.knowledge_bases["docs"].mode = "semantic"
    incoming = published.model_copy(update={"ai_policy": AIPolicyConfig(default="any", purposes={"embedding": []})})
    paths = test_runtime_paths(tmp_path)
    runtime = _MultiAgentOrchestrator(paths, config=published)
    ready = KnowledgeRefreshResult(0, True, KnowledgeAvailability.READY)
    refresh = AsyncMock(return_value=ready)
    monkeypatch.setattr(refresh_runner_module, "refresh_knowledge_binding_in_subprocess", refresh)

    scheduler = runtime.knowledge_refresh_scheduler
    with runtime._use_incoming_reload_config(incoming):
        if stale_semantic:
            with pytest.raises(AIPolicyError, match="AI destinations or policy changed"):
                await scheduler.refresh_now("docs", config=saved, runtime_paths=paths)
            refresh.assert_not_awaited()
        else:
            assert await scheduler.refresh_now("docs", config=saved, runtime_paths=paths) is ready
            refresh.assert_awaited_once()
            assert refresh.await_args.kwargs["config"] is published


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["memory", "model", "fallback"])
async def test_teardown_vetoes_changed_chunk_context_routes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    """Contextual retrieval uses the memory purpose and can send chunks to the model's fallbacks."""
    published = _config(tmp_path)
    published.ai_policy = AIPolicyConfig(default=["trusted"])
    published.memory.embedder.tags = ["trusted"]
    published.knowledge_bases["docs"].chunk_context_model = "default"
    published.models["default"].tags = ["trusted"]
    published.models["default"].fallbacks = ["backup"]
    published.models["backup"] = ModelConfig(provider="openai", id="context-backup", tags=["trusted"])
    incoming = published.model_copy(deep=True)
    if change == "memory":
        incoming.ai_policy = AIPolicyConfig(default=["trusted"], purposes={"memory": []})
    elif change == "model":
        incoming.knowledge_bases["docs"].chunk_context_model = "backup"
    else:
        incoming.models["backup"].id = "next-context-backup"

    paths = test_runtime_paths(tmp_path)
    runtime = _MultiAgentOrchestrator(paths, config=published)
    refresh = AsyncMock()
    monkeypatch.setattr(refresh_runner_module, "refresh_knowledge_binding_in_subprocess", refresh)
    with (
        runtime._use_incoming_reload_config(incoming),
        pytest.raises(AIPolicyError, match="AI destinations or policy changed"),
    ):
        await runtime.knowledge_refresh_scheduler.refresh_now("docs", config=published, runtime_paths=paths)
    refresh.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["policy", "tags", "removed-policy", "removed-tags"])
async def test_queued_refreshes_use_published_policy_and_keep_runtime_overlay(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    """A queued refresh cannot run after trust changes, including for overlays and removed bases."""
    original = published = _config(tmp_path)
    original.ai_policy = AIPolicyConfig(default=["trusted"])
    original.memory.embedder.tags = ["trusted"]
    original.memory.embedder.provider = "ollama"
    original.memory.embedder.config.host = "https://embedder.example.test"
    paths = test_runtime_paths(tmp_path)
    scheduler = KnowledgeRefreshScheduler(config_provider=lambda: published)
    overlay = KnowledgeBaseConfig(path=str(tmp_path / "workspace"))
    with_overlay = original.with_runtime_knowledge_base_overlay("memory", overlay)
    started = asyncio.Event()
    finish = asyncio.Event()

    async def refresh(
        base_id: str,
        *,
        config: Config,
        **_kwargs: object,
    ) -> KnowledgeRefreshResult:
        assert not started.is_set(), "Queued refresh reached the runner after a snapshot disagreement"
        assert base_id == "memory"
        assert config.runtime_knowledge_base_overlay(base_id) is overlay
        assert config.ai_policy is original.ai_policy
        started.set()
        await finish.wait()
        return KnowledgeRefreshResult(0, False, KnowledgeAvailability.REFRESH_FAILED)

    monkeypatch.setattr(refresh_runner_module, "refresh_knowledge_binding_in_subprocess", refresh)
    try:
        scheduler.schedule_refresh("memory", config=with_overlay, runtime_paths=paths)
        await asyncio.wait_for(started.wait(), timeout=5)
        memory = asyncio.create_task(scheduler.refresh_now("memory", config=with_overlay, runtime_paths=paths))
        docs = asyncio.create_task(scheduler.refresh_now("docs", config=original, runtime_paths=paths))
        # Let the callers submit their requests and the new task wait on the occupied slot.
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        published = original.model_copy(deep=True)
        if change.endswith("tags"):
            published.memory.embedder.tags = []
        else:
            published.ai_policy = AIPolicyConfig(default=[])
        if change.startswith("removed-"):
            published.knowledge_bases = {}
            published.agents = {}
        if change == "removed-policy":
            published.memory.embedder.config.host = "https://new-embedder.example.test"
        finish.set()
        for result in await asyncio.wait_for(asyncio.gather(memory, docs, return_exceptions=True), timeout=5):
            assert isinstance(result, AIPolicyError)
            assert result.hint == "AI destinations or policy changed; retry after reload."
    finally:
        await scheduler.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["enabled", "settings", "disabled", "route", "missing-base"])
async def test_queued_refresh_rechecks_the_published_model_stage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    """An eligible queued refresh uses the live selection and settings, even without an AI policy."""
    saved = published = _config(tmp_path)
    saved.knowledge_bases["docs"].chunk_context_model = "default"
    saved.plugins = [PluginEntryConfig(path="example-stage", settings={"marker": "old"})]
    if change in {"settings", "disabled"}:
        saved.model_stage = "plugin:example-stage"
    paths = test_runtime_paths(tmp_path)
    scheduler = KnowledgeRefreshScheduler(config_provider=lambda: published, max_concurrent_refreshes=1)
    started, finish = asyncio.Event(), asyncio.Event()
    ready = KnowledgeRefreshResult(1, True, KnowledgeAvailability.READY)
    received: list[Config] = []

    async def refresh(_base_id: str, *, config: Config, **_kwargs: object) -> KnowledgeRefreshResult:
        received.append(config)
        started.set()
        await finish.wait()
        return ready

    monkeypatch.setattr(refresh_runner_module, "refresh_knowledge_binding_in_subprocess", refresh)
    try:
        overlay = saved.with_runtime_knowledge_base_overlay("other", saved.knowledge_bases["docs"])
        scheduler.schedule_refresh("other", config=overlay, runtime_paths=paths)
        await asyncio.wait_for(started.wait(), timeout=5)
        queued = asyncio.create_task(scheduler.refresh_now("docs", config=saved, runtime_paths=paths))
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        published = saved.model_copy(deep=True)
        published.model_stage = None if change == "disabled" else "plugin:example-stage"
        published.plugins[0].settings["marker"] = "new"
        if change == "route":
            published.models["default"].id = "changed-model"
        elif change == "missing-base":
            published.knowledge_bases = {}
        finish.set()
        if change == "route":
            with pytest.raises(ValueError, match="Knowledge refresh configuration changed; retry after reload"):
                await asyncio.wait_for(queued, timeout=5)
        elif change == "missing-base":
            with pytest.raises(ValueError, match="Knowledge base 'docs' is not configured"):
                await asyncio.wait_for(queued, timeout=5)
        else:
            assert await asyncio.wait_for(queued, timeout=5) == ready
        assert received == ([overlay] if change in {"route", "missing-base"} else [overlay, published])
    finally:
        finish.set()
        await scheduler.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["matching", "selector", "settings", "settings-type", "unstaged"])
async def test_refresh_newly_saved_base_checks_model_stage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    """A newly saved base can refresh before publication without changing the selected stage."""
    saved = _config(tmp_path)
    saved.model_stage = "plugin:example-stage" if change != "unstaged" else None
    saved.plugins = [
        PluginEntryConfig(path="example-stage", settings={"marker": 1}),
        PluginEntryConfig(path="other-stage"),
    ]
    if change == "unstaged":
        saved.ai_policy = AIPolicyConfig(default=["cloud"])
    published = saved.model_copy(deep=True)
    published.knowledge_bases = {}
    published.agents = {}
    if change == "selector":
        published.model_stage = "plugin:other-stage"
    elif change == "settings-type":
        published.plugins[0].settings["marker"] = True
    elif change in {"settings", "unstaged"}:
        published.plugins[0].settings["marker"] = "new"
    scheduler = KnowledgeRefreshScheduler(config_provider=lambda: published)
    ready = KnowledgeRefreshResult(1, True, KnowledgeAvailability.READY)
    refresh = AsyncMock(return_value=ready)
    monkeypatch.setattr(refresh_runner_module, "refresh_knowledge_binding_in_subprocess", refresh)
    paths = test_runtime_paths(tmp_path)

    if change in {"selector", "settings", "settings-type"}:
        with pytest.raises(ValueError, match="Knowledge base 'docs' is not configured"):
            await scheduler.refresh_now("docs", config=saved, runtime_paths=paths)
        refresh.assert_not_called()
    else:
        assert await scheduler.refresh_now("docs", config=saved, runtime_paths=paths) == ready
        refresh.assert_awaited_once()
        assert refresh.await_args.kwargs["config"] is saved


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["policy", "embedder", "mode", "mode-and-policy", "fallback"])
async def test_reindex_existing_base_rejects_snapshot_disagreement(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    """A dashboard save must not refresh with stale destinations, even if each snapshot permits its own."""
    published = _config(tmp_path)
    published.ai_policy = AIPolicyConfig(default=["cloud", "local"])
    published.memory.embedder.tags = ["cloud"]
    if change == "fallback":
        published.knowledge_bases["docs"].chunk_context_model = "default"
        published.models["default"].tags = ["cloud"]
        published.models["default"].fallbacks = ["backup"]
        published.models["backup"] = ModelConfig(provider="openai", id="backup", tags=["cloud"])
    request_config = published.model_copy(deep=True)
    if change in {"mode", "mode-and-policy"}:
        request_config.knowledge_bases["docs"].mode = "files"
    if change in {"policy", "mode-and-policy"}:
        request_config.ai_policy = AIPolicyConfig(default=["cloud"], purposes={"embedding": []})
    elif change == "embedder":
        request_config.memory.embedder.provider = "ollama"
        request_config.memory.embedder.tags = ["local"]
    elif change == "fallback":
        request_config.models["backup"].id = "new-backup"
    scheduler = KnowledgeRefreshScheduler(config_provider=lambda: published)
    refresh = AsyncMock()
    monkeypatch.setattr(refresh_runner_module, "refresh_knowledge_binding_in_subprocess", refresh)

    with pytest.raises(AIPolicyError, match="AI destinations or policy changed; retry after reload"):
        await scheduler.refresh_now(
            "docs",
            config=request_config,
            runtime_paths=test_runtime_paths(tmp_path),
            force_reindex=True,
        )

    refresh.assert_not_called()


@pytest.mark.asyncio
async def test_policy_off_reindex_preserves_the_newer_request_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An API commit can switch a base to files before the orchestrator publishes that config."""
    live = _config(tmp_path)
    assert live.knowledge_bases["docs"].mode == "semantic"
    saved = live.model_copy(deep=True)
    saved.knowledge_bases["docs"].mode = "files"
    ready = KnowledgeRefreshResult(1, True, KnowledgeAvailability.READY)
    refresh = AsyncMock(return_value=ready)
    monkeypatch.setattr(refresh_runner_module, "refresh_knowledge_binding_in_subprocess", refresh)
    scheduler = KnowledgeRefreshScheduler(config_provider=lambda: live)

    result = await scheduler.refresh_now("docs", config=saved, runtime_paths=test_runtime_paths(tmp_path))

    assert result == ready
    refresh.assert_awaited_once()
    assert refresh.await_args.kwargs["config"] is saved


@pytest.mark.asyncio
@pytest.mark.usefixtures("patch_vector_store")
async def test_agreeing_snapshots_can_refresh_without_invoking_the_context_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A configured but disallowed context model does not prevent indexing a single-chunk file."""
    authored = _config(tmp_path).authored_model_dump()
    authored["memory"] = {"embedder": {"tags": ["local"]}}
    authored["ai_policy"] = {"default": ["local"], "purposes": {"memory": []}}
    authored["models"]["context"] = {"provider": "openai", "id": "context-model", "tags": ["local"]}
    authored["knowledge_bases"]["docs"]["chunk_context_model"] = "context"
    paths = test_runtime_paths(tmp_path)
    published = validate_config_with_runtime(authored, paths)
    request_config = validate_config_with_runtime(authored, paths)
    (tmp_path / "docs" / "note.md").write_text("one chunk only", encoding="utf-8")
    scheduler = KnowledgeRefreshScheduler(config_provider=lambda: published)
    monkeypatch.setattr(refresh_runner_module, "_run_refresh_child", run_refresh_child_in_process)

    result = await scheduler.refresh_now("docs", config=request_config, runtime_paths=paths)

    assert result == KnowledgeRefreshResult(1, True, KnowledgeAvailability.READY)


@pytest.mark.asyncio
async def test_refresh_before_runtime_knows_new_base(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A newly saved base keeps its config when its destinations agree with the runtime snapshot."""
    request_config = _config(tmp_path)
    request_config.memory.embedder.provider = "ollama"
    request_config.memory.embedder.tags = ["local"]
    request_config.models["context"] = ModelConfig(provider="openai", id="context-model", tags=["local"])
    request_config.knowledge_bases["docs"].chunk_context_model = "context"
    request_config.ai_policy = AIPolicyConfig(default=["local"])
    published = request_config.model_copy(deep=True)
    published.knowledge_bases = {}
    published.agents = {}
    scheduler = KnowledgeRefreshScheduler(config_provider=lambda: published)
    ready = KnowledgeRefreshResult(1, True, KnowledgeAvailability.READY)

    async def refresh(base_id: str, *, config: Config, **_kwargs: object) -> KnowledgeRefreshResult:
        assert base_id == "docs"
        assert config is request_config
        return ready

    monkeypatch.setattr(refresh_runner_module, "refresh_knowledge_binding_in_subprocess", refresh)
    assert (
        await scheduler.refresh_now("docs", config=request_config, runtime_paths=test_runtime_paths(tmp_path)) == ready
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("purpose", ["embedding", "memory"])
async def test_refresh_before_runtime_knows_new_base_respects_request_policy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    purpose: AIPurpose,
) -> None:
    """A newly saved base cannot refresh until the runtime snapshot agrees with its saved policy."""
    request_config = _config(tmp_path)
    request_config.models["context"] = ModelConfig(provider="openai", id="context-model")
    request_config.knowledge_bases["docs"].chunk_context_model = "context"
    request_config.ai_policy = AIPolicyConfig(default="any", purposes={purpose: []})
    published = Config()
    scheduler = KnowledgeRefreshScheduler(config_provider=lambda: published)
    refresh = AsyncMock()
    monkeypatch.setattr(refresh_runner_module, "refresh_knowledge_binding_in_subprocess", refresh)

    with pytest.raises(AIPolicyError, match="AI destinations or policy changed; retry after reload"):
        await scheduler.refresh_now("docs", config=request_config, runtime_paths=test_runtime_paths(tmp_path))

    refresh.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.usefixtures("idle_refreshes")
async def test_cooldown_window_boundary_is_exact(tmp_path: Path, scheduler_clock: list[float]) -> None:
    """A cooldown suppresses rescheduling right up to its boundary, then allows it."""
    config = _config(tmp_path)
    runtime_paths = test_runtime_paths(tmp_path)
    lookup = _resolution(config, runtime_paths, availability=KnowledgeAvailability.STALE)
    scheduler = KnowledgeRefreshScheduler()
    try:
        scheduler_clock[0] = 1_000.0
        assert _schedule_after_cooldown(scheduler, lookup, config, runtime_paths)
        assert scheduler.is_refreshing(refresh_target_for_published_index_key(lookup.key))

        scheduler_clock[0] = 1_299.0
        assert not _schedule_after_cooldown(scheduler, lookup, config, runtime_paths)
        scheduler_clock[0] = 1_300.0
        assert _schedule_after_cooldown(scheduler, lookup, config, runtime_paths)
    finally:
        await scheduler.shutdown()


@pytest.mark.asyncio
@pytest.mark.usefixtures("idle_refreshes")
async def test_changed_git_credentials_retry_a_failed_refresh_before_the_cooldown(
    tmp_path: Path,
    scheduler_clock: list[float],
) -> None:
    """Rotating the credential that broke a refresh must not wait out the retry cooldown."""
    git = KnowledgeGitConfig(repo_url="https://user:old-secret@example.com/x.git")
    config = _config(tmp_path, git=git)
    runtime_paths = test_runtime_paths(tmp_path)
    lookup = _resolution(config, runtime_paths, availability=KnowledgeAvailability.REFRESH_FAILED)
    scheduler = KnowledgeRefreshScheduler()
    try:
        scheduler_clock[0] = 1_000.0
        assert _schedule_after_cooldown(scheduler, lookup, config, runtime_paths)
        scheduler_clock[0] = 1_100.0
        assert not _schedule_after_cooldown(scheduler, lookup, config, runtime_paths)

        rotated_config = _config(
            tmp_path,
            git=git.model_copy(update={"repo_url": "https://user:new-secret@example.com/x.git"}),
        )
        rotated_lookup = _resolution(rotated_config, runtime_paths, availability=KnowledgeAvailability.REFRESH_FAILED)
        failed_key = refresh_cooldown_key(lookup, config, runtime_paths, KnowledgeAvailability.REFRESH_FAILED)
        rotated_key = refresh_cooldown_key(
            rotated_lookup,
            rotated_config,
            runtime_paths,
            KnowledgeAvailability.REFRESH_FAILED,
        )

        assert rotated_key != failed_key
        assert _schedule_after_cooldown(scheduler, rotated_lookup, rotated_config, runtime_paths)
        assert "new-secret" not in repr(rotated_key)
        assert "old-secret" not in repr(rotated_key)
    finally:
        await scheduler.shutdown()


@pytest.mark.asyncio
@pytest.mark.usefixtures("idle_refreshes")
@pytest.mark.parametrize("published", [True, False])
async def test_a_refresh_in_flight_supersedes_the_failure_it_retries(tmp_path: Path, published: bool) -> None:
    """While the scheduler refreshes a failed base, a turn sees it STALE, or INITIALIZING with no publication, and no error."""
    config = _config(tmp_path)
    runtime_paths = test_runtime_paths(tmp_path)
    failed = _resolution(config, runtime_paths, availability=KnowledgeAvailability.REFRESH_FAILED, last_error="boom")
    if not published:
        failed = replace(
            failed,
            reader=None,
            publication=None,
            availability=index_availability(
                failed.key,
                None,
                failed.status,
                publication_unreadable=False,
                refreshing=False,
            ),
        )
    assert failed.availability is KnowledgeAvailability.REFRESH_FAILED
    scheduler = KnowledgeRefreshScheduler()
    try:
        scheduler.schedule_refresh("docs", config=config, runtime_paths=runtime_paths)
        assert scheduler.is_refreshing(refresh_target_for_published_index_key(failed.key))
        source, availability, last_error = knowledge_utils._finish_base_knowledge_resolution(
            "docs",
            lookup=failed,
            config=config,
            runtime_paths=runtime_paths,
            refresh_scheduler=scheduler,
            execution_identity=None,
        )
        idle = knowledge_utils._finish_base_knowledge_resolution(
            "docs",
            lookup=failed,
            config=config,
            runtime_paths=runtime_paths,
            refresh_scheduler=None,
            execution_identity=None,
        )
    finally:
        await scheduler.shutdown()

    assert availability is (KnowledgeAvailability.STALE if published else KnowledgeAvailability.INITIALIZING)
    assert last_error is None
    assert (source is not None) is published
    assert idle[1:] == (KnowledgeAvailability.REFRESH_FAILED, "boom")


@pytest.mark.parametrize(
    "availability",
    [
        KnowledgeAvailability.READY,
        KnowledgeAvailability.INITIALIZING,
        KnowledgeAvailability.CONFIG_MISMATCH,
    ],
)
def test_cooldown_key_carries_indexing_settings(tmp_path: Path, availability: KnowledgeAvailability) -> None:
    """These availabilities fold indexing settings in, so newer config bypasses the cooldown."""
    config = _config(tmp_path)
    runtime_paths = test_runtime_paths(tmp_path)
    lookup = _resolution(config, runtime_paths, availability=availability)

    _target, keyed_availability, settings = refresh_cooldown_key(lookup, config, runtime_paths, availability)
    assert keyed_availability is availability
    assert settings == lookup.key.indexing_settings


def test_stale_cooldown_key_omits_indexing_settings(tmp_path: Path) -> None:
    """STALE means the settings already matched, so the key deliberately carries none."""
    config = _config(tmp_path)
    runtime_paths = test_runtime_paths(tmp_path)
    lookup = _resolution(config, runtime_paths, availability=KnowledgeAvailability.STALE)

    _target, keyed_availability, settings = refresh_cooldown_key(
        lookup,
        config,
        runtime_paths,
        KnowledgeAvailability.STALE,
    )
    assert keyed_availability is KnowledgeAvailability.STALE
    assert settings is None


def test_failed_cooldown_key_extends_indexing_settings_with_a_fingerprint(tmp_path: Path) -> None:
    """A failed retry keys on settings plus the Git credential that could fix it."""
    config = _config(tmp_path, git=KnowledgeGitConfig(repo_url="https://user:secret@example.com/x.git"))
    runtime_paths = test_runtime_paths(tmp_path)
    lookup = _resolution(config, runtime_paths, availability=KnowledgeAvailability.REFRESH_FAILED)

    _target, keyed_availability, settings = refresh_cooldown_key(
        lookup,
        config,
        runtime_paths,
        KnowledgeAvailability.REFRESH_FAILED,
    )
    assert keyed_availability is KnowledgeAvailability.REFRESH_FAILED
    assert isinstance(settings, tuple)
    assert settings[0] == lookup.key.indexing_settings
    assert len(settings) > 1
    assert "secret" not in repr(settings)
