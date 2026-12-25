"""Knowledge fakes: a recording refresh scheduler, indexing settings, published-index lookups, and requesters."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, cast

import mindroom.knowledge.refresh_scheduler as knowledge_refresh_scheduler
from mindroom.knowledge.availability import KnowledgeAvailability
from mindroom.knowledge.index_metadata import RefreshStatus, new_publication
from mindroom.knowledge.indexing_config import IndexingSettings
from mindroom.knowledge.refresh_scheduler import KnowledgeRefreshScheduler
from mindroom.knowledge.registry import PublishedIndexKey, PublishedIndexResolution
from mindroom.tool_system.worker_routing import ToolExecutionIdentity

if TYPE_CHECKING:
    import asyncio

    import pytest

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.knowledge.index_reader import PublishedIndexReader
    from mindroom.knowledge.refresh_runner import KnowledgeRefreshResult


@dataclass(frozen=True)
class ScheduledRefresh:
    """One refresh a recording scheduler would have started."""

    base_id: str
    config: Config
    runtime_paths: RuntimePaths
    execution_identity: ToolExecutionIdentity | None
    policy_agent: str | None = None


@dataclass
class RecordingRefreshScheduler(KnowledgeRefreshScheduler):
    """A refresh scheduler that keeps its cooldowns but records each refresh it would start instead of running it."""

    scheduled: list[ScheduledRefresh] = field(default_factory=list)

    def _schedule(
        self,
        base_id: str,
        *,
        config: Config,
        runtime_paths: RuntimePaths,
        execution_identity: ToolExecutionIdentity | None,
        force_reindex: bool = False,
        waiter: asyncio.Future[KnowledgeRefreshResult] | None = None,
        policy_agent: str | None = None,
    ) -> None:
        del force_reindex
        if waiter is not None:
            waiter.cancel()
        self.scheduled.append(ScheduledRefresh(base_id, config, runtime_paths, execution_identity, policy_agent))

    @property
    def scheduled_base_ids(self) -> list[str]:
        """Return the base of each recorded refresh, in order."""
        return [refresh.base_id for refresh in self.scheduled]


def install_recording_refresh_scheduler(monkeypatch: pytest.MonkeyPatch) -> RecordingRefreshScheduler:
    """Make a recording scheduler the process's refresh scheduler, which file memory schedules through."""
    scheduler = RecordingRefreshScheduler()
    monkeypatch.setattr(knowledge_refresh_scheduler, "_runtime_scheduler", scheduler)
    return scheduler


def requester_identity(requester_id: str, *, agent_name: str = "helper") -> ToolExecutionIdentity:
    """Return the execution identity of one requester talking to an agent in a Matrix room."""
    return ToolExecutionIdentity(
        channel="matrix",
        agent_name=agent_name,
        requester_id=requester_id,
        room_id="!room:localhost",
        thread_id=None,
        resolved_thread_id=None,
        session_id="session",
    )


def fake_indexing_settings(
    base_id: str = "docs",
    *,
    storage_root: str = "storage",
    knowledge_path: str = "knowledge/docs",
) -> IndexingSettings:
    """Return semantic indexing settings for one base, as a publication records them."""
    return IndexingSettings(
        base_id=base_id,
        storage_root=storage_root,
        knowledge_path=knowledge_path,
        mode="semantic",
        embedder_provider="openai",
        embedder_model="text-embedding-3-small",
        embedder_host="",
        embedder_dimensions="",
        chunk_size="5000",
        chunk_overlap="0",
        repo_identity="",
        git_branch="",
        git_lfs="",
        git_skip_hidden="",
        git_include_patterns="",
        git_exclude_patterns="",
        include_patterns="()",
        exclude_patterns="()",
        include_extensions="",
        exclude_extensions="()",
        extra_extensions="()",
    )


def published_index_lookup(
    base_id: str,
    reader: object | None,
    *,
    storage_root: str = "storage",
    knowledge_path: str | None = None,
) -> PublishedIndexResolution:
    """Return a lookup of ``base_id``: published, ready, and served by ``reader``, or unpublished when it is None."""
    knowledge_path = knowledge_path or f"{storage_root}/{base_id}"
    settings = fake_indexing_settings(base_id, storage_root=storage_root, knowledge_path=knowledge_path)
    publication = (
        None
        if reader is None
        else new_publication(
            settings=settings,
            collection=f"{base_id}_collection",
            indexed_count=1,
            source_signature=hashlib.sha256().hexdigest(),
            published_revision=None,
        )
    )
    return PublishedIndexResolution(
        key=PublishedIndexKey(
            base_id=base_id,
            storage_root=storage_root,
            knowledge_path=knowledge_path,
            indexing_settings=settings,
        ),
        reader=cast("PublishedIndexReader | None", reader),
        publication=publication,
        status=RefreshStatus(),
        availability=KnowledgeAvailability.INITIALIZING if reader is None else KnowledgeAvailability.READY,
    )
