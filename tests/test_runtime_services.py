"""Every config-driven runtime service has the one lifecycle the orchestrator syncs and stops."""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, Mock, call, patch

import pytest

from mindroom.agent_reply_membership import AgentReplyMembershipIndex
from mindroom.automations.runner import AutomationRunner
from mindroom.budgets.monitor import BudgetMonitor
from mindroom.config.main import Config
from mindroom.constants import resolve_runtime_paths
from mindroom.knowledge.refresh_scheduler import KnowledgeRefreshScheduler
from mindroom.knowledge.watch import KnowledgeSourceWatcher
from mindroom.knowledge_graph.runtime import KnowledgeGraphRuntime
from mindroom.memory.auto_flush import MemoryAutoFlushService
from mindroom.orchestration.thread_snooze_runtime import ThreadSnoozeRuntimeCoordinator
from mindroom.orchestration.todo_poke_runtime import TodoPokeRuntimeCoordinator
from mindroom.orchestrator import _MultiAgentOrchestrator
from mindroom.response_admission import ResponseAdmissionGate
from mindroom.thread_export.workspace_sync import WorkspaceThreadExportDeps, WorkspaceThreadExportRunner
from tests.support.config_reload import orchestrator_runtime_paths

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.orchestration.services import RuntimeService


async def _no_redactions(agent_name: str, room_id: str, event_ids: tuple[str, ...]) -> frozenset[str] | None:
    del agent_name, room_id, event_ids
    return frozenset()


@pytest.mark.asyncio
async def test_runtime_services_share_the_sync_and_stop_lifecycle(tmp_path: Path) -> None:
    """Each service fits ``RuntimeService``, names its own shutdown step, and stops before it ever started."""
    runtime_paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path)
    config = Config()
    memberships = AgentReplyMembershipIndex()
    services: tuple[RuntimeService, ...] = (
        MemoryAutoFlushService(
            runtime_paths=runtime_paths,
            config_provider=lambda: config,
            redacted_event_ids=_no_redactions,
        ),
        KnowledgeSourceWatcher(KnowledgeRefreshScheduler(), runtime_paths),
        KnowledgeGraphRuntime(
            runtime_paths=runtime_paths,
            config_provider=lambda: config,
            request_config_provider=lambda: None,
            redacted_event_ids=_no_redactions,
        ),
        TodoPokeRuntimeCoordinator(
            runtime_paths=runtime_paths,
            config_provider=lambda: config,
            bot_provider=lambda _name: None,
            agent_reply_memberships=memberships,
        ),
        ThreadSnoozeRuntimeCoordinator(
            runtime_paths=runtime_paths,
            config_provider=lambda: config,
            bots=dict,
        ),
        AutomationRunner(
            runtime_paths=runtime_paths,
            config_provider=lambda: config,
            bot_provider=lambda _name: None,
            definition_provider=lambda _name: None,
            agent_reply_memberships=memberships,
        ),
        BudgetMonitor(runtime_paths=runtime_paths, config_provider=lambda: config),
        WorkspaceThreadExportRunner(
            WorkspaceThreadExportDeps(
                runtime_paths=runtime_paths,
                config_provider=lambda: config,
                bot_provider=lambda _name: None,
                steward_provider=lambda _room_id: None,
                response_admission_gate=ResponseAdmissionGate(),
                agent_reply_memberships=memberships,
            ),
        ),
    )

    for service in services:
        await service.stop()

    assert [service.name for service in services] == [
        "memory_auto_flush",
        "knowledge_source_watchers",
        "knowledge_graph",
        "todo_poke",
        "thread_snooze",
        "automations",
        "budgets",
        "thread_exports",
    ]


@dataclass
class _RecordingService:
    name: str
    calls: list[str]

    async def sync(self, config: Config) -> None:
        del config
        self.calls.append(f"sync:{self.name}")

    async def stop(self) -> None:
        self.calls.append(f"stop:{self.name}")


@pytest.mark.asyncio
async def test_orchestrator_syncs_services_in_order_and_stops_them_in_reverse(tmp_path: Path) -> None:
    """A later service may use an earlier one, so shutdown stops them in the reverse of their sync order."""
    orchestrator = _MultiAgentOrchestrator(runtime_paths=orchestrator_runtime_paths(tmp_path), config=Config())
    names = [service.name for service in orchestrator._services]
    calls: list[str] = []
    orchestrator._services = tuple(_RecordingService(name, calls) for name in names)

    await orchestrator._sync_runtime_support_services(Config())
    await orchestrator.stop()

    assert len(names) == len(set(names)) > 1
    assert calls == [*(f"sync:{name}" for name in names), *(f"stop:{name}" for name in reversed(names))]


@pytest.mark.asyncio
async def test_runtime_binders_publish_only_while_running_and_withdraw_before_release(tmp_path: Path) -> None:
    """The three wired capabilities bind in order and withdraw before schedules release the bots."""
    orchestrator = _MultiAgentOrchestrator(runtime_paths=orchestrator_runtime_paths(tmp_path), config=Config())
    calls = Mock()
    names = ("external_trigger", "computer", "call_transcripts")
    with ExitStack() as patches:
        for name in names:
            binder = getattr(orchestrator, f"_{name}_runtime")
            patches.enter_context(patch.object(binder, "bind_if_ready", getattr(calls, f"bind_{name}")))
            patches.enter_context(patch.object(binder, "unbind", getattr(calls, f"unbind_{name}")))
        release = patches.enter_context(patch.object(orchestrator.scheduled_tasks, "release", new_callable=AsyncMock))
        calls.attach_mock(release, "release")

        orchestrator._bind_trigger_runtimes()
        assert calls.mock_calls == []
        orchestrator.running = True
        orchestrator._bind_trigger_runtimes()
        await orchestrator._entities_changing({"code"})

    assert calls.mock_calls == [
        *(getattr(call, f"bind_{name}")(orchestrator.config, orchestrator.agent_bots) for name in names),
        *(getattr(call, f"unbind_{name}")() for name in names),
        call.release({"code"}),
    ]
    release.assert_awaited_once_with({"code"})
