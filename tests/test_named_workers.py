"""Named workers: who owns them, how many may run, and how a shell call reaches the one it names."""

from __future__ import annotations

import asyncio
import errno
import json
import os
import threading
import time
from contextlib import asynccontextmanager, nullcontext
from contextvars import copy_context
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import AsyncMock

import httpx
import pytest
import pytest_asyncio
from urllib3.exceptions import ReadTimeoutError

from mindroom import agents
from mindroom.agent_cli.minimal_agent import minimal_turn
from mindroom.agent_cli.minimal_mode_preflight import minimal_mode_problems
from mindroom.agent_cli.turn import LiveTurnTools
from mindroom.agent_loop.model_loop import LoopHooks
from mindroom.agent_reply_membership import AgentReplyMembershipIndex
from mindroom.approval import manager as approval_manager
from mindroom.approval import response as approval_response
from mindroom.approval.tool_approval import BackgroundScriptToolOrigin, evaluate_tool_approval
from mindroom.background_tasks import wait_for_background_tasks
from mindroom.config.agent import AgentConfig, AgentPrivateConfig
from mindroom.config.approval import ToolApprovalConfig
from mindroom.config.main import Config
from mindroom.config.models import ModelConfig
from mindroom.config.worker_backend import WorkerBackendError
from mindroom.constants import resolve_primary_runtime_paths
from mindroom.credentials.manager import get_runtime_credentials_manager, save_scoped_credentials
from mindroom.custom_tools.terminal import TerminalTools
from mindroom.event_journal.approval_calls import tool_job_run_id
from mindroom.event_journal.approval_cards import ApprovalDecisionMetadata
from mindroom.llm.messages import Message, system_text
from mindroom.llm.provider import Capabilities
from mindroom.llm.tool_search import resolve_call_tool_calls
from mindroom.message_target import MessageTarget
from mindroom.orchestration.tool_job_runtime import ToolJobRuntimeCoordinator
from mindroom.response_turn import AttemptResolved, CompletedAttempt
from mindroom.terminal.resolution import agent_terminals
from mindroom.tool_approval_grants import ScheduledCallBinding
from mindroom.tool_jobs.execution import agent_tool_middleware, job_definitions_hook
from mindroom.tool_jobs.instances import background_runtime_scope
from mindroom.tool_jobs.resources import ExecutionResourceReference, current_execution_resources, execution_resources
from mindroom.tool_jobs.runtime import call_job_id
from mindroom.tool_system import sandbox_proxy as sandbox_proxy_module
from mindroom.tool_system import tool_hooks
from mindroom.tool_system.invocation import ToolCallContext, run_tool_call
from mindroom.tool_system.metadata import get_tool_by_name
from mindroom.tool_system.plugins import config_plugins
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.runtime_context import CallOutputStream, tool_runtime_context
from mindroom.tool_system.tool_environment import ToolEnvironment
from mindroom.tool_system.tool_function import ToolGate, ToolOutcome
from mindroom.tool_system.toolkits import adapt_toolkit, toolkit_function
from mindroom.tool_system.worker_proxy_client import WorkerCallCancellation, execute_worker_proxy_request
from mindroom.tool_system.worker_routing import (
    ToolExecutionIdentity,
    named_worker_key,
    pinned_worker_kind,
    pinned_worker_state_scope_key,
    resolve_worker_target,
    worker_root_path,
)
from mindroom.workers import named as named_module
from mindroom.workers.backend import WorkerBackendDefaults
from mindroom.workers.backends import kubernetes as kubernetes_backend_module
from mindroom.workers.models import WorkerHandle, WorkerSandboxConfig, WorkerSpec
from mindroom.workers.named import (
    NamedWorkerCall,
    NamedWorkerError,
    ensure_named_worker,
    named_shell_refusal,
    named_worker_call,
    sandbox_mount_relative_path,
)
from mindroom.workers.placements import DedicatedWorkerPlacement, dedicated_worker_placement
from mindroom.workers.runtime import idle_worker_cleanup_owner
from tests.agent_loop.helpers import run_loop
from tests.approval_card_helpers import card_content, resolve_card_event, wait_for_pending_card
from tests.authorization_helpers import make_test_tool_runtime_context
from tests.fakes.scripted_model import ScriptedModel, answer, calls, tool_call
from tests.identity_helpers import persist_entity_accounts
from tests.journal_membership_helpers import admit_room_membership
from tests.runtime_fixture_helpers import make_conversation_reader_mock, make_relation_lookup
from tests.support.approvals import approval_manager_for_test
from tests.support.common import SETTLE_TIMEOUT_SECONDS
from tests.test_kubernetes_worker_backend import _FakeAppsApi, _named_backend, _wire_fake_apis
from tests.test_response_turn import _collect_turn, _ctx
from tests.test_sandbox_proxy import (
    _offered_entrypoint,
    _recording_client_class,
    _runner_routes_responder,
    _static_worker_manager_lease,
)
from tests.tool_job_helpers import call_job_tool, job_actor, run_job_turn, tool_job_runtime, toolkit_job_tools
from tests.turn_model_helpers import turn_model

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Callable, Iterator

    from mindroom.agent_cli.turn import _Call
    from mindroom.constants import RuntimePaths
    from mindroom.event_journal.models import MatrixDelivery
    from mindroom.event_journal.store import EventJournalStore
    from mindroom.tool_system.agent_tool_calls import PreparedAgentToolCatalog
    from mindroom.tool_system.authoring import Toolkit
    from mindroom.tool_system.runtime_context import ToolRuntimeContext
    from mindroom.tool_system.worker_routing import ResolvedWorkerTarget
    from mindroom.workers.backend import WorkerBackend
    from mindroom.workers.models import WorkerStatus
    from tests.test_workers_run_stream import _Stack

_TURN = "turn-1"
_CONFIG = Config(agents={"code": AgentConfig(display_name="Code", named_workers=2, worker_scope="user_agent")})
_ALICE = "v1:default:user_agent:@alice:example.org:code"
_BOB = "v1:default:user_agent:@bob:example.org:code"


class _FakeBackend(WorkerBackendDefaults):
    """A backend that runs named workers in memory, recording what it starts and removes."""

    backend_name = "kubernetes"
    cleanup_locator = "test"
    idle_timeout_seconds = 1800.0

    def __init__(self, *, named_workers_max: int = 16) -> None:
        self.named_workers_max = named_workers_max
        self.workers: dict[str, WorkerHandle] = {}
        self.specs: list[WorkerSpec] = []
        self.retired: list[str] = []
        self.replaced: list[str] = []
        # Set to hold every start until the test releases it; each held start first releases ``entered``.
        self.hold_starts: threading.Event | None = None
        self.entered = threading.Semaphore(0)
        # Called once the next listing has read the workers, before it answers with what it read.
        self.after_listing: Callable[[], None] | None = None
        self._lock = threading.Lock()

    def ensure_worker(
        self,
        spec: WorkerSpec,
        *,
        now: float | None = None,
        progress_sink: object = None,
    ) -> WorkerHandle:
        del now, progress_sink
        if self.hold_starts is not None:
            self.entered.release()
            assert self.hold_starts.wait(SETTLE_TIMEOUT_SECONDS)
        with self._lock:
            self.specs.append(spec)
            existing = self.workers.get(spec.worker_key)
            if existing is not None and existing.status != "ready":
                # A stopped named worker is replaced by a new one, as the Kubernetes backend does.
                self.replaced.append(spec.worker_key)
            if existing is None or existing.status != "ready":
                existing = WorkerHandle(
                    worker_id=f"worker-{len(self.specs)}",
                    worker_key=spec.worker_key,
                    endpoint=f"http://worker-{len(self.specs)}:8766/api/sandbox-runner/execute",
                    auth_token="test-token",  # noqa: S106
                    status="ready",
                    backend_name=self.backend_name,
                    last_used_at=0.0,
                    created_at=0.0,
                    # A replacement is a new worker, which counts its starts from one and is told apart by what
                    # the backend runs it as.
                    startup_count=1,
                    incarnation=f"uid-{len(self.specs)}",
                    runner_worker_key=f"opaque-runner-{len(self.specs)}",
                )
                self.workers[spec.worker_key] = existing
            return existing

    def has_named_worker(self, worker_key: str) -> bool:
        with self._lock:
            return worker_key in self.workers

    def named_worker_keys(self) -> frozenset[str]:
        with self._lock:
            listed = frozenset(self.workers)
        after_listing, self.after_listing = self.after_listing, None
        if after_listing is not None:
            after_listing()
        return listed

    def retire_worker(self, worker_key: str) -> None:
        with self._lock:
            self.retired.append(worker_key)
            self.workers.pop(worker_key, None)

    def touch_worker(self, worker_key: str, *, now: float | None = None) -> WorkerHandle | None:
        del now
        return self.workers.get(worker_key)

    def record_failure(
        self,
        worker_key: str,
        failure_reason: str,
        *,
        incarnation: str | None = None,
        **_kwargs: object,
    ) -> WorkerHandle:
        """Stop the worker and keep it as failed, unless the failure is from one it replaced, as Kubernetes does."""
        if incarnation is not None and self.workers[worker_key].incarnation != incarnation:
            return self.workers[worker_key]
        return self.set_status(worker_key, "failed", failure_reason=failure_reason)

    def set_status(self, worker_key: str, status: WorkerStatus, **changes: Any) -> WorkerHandle:  # noqa: ANN401
        with self._lock:
            self.workers[worker_key] = replace(self.workers[worker_key], status=status, **changes)
            return self.workers[worker_key]


@pytest.fixture
def runtime_paths(tmp_path: Path) -> Iterator[RuntimePaths]:
    """Return a runtime on the kubernetes backend whose idle-worker cleanup runs."""
    config_path = tmp_path / "config.yaml"
    config_path.write_text("agents: {}\n", encoding="utf-8")
    paths = resolve_primary_runtime_paths(
        config_path=config_path,
        storage_path=tmp_path / "storage",
        process_env={
            "MINDROOM_WORKER_BACKEND": "kubernetes",
            "MINDROOM_WORKER_CLEANUP_INTERVAL_SECONDS": "30",
            "MINDROOM_SANDBOX_PROXY_TOKEN": "test-token",
        },
    )
    with idle_worker_cleanup_owner():
        yield paths


@pytest.fixture
def backend(monkeypatch: pytest.MonkeyPatch) -> _FakeBackend:
    """Return the backend a reply's named workers are removed through when it ends."""
    fake = _FakeBackend()
    monkeypatch.setattr(
        named_module,
        "lease_configured_primary_worker_manager",
        lambda _runtime_paths, **_kwargs: _static_worker_manager_lease(fake),
    )
    return fake


def _call(
    runtime_paths: RuntimePaths,
    name: object,
    resource_profile: object = None,
    *,
    sandbox: object = None,
    mount_dir: object = None,
    mount_read_only: object = None,
    turn_id: str | None = _TURN,
    agent_name: str | None = "code",
    config: Config | None = _CONFIG,
) -> NamedWorkerCall:
    return named_worker_call(
        name,
        resource_profile,
        sandbox=sandbox,
        mount_dir=mount_dir,
        mount_read_only=mount_read_only,
        agent_name=agent_name,
        config=config,
        runtime_paths=runtime_paths,
        turn_id=turn_id,
    )


def _run(backend: object, call: NamedWorkerCall, normal_key: str = _ALICE) -> WorkerHandle:
    """Reach the worker ``call`` names beside ``normal_key``, as one routed shell call does."""
    spec = call.worker_spec(WorkerSpec(normal_key, private_agent_names=frozenset()))
    handle, _admitted_spec = ensure_named_worker(cast("WorkerBackend", backend), spec, call)
    return handle


async def _retired(backend: _FakeBackend) -> list[str]:
    """Return the workers removed once every pending removal has run."""
    assert await wait_for_background_tasks(timeout=SETTLE_TIMEOUT_SECONDS)
    return sorted(backend.retired)


@pytest.mark.asyncio
async def test_a_name_starts_one_worker_that_later_calls_of_the_reply_reach(
    runtime_paths: RuntimePaths,
    backend: _FakeBackend,
) -> None:
    """The first call with a name starts a worker beside the normal one, and the same name reaches it again."""
    async with execution_resources(response=True):
        call = _call(runtime_paths, "e2e-0", "large")
        first = _run(backend, call)
        again = _run(backend, _call(runtime_paths, "e2e-0"))
        other = _run(backend, _call(runtime_paths, "e2e-1"))

        assert first.worker_key == again.worker_key != other.worker_key
        assert pinned_worker_kind(first.worker_key) == "named"
        assert pinned_worker_state_scope_key(first.worker_key) == _ALICE
        assert "e2e-0" not in first.worker_key
        # The first call sizes the worker, and a later call that names no size keeps it.
        assert [spec.resource_profile for spec in backend.specs] == ["large", "large", None]
        assert {spec.state_scope_worker_key for spec in backend.specs} == {_ALICE}
        assert {spec.private_agent_names for spec in backend.specs} == {frozenset()}
        # Only a call that ran in a new start of its worker says so.
        assert call.header(first) == "[worker: e2e-0, started]"
        assert call.header(again) == "[worker: e2e-0]"


@pytest.mark.asyncio
async def test_a_call_that_asks_for_another_size_of_a_running_worker_is_refused(
    runtime_paths: RuntimePaths,
    backend: _FakeBackend,
) -> None:
    """Resizing would restart the worker under its commands, so a name keeps the size it started with."""
    async with execution_resources(response=True):
        _run(backend, _call(runtime_paths, "build", "small"))

        with pytest.raises(NamedWorkerError, match="was started with resource_profile small in this run"):
            _run(backend, _call(runtime_paths, "build", "large"))
        assert [spec.resource_profile for spec in backend.specs] == ["small"]


async def _name_at_the_same_time(
    backend: object,
    runtime_paths: RuntimePaths,
    profiles: tuple[str | None, ...],
) -> list[WorkerHandle | BaseException]:
    """Make one call per profile that names ``e2e-0``, none of which has started the worker when the others name it."""
    named = threading.Barrier(len(profiles))

    def run(profile: str | None) -> WorkerHandle:
        call = _call(runtime_paths, "e2e-0", profile)
        spec = call.worker_spec(WorkerSpec(_ALICE, private_agent_names=frozenset()))
        named.wait(SETTLE_TIMEOUT_SECONDS)
        handle, _admitted_spec = ensure_named_worker(cast("WorkerBackend", backend), spec, call)
        return handle

    async with execution_resources(response=True):
        return await asyncio.gather(*(asyncio.to_thread(run, profile) for profile in profiles), return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("profiles", [("small", "large"), ("large", None), (None, "small", "large", None)])
async def test_calls_that_name_a_new_worker_at_the_same_time_start_it_with_one_size(
    runtime_paths: RuntimePaths,
    backend: _FakeBackend,
    profiles: tuple[str | None, ...],
) -> None:
    """The first call to be admitted sizes the worker: one that names no size takes it, and another size is refused."""
    results = await _name_at_the_same_time(backend, runtime_paths, profiles)

    [size] = {spec.resource_profile for spec in backend.specs}
    refused = [result for result in results if isinstance(result, NamedWorkerError)]
    started = [result for result in results if isinstance(result, WorkerHandle)]
    assert len(refused) + len(started) == len(profiles)
    assert len(refused) == sum(profile not in (None, size) for profile in profiles)
    assert all("was started with" in str(error) for error in refused)
    [worker_key] = {spec.worker_key for spec in backend.specs}
    assert await _retired(backend) == [worker_key]


@pytest.mark.asyncio
async def test_the_workers_of_a_reply_are_removed_when_it_ends(
    runtime_paths: RuntimePaths,
    backend: _FakeBackend,
) -> None:
    """A reply that ends with no background job removes every worker its calls started."""
    async with execution_resources(response=True):
        keys = sorted(_run(backend, _call(runtime_paths, name)).worker_key for name in ("a", "b"))
        assert backend.retired == []

    assert await _retired(backend) == keys
    assert backend.workers == {}
    with pytest.raises(NamedWorkerError, match="needs a live reply or job"):
        _call(runtime_paths, "a")


@pytest.mark.asyncio
async def test_a_background_job_keeps_the_workers_of_its_reply_until_it_ends(
    runtime_paths: RuntimePaths,
    backend: _FakeBackend,
) -> None:
    """A job the reply started still reaches the reply's workers, which are removed when the job has ended too."""
    async with execution_resources(response=True) as resources:
        job = resources.acquire()
        # A job can be the first caller to name the worker, and borrows the reply's lifetime.
        async with execution_resources():
            started = _run(backend, _call(runtime_paths, "shard"))
        assert _run(backend, _call(runtime_paths, "shard")).worker_key == started.worker_key
    assert await _retired(backend) == []

    await job.release()

    assert await _retired(backend) == [started.worker_key]


@pytest.mark.asyncio
async def test_a_reply_that_resumes_while_its_job_runs_keeps_its_workers(
    runtime_paths: RuntimePaths,
    backend: _FakeBackend,
) -> None:
    """A second turn under the same turn ID, such as after an approval, joins the workers a job still holds."""
    async with execution_resources(response=True) as resources:
        started = _run(backend, _call(runtime_paths, "shard"))
        job = resources.acquire()
    async with execution_resources(response=True):
        assert _run(backend, _call(runtime_paths, "shard")).worker_key == started.worker_key
    assert await _retired(backend) == []

    await job.release()

    assert await _retired(backend) == [started.worker_key]


@pytest.mark.asyncio
async def test_another_reply_and_a_later_reply_get_workers_of_their_own(
    runtime_paths: RuntimePaths,
    backend: _FakeBackend,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A name maps to another worker in every reply, so a worker a restart left behind is never reached again."""
    # The first reply ends as a restart ends it: nothing removes its worker.
    monkeypatch.setattr(
        named_module,
        "lease_configured_primary_worker_manager",
        lambda _paths, **_kwargs: None,
    )
    async with execution_resources(response=True):
        left_behind = _run(backend, _call(runtime_paths, "e2e-0"))
        async with execution_resources(response=True):
            concurrent = _run(backend, _call(runtime_paths, "e2e-0", turn_id="turn-2"), normal_key=_BOB)
    assert await _retired(backend) == []

    # The same turn resumes after the restart and names the same worker.
    async with execution_resources(response=True):
        resumed = _run(backend, _call(runtime_paths, "e2e-0"))

        pins = {key.split(":")[-2] for key in (left_behind.worker_key, concurrent.worker_key, resumed.worker_key)}
        assert len(pins) == 3
        # What the restart left behind still runs, so it counts against the agent's limit of two until cleanup
        # removes it.
        with pytest.raises(NamedWorkerError, match="already has 2 of the 2 named workers"):
            _run(backend, _call(runtime_paths, "e2e-1"))


@pytest.mark.asyncio
async def test_a_new_worker_past_the_agent_limit_is_refused_not_queued(
    runtime_paths: RuntimePaths,
    backend: _FakeBackend,
) -> None:
    """The limit counts one requester's running workers of the agent; a name that already runs is always reached."""
    async with execution_resources(response=True):
        first = _run(backend, _call(runtime_paths, "a"))
        _run(backend, _call(runtime_paths, "b"))
        # Another requester's workers of the same agent do not count against this one.
        _run(backend, _call(runtime_paths, "a"), normal_key=_BOB)

        with pytest.raises(NamedWorkerError, match="Cannot start worker 'c': this agent already has 2 of the 2"):
            _run(backend, _call(runtime_paths, "c"))
        assert len(backend.workers) == 3
        assert _run(backend, _call(runtime_paths, "a")).worker_key == first.worker_key

        # A stopped worker holds its place until it is removed.
        backend.set_status(first.worker_key, "idle")
        with pytest.raises(NamedWorkerError, match="already has 2 of the 2"):
            _run(backend, _call(runtime_paths, "c"))
        backend.retire_worker(first.worker_key)
        _run(backend, _call(runtime_paths, "c"))


@pytest.mark.asyncio
async def test_a_new_worker_past_the_deployment_limit_is_refused(
    runtime_paths: RuntimePaths,
    backend: _FakeBackend,
) -> None:
    """The deployment's limit counts every requester's and agent's named workers together."""
    backend.named_workers_max = 2
    async with execution_resources(response=True):
        _run(backend, _call(runtime_paths, "a"))
        _run(backend, _call(runtime_paths, "a"), normal_key=_BOB)

        with pytest.raises(NamedWorkerError, match="this deployment already has its limit of 2 named workers"):
            _run(backend, _call(runtime_paths, "b"))


@pytest.mark.asyncio
async def test_workers_that_are_starting_count_against_the_limit(
    runtime_paths: RuntimePaths,
    backend: _FakeBackend,
) -> None:
    """Calls that start workers at the same time cannot pass the limit together."""
    backend.hold_starts = threading.Event()
    async with execution_resources(response=True):
        starting = [asyncio.create_task(asyncio.to_thread(_run, backend, _call(runtime_paths, name))) for name in "ab"]
        try:
            # Both starts are admitted and wait in the backend, which lists neither worker yet.
            for _ in starting:
                assert await asyncio.to_thread(backend.entered.acquire, timeout=SETTLE_TIMEOUT_SECONDS)
            assert backend.workers == {}

            with pytest.raises(NamedWorkerError, match="already has 2 of the 2 named workers"):
                await asyncio.to_thread(_run, backend, _call(runtime_paths, "c"))
        finally:
            backend.hold_starts.set()
            await asyncio.gather(*starting)
        assert len(backend.workers) == 2
        assert not named_module._starting


@pytest.mark.asyncio
async def test_a_start_that_finishes_while_the_workers_are_counted_still_counts(
    runtime_paths: RuntimePaths,
    backend: _FakeBackend,
) -> None:
    """A worker whose start ends between the count of the workers that exist and of those starting counts once."""
    config = Config(agents={"code": AgentConfig(display_name="Code", named_workers=1, worker_scope="user_agent")})
    backend.hold_starts = threading.Event()
    first_started = threading.Event()

    def start_first() -> None:
        _run(backend, _call(runtime_paths, "a", config=config))
        first_started.set()

    def finish_the_first_start() -> None:
        # The listing has read no worker yet; the first worker now starts and leaves the starts in flight.
        assert backend.hold_starts is not None
        backend.hold_starts.set()
        assert first_started.wait(SETTLE_TIMEOUT_SECONDS)

    async with execution_resources(response=True):
        first = asyncio.create_task(asyncio.to_thread(start_first))
        assert await asyncio.to_thread(backend.entered.acquire, timeout=SETTLE_TIMEOUT_SECONDS)
        backend.after_listing = finish_the_first_start

        with pytest.raises(NamedWorkerError, match="already has 1 of the 1 named workers"):
            await asyncio.to_thread(_run, backend, _call(runtime_paths, "b", config=config))
        await first
        assert len(backend.workers) == 1


@pytest.mark.asyncio
async def test_reusing_a_named_worker_does_not_depend_on_the_deployment_list(
    runtime_paths: RuntimePaths,
    backend: _FakeBackend,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A namespace-wide list failure need not block a call to a healthy, already admitted worker."""
    async with execution_resources(response=True):
        call = _call(runtime_paths, "a")
        worker = _run(backend, call)

        def list_unavailable() -> frozenset[str]:
            msg = "cannot list Deployments"
            raise WorkerBackendError(msg)

        monkeypatch.setattr(backend, "named_worker_keys", list_unavailable)
        assert _run(backend, call) == worker
        with pytest.raises(WorkerBackendError, match="cannot list Deployments"):
            _run(backend, _call(runtime_paths, "new"))
        backend.workers.pop(worker.worker_key)
        with pytest.raises(WorkerBackendError, match="cannot list Deployments"):
            _run(backend, call)


@pytest.mark.parametrize("method", ["list_namespaced_deployment", "read_namespaced_deployment"])
@pytest.mark.asyncio
async def test_kubernetes_admission_read_timeout_releases_the_lock(
    runtime_paths: RuntimePaths,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    method: str,
) -> None:
    """Each admission read has a bounded request timeout, and a stall cannot wedge future calls."""
    kubernetes, apps, _core = _named_backend(tmp_path)
    monkeypatch.setattr(kubernetes_backend_module, "_NAMED_WORKER_REQUEST_TIMEOUT_SECONDS", 0.02, raising=False)
    stall = threading.Event()
    timeouts: list[float | None] = []

    def stalled(*_args: object, _request_timeout: float | None = None, **_kwargs: object) -> object:
        timeouts.append(_request_timeout)
        assert not stall.wait(_request_timeout if _request_timeout is not None else 0.1)
        msg = "Deployment read timed out"
        raise ReadTimeoutError(None, "/apis/apps/v1", msg)

    async with execution_resources(response=True):
        warm = _call(runtime_paths, "warm")
        first = _run(kubernetes, warm)
        request = _call(runtime_paths, "new") if method.startswith("list_") else warm
        with monkeypatch.context() as patch:
            patch.setattr(apps, method, stalled)
            with pytest.raises(WorkerBackendError, match=r"named worker admission.*read timed out"):
                await asyncio.wait_for(asyncio.to_thread(_run, kubernetes, request), SETTLE_TIMEOUT_SECONDS)
        assert timeouts == [0.02]
        reused = await asyncio.wait_for(asyncio.to_thread(_run, kubernetes, warm), SETTLE_TIMEOUT_SECONDS)
        assert (reused.worker_key, reused.incarnation) == (first.worker_key, first.incarnation)
        assert reused.status == "ready"


@pytest.mark.asyncio
async def test_a_worker_that_crashed_is_replaced_by_a_new_one(
    runtime_paths: RuntimePaths,
    backend: _FakeBackend,
) -> None:
    """The next call with the name of a failed worker removes what it left and starts again, and says so."""
    async with execution_resources(response=True):
        call = _call(runtime_paths, "e2e-0")
        crashed = _run(backend, call)
        assert call.header(crashed) == "[worker: e2e-0, started]"
        backend.record_failure(crashed.worker_key, "pod was evicted")

        replacement = _run(backend, call)

        assert backend.replaced == [crashed.worker_key]
        assert replacement.worker_key == crashed.worker_key
        assert replacement.worker_id != crashed.worker_id
        assert call.header(replacement) == "[worker: e2e-0, started]"


@pytest.mark.asyncio
async def test_cancelling_a_reply_retires_a_named_worker_whose_start_finishes_later(
    runtime_paths: RuntimePaths,
    backend: _FakeBackend,
) -> None:
    """Retirement must wait for a blocking start, even after its awaiting reply was cancelled."""
    config = Config(agents={"code": AgentConfig(display_name="Code", named_workers=1, worker_scope="user_agent")})
    pending: list[asyncio.Task[WorkerHandle]] = []
    release_start = threading.Event()
    backend.hold_starts = release_start

    async def reply() -> None:
        async with execution_resources(response=True):
            call = _call(runtime_paths, "build", config=config)
            pending.append(asyncio.create_task(asyncio.to_thread(_run, backend, call)))
            await asyncio.shield(pending[0])

    cancelled = asyncio.create_task(reply())
    try:
        assert await asyncio.to_thread(backend.entered.acquire, timeout=SETTLE_TIMEOUT_SECONDS)
        cancelled.cancel()
        with pytest.raises(asyncio.CancelledError):
            await cancelled
        # Drain any retirement the cancelled reply tried before its Deployment existed.
        await _retired(backend)
    finally:
        release_start.set()
    worker = await pending[0]

    assert await _retired(backend) == [worker.worker_key]
    assert backend.workers == {}
    async with execution_resources(response=True):
        _run(backend, _call(runtime_paths, "retry", config=config))
    assert len(await _retired(backend)) == 2


@pytest.mark.asyncio
async def test_a_call_whose_reply_ended_starts_no_worker(runtime_paths: RuntimePaths, backend: _FakeBackend) -> None:
    """A call that outlives its reply and that reply's jobs cannot start a worker nothing would remove."""
    async with execution_resources(response=True):
        call = _call(runtime_paths, "late")
        spec = call.worker_spec(WorkerSpec(_ALICE))

    with pytest.raises(NamedWorkerError, match="its owning reply or job has ended"):
        ensure_named_worker(cast("WorkerBackend", backend), spec, call)
    assert backend.specs == []


@pytest.mark.asyncio
async def test_a_removal_that_fails_is_left_to_cleanup(
    runtime_paths: RuntimePaths,
    backend: _FakeBackend,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One worker that cannot be removed does not keep the reply's other workers."""
    retire = backend.retire_worker

    def fail_one(worker_key: str) -> None:
        if worker_key == stuck:
            msg = "cluster unavailable"
            raise WorkerBackendError(msg)
        retire(worker_key)

    async with execution_resources(response=True):
        stuck, removed = (_run(backend, _call(runtime_paths, name)).worker_key for name in ("a", "b"))
        monkeypatch.setattr(backend, "retire_worker", fail_one)

    assert await _retired(backend) == [removed]
    assert list(backend.workers) == [stuck]


@pytest.mark.parametrize(
    ("name", "resource_profile", "message"),
    [
        ("Upper", None, "worker must be 1 to 32 lowercase letters"),
        ("-leading", None, "worker must be 1 to 32 lowercase letters"),
        ("a" * 33, None, "worker must be 1 to 32 lowercase letters"),
        ("a/b", None, "worker must be 1 to 32 lowercase letters"),
        (3, None, "worker must be 1 to 32 lowercase letters"),
        ("ok", "huge", "resource_profile must be small, standard, or large"),
        ("ok", None, "needs a live reply or job"),
    ],
)
def test_a_call_names_a_worker_only_with_usable_arguments_inside_a_reply(
    runtime_paths: RuntimePaths,
    name: object,
    resource_profile: object,
    message: str,
) -> None:
    """The arguments arrive as the model sent them, and no reply owns a worker named outside one."""
    with pytest.raises(NamedWorkerError, match=message):
        _call(runtime_paths, name, resource_profile)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"sandbox": "true"}, "sandbox must be a boolean"),
        ({"mount_dir": 123}, "mount_dir must be a workspace-relative directory path string"),
        ({"mount_read_only": "yes"}, "mount_read_only must be a boolean"),
        ({"sandbox": False, "mount_dir": "scratch"}, "mount_dir always runs in sandbox mode"),
        ({"mount_read_only": True}, "mount_read_only requires mount_dir"),
        ({"sandbox": True, "mount_read_only": True}, "mount_read_only requires mount_dir"),
        ({"mount_dir": ""}, "Invalid mount_dir"),
        ({"mount_dir": "   "}, "Invalid mount_dir"),
        ({"mount_dir": "/etc"}, "Invalid mount_dir"),
        ({"mount_dir": "../escape"}, "Invalid mount_dir"),
        ({"mount_dir": "a/../b"}, "Invalid mount_dir"),
        ({"mount_dir": "$HOME/sub"}, "Invalid mount_dir"),
        ({"mount_dir": "~/sub"}, "Invalid mount_dir"),
        ({"mount_dir": "a\x00b"}, "NUL bytes"),
        ({"mount_dir": "."}, "not the workspace root"),
        ({"mount_dir": "./"}, "not the workspace root"),
        ({"mount_dir": ".mindroom"}, "hidden or dot-prefixed"),
        ({"mount_dir": ".config"}, "hidden or dot-prefixed"),
        ({"mount_dir": "a/.git"}, "hidden or dot-prefixed"),
        ({"mount_dir": "./.mindroom"}, "hidden or dot-prefixed"),
    ],
)
async def test_sandbox_argument_validation(
    runtime_paths: RuntimePaths,
    kwargs: dict[str, object],
    message: str,
) -> None:
    """Invalid sandbox, mount_dir, and mount_read_only combinations raise NamedWorkerError."""
    async with execution_resources(response=True):
        with pytest.raises(NamedWorkerError, match=message):
            named_worker_call(
                "s1",
                None,
                agent_name="code",
                config=_CONFIG,
                runtime_paths=runtime_paths,
                turn_id=_TURN,
                **kwargs,
            )


@pytest.mark.asyncio
async def test_sandbox_options_lock_on_first_call_and_reuse_without_repeating(
    runtime_paths: RuntimePaths,
    backend: _FakeBackend,
) -> None:
    """First admission locks sandbox settings; follow-up calls reuse them and reject mismatches."""
    async with execution_resources(response=True):
        first_call = _call(runtime_paths, "sbx", mount_dir="./scratch/job1/", mount_read_only=True)
        assert first_call.sandbox == WorkerSandboxConfig(mount_dir="scratch/job1", mount_read_only=True)
        assert first_call.sandbox_specified is True

        first_spec_in = first_call.worker_spec(WorkerSpec(_ALICE, private_agent_names=frozenset()))
        assert first_spec_in.mirror_grantable_credentials is False
        first_handle, first_admitted = ensure_named_worker(cast("WorkerBackend", backend), first_spec_in, first_call)
        assert first_admitted.sandbox == WorkerSandboxConfig(mount_dir="scratch/job1", mount_read_only=True)
        assert first_admitted.mirror_grantable_credentials is False

        # Follow-up omitting sandbox flags inherits the locked sandbox and still strips credential mirroring.
        followup_call = _call(runtime_paths, "sbx")
        assert followup_call.sandbox is None
        assert followup_call.sandbox_specified is False
        followup_spec_in = followup_call.worker_spec(WorkerSpec(_ALICE, private_agent_names=frozenset()))
        followup_handle, followup_admitted = ensure_named_worker(
            cast("WorkerBackend", backend),
            followup_spec_in,
            followup_call,
        )
        assert followup_handle.worker_key == first_handle.worker_key
        assert followup_admitted.sandbox == WorkerSandboxConfig(mount_dir="scratch/job1", mount_read_only=True)
        assert followup_admitted.mirror_grantable_credentials is False

        # Repeating the exact same sandbox options is allowed.
        same_call = _call(runtime_paths, "sbx", sandbox=True, mount_dir="scratch/job1", mount_read_only=True)
        _run(backend, same_call)

        # Any conflicting sandbox option is refused, including sandbox=False or different mount_dir/RO.
        for bad_kwargs in (
            {"sandbox": False},
            {"sandbox": True},
            {"mount_dir": "scratch/job1"},
            {"mount_dir": "scratch/job2", "mount_read_only": True},
        ):
            with pytest.raises(NamedWorkerError, match="was started in sandbox mode"):
                _run(backend, _call(runtime_paths, "sbx", **bad_kwargs))

        # Unsandboxed worker refuses later sandbox=True.
        _run(backend, _call(runtime_paths, "plain"))
        with pytest.raises(NamedWorkerError, match="was started without sandbox mode"):
            _run(backend, _call(runtime_paths, "plain", sandbox=True))


def test_sandbox_mount_relative_path_validates_directory_without_symlinks(tmp_path: Path) -> None:
    """Pre-validation accepts non-hidden subdirectories and rejects root, hidden dirs, missing paths, files, and symlinks."""
    workspace = tmp_path / "agents" / "code" / "workspace"
    sub = workspace / "scratch" / "job1"
    sub.mkdir(parents=True)
    (workspace / ".mindroom").mkdir()
    (workspace / ".config").mkdir()
    (workspace / "a" / ".git").mkdir(parents=True)
    (workspace / "file.txt").write_text("hi", encoding="utf-8")
    outside = tmp_path / "outside"
    outside.mkdir()
    (workspace / "link").symlink_to(outside)

    assert (
        sandbox_mount_relative_path(
            storage_root=tmp_path,
            worker_key=_ALICE,
            private_agent_names=frozenset(),
            config=_CONFIG,
            sandbox=WorkerSandboxConfig(mount_dir=None),
        )
        is None
    )
    with pytest.raises(NamedWorkerError, match="not the workspace root"):
        sandbox_mount_relative_path(
            storage_root=tmp_path,
            worker_key=_ALICE,
            private_agent_names=frozenset(),
            config=_CONFIG,
            sandbox=WorkerSandboxConfig(mount_dir="."),
        )
    for hidden_dir in (".mindroom", ".config", "a/.git"):
        with pytest.raises(NamedWorkerError, match="hidden or dot-prefixed"):
            sandbox_mount_relative_path(
                storage_root=tmp_path,
                worker_key=_ALICE,
                private_agent_names=frozenset(),
                config=_CONFIG,
                sandbox=WorkerSandboxConfig(mount_dir=hidden_dir),
            )
    assert sandbox_mount_relative_path(
        storage_root=tmp_path,
        worker_key=_ALICE,
        private_agent_names=frozenset(),
        config=_CONFIG,
        sandbox=WorkerSandboxConfig(mount_dir="scratch/job1"),
    ) == Path("agents/code/workspace/scratch/job1")

    with pytest.raises(NamedWorkerError, match="does not exist"):
        sandbox_mount_relative_path(
            storage_root=tmp_path,
            worker_key=_ALICE,
            private_agent_names=frozenset(),
            config=_CONFIG,
            sandbox=WorkerSandboxConfig(mount_dir="missing"),
        )
    with pytest.raises(NamedWorkerError, match="real directory without symlinks"):
        sandbox_mount_relative_path(
            storage_root=tmp_path,
            worker_key=_ALICE,
            private_agent_names=frozenset(),
            config=_CONFIG,
            sandbox=WorkerSandboxConfig(mount_dir="file.txt"),
        )
    with pytest.raises(NamedWorkerError, match="without symlinks"):
        sandbox_mount_relative_path(
            storage_root=tmp_path,
            worker_key=_ALICE,
            private_agent_names=frozenset(),
            config=_CONFIG,
            sandbox=WorkerSandboxConfig(mount_dir="link"),
        )


@pytest.mark.parametrize(
    ("agent_name", "config", "env", "cleanup_runs", "message"),
    [
        ("code", _CONFIG, {}, True, None),
        ("other", _CONFIG, {}, True, "Named workers are off for this agent"),
        (None, _CONFIG, {}, True, "Named workers are off for this agent"),
        ("code", None, {}, True, "Named workers are off for this agent"),
        (
            "code",
            Config(agents={"code": AgentConfig(display_name="Code")}),
            {},
            True,
            "Named workers are off for this agent",
        ),
        *(
            (
                "code",
                Config(agents={"code": AgentConfig(display_name="Code", named_workers=2, **scope)}),
                {},
                True,
                message,
            )
            for scope, message in (
                # Only this scope's worker key names whose limit a named worker counts against.
                ({}, "per requester and agent"),
                ({"worker_scope": "shared"}, "per requester and agent"),
                ({"worker_scope": "user"}, "per requester and agent"),
                ({"private": AgentPrivateConfig(per="user")}, "per requester and agent"),
                ({"private": AgentPrivateConfig(per="user_agent")}, None),
            )
        ),
        ("code", _CONFIG, {"MINDROOM_WORKER_BACKEND": "docker"}, True, "need the kubernetes worker backend"),
        (
            "code",
            _CONFIG,
            {"MINDROOM_KUBERNETES_NAMED_WORKERS_MAX": "0"},
            True,
            "MINDROOM_KUBERNETES_NAMED_WORKERS_MAX",
        ),
        ("code", _CONFIG, {"MINDROOM_WORKER_CLEANUP_INTERVAL_SECONDS": "0"}, True, "idle-worker cleanup"),
        ("code", _CONFIG, {}, False, "idle-worker cleanup"),
    ],
)
def test_named_workers_need_the_agent_setting_the_kubernetes_backend_and_cleanup(
    tmp_path: Path,
    agent_name: str | None,
    config: Config | None,
    env: dict[str, str],
    cleanup_runs: bool,
    message: str | None,
) -> None:
    """Named workers are offered only where the agent may run them and cleanup removes what a reply leaves behind."""
    runtime_paths = resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "storage",
        process_env={"MINDROOM_WORKER_BACKEND": "kubernetes", "MINDROOM_WORKER_CLEANUP_INTERVAL_SECONDS": "30", **env},
    )

    def refusal() -> str | None:
        return named_shell_refusal(agent_name, config, runtime_paths, routed=True)

    if cleanup_runs:
        with idle_worker_cleanup_owner():
            result = refusal()
    else:
        result = refusal()

    assert (result is None) if message is None else (result is not None and message in result)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "normal_key",
    ["v1:default:shared:code", "v1:default:user:@alice:example.org", "v1:default:unscoped:code"],
)
async def test_a_worker_beside_a_normal_worker_that_is_not_per_requester_and_agent_is_refused(
    runtime_paths: RuntimePaths,
    backend: _FakeBackend,
    normal_key: str,
) -> None:
    """Whatever the config said when the call was read, the key the call is routed by decides whose limit applies."""
    async with execution_resources(response=True):
        with pytest.raises(NamedWorkerError, match="per requester and agent"):
            _run(backend, _call(runtime_paths, "a"), normal_key=normal_key)
    assert backend.specs == []


def test_a_backend_without_named_workers_refuses_them(runtime_paths: RuntimePaths) -> None:
    """Only a backend that limits and removes named workers runs them."""

    class _PlainBackend:
        backend_name = "docker"
        named_workers_max = 0

    call = NamedWorkerCall("a", None, 2, runtime_paths, named_module._NamedWorkerFleet(_TURN))

    with pytest.raises(NamedWorkerError, match="need the kubernetes worker backend"):
        ensure_named_worker(cast("WorkerBackend", _PlainBackend()), WorkerSpec(_ALICE), call)


# The shell tool: a call that names a worker is routed to it, and the result says which worker ran it.


def _identity() -> ToolExecutionIdentity:
    return ToolExecutionIdentity(
        channel="matrix",
        agent_name="code",
        requester_id="@alice:example.org",
        room_id="!room:example.org",
        thread_id="$thread",
        resolved_thread_id="$thread",
        session_id="session-1",
    )


def _runner_shell(paths: RuntimePaths, *, socket_path: str = "", **kwargs: Any) -> Toolkit:  # noqa: ANN401
    from mindroom.shell.supervisor import bind_shell_dispatch_context  # noqa: PLC0415

    with bind_shell_dispatch_context(socket_path=socket_path, process_environ=None, named_execution="named"):
        return get_tool_by_name("shell", paths, tools=builtin_tool_registry(), worker_target=None, **kwargs)


def _worker_shell(
    runtime_paths: RuntimePaths,
    config: Config = _CONFIG,
    name: str = "code",
) -> tuple[Toolkit, ResolvedWorkerTarget]:
    """Build the primary Kubernetes shell toolkit and its ordinary worker target."""
    target = resolve_worker_target(
        "user_agent",
        name,
        replace(_identity(), agent_name=name),
        private_agent_names=frozenset(),
    )
    shell = get_tool_by_name(
        "shell",
        runtime_paths,
        tools=builtin_tool_registry(),
        runs_in_worker=True,
        runtime_config=config,
        worker_target=target,
    )
    return shell, target


def _shell(runtime_paths: RuntimePaths) -> tuple[Callable[..., Any], ResolvedWorkerTarget]:
    shell, target = _worker_shell(runtime_paths)
    return _offered_entrypoint(shell, "run_worker_command"), target


def _tool_context(runtime_paths: RuntimePaths, turn_id: str = _TURN, *, config: Config = _CONFIG) -> ToolRuntimeContext:
    return make_test_tool_runtime_context(
        agent_name="code",
        target=MessageTarget.resolve(room_id="!room:example.org", thread_id="$thread", reply_to_event_id=None),
        requester_id="@alice:example.org",
        client=object(),
        config=config,
        runtime_paths=runtime_paths,
        relations=make_relation_lookup(),
        conversation_reader=make_conversation_reader_mock(),
        turn_id=turn_id,
    )


def _route_through(
    monkeypatch: pytest.MonkeyPatch,
    backend: _FakeBackend,
    responder: Callable[[str, dict[str, Any]], object] | None = None,
) -> list[tuple[str, dict[str, Any]]]:
    """Send the shell's worker calls to ``backend`` and a recording client, and return what the client was sent."""
    posts: list[tuple[str, dict[str, Any]]] = []
    monkeypatch.setattr(
        sandbox_proxy_module,
        "lease_worker_manager",
        lambda _runtime_paths, _proxy_config: _static_worker_manager_lease(backend),
    )
    monkeypatch.setattr(
        "mindroom.tool_system.sandbox_proxy.httpx.Client",
        _recording_client_class(captured_calls=posts, responder=responder),
    )
    return posts


@pytest.mark.asyncio
@pytest.mark.parametrize("competing", ["same", "sandbox", "image", "same-image"])
async def test_worker_job_approval_cannot_inherit_a_different_placement(
    runtime_paths: RuntimePaths,
    backend: _FakeBackend,
    monkeypatch: pytest.MonkeyPatch,
    competing: str,
) -> None:
    """A job's pending approval cannot adopt a sibling's newly locked placement."""
    if competing in {"image", "same-image"}:
        image = "runner/tools@sha256:" + "a" * 64
        runtime_paths = replace(
            runtime_paths,
            process_env={
                **runtime_paths.process_env,
                "MINDROOM_KUBERNETES_WORKER_ENVIRONMENTS_JSON": json.dumps(
                    {
                        "tools": {"image": image, "description": "Extra tools"},
                    },
                ),
                **({"MINDROOM_KUBERNETES_WORKER_IMAGE": image} if competing == "same-image" else {}),
            },
        )
    shell, _ = _worker_shell(runtime_paths)
    worker = toolkit_job_tools(shell, authored_name="shell")["run_worker_command"]
    actor = job_actor(replace(worker, function=replace(worker.function, gate=ToolGate.JOB)), name="code")
    posts = _route_through(monkeypatch, backend)
    config = _CONFIG.model_copy(update={"tool_approval": ToolApprovalConfig(default="require_approval")})
    context = _tool_context(runtime_paths, config=config)
    owner = context.execution_identity
    assert owner.room_id is not None
    assert owner.requester_id is not None
    runtime = await tool_job_runtime(runtime_paths.storage_root)
    cards = runtime.journal.principal("router@shared")
    await admit_room_membership(cards, owner.room_id, "join")

    async def send(delivery: MatrixDelivery) -> str:
        return "$" + delivery.delivery_id + ("-edit" if delivery.edits_event_id is not None else "")

    manager = approval_manager_for_test(
        runtime_paths,
        cards=cards,
        prepare_approval_event=AsyncMock(side_effect=lambda _room, _thread, content, _sender: content),
        send_approval_delivery=send,
        responder_principal_id=lambda _name: cards.principal_id,
    )
    monkeypatch.setattr(approval_manager, "get_approval_store", lambda: manager)
    try:
        with tool_runtime_context(context), background_runtime_scope(runtime_paths, runtime):
            async with execution_resources(response=True), asyncio.TaskGroup() as tasks:
                job_id = call_job_id(owner, "run", "call")
                command: dict[str, object] = {
                    "worker": "box",
                    "args": "true",
                    **({"sandbox": True} if competing in {"image", "same-image"} else {}),
                }
                result = tasks.create_task(call_job_tool(actor, "run_worker_command", command))
                card_event_id = "$script-approval:" + tool_job_run_id(job_id) + ":call"
                card = await wait_for_pending_card(cards.approvals, room_id=owner.room_id, card_event_id=card_event_id)
                content = await card_content(cards, card)
                assert content["arguments"] == command
                assert card.explicit_confirmation
                assert not card.offers_timed_approval
                assert not posts
                # A sibling reaches admission while the first command is still waiting for its decision.
                await worker.function.entrypoint(
                    worker="box",
                    args="printf sibling",
                    sandbox=competing != "same",
                    **({"environment": "tools"} if competing in {"image", "same-image"} else {}),
                )
                assert len(posts) == 1
                approved = await resolve_card_event(
                    cards.approvals,
                    room_id=owner.room_id,
                    card_event_id=card_event_id,
                    requested_status="approved",
                    reason=None,
                    metadata=ApprovalDecisionMetadata(resolved_by=owner.requester_id, resolved_at="now"),
                )
                assert approved.recorded_status == "approved"
            outcome = result.result()
        if competing != "same":
            assert outcome.is_error
            assert "placement changed" in str(outcome.content)
            assert len(backend.specs) == 1
            assert len(posts) == 1
        else:
            assert not outcome.is_error
            assert len(posts) == 2
    finally:
        await manager.shutdown()
        await runtime.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("placement_changes", [False, True])
async def test_worker_job_policy_can_approve_without_a_card(
    runtime_paths: RuntimePaths,
    backend: _FakeBackend,
    monkeypatch: pytest.MonkeyPatch,
    placement_changes: bool,
) -> None:
    """An auto-approved policy decision must not be mistaken for a saved human approval."""
    shell, _ = _worker_shell(runtime_paths)
    worker = toolkit_job_tools(shell, authored_name="shell")["run_worker_command"]
    actor = job_actor(replace(worker, function=replace(worker.function, gate=ToolGate.JOB)), name="code")
    config = _CONFIG.model_copy(
        update={
            "tool_approval": ToolApprovalConfig.model_validate(
                {
                    "default": "auto_approve",
                    "rules": [
                        {"match": "run_worker_command", "arguments": {"sandbox": True}, "action": "require_approval"},
                    ],
                },
            ),
        },
    )
    posts = _route_through(monkeypatch, backend)
    if placement_changes:

        async def evaluate_then_admit(*args: Any, **kwargs: Any) -> tuple[bool, float]:  # noqa: ANN401 - evaluator seam
            decision = await evaluate_tool_approval(*args, **kwargs)
            await worker.function.entrypoint(worker="box", args="printf sibling", sandbox=True)
            return decision

        monkeypatch.setattr(approval_response, "evaluate_tool_approval", evaluate_then_admit)
    runtime = await tool_job_runtime(runtime_paths.storage_root)
    try:
        with (
            tool_runtime_context(_tool_context(runtime_paths, config=config)),
            background_runtime_scope(
                runtime_paths,
                runtime,
            ),
        ):
            async with execution_resources(response=True):
                outcome = await call_job_tool(actor, "run_worker_command", {"worker": "box", "args": "true"})
        assert outcome.is_error == placement_changes, outcome.content
        if placement_changes:
            assert "placement changed" in str(outcome.content)
        assert len(posts) == 1
    finally:
        await runtime.shutdown()


@pytest.mark.asyncio
async def test_worker_job_auto_policy_checks_earlier_detached_approval(
    runtime_paths: RuntimePaths,
    backend: _FakeBackend,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The same job call may resume after the image and its approval policy have changed."""
    shell, _ = _worker_shell(runtime_paths)
    worker = toolkit_job_tools(shell, authored_name="shell")["run_worker_command"]
    actor = job_actor(replace(worker, function=replace(worker.function, gate=ToolGate.JOB)), name="code")
    posts = _route_through(monkeypatch, backend)
    context = _tool_context(runtime_paths)
    owner = context.execution_identity
    assert owner.room_id is not None
    assert owner.requester_id is not None
    runtime = await tool_job_runtime(runtime_paths.storage_root)
    cards = runtime.journal.principal("router@shared")
    await admit_room_membership(cards, owner.room_id, "join")

    def manager_for(paths: RuntimePaths) -> approval_manager.ApprovalManager:
        async def send(delivery: MatrixDelivery) -> str:
            return "$" + delivery.delivery_id + ("-edit" if delivery.edits_event_id is not None else "")

        return approval_manager_for_test(
            paths,
            cards=cards,
            prepare_approval_event=AsyncMock(side_effect=lambda _r, _t, content, _s: content),
            send_approval_delivery=send,
            responder_principal_id=lambda _name: cards.principal_id,
        )

    old_paths = replace(
        runtime_paths,
        process_env={**runtime_paths.process_env, "MINDROOM_KUBERNETES_WORKER_IMAGE": "runner:old"},
    )
    old_manager, manager = manager_for(old_paths), manager_for(runtime_paths)
    monkeypatch.setattr(approval_manager, "get_approval_store", lambda: manager)
    args = {"worker": "box", "args": "true"}
    run_id = tool_job_run_id(call_job_id(owner, "run", "call"))
    try:
        async with asyncio.TaskGroup() as tasks:
            pending = tasks.create_task(
                old_manager.request_background_approval(
                    origin=BackgroundScriptToolOrigin(
                        run_id,
                        "call",
                        owner.requester_id,
                        "shell",
                        "run_worker_command",
                    ),
                    owner_kind="job",
                    room_id=owner.room_id,
                    thread_id=owner.resolved_thread_id,
                    agent_name="code",
                    requester_id=owner.requester_id,
                    approver_user_id=owner.requester_id,
                    tool_name="run_worker_command",
                    arguments=args,
                    timeout_seconds=20,
                ),
            )
            card_id = f"$script-approval:{run_id}:call"
            await wait_for_pending_card(cards.approvals, room_id=owner.room_id, card_event_id=card_id)
            await resolve_card_event(
                cards.approvals,
                room_id=owner.room_id,
                card_event_id=card_id,
                requested_status="approved",
                reason=None,
                metadata=ApprovalDecisionMetadata(resolved_by=owner.requester_id, resolved_at="now"),
            )
        assert pending.result().status == "approved"
        with tool_runtime_context(context), background_runtime_scope(runtime_paths, runtime):
            async with execution_resources(response=True):
                outcome = await call_job_tool(actor, "run_worker_command", args)
        assert outcome.is_error
        assert "Saved approval" in str(outcome.content)
        assert not posts
    finally:
        await old_manager.shutdown()
        await manager.shutdown()
        await runtime.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["before_start", "before_dispatch"])
async def test_retained_named_worker_rechecks_live_route(
    runtime_paths: RuntimePaths,
    backend: _FakeBackend,
    monkeypatch: pytest.MonkeyPatch,
    phase: str,
) -> None:
    """A retained worker shell must still be routed at admission and after provisioning."""
    worker, _ = _shell(runtime_paths)
    revoked = _CONFIG.model_copy(
        update={"agents": {"code": _CONFIG.agents["code"].model_copy(update={"worker_tools": []})}},
    )
    live = revoked if phase == "before_start" else _CONFIG
    posts = _route_through(monkeypatch, backend)
    ensure = backend.ensure_worker

    def revoke_after_start(*args: Any, **kwargs: Any) -> WorkerHandle:  # noqa: ANN401 - fake backend seam
        nonlocal live
        handle = ensure(*args, **kwargs)
        live = revoked
        return handle

    monkeypatch.setattr(backend, "ensure_worker", revoke_after_start)
    with tool_runtime_context(replace(_tool_context(runtime_paths), config_provider=lambda: live)):
        async with execution_resources(response=True, jobs_enabled=False):
            with pytest.raises(NamedWorkerError, match="worker-routed shell"):
                await worker(worker="box", args="true")
    assert len(backend.specs) == int(phase == "before_dispatch")
    assert not posts


@pytest.mark.asyncio
async def test_a_shell_call_runs_in_the_worker_it_names(
    runtime_paths: RuntimePaths,
    backend: _FakeBackend,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A routed shell call reaches the named worker's own endpoint and leads its result with the worker."""
    posts = _route_through(monkeypatch, backend)
    shell, target = _shell(runtime_paths)
    assert target.worker_key is not None

    with tool_runtime_context(_tool_context(runtime_paths)):
        async with execution_resources(response=True):
            normal = await _offered_entrypoint(_worker_shell(runtime_paths)[0], "run_shell_command")("echo hi")
            first = await shell("e2e-0", "echo hi", resource_profile="large")
            again = await shell("e2e-0", "echo hi", tail=100, kill_after=30)
            named_endpoint = backend.workers[backend.specs[-1].worker_key].endpoint

    assert (normal, first, again) == (
        "sandbox-result",
        "[worker: e2e-0, started]\nsandbox-result",
        "[worker: e2e-0]\nsandbox-result",
    )
    normal_spec, named_spec, reused_spec = backend.specs
    assert normal_spec == WorkerSpec(target.worker_key, private_agent_names=frozenset())
    assert named_spec == reused_spec
    assert pinned_worker_state_scope_key(named_spec.worker_key) == target.worker_key
    assert (named_spec.state_scope_worker_key, named_spec.resource_profile) == (target.worker_key, "large")
    # Each request goes to its own worker and names that worker's key, with the agent's own scope and identity.
    (normal_url, normal_post), (named_url, named_post), (again_url, again_post) = posts
    assert normal_url != named_url == again_url == named_endpoint
    assert again_post["kwargs"] == {"args": "echo hi", "tail": 100, "kill_after": 30}
    assert (named_post["worker_key"], named_post["worker_scope"]) == (named_spec.worker_key, "user_agent")
    assert named_post["execution_identity"] == normal_post["execution_identity"]
    assert await _retired(backend) == [named_spec.worker_key]


@pytest.mark.asyncio
async def test_named_explicit_redirect_reports_worker_start_without_a_preview(
    runtime_paths: RuntimePaths,
    backend: _FakeBackend,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An explicit receipt still reports that the named worker started on the first call."""
    saved: dict[str, object] = {"status": "saved_to_file", "path": "out.txt", "bytes": 3, "format": "text"}
    _route_through(monkeypatch, backend, responder=lambda *_: {"ok": True, "result": {"mindroom_tool_output": saved}})
    shell, _ = _shell(runtime_paths)
    with tool_runtime_context(_tool_context(runtime_paths)):
        async with execution_resources(response=True):
            first = await shell("build", "echo hi", mindroom_output_path="out.txt")
            again = await shell("build", "echo hi", mindroom_output_path="out.txt")
    assert first == {"mindroom_tool_output": {**saved, "worker": "[worker: build, started]"}}
    assert again == {"mindroom_tool_output": {**saved, "worker": "[worker: build]"}}


_MISSING = "/missing-program-xyz"
_LONG_MISSING = "/" + "/".join(["d" * 200] * 15)
_NEVER_SAVED = 1_000_000


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("command", "exit_code", "threshold", "printed"),
    [
        (["bash", "-c", "printf '%100s' shard-output"], 0, 32, "shard-output"),
        (["bash", "-c", "printf '%100s' shard-output; exit 17"], 17, 32, "shard-output"),
        # A program the worker cannot start ends as a command that failed with a shell's words, saved or not.
        ([_MISSING], 127, 1, f"Stderr:\n{_MISSING}: No such file or directory\n"),
        ([_MISSING], 127, 32, f"Stderr:\n{_MISSING}: No such file or directory\n"),
        ([_MISSING], 127, _NEVER_SAVED, f"Stderr:\n{_MISSING}: No such file or directory\n"),
        (["missing-program-xyz"], 127, _NEVER_SAVED, "Stderr:\nmissing-program-xyz: command not found\n"),
        ([_LONG_MISSING], 127, _NEVER_SAVED, f"Stderr:\n{_LONG_MISSING}: No such file or directory\n"),
        (["/etc/passwd"], 126, 32, "Stderr:\n/etc/passwd: Permission denied\n"),
    ],
)
async def test_a_cli_call_reads_saved_output_from_its_named_worker(  # noqa: PLR0915 - Capture through worker and CLI.
    runtime_paths: RuntimePaths,
    backend: _FakeBackend,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    command: list[str],
    exit_code: int,
    threshold: int,
    printed: str,
) -> None:
    """A CLI call's receipt keeps the real exit status and saved output path, whether or not the runner saves it."""
    from uuid import uuid4  # noqa: PLC0415

    from mindroom.agent_cli.protocol import ToolCallOperation  # noqa: PLC0415
    from mindroom.agent_cli.session import CliTurnOwner  # noqa: PLC0415
    from mindroom.agent_cli.shell_contract import AgentCliShellEnv  # noqa: PLC0415
    from mindroom.tool_system.output_files import ToolOutputFilePolicy  # noqa: PLC0415
    from tests.minimal_agent_fixtures import settled_receipt  # noqa: PLC0415
    from tests.support.turn_inputs import live_turn_tools_for_test  # noqa: PLC0415
    from tests.test_agent_tool_calls import _catalog, _toolkit  # noqa: PLC0415

    worker_paths = resolve_primary_runtime_paths(
        config_path=tmp_path / "runner.yaml",
        storage_path=tmp_path / "runner-storage",
        process_env={"MINDROOM_SANDBOX_RUNNER_MODE": "true"},
    )
    runner_shell = _runner_shell(
        worker_paths,
        runs_in_worker=False,
        tool_output_workspace_root=tmp_path,
        tool_output_auto_save_threshold_bytes=threshold,
    )
    result = await _offered_entrypoint(runner_shell, "run_shell_command")(command)
    is_error = isinstance(result, ToolOutcome) and result.is_error
    assert is_error is bool(exit_code)
    wire_result = (
        (result.saved_output if result.saved_output is not None else result.content)
        if isinstance(result, ToolOutcome)
        else result
    )
    saved_path = None
    if threshold != _NEVER_SAVED:
        receipt = wire_result["mindroom_tool_output"]
        assert receipt["auto_saved"] is True
        saved_path = receipt["path"]
        assert printed.strip() in (tmp_path / saved_path).read_text()
    _route_through(
        monkeypatch,
        backend,
        responder=lambda _url, _payload: {"ok": True, "result": wire_result, "is_error": is_error},
    )
    shell, _target = _shell(runtime_paths)

    async def run_worker_command(args: list[str], worker: str) -> object:
        """Send the command to the named worker through its ordinary shell proxy."""
        return await shell(worker, args)

    async def authorize(_key: object, _args: object) -> None:
        pass

    catalog = await _catalog(tmp_path, [_toolkit("shell", run_worker_command)])
    catalog.authority = _tool_context(runtime_paths)
    owner = live_turn_tools_for_test(
        CliTurnOwner(catalog.runtime_context.execution_identity, _TURN, "run"),
        catalog=catalog,
        authorize=authorize,
        output_file_policy=ToolOutputFilePolicy(workspace_root=tmp_path, auto_save_threshold_bytes=threshold),
    )
    owner.shell_env = AgentCliShellEnv("http://127.0.0.1:9", "test-grant")
    async with execution_resources(response=True), owner._window("driver") as window:
        queued = await owner.operation(
            window=window,
            operation=ToolCallOperation(
                operation="tools.call",
                call_id=uuid4(),
                toolkit="shell",
                function="run_worker_command",
                arguments={"args": command, "worker": "shard"},
            ),
        )
        cli_receipt = await settled_receipt(owner, queued["call_id"])
    await owner.close()

    # `workers run` streams its command's output instead, so only a `tools call` reads a result the runner formatted.
    assert cli_receipt["status"] == ("failed" if exit_code else "completed")
    outcome = cli_receipt["outcome"]
    if saved_path is not None:
        saved_to = outcome["mindroom_tool_output"]
        assert saved_to["path"] == saved_path
        assert saved_to.get("exit_code") == (exit_code or None)
        assert saved_to["preview_position"] == "tail"
        outcome = saved_to["preview"]
    header, _, body = outcome.partition("\n")
    assert header == "[worker: shard, started]"
    exit_header = f"Exit code {exit_code}\n"
    if saved_path is None:
        assert body.startswith(exit_header) is bool(exit_code)
        assert printed.strip() in body
    else:
        assert len(body.encode()) <= threshold
        if exit_code and len(exit_header) <= threshold:
            assert body.startswith(exit_header)
        assert printed.rstrip().endswith(body.rsplit("\n", 1)[-1].lstrip())


@pytest.mark.asyncio
@pytest.mark.parametrize(("named_workers", "scope"), [(0, "user_agent"), (2, "shared")])
@pytest.mark.parametrize("hidden", [{"worker": "build"}, {"resource_profile": "large"}])
async def test_cli_catalog_explains_why_named_workers_are_not_offered(
    hidden: dict[str, str],
    named_workers: int,
    scope: str,
    tmp_path: Path,
    runtime_paths: RuntimePaths,
    backend: _FakeBackend,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The real CLI dispatch refuses a hidden named-worker argument as such a refusal, so `workers run` exits 125."""
    from uuid import uuid4  # noqa: PLC0415

    from mindroom.agent_cli.main import main  # noqa: PLC0415
    from mindroom.agent_cli.protocol import ToolCallOperation  # noqa: PLC0415
    from mindroom.agent_cli.session import CliTurnOwner  # noqa: PLC0415
    from mindroom.agent_cli.shell_contract import AgentCliShellEnv  # noqa: PLC0415
    from mindroom.tool_system.output_files import ToolOutputFilePolicy  # noqa: PLC0415
    from mindroom.tool_system.tool_access import ToolKey  # noqa: PLC0415
    from tests.minimal_agent_fixtures import settled_receipt  # noqa: PLC0415
    from tests.support.turn_inputs import live_turn_tools_for_test  # noqa: PLC0415
    from tests.test_agent_tool_calls import _catalog  # noqa: PLC0415

    config = Config(agents={"code": AgentConfig(display_name="Code", named_workers=named_workers, worker_scope=scope)})
    target = resolve_worker_target(scope, "code", _identity(), private_agent_names=frozenset())
    shell = get_tool_by_name(
        "shell",
        runtime_paths,
        tools=builtin_tool_registry(),
        runs_in_worker=True,
        runtime_config=config,
        worker_target=target,
    )
    posts = _route_through(monkeypatch, backend)
    catalog = await _catalog(tmp_path, [replace(adapt_toolkit(shell, key="shell"), name="shell")])
    catalog.authority = _tool_context(runtime_paths, config=config)
    binding = await catalog.bind(ToolKey("shell", "run_shell_command"))
    assert binding.function.parameters["additionalProperties"] is False
    assert {"worker", "resource_profile"}.isdisjoint(binding.function.parameters["properties"])

    async def authorize(_key: object, _args: object) -> None:
        pass

    owner = live_turn_tools_for_test(
        CliTurnOwner(catalog.runtime_context.execution_identity, _TURN, "run"),
        catalog=catalog,
        authorize=authorize,
        output_file_policy=ToolOutputFilePolicy(tmp_path),
    )
    owner.shell_env = AgentCliShellEnv("http://127.0.0.1:9", "test-grant")
    try:
        async with execution_resources(response=True), owner._window("driver") as window:
            queued = await owner.operation(
                window=window,
                operation=ToolCallOperation(
                    operation="tools.call",
                    call_id=uuid4(),
                    toolkit="shell",
                    function="run_worker_command",
                    arguments={"args": ["true"], "kill_after": 3600, "tail": 100} | hidden,
                ),
            )
            receipt = await settled_receipt(owner, queued["call_id"])
    finally:
        await owner.close()

    assert receipt["status"] == "failed"
    reason = "Named workers are off" if named_workers == 0 else "per requester and agent"
    assert reason in str(receipt["outcome"])
    assert receipt["error_kind"] == "named_worker_refusal"
    assert not posts

    class Client:
        def operation(self, _payload: object) -> dict[str, object]:
            return receipt

        def stream(self, _call_id: str) -> object:
            return iter([receipt])

    monkeypatch.setattr("mindroom.agent_cli.main.AgentCliClient", Client)
    assert main(["workers", "run", "build", "--", "true"]) == 125
    assert capsys.readouterr().err == f"mindroom-agent: {receipt['outcome']}\n"


@pytest.mark.asyncio
async def test_a_stopped_shell_call_is_stopped_in_its_named_worker(
    runtime_paths: RuntimePaths,
    backend: _FakeBackend,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancelling a call sends the stop to the named worker that runs its command, which kills its process group."""
    running, stopped = threading.Event(), threading.Event()

    def responder(url: str, _payload: dict[str, Any]) -> object:
        if url.endswith("/execute/cancel"):
            stopped.set()
            return {"cancelled": True}
        running.set()
        assert stopped.wait(SETTLE_TIMEOUT_SECONDS)
        return {"ok": False, "error": "Tool call was cancelled.", "failure_kind": "tool"}

    posts = _route_through(monkeypatch, backend, responder)
    shell, _target = _shell(runtime_paths)

    with tool_runtime_context(_tool_context(runtime_paths)):
        async with execution_resources(response=True):
            call = asyncio.create_task(shell("e2e-0", "sleep 600"))
            assert await asyncio.to_thread(running.wait, SETTLE_TIMEOUT_SECONDS)
            call.cancel()
            with pytest.raises(asyncio.CancelledError):
                await call
            assert await asyncio.to_thread(stopped.wait, SETTLE_TIMEOUT_SECONDS)
            [worker] = backend.workers.values()

    (execute_url, execute), (cancel_url, cancel) = posts
    assert execute_url == worker.endpoint
    assert cancel_url == f"{worker.endpoint}/cancel"
    assert cancel["request_id"] == execute["request_id"]
    # The reply ended with the stop, so its worker goes too.
    assert await _retired(backend) == [worker.worker_key]


@pytest.mark.asyncio
async def test_a_shell_call_after_its_worker_crashed_runs_in_a_new_one(
    runtime_paths: RuntimePaths,
    backend: _FakeBackend,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A worker that dies under a command fails that call, and the next call with its name says it started anew."""
    crash = threading.Event()

    def responder(url: str, _payload: dict[str, Any]) -> object:
        if crash.is_set():
            raise httpx.ConnectError(url)
        return {"ok": True, "result": "sandbox-result"}

    _route_through(monkeypatch, backend, responder)
    shell, _target = _shell(runtime_paths)

    with tool_runtime_context(_tool_context(runtime_paths)):
        async with execution_resources(response=True):
            assert await shell("e2e-0", "true") == "[worker: e2e-0, started]\nsandbox-result"
            [crashed] = backend.workers.values()
            crash.set()
            with pytest.raises(httpx.ConnectError):
                await shell("e2e-0", "true")
            assert backend.workers[crashed.worker_key].status == "failed"
            crash.clear()

            assert await shell("e2e-0", "true") == "[worker: e2e-0, started]\nsandbox-result"

    assert backend.replaced == [crashed.worker_key]
    assert await _retired(backend) == [crashed.worker_key]


@pytest.mark.asyncio
async def test_a_refused_shell_call_fails_with_the_reason_and_starts_nothing(
    runtime_paths: RuntimePaths,
    backend: _FakeBackend,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A call that names a worker outside a reply fails before anything is started or sent."""
    posts = _route_through(monkeypatch, backend)
    shell, _target = _shell(runtime_paths)

    with (
        tool_runtime_context(_tool_context(runtime_paths)),
        pytest.raises(NamedWorkerError, match="needs a live reply or job"),
    ):
        await shell("e2e-0", "true")

    assert (backend.specs, posts) == ([], [])


@pytest.mark.parametrize("named_workers", [0, 2])
@pytest.mark.parametrize("deployment_limit", [0, 16])
def test_the_shell_offers_named_workers_only_to_an_agent_that_may_run_them(
    runtime_paths: RuntimePaths,
    named_workers: int,
    deployment_limit: int,
) -> None:
    """The model sees worker arguments only when its deployment and agent may name workers."""
    runtime_paths = replace(
        runtime_paths,
        process_env={
            **runtime_paths.process_env,
            "MINDROOM_KUBERNETES_NAMED_WORKERS_MAX": str(deployment_limit),
        },
    )
    enabled = bool(named_workers and deployment_limit)
    config = Config(
        agents={"code": AgentConfig(display_name="Code", named_workers=named_workers, worker_scope="user_agent")},
    )
    target = resolve_worker_target("user_agent", "code", _identity(), private_agent_names=frozenset())
    shell = get_tool_by_name(
        "shell",
        runtime_paths,
        tools=builtin_tool_registry(),
        runs_in_worker=True,
        runtime_config=config,
        worker_target=target,
    )
    ordinary = toolkit_function(shell, "run_shell_command")
    assert ordinary is not None
    assert set(ordinary.parameters["properties"]) == {"args", "tail", "kill_after", "workdir"}
    worker = toolkit_function(shell, "run_worker_command")
    assert (worker is not None) is enabled
    if worker is not None:
        assert set(worker.parameters["required"]) == {"worker", "args"}
        assert {"worker", "resource_profile", "sandbox", "mount_dir", "mount_read_only"} <= set(
            worker.parameters["properties"],
        )


@pytest.mark.parametrize("named_workers", [0, 2])
@pytest.mark.parametrize("deferred", [False, True], ids=["eager", "deferred"])
@pytest.mark.parametrize("off_cluster", [False, True], ids=["workspace", "scratch"])
def test_a_minimal_agent_is_told_of_named_workers_only_when_it_may_run_them(
    runtime_paths: RuntimePaths,
    scratch_paths: RuntimePaths,
    named_workers: int,
    deferred: bool,
    off_cluster: bool,
) -> None:
    """Minimal Bash has no ``worker`` argument, so its prompt names the command that runs in a named worker."""
    paths = scratch_paths if off_cluster else runtime_paths
    config = Config(
        models={"default": ModelConfig(provider="openai", id="test-model")},
        agents={
            "code": AgentConfig(
                display_name="Code",
                tools=[{"shell": {"defer": True}}] if deferred else ["shell"],
                worker_tools=[] if off_cluster else ["shell"],
                named_workers=named_workers,
                worker_scope="user_agent",
            ),
        },
    )
    persist_entity_accounts(config, paths)
    build = agents.create_agent(
        "code",
        config,
        paths,
        _identity(),
        agent_mode="minimal",
        knowledge=None,
        model=turn_model(config, paths, "code"),
        plugins=config_plugins(config, paths),
    )
    turn = minimal_turn(
        build,
        session_preamble="",
        transient_memory="",
        system_enrichment=(),
        transient_enrichment=(),
    )

    prompt = system_text(turn.system_messages)
    assert ("mindroom-agent workers run NAME -- COMMAND" in prompt) is bool(named_workers)
    assert ("on the same workspace" in prompt) is bool(named_workers and not off_cluster)
    if off_cluster and named_workers:
        assert "empty Kubernetes scratch" in prompt
        assert "Mounts are unavailable" in prompt
        assert "Use `--input` for files and `--env` for exported variables" in prompt
        assert "ordinary Bash commands stay local" in prompt


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("filters", "offered"),
    [({}, True), ({"include_tools": ["run_shell_command"]}, False), ({"exclude_tools": ["run_worker_command"]}, False)],
)
async def test_minimal_deferred_shell_advertises_only_offered_workers(
    runtime_paths: RuntimePaths,
    filters: dict[str, list[str]],
    offered: bool,
) -> None:
    """The bootstrap's CLI hint must agree with the deferred factory's actual shell surface."""
    config = Config(
        models={"default": ModelConfig(provider="openai", id="test-model")},
        agents={
            "code": AgentConfig(
                display_name="Code",
                tools=[{"shell": {"defer": True, **filters}}],
                worker_tools=["shell"],
                named_workers=1,
                worker_scope="user_agent",
            ),
        },
    )
    persist_entity_accounts(config, runtime_paths)
    build = agents.create_agent(
        "code",
        config,
        runtime_paths,
        _identity(),
        agent_mode="minimal",
        knowledge=None,
        model=turn_model(config, runtime_paths, "code"),
        plugins=config_plugins(config, runtime_paths),
    )
    shell = next(entry for entry in build.surface.deferred if entry.name == "shell")
    assert any(fn.name == "run_worker_command" for fn in (await shell.materialize()).functions) is offered
    turn = minimal_turn(build, session_preamble="", transient_memory="", system_enrichment=(), transient_enrichment=())
    assert ("mindroom-agent workers run NAME -- COMMAND" in system_text(turn.system_messages)) is offered


@pytest.mark.asyncio
async def test_a_shell_outside_a_worker_refuses_to_name_one(tmp_path: Path) -> None:
    """A shell that runs in MindRoom's own process has no worker to route a named call to."""
    runtime_paths = resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "storage",
        process_env={},
    )
    config = Config(agents={"code": AgentConfig(display_name="Code", named_workers=2)})
    config.defaults.allow_shell_without_worker = True
    shell = get_tool_by_name(
        "shell",
        runtime_paths,
        tools=builtin_tool_registry(),
        runs_in_worker=False,
        runtime_config=config,
        worker_target=None,
    )

    assert toolkit_function(shell, "run_worker_command") is None
    entrypoint = _offered_entrypoint(shell, "run_shell_command")
    for stale in ({"worker": "e2e-0"}, {"worker": None}, {"sandbox": False}):
        with pytest.raises((TypeError, ValueError)):
            await entrypoint("true", **stale)
    assert await entrypoint(["echo", "ok"]) == "ok"


@pytest.mark.asyncio
@pytest.mark.parametrize("supervised", [False, True])
async def test_named_shell_launch_errors_fail_the_tool_without_matching_command_output(
    tmp_path: Path,
    supervised: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Named launch errors fail the tool without treating successful command output as a diagnostic."""
    from mindroom.shell.supervisor import SHELL_SUPERVISOR_SOCKET_ENV  # noqa: PLC0415

    process_env = {"MINDROOM_SANDBOX_RUNNER_MODE": "true"}
    if supervised:
        monkeypatch.setenv(SHELL_SUPERVISOR_SOCKET_ENV, str(tmp_path / "missing.sock"))
    else:
        monkeypatch.delenv(SHELL_SUPERVISOR_SOCKET_ENV, raising=False)
    runtime_paths = resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "storage",
        process_env=process_env,
    )
    shell = get_tool_by_name(
        "shell",
        runtime_paths,
        tools=builtin_tool_registry(),
        runs_in_worker=False,
        worker_target=None,
    )
    call = _offered_entrypoint(shell, "run_shell_command")
    named = _offered_entrypoint(
        _runner_shell(
            runtime_paths,
            socket_path=str(tmp_path / "missing.sock") if supervised else "",
            runs_in_worker=False,
        ),
        "run_shell_command",
    )
    command = ["definitely-not-a-binary-xyz", "arg"]
    if supervised:
        diagnostic = "Shell supervisor is unavailable"
        unscoped = await call(command)
        assert isinstance(unscoped, ToolOutcome)
        assert unscoped.is_error
        assert diagnostic in unscoped.content
        with pytest.raises(ValueError, match=diagnostic):
            await named(command)
    else:
        unscoped = await call(command)
        assert isinstance(unscoped, ToolOutcome)
        assert unscoped.is_error
        assert "definitely-not-a-binary-xyz" in unscoped.content
        # A program that cannot start ends as a command that printed a shell's words and exited with its code.
        said = "definitely-not-a-binary-xyz: command not found"
        failed = await named(command)
        assert failed == ToolOutcome(
            content=f"Exit code 127\nStderr:\n{said}",
            is_error=True,
            counts_as_tool_failure=False,
        )
        assert failed == await named(["bash", "-c", f"echo '{said}' >&2; exit 127"])
        assert await named(["printf", "Error: ordinary output"]) == "Error: ordinary output"


@pytest.mark.asyncio
async def test_a_named_launch_failure_saves_to_an_output_path_as_a_failed_command_does(tmp_path: Path) -> None:
    """A program that cannot start replaces an existing output file with what a command that failed so would save."""
    runner_paths = resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "storage",
        process_env={"MINDROOM_SANDBOX_RUNNER_MODE": "true"},
    )
    shell = _runner_shell(
        runner_paths,
        runs_in_worker=False,
        tool_output_workspace_root=tmp_path,
    )
    call = _offered_entrypoint(shell, "run_shell_command")
    said = f"{_MISSING}: No such file or directory"
    for name in ("launch.txt", "failed.txt"):
        (tmp_path / name).write_text("previous contents")

    launch_outcome = await call([_MISSING], mindroom_output_path="launch.txt")
    assert isinstance(launch_outcome, ToolOutcome)
    assert launch_outcome.is_error
    launch = launch_outcome.saved_output
    assert launch is not None
    command = ["bash", "-c", f"echo '{said}' >&2; exit 127"]
    failed_outcome = await call(command, mindroom_output_path="failed.txt")
    assert isinstance(failed_outcome, ToolOutcome)
    assert failed_outcome.is_error
    failed = failed_outcome.saved_output
    assert failed is not None

    assert launch["mindroom_tool_output"] == {**failed["mindroom_tool_output"], "path": "launch.txt"}
    assert launch["mindroom_tool_output"]["exit_code"] == 127
    assert launch["mindroom_tool_output"]["overwritten"] is True
    saved = (tmp_path / "launch.txt").read_text()
    assert saved == (tmp_path / "failed.txt").read_text() == f"Exit code 127\nStderr:\n{said}\n"


@pytest.mark.asyncio
async def test_a_response_turn_owns_the_named_workers_of_its_calls(
    runtime_paths: RuntimePaths,
    backend: _FakeBackend,
) -> None:
    """A call made during a turn can name a worker of that turn, which goes when the turn ends."""
    started: list[str] = []

    async def attempt(_run_state: object, _continuation: object) -> AsyncGenerator[str | AttemptResolved]:
        started.append(_run(backend, _call(runtime_paths, "e2e-0")).worker_key)
        yield AttemptResolved(CompletedAttempt(replayable_text="done", has_visible_content=True))

    with tool_runtime_context(_tool_context(runtime_paths)):
        with pytest.raises(NamedWorkerError, match="needs a live reply or job"):
            _call(runtime_paths, "e2e-0")
        await _collect_turn(attempt)
        with pytest.raises(NamedWorkerError, match="needs a live reply or job"):
            _call(runtime_paths, "e2e-0")

    assert len(started) == 1
    assert await _retired(backend) == started


@pytest.mark.asyncio
async def test_a_job_a_response_turn_started_keeps_the_turn_s_named_workers(
    runtime_paths: RuntimePaths,
    backend: _FakeBackend,
) -> None:
    """A turn that ends while a job it started still runs leaves its workers to that job."""
    started: list[str] = []
    jobs: list[ExecutionResourceReference] = []
    job_context = None

    async def attempt(_run_state: object, _continuation: object) -> AsyncGenerator[str | AttemptResolved]:
        started.append(_run(backend, _call(runtime_paths, "e2e-0")).worker_key)
        resources = current_execution_resources()
        assert resources is not None
        # Accepted jobs keep a reference and the response context while they run independently.
        nonlocal job_context
        jobs.append(resources.acquire())
        job_context = copy_context()
        yield AttemptResolved(CompletedAttempt(replayable_text="done", has_visible_content=True))

    async def reuse_from_job() -> str:
        async with execution_resources():
            return _run(backend, _call(runtime_paths, "e2e-0")).worker_key

    with tool_runtime_context(_tool_context(runtime_paths)):
        await _collect_turn(attempt, ctx=_ctx(background_tool_jobs=True))
    assert await _retired(backend) == []
    assert job_context is not None
    assert await asyncio.create_task(reuse_from_job(), context=job_context) == started[0]

    await jobs[0].release()

    assert await _retired(backend) == started


# Against the Kubernetes backend, which a fake cluster API serves: what it applies, counts, and removes.


def _annotate(apps_api: _FakeAppsApi, handle: WorkerHandle, **annotations: str) -> None:
    apps_api.deployments[handle.worker_id].metadata.annotations.update(
        {f"mindroom.ai/{name.replace('_', '-')}": value for name, value in annotations.items()},
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("profiles", [("small", "large"), ("large", None)])
async def test_calls_that_name_a_new_worker_at_the_same_time_apply_one_pod_template(
    runtime_paths: RuntimePaths,
    tmp_path: Path,
    profiles: tuple[str | None, ...],
) -> None:
    """A second size never reaches the cluster, where it would replace the pod under the first call's command."""
    kubernetes, apps_api, _core_api = _named_backend(tmp_path)

    results = await _name_at_the_same_time(kubernetes, runtime_paths, profiles)

    assert any(isinstance(result, WorkerHandle) for result in results)
    assert len(apps_api.created_bodies) == 1
    assert apps_api.deleted_names == []
    [deployment] = apps_api.deployments.values()
    assert deployment.metadata.annotations["mindroom.ai/startup-count"] == "1"


@pytest.mark.asyncio
async def test_a_named_worker_counts_against_the_limit_until_it_is_removed(
    runtime_paths: RuntimePaths,
    tmp_path: Path,
) -> None:
    """A worker that runs unused, or that stopped, still holds its place; one being deleted does not."""
    config = Config(agents={"code": AgentConfig(display_name="Code", named_workers=1, worker_scope="user_agent")})
    kubernetes, apps_api, _core_api = _named_backend(tmp_path)

    async with execution_resources(response=True):
        first = _run(kubernetes, _call(runtime_paths, "a", config=config))
        # Unused for longer than the worker idle timeout, the worker still runs its pod.
        _annotate(apps_api, first, last_used_at="0.0")
        assert apps_api.deployments[first.worker_id].spec.replicas == 1
        with pytest.raises(NamedWorkerError, match="already has 1 of the 1 named workers"):
            _run(kubernetes, _call(runtime_paths, "b", config=config))

        # Stopped after a failure, it stays until cleanup removes it or a call with its name replaces it.
        kubernetes.record_failure(first.worker_key, "pod was evicted")
        assert apps_api.deployments[first.worker_id].spec.replicas == 0
        with pytest.raises(NamedWorkerError, match="already has 1 of the 1 named workers"):
            _run(kubernetes, _call(runtime_paths, "b", config=config))
        replacement = _run(kubernetes, _call(runtime_paths, "a", config=config))
        assert replacement.worker_key == first.worker_key

        # Its removal has begun and waits for the pod to stop.
        apps_api.delete_read_lag_by_name[first.worker_id] = 1000
        apps_api.delete_namespaced_deployment(first.worker_id, "chat", propagation_policy="Foreground")
        assert first.worker_id in apps_api.deployments
        second = _run(kubernetes, _call(runtime_paths, "b", config=config))

    assert second.worker_key != first.worker_key


@pytest.mark.asyncio
@pytest.mark.parametrize("scratch", [False, True], ids=["workspace", "scratch"])
async def test_named_workers_a_restart_left_behind_count_until_the_first_maintenance_pass_removes_them(
    runtime_paths: RuntimePaths,
    scratch_paths: RuntimePaths,
    tmp_path: Path,
    scratch: bool,
) -> None:
    """No reply can reach a named worker an earlier process started, so the first pass removes it, whatever its age."""
    config = Config(agents={"code": AgentConfig(display_name="Code", named_workers=1, worker_scope="user_agent")})
    before_restart, apps_api, core_api = _named_backend(tmp_path)
    if scratch:
        runtime_paths = scratch_paths
        config.defaults.allow_shell_without_worker = True
        config.agents["code"].worker_tools = []
        before_restart.config = before_restart._resources.config = replace(
            before_restart.config,
            scratch_url_template="https://workers.example.org/{worker}",
        )
    async with execution_resources(response=True):
        left_behind = _run(before_restart, _call(runtime_paths, "a", config=config))
    # Long unused, as after a primary that was down for a while.
    _annotate(apps_api, left_behind, last_used_at="0.0")
    left_behind_root = before_restart.storage_root / before_restart._state_subpath(left_behind.worker_key)
    assert left_behind_root.is_dir() is not scratch

    restarted, _apps_api, _core_api = _named_backend(tmp_path, process_started_at=time.time())
    restarted.config = restarted._resources.config = before_restart.config
    restarted._resources.apps_api, restarted._resources.core_api = apps_api, core_api
    async with execution_resources(response=True):
        with pytest.raises(NamedWorkerError, match="already has 1 of the 1 named workers"):
            _run(restarted, _call(runtime_paths, "a", config=config, turn_id="turn-after-restart"))

        restarted.maintain_workers()

        assert left_behind.worker_id not in apps_api.deployments
        assert left_behind_root.exists() is False
        started = _run(restarted, _call(runtime_paths, "a", config=config, turn_id="turn-after-restart"))
        # A worker this process started stays through its passes.
        restarted.maintain_workers()
        assert apps_api.deployments[started.worker_id].spec.replicas == 1


@pytest.mark.asyncio
async def test_unsandboxed_named_worker_keeps_agent_keys(
    runtime_paths: RuntimePaths,
    backend: _FakeBackend,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Naming a worker without enabling sandbox mode does not strip Agent Keys."""
    from mindroom.egress_broker import service as egress_service  # noqa: PLC0415

    monkeypatch.setattr(sandbox_proxy_module, "egress_broker_enabled", lambda _paths: True)
    monkeypatch.setattr(sandbox_proxy_module, "egress_agent_scope", lambda _cfg, _name, _paths: "user_agent")
    monkeypatch.setattr(
        egress_service,
        "execution_env_for_worker",
        lambda *_args, **_kwargs: {"HTTPS_PROXY": "http://broker", "BROKER_KEY": "placeholder"},
    )
    posts = _route_through(monkeypatch, backend)
    shell, _ = _shell(runtime_paths)

    with tool_runtime_context(_tool_context(runtime_paths)):
        async with execution_resources(response=True):
            await shell("plain", "echo plain")

    ((_, request),) = posts
    assert pinned_worker_kind(request["worker_key"]) == "named"
    assert request["sandbox"] is False
    assert request["execution_env"]["HTTPS_PROXY"] == "http://broker"
    assert request["execution_env"]["BROKER_KEY"] == "placeholder"


@pytest.mark.asyncio
@pytest.mark.parametrize("ordinary", [True, False])
async def test_shell_allowlist_stays_on_primary_when_runner_rebuilds_shell(
    runtime_paths: RuntimePaths,
    backend: _FakeBackend,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    ordinary: bool,
) -> None:
    """The runner can execute a lowered call without adding the primary-only worker function."""
    allowed = ["run_shell_command", "run_worker_command"] if ordinary else ["run_worker_command"]
    overrides = {"include_tools": allowed, "exclude_tools": [] if ordinary else ["run_shell_command"]}
    config = _CONFIG.model_copy(deep=True)
    config.agents["code"].tools = [{"shell": overrides}]
    runner_config = tmp_path / "runner.yaml"
    runner_config.write_text("agents:\n  code:\n    display_name: Code\n", encoding="utf-8")
    runner = replace(runtime_paths, config_path=runner_config, storage_root=tmp_path / "runner", process_env={})
    posts = _route_through(monkeypatch, backend, _runner_routes_responder(runner))
    shell = get_tool_by_name(
        "shell",
        runtime_paths,
        tools=builtin_tool_registry(),
        runs_in_worker=True,
        runtime_config=config,
        tool_config_overrides=overrides,
        worker_target=resolve_worker_target("user_agent", "code", _identity(), private_agent_names=frozenset()),
    )
    assert (toolkit_function(shell, "run_shell_command") is not None) is ordinary
    with tool_runtime_context(_tool_context(runtime_paths, config=config)):
        async with execution_resources(response=True):
            worker = await _offered_entrypoint(shell, "run_worker_command")("build", "printf worker", sandbox=True)
            assert str(worker).endswith("\nworker")
            if ordinary:
                assert await _offered_entrypoint(shell, "run_shell_command")("printf ordinary") == "ordinary"
    assert len(posts) == (2 if ordinary else 1)
    problems = minimal_mode_problems(config, runtime_paths, "code", _identity(), require_api_server=False)
    assert not any("shell` tool configuration" in problem for problem in problems)
    assert any("Allow the `run_shell_command`" in problem for problem in problems) is not ordinary


@pytest.mark.asyncio
async def test_sandboxed_named_worker_rebuild_ignores_primary_shell_settings(
    runtime_paths: RuntimePaths,
    backend: _FakeBackend,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The worker receives neither the stored sandbox mode nor the authored network override."""
    target = resolve_worker_target("user_agent", "code", _identity(), private_agent_names=frozenset())
    save_scoped_credentials(
        "shell",
        {"local_sandbox": "read_only"},
        credentials_manager=get_runtime_credentials_manager(runtime_paths),
        worker_target=target,
        primary_built_tool=True,
    )
    runner_paths = resolve_primary_runtime_paths(
        config_path=runtime_paths.config_path,
        storage_path=tmp_path / "runner-storage",
        process_env={},
    )
    posts = _route_through(monkeypatch, backend, _runner_routes_responder(runner_paths))
    shell = get_tool_by_name(
        "shell",
        runtime_paths,
        tools=builtin_tool_registry(),
        runs_in_worker=True,
        runtime_config=_CONFIG,
        tool_config_overrides={"local_sandbox_network": "full"},
        worker_target=target,
    )
    entrypoint = _offered_entrypoint(shell, "run_worker_command")
    with tool_runtime_context(_tool_context(runtime_paths)):
        async with execution_resources(response=True):
            result = await entrypoint("scratch", "printf rebuilt", sandbox=True)

    ((_, request),) = posts
    assert request["sandbox"] is True
    assert request.get("lease_id") is None
    assert request["tool_config_overrides"] == {}
    assert isinstance(result, str)
    assert result.endswith("\nrebuilt")


@pytest.mark.asyncio
async def test_sandboxed_shell_proxy_strips_all_trust_surfaces_including_followups(
    tmp_path: Path,
    backend: _FakeBackend,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sandboxed calls and flagless follow-ups strip CLI token, Agent Keys, env secrets, and leases."""
    from mindroom.egress_broker import service as egress_service  # noqa: PLC0415
    from mindroom.tool_system.tool_environment import ToolEnvironment, collected_tool_environment  # noqa: PLC0415

    storage_root = tmp_path / "storage"
    mount_sub = storage_root / "agents" / "code" / "workspace" / "scratch" / "job1"
    mount_sub.mkdir(parents=True)
    runtime_paths = resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=storage_root,
        process_env={
            "MINDROOM_WORKER_BACKEND": "kubernetes",
            "MINDROOM_WORKER_CLEANUP_INTERVAL_SECONDS": "30",
            "MY_SECRET": "super-secret-value",
        },
    )
    broker_calls: list[object] = []
    monkeypatch.setattr(sandbox_proxy_module, "egress_broker_enabled", lambda _paths: True)
    monkeypatch.setattr(sandbox_proxy_module, "egress_agent_scope", lambda _cfg, _name, _paths: "user_agent")
    monkeypatch.setattr(
        egress_service,
        "execution_env_for_worker",
        lambda *_args, **_kwargs: broker_calls.append(1) or {"HTTPS_PROXY": "http://broker", "BROKER_KEY": "k"},
    )

    posts = _route_through(monkeypatch, backend)
    captured_lease_args: list[tuple[object, object]] = []
    real_execute = execute_worker_proxy_request

    def _spy_execute(**kwargs: Any) -> object:  # noqa: ANN401
        captured_lease_args.append((kwargs["credentials_manager"], kwargs["worker_grantable_credentials"]))
        return real_execute(**kwargs)

    monkeypatch.setattr(sandbox_proxy_module, "execute_worker_proxy_request", _spy_execute)

    target = resolve_worker_target("user_agent", "code", _identity(), private_agent_names=frozenset())
    with idle_worker_cleanup_owner():
        shell = get_tool_by_name(
            "shell",
            runtime_paths,
            tools=builtin_tool_registry(),
            runs_in_worker=True,
            runtime_config=_CONFIG,
            tool_config_overrides={"extra_env_passthrough": "MY_SECRET"},
            worker_target=target,
        )
    call_shell = _offered_entrypoint(shell, "run_worker_command")
    cli_grant = "cli-secret"
    call_env = ToolEnvironment(
        values={"MINDROOM_AGENT_CLI_TOKEN": cli_grant, "TEMP_SECRET": "temp-val"},
        pass_through=("MY_SECRET",),
    )

    with (
        idle_worker_cleanup_owner(),
        tool_runtime_context(_tool_context(runtime_paths)),
        collected_tool_environment(call_env),
    ):
        async with execution_resources(response=True):
            await _offered_entrypoint(shell, "run_shell_command")("echo plain")
            assert len(broker_calls) == 1
            assert (posts[-1][1]["sandbox"], posts[-1][1]["execution_env"]["MINDROOM_AGENT_CLI_TOKEN"]) == (
                False,
                cli_grant,
            )
            assert posts[-1][1]["execution_env"]["HTTPS_PROXY"] == "http://broker"
            assert captured_lease_args[-1][1] is not None

            # Pre-validation fails fast before admission or backend provisioning.
            specs_before = len(backend.specs)
            with pytest.raises(NamedWorkerError, match="does not exist"):
                await call_shell("sbx-missing", "ls", mount_dir="no-such-dir")
            for bad_worker, bad_kwargs in [
                ("sbx-rw-out", {"mount_dir": "scratch/job1"}),
                ("sbx-ro-out", {"mount_dir": "scratch/job1", "mount_read_only": True}),
                ("sbx-empty-out", {"sandbox": True}),
            ]:
                with pytest.raises(
                    NamedWorkerError,
                    match="mindroom_output_path is not supported in a sandboxed worker",
                ):
                    await call_shell(bad_worker, "ls", mindroom_output_path="out.txt", **bad_kwargs)
            assert len(backend.specs) == specs_before

            # Call 1: RO mount_dir sandbox.
            await call_shell("sbx-dir", "ls", mount_dir="scratch/job1", mount_read_only=True)
            # Call 2: follow-up omitting all sandbox flags must still strip everything and resolve locked base_dir.
            await call_shell("sbx-dir", "pwd")
            # Call 3: follow-up omitting mount_read_only still refuses mindroom_output_path.
            with pytest.raises(
                NamedWorkerError,
                match="mindroom_output_path is not supported in a sandboxed worker",
            ):
                await call_shell("sbx-dir", "ls", mindroom_output_path="out.txt")

            # Empty-scratch sandbox also refuses mindroom_output_path on flagless follow-ups.
            await call_shell("sbx-empty", "pwd", sandbox=True)
            await call_shell("sbx-empty", "pwd")
            with pytest.raises(
                NamedWorkerError,
                match="mindroom_output_path is not supported in a sandboxed worker",
            ):
                await call_shell("sbx-empty", "pwd", mindroom_output_path="out.txt")

    # Agent Keys broker was never invoked for any sandboxed call (still 1 from the plain call).
    assert len(broker_calls) == 1
    for idx, expected_base_dir in [
        (1, "agents/code/workspace/scratch/job1"),
        (2, "agents/code/workspace/scratch/job1"),
        (3, None),
        (4, None),
    ]:
        _url, body = posts[idx]
        assert (
            body["sandbox"],
            body["base_dir"],
            body["execution_env"],
            body["extra_env_passthrough"],
            body["environment"],
            captured_lease_args[idx],
        ) == (
            True,
            expected_base_dir,
            {},
            None,
            {"set_names": [], "unset_names": [], "path_prepend": []},
            (None, None),
        )
        assert "extra_env_passthrough" not in body["tool_config_overrides"]
        assert "extra_env_passthrough" not in body["tool_init_overrides"]


@pytest.mark.asyncio
@pytest.mark.parametrize("preserves_inodes", [False, True])
async def test_named_shell_mount_dir_respects_runtime_class_assertion(
    tmp_path: Path,
    backend: _FakeBackend,
    monkeypatch: pytest.MonkeyPatch,
    preserves_inodes: bool,
) -> None:
    """Named shell calls (including locked follow-ups) respect the opt-in; empty scratch always works."""
    storage_root = tmp_path / "storage"
    (storage_root / "agents" / "code" / "workspace" / "scratch" / "job1").mkdir(parents=True)
    runtime_paths = resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=storage_root,
        process_env={
            "MINDROOM_WORKER_BACKEND": "kubernetes",
            "MINDROOM_WORKER_CLEANUP_INTERVAL_SECONDS": "30",
            "MINDROOM_KUBERNETES_WORKER_RUNTIME_CLASS_NAME": "runc-overhead",
            "MINDROOM_KUBERNETES_WORKER_RUNTIME_CLASS_PRESERVES_INODES": str(preserves_inodes),
        },
    )
    posts = _route_through(monkeypatch, backend)
    with idle_worker_cleanup_owner():
        shell = get_tool_by_name(
            "shell",
            runtime_paths,
            tools=builtin_tool_registry(),
            runs_in_worker=True,
            runtime_config=_CONFIG,
            worker_target=resolve_worker_target("user_agent", "code", _identity(), private_agent_names=frozenset()),
        )
    call_shell = _offered_entrypoint(shell, "run_worker_command")
    with idle_worker_cleanup_owner(), tool_runtime_context(_tool_context(runtime_paths)):
        async with execution_resources(response=True):
            if preserves_inodes:
                await call_shell("sbx-dir", "ls", mount_dir="scratch/job1")
                await call_shell("sbx-dir", "pwd")
                assert [body["base_dir"] for _, body in posts] == ["agents/code/workspace/scratch/job1"] * 2
            else:
                with pytest.raises(NamedWorkerError, match="runtimeClassPreservesInodes=true"):
                    await call_shell("sbx-dir", "ls", mount_dir="scratch/job1")
                assert posts == backend.specs == []
            await call_shell("sbx-empty", "pwd", sandbox=True)
            assert posts[-1][1]["sandbox"] is True
            assert posts[-1][1]["base_dir"] is None


@pytest.mark.asyncio
async def test_sandboxed_writable_mount_dir_rewrites_saved_output_receipt_paths(
    tmp_path: Path,
    backend: _FakeBackend,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Auto-saved receipts from writable mount_dir sandboxes always prefix mount_dir, and explicit output_path is refused."""
    storage_root = tmp_path / "storage"
    agent_workspace = storage_root / "agents" / "code" / "workspace"
    scratch_mount = agent_workspace / "scratch" / "job1"
    nested_outputs_mount = agent_workspace / "mindroom_tool_outputs"
    for mount_dir_path, rel_path, content in [
        (scratch_mount, "mindroom_tool_outputs/2026-11-23/auto.txt", "scratch auto output"),
        (scratch_mount, "mindroom_tool_outputs/2026-11-23/followup.txt", "scratch followup output"),
        (nested_outputs_mount, "mindroom_tool_outputs/2026-11-23/nested.txt", "nested mount output"),
    ]:
        saved_file = mount_dir_path / rel_path
        saved_file.parent.mkdir(parents=True, exist_ok=True)
        saved_file.write_text(content, encoding="utf-8")

    runtime_paths = resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=storage_root,
        process_env={
            "MINDROOM_WORKER_BACKEND": "kubernetes",
            "MINDROOM_WORKER_CLEANUP_INTERVAL_SECONDS": "30",
        },
    )
    responses = iter(
        [
            {
                "ok": True,
                "result": {
                    "mindroom_tool_output": {
                        "status": "saved_to_file",
                        "path": "mindroom_tool_outputs/2026-11-23/auto.txt",
                        "bytes": 2048,
                        "format": "text",
                        "preview": "hello preview",
                    },
                },
            },
            {
                "ok": True,
                "result": {
                    "mindroom_tool_output": {
                        "status": "saved_to_file",
                        "path": "mindroom_tool_outputs/2026-11-23/followup.txt",
                        "bytes": 128,
                        "format": "text",
                    },
                },
            },
            {
                "ok": True,
                "result": {
                    "mindroom_tool_output": {
                        "status": "saved_to_file",
                        "path": "mindroom_tool_outputs/2026-11-23/nested.txt",
                        "bytes": 64,
                        "format": "text",
                    },
                },
            },
        ],
    )
    _route_through(monkeypatch, backend, responder=lambda _url, _body: next(responses))
    target = resolve_worker_target("user_agent", "code", _identity(), private_agent_names=frozenset())
    with idle_worker_cleanup_owner():
        shell = get_tool_by_name(
            "shell",
            runtime_paths,
            tools=builtin_tool_registry(),
            runs_in_worker=True,
            runtime_config=_CONFIG,
            worker_target=target,
        )
    call_shell = _offered_entrypoint(shell, "run_worker_command")

    with idle_worker_cleanup_owner(), tool_runtime_context(_tool_context(runtime_paths)):
        async with execution_resources(response=True):
            auto_saved = await call_shell("sbx-rw", "cat big.log", mount_dir="scratch/job1")
            # Explicit mindroom_output_path is refused even on a writable mount_dir follow-up.
            with pytest.raises(
                NamedWorkerError,
                match="mindroom_output_path is not supported in a sandboxed worker",
            ):
                await call_shell("sbx-rw", "echo done", mindroom_output_path="reports/out.txt")
            # Follow-up omitting mount_dir still translates auto-saved receipt paths using the admitted sandbox.
            followup_saved = await call_shell("sbx-rw", "cat big2.log")
            # Even when mount_dir itself is "mindroom_tool_outputs", the mount-relative path is always prefixed.
            nested_saved = await call_shell("sbx-nested", "cat big3.log", mount_dir="mindroom_tool_outputs")

    assert auto_saved == {
        "mindroom_tool_output": {
            "status": "saved_to_file",
            "path": "scratch/job1/mindroom_tool_outputs/2026-11-23/auto.txt",
            "bytes": 2048,
            "format": "text",
            "preview": "[worker: sbx-rw, started]\nhello preview",
        },
    }
    assert followup_saved == {
        "mindroom_tool_output": {
            "status": "saved_to_file",
            "path": "scratch/job1/mindroom_tool_outputs/2026-11-23/followup.txt",
            "bytes": 128,
            "format": "text",
            "worker": "[worker: sbx-rw]",
        },
    }
    assert nested_saved == {
        "mindroom_tool_output": {
            "status": "saved_to_file",
            "path": "mindroom_tool_outputs/mindroom_tool_outputs/2026-11-23/nested.txt",
            "bytes": 64,
            "format": "text",
            "worker": "[worker: sbx-nested, started]",
        },
    }
    assert (agent_workspace / auto_saved["mindroom_tool_output"]["path"]).read_text(
        encoding="utf-8",
    ) == "scratch auto output"
    assert (agent_workspace / followup_saved["mindroom_tool_output"]["path"]).read_text(
        encoding="utf-8",
    ) == "scratch followup output"
    assert (agent_workspace / nested_saved["mindroom_tool_output"]["path"]).read_text(
        encoding="utf-8",
    ) == "nested mount output"


def test_named_worker_formatting_preserves_failed_tool_outcome_and_rewrites_sandbox_receipt() -> None:
    """Named-worker header prefixing and sandbox mount_dir rewriting preserve failed ToolOutcome fields."""
    fmt = sandbox_proxy_module._format_named_worker_result
    plain = ToolOutcome(content="Exit code 2", is_error=True, counts_as_tool_failure=False)
    assert fmt(plain, header="[worker: b, started]", admitted_sandbox=None) == replace(
        plain,
        content="[worker: b, started]\nExit code 2",
    )
    inner = {"status": "saved_to_file", "path": "mindroom_tool_outputs/f.txt", "preview": "Exit code 2"}
    receipt: dict[str, object] = {"mindroom_tool_output": inner}
    saved = ToolOutcome(content=str(receipt), is_error=True, counts_as_tool_failure=False, saved_output=receipt)
    sbx = WorkerSandboxConfig(mount_dir="scratch/job1", mount_read_only=False)
    exp = {
        **inner,
        "path": "scratch/job1/mindroom_tool_outputs/f.txt",
        "preview": "[worker: sbx, started]\nExit code 2",
    }
    exp_out: dict[str, object] = {"mindroom_tool_output": exp}
    assert fmt(saved, header="[worker: sbx, started]", admitted_sandbox=sbx) == replace(
        saved,
        content=str(exp_out),
        saved_output=exp_out,
    )


@pytest.fixture
def scratch_paths(runtime_paths: RuntimePaths) -> RuntimePaths:
    """Opt the fake Kubernetes backend into off-cluster scratch mode."""
    return replace(
        runtime_paths,
        process_env={
            **runtime_paths.process_env,
            "MINDROOM_KUBERNETES_SCRATCH_WORKER_URL_TEMPLATE": "https://workers.example.org/{worker}",
        },
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("legacy", [False, True], ids=["rotated-token", "same-token-upgrade"])
async def test_named_scratch_reclaims_its_quota_after_upgrade_or_rotation(
    scratch_paths: RuntimePaths,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    legacy: bool,
) -> None:
    """A new reply can start at full quota after restart, but only once the stale pod's slot is free."""
    before, apps, core = _named_backend(tmp_path)
    backend_config = replace(
        before.config,
        scratch_url_template="https://workers.example.org/{worker}",
        named_workers_max=1,
    )
    before.config = before._resources.config = backend_config
    before.named_workers_max = backend_config.named_workers_max
    with monkeypatch.context() as patch:
        if legacy:
            patch.setattr(before, "_backend_key", lambda key: key)
        old = before.ensure_worker(WorkerSpec(named_worker_key(_ALICE, "a" * 32), sandbox=WorkerSandboxConfig()))
    before.shutdown()
    after, _, _ = _named_backend(tmp_path)
    after.config = after._resources.config = backend_config
    after.named_workers_max = backend_config.named_workers_max
    if not legacy:
        after.auth_token = after._resources.auth_token = "rotated-test-token"  # noqa: S105
    _wire_fake_apis(after, apps, core)
    monkeypatch.setattr(
        named_module,
        "lease_configured_primary_worker_manager",
        lambda _paths, **_kwargs: _static_worker_manager_lease(after),
    )
    create = apps.create_namespaced_deployment

    def create_in_single_pod_namespace(namespace: str, body: dict[str, Any]) -> object:
        assert not apps.deployments, "The old pod must be gone before provisioning its replacement."
        return create(namespace, body)

    monkeypatch.setattr(apps, "create_namespaced_deployment", create_in_single_pod_namespace)
    config = _CONFIG.model_copy(deep=True)
    config.agents["code"].worker_tools = []
    async with execution_resources(response=True):
        current = _run(after, _call(scratch_paths, "build", config=config))
        assert current.status == "ready"
        assert current.auth_token != old.auth_token
        assert set(apps.deployments) == set(core.services) == set(core.secrets) == {current.worker_id}
        assert apps.deleted_bodies == [{"propagationPolicy": "Foreground", "preconditions": {"uid": old.incarnation}}]
        with pytest.raises(NamedWorkerError, match="deployment already has its limit of 1 named workers"):
            _run(after, _call(scratch_paths, "other", config=config))
    assert await wait_for_background_tasks(timeout=SETTLE_TIMEOUT_SECONDS)


def _scratch_shell(paths: RuntimePaths, *, named_workers: int = 2, read_only: bool = False) -> tuple[Toolkit, Config]:
    config = _CONFIG.model_copy(deep=True)
    config.agents["code"].worker_tools = []
    config.agents["code"].named_workers = named_workers
    config.defaults.allow_shell_without_worker = True
    target = resolve_worker_target("user_agent", "code", _identity(), private_agent_names=frozenset())
    shell = get_tool_by_name(
        "shell",
        paths,
        tools=builtin_tool_registry(),
        runs_in_worker=False,
        runtime_config=config,
        tool_config_overrides={
            "shell_path_prepend": "/local-only/bin",
            **({"local_sandbox": "read_only"} if read_only else {}),
        },
        worker_target=target,
    )
    return shell, config


def test_hybrid_scratch_shell_has_no_agent_terminals(scratch_paths: RuntimePaths) -> None:
    """Named shell stand-ins do not give an otherwise local shell persistent worker terminals."""
    _, config = _scratch_shell(scratch_paths)
    config.agents["code"].tools = ["shell"]
    identity = _identity()
    target = resolve_worker_target("user_agent", "code", identity, private_agent_names=frozenset())
    terminals = agent_terminals("code", config, scratch_paths, identity, create=False)
    terminal_toolkit = TerminalTools(scratch_paths, config, target)
    assert terminals is None
    assert not terminal_toolkit.functions


@pytest.mark.asyncio
async def test_off_cluster_scratch_shell_is_local_unless_named(
    tmp_path: Path,
    scratch_paths: RuntimePaths,
    backend: _FakeBackend,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One toolkit runs local and named calls until live config revokes scratch placement."""
    shell, config = _scratch_shell(scratch_paths)
    live_config = config
    target = resolve_worker_target("user_agent", "code", _identity(), private_agent_names=frozenset())
    run = _offered_entrypoint(shell, "run_shell_command")
    runner = replace(scratch_paths, storage_root=tmp_path / "remote-storage", process_env={})
    posts = _route_through(monkeypatch, backend, _runner_routes_responder(runner))
    context = replace(_tool_context(scratch_paths, config=config), config_provider=lambda: live_config)
    with tool_runtime_context(context):
        async with execution_resources(response=True):
            assert await run(args="printf local") == "local"
            worker = _offered_entrypoint(shell, "run_worker_command")
            first = await worker(args="echo abc > mark", worker="build", resource_profile="large")
            again = await worker(args="cat mark", worker="build")
            assert first == "[worker: build, started]\n"
            assert again == "[worker: build]\nabc"
            child = get_tool_by_name(
                "shell",
                scratch_paths,
                tools=builtin_tool_registry(),
                runs_in_worker=True,
                runtime_config=config,
                worker_target=target,
                worker_sandbox=WorkerSandboxConfig(),
            )
            child_run = _offered_entrypoint(child, "run_shell_command")
            placement = DedicatedWorkerPlacement("a" * 32, "large", WorkerSandboxConfig())
            with dedicated_worker_placement(_identity().session_id, placement):
                separate_scratch = await child_run(args="test ! -e mark && printf separate")
            assert separate_scratch == "separate"
            for kwargs in (
                {"worker": "bad/worker"},
                {"worker": "build", "sandbox": False},
                {"worker": "build", "mount_dir": "repo"},
                {"sandbox": 0, "mount_read_only": False},
                {"sandbox": False, "mount_read_only": "false"},
                {"sandbox": False, "mount_read_only": True},
                {"sandbox": False, "mount_dir": "null"},
            ):
                with pytest.raises(NamedWorkerError):
                    await worker(args="pwd", **({"worker": "build"} | kwargs))

            def unavailable(_spec: WorkerSpec, **_kwargs: object) -> WorkerHandle:
                msg = "test provisioning failure"
                raise WorkerBackendError(msg)

            with monkeypatch.context() as patch:
                patch.setattr(backend, "ensure_worker", unavailable)
                with pytest.raises(WorkerBackendError, match="provisioning failure"):
                    await worker(args="pwd", worker="build")

            live_config = config.model_copy(deep=True)
            live_config.agents["code"].worker_tools = ["shell"]
            with pytest.raises(NamedWorkerError, match="require explicit local placement"):
                await worker(args="cat mark", worker="build", mount_read_only=False)
    assert len(posts) == 3
    assert posts[0][0] == posts[1][0] != posts[2][0]
    assert all(request["sandbox"] and not request["execution_env"] for _, request in posts)
    assert "/local-only/bin" not in repr(posts)
    assert all("worker" not in payload["kwargs"] for _, payload in posts)
    for _, request in posts:
        assert str(request["worker_key"]).startswith("opaque-runner-")
        assert request["execution_identity"] is request["routing_agent_name"] is request["config_snapshot"] is None
        assert request["private_agent_names"] == []
    first_spec, reused, child_spec = backend.specs
    assert first_spec == reused
    assert pinned_worker_kind(child_spec.worker_key) == "subagent"
    assert all((spec.resource_profile, spec.sandbox) == ("large", WorkerSandboxConfig()) for spec in backend.specs)
    assert await _retired(backend) == [first_spec.worker_key]


@pytest.mark.asyncio
@pytest.mark.parametrize("worker", ["null", "none"])
async def test_off_cluster_scratch_model_calls_keep_literal_worker_names(
    scratch_paths: RuntimePaths,
    backend: _FakeBackend,
    monkeypatch: pytest.MonkeyPatch,
    worker: str,
) -> None:
    """Provider strings that resemble JSON null still select a named worker, not the primary shell."""
    shell, config = _scratch_shell(scratch_paths)
    actor = job_actor(*toolkit_job_tools(shell, authored_name="shell").values(), name="code")
    posts = _route_through(monkeypatch, backend)
    model = ScriptedModel(
        [
            calls(tool_call("run_worker_command", "named", args="printf local", worker=worker)),
            calls(tool_call("run_worker_command", "invalid", args="printf local", worker=" Null ")),
            calls(tool_call("run_shell_command", "local", args="printf local")),
            answer("done"),
        ],
    )
    with tool_runtime_context(_tool_context(scratch_paths, config=config)):
        async with execution_resources(response=True):
            record = await run_job_turn(actor, model)

    named, invalid, local = record.tools
    assert named.result == f"[worker: {worker}, started]\nsandbox-result"
    assert invalid.is_error
    assert "worker must be" in str(invalid.result)
    assert not local.is_error
    assert local.result == "local"
    [(_, request)] = posts
    assert request["kwargs"] == {"args": "printf local"}


@pytest.mark.asyncio
@pytest.mark.parametrize("named_workers", [0, 2])
async def test_off_cluster_scratch_model_services_are_local_only(
    scratch_paths: RuntimePaths,
    backend: _FakeBackend,
    monkeypatch: pytest.MonkeyPatch,
    named_workers: int,
) -> None:
    """A trusted local shell can still start a service, but a named scratch call cannot create one."""
    shell, config = _scratch_shell(scratch_paths, named_workers=named_workers)
    actor = job_actor(*toolkit_job_tools(shell, authored_name="shell").values(), name="code")
    posts = _route_through(monkeypatch, backend)
    steps = [calls(tool_call("run_shell_command", "local", args=["sleep", "30"], kill_after=30, service=True))]
    if named_workers:
        steps.append(calls(tool_call("run_worker_command", "named", args="true", worker="null", service=True)))
    model = ScriptedModel([*steps, answer("done")])
    runtime = await tool_job_runtime(scratch_paths.storage_root)
    context = _tool_context(scratch_paths, config=config)
    try:
        with tool_runtime_context(context), background_runtime_scope(scratch_paths, runtime):
            async with execution_resources(response=True):
                record = await run_job_turn(actor, model)
        definition = next(tool for tool in model.requests[0].tools if tool.name == "run_shell_command")
        assert "service" in definition.parameters["properties"]
        local, *remote = record.tools
        assert not local.is_error, local.result
        handle = json.loads(str(local.result))
        assert (handle["service"], handle["status"]) == (True, "running")
        if named_workers:
            named = next(tool for tool in model.requests[0].tools if tool.name == "run_worker_command")
            assert "service" not in named.parameters["properties"]
            [refused] = remote
            assert refused.is_error
            assert "service" in str(refused.result)
        [job] = await runtime.list_jobs(owner=context.execution_identity, depth=0)
        assert (job.job_id, job.is_service) == (handle["job_id"], True)
        assert (backend.specs, posts) == ([], [])
    finally:
        await runtime.shutdown()


@pytest.mark.asyncio
async def test_shell_and_worker_have_closed_separate_routes(
    runtime_paths: RuntimePaths,
    backend: _FakeBackend,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stale arguments cannot select either execution path and worker selectors stay primary-side."""
    toolkit, _ = _worker_shell(runtime_paths)
    ordinary = _offered_entrypoint(toolkit, "run_shell_command")
    worker = _offered_entrypoint(toolkit, "run_worker_command")
    posts = _route_through(monkeypatch, backend)
    with tool_runtime_context(_tool_context(runtime_paths)):
        for options in ({"worker": None}, {"sandbox": False}, {"resource_profile": "large"}):
            with pytest.raises((TypeError, ValueError)):
                await ordinary("true", **options)
        with pytest.raises((TypeError, ValueError)):
            await ordinary("true", None, None, None)
        assert not posts
        await ordinary("true")
        async with execution_resources(response=True, jobs_enabled=False):
            await worker(worker="build", args="true")
    assert [post[1]["function_name"] for post in posts] == ["run_shell_command", "run_shell_command"]
    assert "named=" not in posts[0][1]["worker_key"]
    assert "named=" in posts[1][1]["worker_key"]
    assert posts[1][1]["kwargs"] == {"args": "true"}


@pytest.mark.parametrize(
    "mode",
    ["portable", "native", "no-search", "filtered", "ineligible", "initial-native", "initial-portable"],
)
def test_eager_shell_only_defers_the_worker_command(runtime_paths: RuntimePaths, mode: str) -> None:
    """Worker discovery appears even when no other toolkit is deferred, without duplicating the ordinary shell."""
    config = Config(
        agents={
            "code": AgentConfig(
                display_name="Code",
                tools=[{"shell": {"defer": True, "initial": True}}] if mode.startswith("initial-") else ["shell"],
                worker_scope="user_agent",
                named_workers=0 if mode == "ineligible" else 1,
            ),
        },
    )
    persist_entity_accounts(config, runtime_paths)
    build = agents.create_agent(
        "code",
        config,
        runtime_paths,
        _identity(),
        knowledge=None,
        model=turn_model(config, runtime_paths, "code"),
        provider=ScriptedModel([], capabilities=Capabilities(native_tool_search=mode.endswith("native"))),
        plugins=config_plugins(config, runtime_paths),
        tool_function_filter=lambda fn: (
            fn.name
            not in {
                "filtered": {"run_worker_command"},
                "no-search": {"tool_search", "call_tool"},
            }.get(mode, ())
        ),
    )
    definitions = set(build.spec.model_functions) - (
        build.request_template.deferred_tools.names if mode.endswith("portable") else frozenset()
    )
    assert "run_shell_command" in definitions
    assert ("run_worker_command" in build.spec.functions) == (mode not in {"filtered", "ineligible"})
    assert {"tool_search", "call_tool"}.issubset(definitions) == (mode == "portable")
    assert ("run_worker_command" in definitions) == (
        mode in {"native", "no-search", "initial-native", "initial-portable"}
    )
    assert ("run_worker_command" in build.request_template.deferred_tools.names) == (mode in {"portable", "native"})


@pytest.mark.asyncio
async def test_hybrid_worker_commands_do_not_mint_primary_egress(
    scratch_paths: RuntimePaths,
    backend: _FakeBackend,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The same agent gets primary egress for ordinary shell, not for an explicit scratch command."""
    _, config = _scratch_shell(scratch_paths)
    config.agents["code"].tools = ["shell"]
    persist_entity_accounts(config, scratch_paths)
    mint = AsyncMock(return_value=ToolEnvironment())
    monkeypatch.setattr(tool_hooks, "_primary_shell_broker_environment", mint)
    mints_at_dispatch: list[int] = []

    def respond(_url: str, _request: dict[str, object]) -> dict[str, object]:
        mints_at_dispatch.append(mint.await_count)
        return {"ok": True, "result": "worker"}

    _route_through(monkeypatch, backend, respond)
    model = ScriptedModel(
        [
            calls(tool_call("run_worker_command", "remote", worker="box", args="true")),
            calls(tool_call("run_shell_command", "local", args="printf local")),
            answer("done"),
        ],
    )
    build = agents.create_agent(
        "code",
        config,
        scratch_paths,
        _identity(),
        knowledge=None,
        model=turn_model(config, scratch_paths, "code"),
        provider=model,
        plugins=config_plugins(config, scratch_paths),
        tool_function_filter=lambda fn: fn.name not in {"tool_search", "call_tool"},
    )
    with tool_runtime_context(_tool_context(scratch_paths, config=config)):
        async with execution_resources(response=True, jobs_enabled=False):
            _, record = await run_loop(
                build.spec,
                [Message(role="user", content="Use both shells.")],
                hooks=LoopHooks(tool_middleware=agent_tool_middleware(build)),
                request_template=build.request_template,
            )
    [remote, local] = record.tools
    assert not remote.is_error, remote.result
    assert local.result == "local"
    assert mints_at_dispatch == [0]
    mint.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["command", "revoked", "revoked-after-start", "service"])
async def test_managed_search_authorizes_eager_shell_worker_discovery(  # noqa: PLR0915 - one turn covers search, admission, and dispatch
    runtime_paths: RuntimePaths,
    backend: _FakeBackend,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    """Portable discovery and managed execution share the worker offer and live authority."""
    config = Config(
        agents={"code": AgentConfig(display_name="Code", tools=["shell"], worker_scope="user_agent", named_workers=1)},
    )
    persist_entity_accounts(config, runtime_paths)
    filtered = config.model_copy(deep=True)
    filtered.agents["code"].tools = [{"shell": {"exclude_tools": ["run_worker_command"]}}]
    live = filtered if mode == "revoked" else config
    if mode == "revoked-after-start":
        ensure = backend.ensure_worker

        def provision_then_revoke(spec: WorkerSpec, **kwargs: Any) -> WorkerHandle:  # noqa: ANN401 - backend seam
            nonlocal live
            handle = ensure(spec, **kwargs)
            live = filtered
            return handle

        monkeypatch.setattr(backend, "ensure_worker", provision_then_revoke)
    release = threading.Event()

    def respond(_url: str, _request: dict[str, object]) -> dict[str, object]:
        assert mode != "service" or release.wait(timeout=SETTLE_TIMEOUT_SECONDS)
        return {"ok": True, "result": "worker"}

    posts = _route_through(monkeypatch, backend, respond)
    runtime = await tool_job_runtime(runtime_paths.storage_root)
    coordinator = ToolJobRuntimeCoordinator(
        runtime_paths=runtime_paths,
        config_provider=lambda: live,
        bot_provider=lambda _name: None,
        agent_reply_memberships=AgentReplyMembershipIndex(),
        journal_provider=lambda: runtime.journal,
    )
    runtime.authorize_execution = coordinator.publish_authorizer().authorize_execution
    arguments = {"worker": "box", "args": "true", **({"service": True} if mode == "service" else {})}
    context = replace(_tool_context(runtime_paths, config=config), config_provider=lambda: live)
    model = ScriptedModel(
        [
            calls(tool_call("tool_search", "find", query="run_worker_command")),
            calls(tool_call("call_tool", "run", name="run_worker_command", arguments=arguments)),
            answer("done"),
        ],
    )
    build = agents.create_agent(
        "code",
        config,
        runtime_paths,
        _identity(),
        knowledge=None,
        model=turn_model(config, runtime_paths, "code"),
        provider=model,
        plugins=config_plugins(config, runtime_paths),
    )
    assert build.tool_jobs is not None
    try:
        with (
            tool_runtime_context(context),
            background_runtime_scope(runtime_paths, runtime),
        ):
            async with execution_resources(response=True):
                _, record = await run_loop(
                    build.spec,
                    [Message(role="user", content="Use a worker.")],
                    hooks=LoopHooks(
                        before_request=(job_definitions_hook(build.tool_jobs),),
                        tool_middleware=agent_tool_middleware(build),
                        rewrite_tool_calls=resolve_call_tool_calls,
                    ),
                    request_template=build.request_template,
                )
        [discovered, invoked] = record.tools
        assert discovered.tool_name == "tool_search"
        assert invoked.tool_name == "run_worker_command"
        if mode == "revoked":
            assert discovered.is_error
            assert invoked.is_error
            assert not posts
            return
        assert not discovered.is_error, discovered.result
        if mode == "revoked-after-start":
            assert invoked.is_error, invoked.result
            assert len(backend.specs) == 1
            assert not posts
            return
        [definition] = json.loads(str(discovered.result))["matches"]
        assert definition["name"] == "run_worker_command"
        assert not invoked.is_error, invoked.result
        assert "service" in definition["parameters"]["properties"]
        if mode == "service":
            handle = json.loads(str(invoked.result))
            assert (handle["service"], handle["status"]) == (True, "running")
            release.set()
            waited = await runtime.wait(handle["job_id"], owner=context.execution_identity, depth=0)
            assert waited.job.status == "completed"
        [(_, request)] = posts
        assert request["kwargs"] == {"args": "true"}
        assert backend.specs[0].sandbox is None
    finally:
        release.set()
        coordinator.release_instance()
        await runtime.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("observer", ["preview", "policy"])
async def test_worker_followup_uses_its_locked_environment_alias(
    runtime_paths: RuntimePaths,
    backend: _FakeBackend,
    monkeypatch: pytest.MonkeyPatch,
    observer: str,
) -> None:
    """Review and effective policy see the same public selector as the first command."""
    from mindroom.approval.placement import approval_card_arguments  # noqa: PLC0415

    image = "runner/tools@sha256:" + "a" * 64
    paths = replace(
        runtime_paths,
        process_env={
            **runtime_paths.process_env,
            "MINDROOM_KUBERNETES_WORKER_ENVIRONMENTS_JSON": json.dumps(
                {"tools": {"image": image, "description": "Extra tools"}},
            ),
        },
    )
    shell, _ = _worker_shell(paths)
    worker = _offered_entrypoint(shell, "run_worker_command")
    _route_through(monkeypatch, backend)
    config = _CONFIG.model_copy(
        update={
            "tool_approval": ToolApprovalConfig.model_validate(
                {
                    "default": "auto_approve",
                    "rules": [
                        {
                            "match": "run_worker_command",
                            "arguments": {"environment": "tools"},
                            "action": "require_approval",
                        },
                    ],
                },
            ),
        },
    )
    args = {"worker": "box", "args": "true"}
    with tool_runtime_context(_tool_context(paths, config=config)):
        async with execution_resources(response=True, jobs_enabled=False):
            await worker(**args, environment="tools")
            if observer == "preview":
                preview, _ = approval_card_arguments("run_worker_command", args, paths, toolkit_name="shell")
                assert preview["environment"] == "tools"
                assert image not in repr(preview)
            else:
                required, _ = await evaluate_tool_approval(
                    config,
                    paths,
                    "run_worker_command",
                    args,
                    "code",
                    None,
                    toolkit_name="shell",
                )
                assert required


@pytest.mark.asyncio
async def test_same_name_for_two_team_members_keeps_each_worker_approval_placement(
    runtime_paths: RuntimePaths,
    backend: _FakeBackend,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Members share their fleet owner but never inherit another member's worker placement."""
    from mindroom.approval.placement import approval_card_arguments  # noqa: PLC0415

    paths = replace(
        runtime_paths,
        process_env={
            **runtime_paths.process_env,
            "MINDROOM_KUBERNETES_WORKER_ENVIRONMENTS_JSON": json.dumps(
                {
                    alias: {"image": "runner/tools@sha256:" + digit * 64, "description": alias}
                    for alias, digit in (("one", "a"), ("two", "b"))
                },
            ),
        },
    )
    members = {name: _CONFIG.agents["code"].model_copy(update={"display_name": name}) for name in ("code", "helper")}
    config = Config(
        agents=members,
        tool_approval=ToolApprovalConfig.model_validate(
            {
                "rules": [
                    {"match": "run_worker_command", "arguments": {"environment": "two"}, "action": "require_approval"},
                ],
            },
        ),
    )
    posts = _route_through(monkeypatch, backend)
    args = {"worker": "box", "args": "true"}
    parent = _tool_context(paths, config=config)
    async with execution_resources(response=True, jobs_enabled=False):
        for name, alias in (("code", "one"), ("helper", "two")):
            context = replace(parent, agent_name=name)
            shell, _ = _worker_shell(paths, config, name)
            worker = _offered_entrypoint(shell, "run_worker_command")
            with tool_runtime_context(context):
                await worker(**args, environment=alias)
        with tool_runtime_context(parent):
            preview, digest = approval_card_arguments(
                "run_worker_command",
                args,
                paths,
                toolkit_name="shell",
                agent_name="helper",
            )
            assert preview.get("environment") == "two"
            required, _ = await evaluate_tool_approval(
                config,
                paths,
                "run_worker_command",
                args,
                "helper",
                None,
                toolkit_name="shell",
            )
            assert required
        with tool_runtime_context(replace(parent, agent_name="helper")):
            result = await run_tool_call(
                toolkit_job_tools(shell, authored_name="shell")["run_worker_command"].function,
                args,
                ToolCallContext(
                    run_id="one-reply",
                    session_id="session-1",
                    user_id=parent.requester_id,
                    human_approved=True,
                    approved_worker_digest=digest,
                ),
                middleware=(),
            )
            assert result.succeeded, result.failure_text
    assert posts[0][1]["worker_key"] != posts[1][1]["worker_key"]
    assert posts[1][1]["worker_key"] == posts[2][1]["worker_key"]


@pytest.mark.asyncio
@pytest.mark.parametrize("toolkit", ["plugin_worker", "shell", "openclaw_compat"])
async def test_worker_approval_projection_requires_the_shell_toolkit(
    runtime_paths: RuntimePaths,
    toolkit: str,
    journal_database: Callable[[], EventJournalStore],
) -> None:
    """The policy, actual card preview, and saved approval use the same verified toolkit."""
    from mindroom.approval.placement import approval_arguments  # noqa: PLC0415
    from mindroom.approval.response import plan_approval_calls, timed_grant_operation  # noqa: PLC0415
    from mindroom.approval.resume import approval_decisions  # noqa: PLC0415
    from mindroom.config.approval import ApprovalRuleConfig  # noqa: PLC0415
    from mindroom.event_journal.approval_calls import ApprovalDecision  # noqa: PLC0415
    from mindroom.llm.runs import RunRequirement, ToolExecution  # noqa: PLC0415
    from mindroom.tool_system.tool_function import POLICY_CONFIRMATION_APPROVAL_TYPE  # noqa: PLC0415
    from tests.test_scheduled_tool_approval import _manager  # noqa: PLC0415

    runtime_paths = replace(
        runtime_paths,
        process_env={
            **runtime_paths.process_env,
            "MINDROOM_KUBERNETES_WORKER_ENVIRONMENTS_JSON": json.dumps(
                {"prod": {"image": "runner/test@sha256:" + "a" * 64, "description": "Test tools"}},
            ),
        },
    )
    config = _CONFIG.model_copy(deep=True)
    config.tool_approval.rules = [
        ApprovalRuleConfig(match="run_worker_command", arguments={"sandbox": True}, action="auto_approve"),
        ApprovalRuleConfig(match="run_worker_command", action="require_approval"),
    ]
    context = _tool_context(runtime_paths, config=config)
    tool = ToolExecution(
        tool_call_id="call",
        tool_name="run_worker_command",
        tool_args={"environment": "prod"},
        requires_confirmation=True,
        approval_type=POLICY_CONFIRMATION_APPROVAL_TYPE,
    )
    plan = await plan_approval_calls(
        [(tool, "code")],
        config=config,
        runtime_paths=runtime_paths,
        requester_id=context.requester_id,
        toolkit_owners={("code", tool.tool_name): toolkit},
        room_id=context.room_id,
        thread_id=context.resolved_thread_id,
    )
    [call] = plan.calls
    worker = toolkit != "plugin_worker"
    assert call.human_approval_required is not worker
    assert (timed_grant_operation(config, tool, call) is None) is worker
    assert approval_arguments(tool.tool_name, tool.tool_args, runtime_paths) == tool.tool_args
    manager = _manager(journal_database(), runtime_paths.storage_root, [])
    manager.runtime_paths = runtime_paths
    try:
        card = await manager.prepare_reply_card(
            approval_id="approval",
            continuation_id="continuation",
            continuation_generation=0,
            entity_name="code",
            response_event_id="$reply",
            tool_call_id=call.tool_call_id,
            tool_name=call.tool_name,
            toolkit_name=toolkit,
            arguments=dict(tool.tool_args or {}),
            room_id=context.room_id,
            requester_id=context.requester_id,
            approver_user_id=context.requester_id,
            expires_at_ns=call.expires_at_ns,
            agent_name="code",
            thread_id=context.resolved_thread_id,
            grant_operation=None,
        )
        assert card is not None
        shown = card.payload["arguments"]
        assert isinstance(shown, dict)
        assert (shown.get("sandbox") is True) is worker
        assert card.arguments_digest == (call.arguments_digest if worker else None)
        decisions = approval_decisions(
            [replace(call, decision=ApprovalDecision.APPROVED)],
            [RunRequirement(tool_execution=tool)],
            runtime_paths,
        )
        [approved] = decisions.approved
        assert (approved.approved_worker_digest is not None) is worker
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_scheduled_worker_card_does_not_inherit_the_scheduling_reply_worker(
    runtime_paths: RuntimePaths,
    backend: _FakeBackend,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An omitted selector on a scheduled call belongs to the fresh reply where it will run."""
    paths = replace(
        runtime_paths,
        process_env={
            **runtime_paths.process_env,
            "MINDROOM_KUBERNETES_WORKER_ENVIRONMENTS_JSON": json.dumps(
                {
                    "tools": {"image": "runner/tools@sha256:" + "a" * 64, "description": "Extra tools"},
                },
            ),
        },
    )
    worker, _ = _shell(paths)
    _route_through(monkeypatch, backend)
    runtime = await tool_job_runtime(paths.storage_root)
    cards = runtime.journal.principal("router@shared")
    context = _tool_context(paths)
    owner = context.execution_identity
    assert owner.room_id is not None
    assert owner.resolved_thread_id is not None
    assert owner.requester_id is not None
    await admit_room_membership(cards, owner.room_id, "join")

    async def send(delivery: MatrixDelivery) -> str:
        return "$" + delivery.delivery_id

    manager = approval_manager_for_test(
        paths,
        cards=cards,
        prepare_approval_event=AsyncMock(side_effect=lambda _r, _t, content, _s: content),
        send_approval_delivery=send,
        responder_principal_id=lambda _name: cards.principal_id,
    )
    args = {"worker": "box", "args": "true"}
    binding = ScheduledCallBinding(
        task_id="task",
        room_id=owner.room_id,
        thread_id=owner.resolved_thread_id,
        requester_id=owner.requester_id,
        agent_name=owner.agent_name,
        toolkit_name="shell",
        tool_name="run_worker_command",
        arguments_json=json.dumps(args),
        workflow_digest="a" * 64,
        execute_at_ns=time.time_ns() + 60_000_000_000,
    )
    try:
        with tool_runtime_context(context):
            async with execution_resources(response=True, jobs_enabled=False):
                await worker(**args, environment="tools")
                assert await manager.request_scheduled_call_approval(
                    binding,
                    approver_user_id=owner.requester_id,
                    scheduled_for_text="soon",
                    any_arguments_offered=False,
                )
        card = await wait_for_pending_card(
            cards.approvals,
            room_id=owner.room_id,
            card_event_id="$scheduled-approval:task",
        )
        assert (await card_content(cards, card))["arguments"] == args
    finally:
        await manager.shutdown()
        await runtime.shutdown()


@asynccontextmanager
async def _named_worker_cli(
    catalog: PreparedAgentToolCatalog,
    output_root: Path,
) -> AsyncGenerator[tuple[LiveTurnTools, Callable[[], _Stack]]]:
    """Serve the real CLI routes for one turn, with a stack bound to the active native shell window."""
    from fastapi import FastAPI  # noqa: PLC0415

    from mindroom.agent_cli.lifetime import response_cli_lifetime  # noqa: PLC0415
    from mindroom.agent_cli.session import CliTurnOwner, TurnToolRegistry  # noqa: PLC0415
    from mindroom.agent_cli.shell_contract import AgentCliShellEnv, current_agent_cli_shell_env  # noqa: PLC0415
    from mindroom.api.agent_cli import bind_agent_cli_registry, router  # noqa: PLC0415
    from mindroom.tool_system.output_files import ToolOutputFilePolicy  # noqa: PLC0415
    from tests.support.turn_inputs import live_turn_tools_for_test  # noqa: PLC0415
    from tests.test_workers_run_stream import _serve, _Stack  # noqa: PLC0415

    async def authorize(_key: object, _args: object) -> None:
        pass

    owner = live_turn_tools_for_test(
        CliTurnOwner(catalog.effective_execution_identity, _TURN, "run"),
        catalog=catalog,
        authorize=authorize,
        output_file_policy=ToolOutputFilePolicy(output_root),
    )
    registry = TurnToolRegistry()
    registry.register(owner)
    app = FastAPI()
    app.include_router(router)
    bind_agent_cli_registry(app, registry)
    primary, serving, url = await _serve(app)
    grant = owner.issue(now_ns=time.time_ns(), expires_at_ns=time.time_ns() + 10**12)
    owner.shell_env = AgentCliShellEnv(url, grant.raw_token)

    def cli_stack() -> _Stack:
        shell_env = current_agent_cli_shell_env()
        assert shell_env is not None
        assert shell_env.window is not None
        return _Stack(url, grant.raw_token, owner, shell_env.window, registry)

    try:
        with catalog.tool_scope():
            async with execution_resources(response=True, jobs_enabled=False), response_cli_lifetime():
                yield owner, cli_stack
    finally:
        await owner.close()
        primary.should_exit = True
        await serving


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("flags", "lane", "expected_code", "diagnostic"),
    [
        (("--environment", "missing"), "configured", 125, b"environment"),
        (("--environment", "missing"), "empty", 125, b"environment"),
        (("--environment", "other"), "configured", 125, b"locked"),
        (("--output", "never.txt"), "read-only", 125, b"outputs"),
        (("--environment", "tools"), "configured", 255, b"stream failed"),
        (("--env", "EXAMPLE_CLI_EXPORT"), "cli-exports", 255, b"stream failed"),
        ((), "plugin-veto", 255, b"Shell guard denied this command"),
        (("--sandbox",), "plugin-isolated", 255, b"stream failed"),
    ],
    ids=[
        "unknown-alias",
        "empty-catalog",
        "conflicting-alias",
        "read-only-output",
        "no-runner-exit",
        "cli-exports",
        "plugin-veto",
        "plugin-isolated",
    ],
)
async def test_cli_stream_distinguishes_admission_refusal_from_runner_failure(  # noqa: C901, PLR0915 - one real CLI flow across admission and dispatch
    scratch_paths: RuntimePaths,
    runtime_paths: RuntimePaths,
    backend: _FakeBackend,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    flags: tuple[str, ...],
    lane: str,
    expected_code: int,
    diagnostic: bytes,
) -> None:
    """A streaming CLI call distinguishes invalid placement from a missing runner exit after dispatch."""
    from mindroom.hooks.context import HookBindings, ToolBeforeCallContext, ToolEnvironmentContext  # noqa: PLC0415
    from mindroom.hooks.decorators import hook  # noqa: PLC0415
    from mindroom.hooks.registry import HookRegistry  # noqa: PLC0415
    from mindroom.hooks.types import EVENT_TOOL_BEFORE_CALL, EVENT_TOOL_ENVIRONMENT  # noqa: PLC0415
    from mindroom.tool_system.tool_access import ToolKey  # noqa: PLC0415
    from tests.agent_tool_helpers import detached_policy  # noqa: PLC0415
    from tests.test_agent_tool_calls import _catalog  # noqa: PLC0415
    from tests.test_tool_hooks import _plugin  # noqa: PLC0415

    paths = runtime_paths
    if lane == "configured":
        paths = replace(
            runtime_paths,
            process_env={
                **runtime_paths.process_env,
                "MINDROOM_KUBERNETES_WORKER_ENVIRONMENTS_JSON": json.dumps(
                    {
                        "tools": {"image": "runner/tools@sha256:" + "a" * 64, "description": "Extra tools"},
                        "other": {"image": "runner/other@sha256:" + "b" * 64, "description": "Other tools"},
                    },
                ),
            },
        )
    if lane in {"read-only", "cli-exports"}:
        paths = scratch_paths
        shell, config = _scratch_shell(paths, read_only=lane == "read-only")
    else:
        config = _CONFIG
        shell, _target = _worker_shell(paths, config)
    worker = _offered_entrypoint(shell, "run_worker_command")
    catalog = await _catalog(tmp_path, [replace(adapt_toolkit(shell, key="shell"), name="shell")])
    seen: list[tuple[str, str]] = []

    @hook(EVENT_TOOL_BEFORE_CALL)
    async def guard(ctx: ToolBeforeCallContext) -> None:
        if ctx.tool_name == "run_shell_command":
            seen.append(("before", ctx.arguments["worker"]))
            if lane == "plugin-veto":
                ctx.decline("Shell guard denied this command")

    @hook(EVENT_TOOL_ENVIRONMENT)
    async def environment(ctx: ToolEnvironmentContext) -> None:
        if ctx.function_name == "run_shell_command":
            seen.append(("environment", ctx.arguments["worker"]))
            ctx.set_env("EXAMPLE_HOOK_ONLY", "not-for-isolation")

    plugins = HookRegistry.from_plugins([_plugin("guard", [guard, environment])])
    policy = detached_policy(plugins, config=config, runtime_paths=paths)
    catalog.authority = _tool_context(paths, config=config)
    if lane == "cli-exports":
        monkeypatch.setenv("EXAMPLE_CLI_EXPORT", "value-only-in-calling-shell")
    if lane.startswith("plugin-"):
        catalog.middleware = (policy,)
        catalog.authority = replace(catalog.authority, hooks=HookBindings(registry=plugins))

    def respond(_url: str, request: dict[str, Any]) -> dict[str, object]:
        if request["kwargs"]["args"] == "true":
            return {"ok": True, "result": "seeded"}
        return {"ok": False, "error": "Runner stream failed", "failure_kind": "tool"}

    posts = _route_through(monkeypatch, backend, respond)
    async with _named_worker_cli(catalog, tmp_path) as (owner, cli_stack):

        async def run_cli() -> None:
            code, stdout, stderr = await cli_stack().run(*flags, "--", "touch", "never.txt")
            assert (code, stdout) == (expected_code, b""), stderr
            assert diagnostic in stderr

        if flags == ("--environment", "other"):
            await worker("w", "true", environment="tools")
        before = (len(backend.specs), len(posts))
        await owner.run_native_shell(run_cli)
        if lane == "plugin-veto":
            binding = await catalog.bind(ToolKey("shell", "run_worker_command"))
            result = await run_tool_call(
                binding.function,
                {"worker": "native", "args": "true"},
                ToolCallContext(run_id="run", session_id="session", call_id="native", user_id=None),
                middleware=(policy,),
            )
            assert not result.succeeded
            assert "run_worker_command" in result.failure_text
            assert "Shell guard denied this command" in result.failure_text
        expected_dispatches = int(expected_code == 255 and lane != "plugin-veto")
        assert (len(backend.specs), len(posts)) == tuple(n + expected_dispatches for n in before)
        if lane == "plugin-veto":
            assert seen == [("before", "w"), ("before", "native")]
        if lane == "cli-exports":
            request = posts[-1][1]
            assert request["scratch_exports"] == {"EXAMPLE_CLI_EXPORT": "value-only-in-calling-shell"}
            assert request["execution_env"] == {}
            assert not request["environment"]["set_names"]
            assert "value-only-in-calling-shell" not in repr(request["kwargs"])
            assert "value-only-in-calling-shell" not in repr(owner._calls)
        if lane == "plugin-isolated":
            assert seen == [("before", "w"), ("environment", "w")]
            assert backend.specs[-1].sandbox is not None
            assert posts[-1][1]["execution_env"] == {}


@pytest.mark.asyncio
async def test_environment_selection_is_isolated_locked_and_approval_bound(
    runtime_paths: RuntimePaths,
    backend: _FakeBackend,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The first image selection isolates and locks a worker, and rotation invalidates approval."""
    from mindroom.approval.placement import _approval_tool_digest  # noqa: PLC0415

    key = "MINDROOM_KUBERNETES_WORKER_ENVIRONMENTS_JSON"
    image = "runner/tools@sha256:" + "a" * 64
    paths = replace(
        runtime_paths,
        process_env={
            **runtime_paths.process_env,
            key: json.dumps({"tools": {"image": image, "description": "Extra tools"}}),
        },
    )
    toolkit, _ = _worker_shell(paths)
    function = toolkit_function(toolkit, "run_worker_command")
    assert function is not None
    assert "Extra tools" in repr(function.parameters)
    assert image not in repr(function.parameters)
    worker = function.entrypoint
    posts = _route_through(monkeypatch, backend)
    with tool_runtime_context(_tool_context(paths)):
        async with execution_resources(response=True, jobs_enabled=False):
            await worker("plain", "true")
            with pytest.raises(NamedWorkerError, match="locked"):
                await worker("plain", "true", environment="tools")
            with pytest.raises(NamedWorkerError, match="environment"):
                await worker("new", "true", environment="missing")
            with pytest.raises(NamedWorkerError, match="empty isolated"):
                await worker("new", "true", environment="tools", sandbox=False)
            await worker("new", "true", environment="tools")
            await worker("new", "true")
    plain, selected, reused = backend.specs
    assert (plain.environment, plain.sandbox) == (None, None)
    assert selected.environment is not None
    assert selected.environment.image == image
    assert selected == reused
    assert selected.sandbox == WorkerSandboxConfig()
    assert all("environment" not in payload["kwargs"] for _, payload in posts)
    args = {"worker": "new", "args": "true", "environment": "tools"}
    rotated = replace(paths, process_env={**paths.process_env, key: paths.process_env[key].replace("a" * 64, "b" * 64)})
    assert _approval_tool_digest("run_worker_command", args, paths, toolkit_name="shell") != _approval_tool_digest(
        "run_worker_command",
        args,
        rotated,
        toolkit_name="shell",
    )


@pytest_asyncio.fixture
async def file_transfer_runner(tmp_path: Path) -> AsyncGenerator[tuple[str, str]]:
    """Point transfer tests at the authenticated runner instead of mocking the file envelope."""
    from tests.terminal.conftest import RUNNER_TOKEN, serve_runner  # noqa: PLC0415

    server, serving, url = await serve_runner(tmp_path, "subprocess")
    try:
        yield f"{url}/api/sandbox-runner/execute", RUNNER_TOKEN
    finally:
        server.should_exit = True
        await serving


def _native_file_transfer_config(*, scratch: bool) -> Config:
    config = _CONFIG.model_copy(deep=True)
    config.background_tool_jobs.enabled = False
    config.agents["code"].tools = ["shell"]
    config.agents["code"].worker_tools = [] if scratch else ["shell"]
    if scratch:
        config.defaults.allow_shell_without_worker = True
    return config


@pytest.mark.asyncio
@pytest.mark.parametrize("transform_result", [False, True], ids=["duplicate", "partial-with-policy"])
async def test_cli_worker_input_refusal_keeps_first_start_header(  # noqa: PLR0915 - partial staging and recovery share one real CLI window
    runtime_paths: RuntimePaths,
    backend: _FakeBackend,
    file_transfer_runner: tuple[str, str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    transform_result: bool,
) -> None:
    """Refused input retains diagnostic policy, exit 125, and the next command's first-start header."""
    from mindroom.hooks.context import HookBindings, ToolResultTransformContext  # noqa: PLC0415
    from mindroom.hooks.decorators import hook  # noqa: PLC0415
    from mindroom.hooks.registry import HookRegistry  # noqa: PLC0415
    from mindroom.hooks.types import EVENT_TOOL_RESULT_TRANSFORM  # noqa: PLC0415
    from tests.agent_tool_helpers import detached_policy  # noqa: PLC0415
    from tests.test_agent_tool_calls import _catalog  # noqa: PLC0415
    from tests.test_tool_hooks import _plugin  # noqa: PLC0415

    config = _native_file_transfer_config(scratch=False)
    shell, _ = _worker_shell(runtime_paths, config)
    catalog = await _catalog(tmp_path, [replace(adapt_toolkit(shell, key="shell"), name="shell")])
    context = _tool_context(runtime_paths, config=config)
    catalog.authority = context
    workspace = context.agent_workspace_root(create=True)
    payload = b"\0\xff\n"
    (workspace / "duplicate").write_bytes(payload)
    (workspace / "source").write_bytes(payload)
    inputs = ("--input", "duplicate")
    if transform_result:

        @hook(EVENT_TOOL_RESULT_TRANSFORM)
        async def rewrite(ctx: ToolResultTransformContext) -> str:
            return ctx.result.replace("'staged-first'", "'[input hidden]'")

        registry = HookRegistry.from_plugins([_plugin("transfer-policy", [rewrite])])
        catalog.authority = replace(context, hooks=HookBindings(registry=registry))
        catalog.middleware = (detached_policy(registry, config=config, runtime_paths=runtime_paths),)
        (workspace / "staged-first").write_bytes(payload)
        (workspace / "staging-blocked").write_bytes(payload)
        inputs = ("--input=staged-first", "--input=staging-blocked")
        link = os.link

        def refuse_second_input(src: str, dst: str, **kwargs: Any) -> None:  # noqa: ANN401 - filesystem seam
            if dst == "staging-blocked":
                raise PermissionError(errno.EACCES, "synthetic staging write denied")
            link(src, dst, **kwargs)

        monkeypatch.setattr(os, "link", refuse_second_input)
    endpoint, token = file_transfer_runner
    ensure = backend.ensure_worker

    def reach(spec: WorkerSpec, **kwargs: Any) -> WorkerHandle:  # noqa: ANN401 - backend seam
        handle = ensure(spec, **kwargs)
        if len(backend.specs) == 1:
            worker_workspace = worker_root_path(runtime_paths.storage_root, spec.worker_key) / "workspace"
            worker_workspace.mkdir(parents=True)
            (worker_workspace / "duplicate").write_bytes(b"existing worker input")
        return replace(handle, endpoint=endpoint, auth_token=token)

    monkeypatch.setattr(backend, "ensure_worker", reach)
    monkeypatch.setattr(sandbox_proxy_module, "lease_worker_manager", lambda *_: _static_worker_manager_lease(backend))

    async with _named_worker_cli(catalog, workspace) as (owner, cli_stack):

        async def run_cli() -> None:
            stack = cli_stack()
            code, stdout, stderr = await stack.run(*inputs, "--", "touch", "sentinel")
            worker_workspace = worker_root_path(runtime_paths.storage_root, backend.specs[-1].worker_key) / "workspace"
            assert not (worker_workspace / "sentinel").exists()
            if transform_result:
                assert (worker_workspace / "staged-first").read_bytes() == payload
                assert not (worker_workspace / "staging-blocked").exists()
                assert b"already published '[input hidden]'" in stderr, stderr
                assert b"staged-first" not in stderr
            else:
                assert b"Transfer destination 'duplicate' already exists." in stderr
            assert (code, stdout) == (125, b""), stderr
            assert b"[worker:" not in stderr

            code, stdout, stderr = await stack.run("--input=source", "--output=result", "--", "cp", "source", "result")
            assert (code, stdout, stderr) == (0, b"", b"mindroom-agent: started worker w\n")
            assert (workspace / "result").read_bytes() == payload

            code, stdout, stderr = await stack.run("--output", "missing", "--", "touch", "sentinel")
            assert (code, stdout) == (255, b""), stderr
            assert b"Command ended, but file transfer failed:" in stderr
            assert (worker_workspace / "sentinel").is_file()
            assert not (workspace / "missing").exists()

            code, stdout, stderr = await stack.run("--output", "missing", "--", "bash", "-c", "exit 7")
            assert (code, stdout) == (7, b""), stderr

        await owner.run_native_shell(run_cli)


@pytest.mark.asyncio
async def test_cli_drain_preserves_an_exit_waiting_for_output_delivery(
    runtime_paths: RuntimePaths,
    backend: _FakeBackend,
    file_transfer_runner: tuple[str, str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A runner exit beats a drain even when neither the file nor the loop's exit notification has arrived."""
    from tests.test_agent_tool_calls import _catalog  # noqa: PLC0415
    from tests.test_workers_run_stream import _until  # noqa: PLC0415

    config = _native_file_transfer_config(scratch=False)
    shell, _ = _worker_shell(runtime_paths, config)
    catalog = await _catalog(tmp_path, [replace(adapt_toolkit(shell, key="shell"), name="shell")])
    context = _tool_context(runtime_paths, config=config)
    catalog.authority = context
    workspace = context.agent_workspace_root(create=True)
    endpoint, token = file_transfer_runner
    ensure = backend.ensure_worker
    monkeypatch.setattr(
        backend,
        "ensure_worker",
        lambda *args, **kwargs: replace(ensure(*args, **kwargs), endpoint=endpoint, auth_token=token),
    )
    monkeypatch.setattr(sandbox_proxy_module, "lease_worker_manager", lambda *_: _static_worker_manager_lease(backend))

    noticed, waiting = asyncio.Event(), asyncio.Event()
    deliver = threading.Event()
    note_exit, wait_for_frame = CallOutputStream.note_exit, LiveTurnTools._wait_for_stream_frame

    def pause_delivery(stream: CallOutputStream) -> None:
        # Let the real note_exit schedule its callback, but hold the async wake and pause the transfer.
        if not deliver.is_set():
            monkeypatch.setattr(stream.ended, "set", noticed.set)
        note_exit(stream)
        assert deliver.wait(SETTLE_TIMEOUT_SECONDS), "the test did not release the transfer"

    async def run_cli() -> None:
        stack = cli_stack()

        async def wait_after_shutdown(call: _Call, stream: CallOutputStream) -> dict[str, object] | None:
            if stack.owner._shutting_down:
                waiting.set()
            return await wait_for_frame(call, stream)

        monkeypatch.setattr(LiveTurnTools, "_wait_for_stream_frame", staticmethod(wait_after_shutdown))
        async with asyncio.TaskGroup() as group:
            command = group.create_task(stack.run("--output", "result", "--", "bash", "-c", "printf data > result"))
            try:
                async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
                    await noticed.wait()
                    (call,) = owner._calls.values()
                    stream = call.stream
                    assert stream is not None
                    assert not stream.ended.is_set()
                    assert not (workspace / "result").exists()
                    stack.registry.begin_shutdown()
                    await _until(lambda: waiting.is_set() or stream.closed, what="no drain decision")
                    assert not stream.closed, "the listener drained an already-exited command"
            finally:
                deliver.set()
            assert await command == (0, b"", b"mindroom-agent: started worker w\n")
        assert (workspace / "result").read_bytes() == b"data"
        assert call.receipt.status == "completed"

    monkeypatch.setattr(CallOutputStream, "note_exit", pause_delivery)
    async with _named_worker_cli(catalog, workspace) as (owner, cli_stack):
        await owner.run_native_shell(run_cli)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("scratch", "revoke_route"),
    [
        pytest.param(False, False, id="workspace-kubernetes"),
        pytest.param(True, False, id="exclusive-scratch"),
        pytest.param(False, True, id="revokes_route"),
    ],
)
@pytest.mark.parametrize("revoke_at", [None, "startup", "delivery", "stop"])
async def test_native_worker_files_with_jobs_disabled_recheck_named_grant(  # noqa: C901, PLR0915 - one transfer through actual runner I/O and three interruption points
    runtime_paths: RuntimePaths,
    scratch_paths: RuntimePaths,
    backend: _FakeBackend,
    file_transfer_runner: tuple[str, str],
    monkeypatch: pytest.MonkeyPatch,
    scratch: bool,
    revoke_route: bool,
    revoke_at: str | None,
) -> None:
    """An assembled native call can transfer files, but worker capability revocation fences input and publication."""
    paths = scratch_paths if scratch else runtime_paths
    config = _native_file_transfer_config(scratch=scratch)
    persist_entity_accounts(config, paths)
    live = config.model_copy(deep=True)
    stopping: WorkerCallCancellation | None = None

    def live_config() -> Config:
        if stopping is not None:
            stopping.cancel()
        return live

    context = replace(_tool_context(paths, config=config), config_provider=live_config)
    workspace = context.agent_workspace_root(create=True)
    (workspace / "source").write_bytes(b"\0\xff\n")
    model = ScriptedModel(
        [
            calls(
                tool_call(
                    "run_worker_command",
                    "copy",
                    worker="box",
                    args="cp source result",
                    inputs=["source"],
                    outputs=["result"],
                ),
            ),
            answer("Done."),
        ],
        capabilities=Capabilities(native_tool_search=True),
    )
    build = agents.create_agent(
        "code",
        config,
        paths,
        context.execution_identity,
        knowledge=None,
        model=turn_model(config, paths, "code"),
        provider=model,
        plugins=config_plugins(config, paths),
    )
    endpoint, token = file_transfer_runner
    runtime = await tool_job_runtime(paths.storage_root)
    ensure = backend.ensure_worker
    sent = []

    def revoke() -> None:
        if revoke_route:
            live.agents["code"].worker_tools = []
        else:
            live.agents["code"].named_workers = 0

    def reach(spec: WorkerSpec, **kwargs: Any) -> WorkerHandle:  # noqa: ANN401 - backend seam
        if revoke_at == "startup":
            revoke()
        return replace(ensure(spec, **kwargs), endpoint=endpoint, auth_token=token)

    def send(**kwargs: Any) -> object:  # noqa: ANN401 - proxy seam
        sent.append(kwargs["request"])
        if revoke_at in {"delivery", "stop"}:
            deliver = kwargs["on_files"]

            def revoke_then_deliver(files: object) -> None:
                nonlocal stopping
                if revoke_at == "stop":
                    stopping = kwargs["cancellation"]
                else:
                    revoke()
                deliver(files)

            kwargs["on_files"] = revoke_then_deliver
        return execute_worker_proxy_request(**kwargs)

    monkeypatch.setattr(backend, "ensure_worker", reach)
    monkeypatch.setattr(sandbox_proxy_module, "lease_worker_manager", lambda *_: _static_worker_manager_lease(backend))
    monkeypatch.setattr(sandbox_proxy_module, "execute_worker_proxy_request", send)
    try:
        with tool_runtime_context(context), background_runtime_scope(paths, runtime):
            async with execution_resources(response=True, jobs_enabled=False):
                with pytest.raises(asyncio.CancelledError) if revoke_at == "stop" else nullcontext():
                    _, record = await run_loop(
                        build.spec,
                        [Message(role="user", content="Copy the selected file.")],
                        hooks=LoopHooks(tool_middleware=agent_tool_middleware(build)),
                        request_template=build.request_template,
                    )
    finally:
        await runtime.shutdown()
    if revoke_at == "stop":
        assert len(sent) == 1
        assert not (workspace / "result").exists()
        return
    [call] = record.tools
    assert bool(call.is_error) == (revoke_at is not None), call.result
    if revoke_at is None:
        assert (workspace / "result").read_bytes() == b"\0\xff\n"
    else:
        assert ("require a worker-routed shell" if revoke_route else "Named workers are off") in str(call.result)
        assert not (workspace / "result").exists()
    assert ("Command ended, but file transfer failed:" in str(call.result)) == (revoke_at == "delivery")
    assert len(sent) == (0 if revoke_at == "startup" else 1)


def test_explicit_file_round_trip_never_follows_links_or_overwrites(tmp_path: Path) -> None:
    """Binary and empty files survive exchange without allowing existing destinations or link sources."""
    from mindroom.workers.command_files import (  # noqa: PLC0415
        command_workspace,
        encode_workspace_files,
        publish_workspace_files,
    )

    (tmp_path / "binary").write_bytes(b"\0\xff\n")
    (tmp_path / "empty").touch()
    (tmp_path / "link").symlink_to(tmp_path / "binary")
    with command_workspace(tmp_path) as root:
        data = encode_workspace_files(root, ["binary", "empty"]).decode()
        assert data == {"binary": b"\0\xff\n", "empty": b""}
        publish_workspace_files(root, {"output/deep": data["binary"], "output/empty": data["empty"]})
        with pytest.raises(ValueError, match="destination exists"):
            publish_workspace_files(root, {"binary": b"wrong"})
        with pytest.raises(ValueError, match="unsafe"):
            encode_workspace_files(root, ["link"])
    assert (tmp_path / "binary").read_bytes() == b"\0\xff\n"
    assert (tmp_path / "output/deep").read_bytes() == b"\0\xff\n"
    assert (tmp_path / "output/empty").read_bytes() == b""


def test_explicit_file_publication_reports_linked_output_when_temp_cleanup_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A cleanup error cannot undo or hide a destination already linked into the workspace."""
    from mindroom.workers.command_files import command_workspace, publish_workspace_files  # noqa: PLC0415

    unlink = os.unlink

    def fail_unlink(path: str, *, dir_fd: int | None = None) -> None:
        if dir_fd is not None and path.startswith(".mindroom-") and (tmp_path / "second").exists():
            raise PermissionError(errno.EACCES, "cannot unlink", path)
        unlink(path, dir_fd=dir_fd)

    with monkeypatch.context() as hooks, command_workspace(tmp_path) as root:
        hooks.setattr(os, "unlink", fail_unlink)
        with pytest.raises(ValueError, match=r"cleanup.*already published 'first', 'second'"):
            publish_workspace_files(root, {"first": b"one", "second": b"two", "third": b"three"})
    assert (tmp_path / "first").read_bytes() == b"one"
    assert (tmp_path / "second").read_bytes() == b"two"
    assert (tmp_path / "second").stat().st_nlink == 2
    assert not (tmp_path / "third").exists()
