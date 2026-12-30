"""A trusted Docker reply can name an isolated Kubernetes shell without moving its normal tools."""

from __future__ import annotations

import asyncio
import hashlib
import queue
import subprocess
import sys
import threading
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from typing import TYPE_CHECKING
from unittest.mock import Mock

import httpx
import pytest
from pydantic import ValidationError, create_model

from mindroom.agent_cli.minimal_agent import minimal_turn
from mindroom.approval.placement import _approval_tool_digest, approval_arguments
from mindroom.config.agent import AgentPrivateConfig
from mindroom.config.worker_backend import WorkerBackendError, scratch_workers_enabled
from mindroom.llm.messages import system_text
from mindroom.shell.background_scope import shell_background_scope
from mindroom.tool_jobs.instances import background_runtime_scope
from mindroom.tool_jobs.resources import execution_resources
from mindroom.tool_system import sandbox_proxy
from mindroom.tool_system.dedicated_threads import JOB_CALL_EXECUTOR
from mindroom.tool_system.invocation import ToolCallContext, run_tool_call
from mindroom.tool_system.runtime_context import CallOutputStream, call_progress_sink_scope, tool_runtime_context
from mindroom.tool_system.tool_environment import worker_env_scope
from mindroom.tool_system.tool_hooks import owned_sync_tool_completion
from mindroom.tool_system.toolkits import toolkit_function
from mindroom.workers import named
from mindroom.workers import runtime as worker_runtime
from mindroom.workers.command_files import publish_workspace_files
from mindroom.workers.protocol import ExecuteRequest, WorkerFileSelection, WorkerRoute
from mindroom.workers.runtime import idle_worker_cleanup_owner, lease_primary_worker_manager
from tests.auxiliary_shell_helpers import (  # noqa: F401 - pytest fixtures
    _shell,
    aux_config,
    aux_paths,
    aux_reply,
    build_agent,
    route_scratch,
    scratch_config,
    scratch_runtime_paths,
)
from tests.fakes.scripted_model import ScriptedModel, answer, calls, tool_call
from tests.identity_helpers import persist_entity_accounts
from tests.test_named_workers import _FakeBackend, _retired, _run
from tests.test_sandbox_proxy import (
    _offered_entrypoint,
    _recording_client_class,
)
from tests.tool_job_helpers import (
    JOB_TEST_TIMEOUT,
    call_job_tool,
    job_actor,
    run_job_turn,
    tool_job_runtime,
    toolkit_job_tools,
)

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path
    from typing import Any, Literal

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.tool_system.runtime_context import ToolRuntimeContext
    from mindroom.workers.models import WorkerHandle, WorkerSpec


@pytest.mark.parametrize(
    "override",
    [
        {"MINDROOM_SCRATCH_WORKER_BACKEND": "docker"},
        {"MINDROOM_KUBERNETES_SCRATCH_WORKER_URL_TEMPLATE": ""},
        {"MINDROOM_KUBERNETES_SCRATCH_WORKER_URL_TEMPLATE": "http://{worker}.scratch.example.org"},
        {"MINDROOM_SCRATCH_WORKER_AUTH_TOKEN": ""},
        {"MINDROOM_SCRATCH_WORKER_AUTH_TOKEN": "test-docker"},
        {"MINDROOM_SANDBOX_PROXY_TOKEN": ""},
        {"MINDROOM_KUBERNETES_WORKER_ENABLE_SERVICE_LINKS": "true"},
    ],
)
def test_unsafe_auxiliary_config_cannot_lease_any_backend(
    paths: RuntimePaths,
    override: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Partial or unsafe opt-in cannot build even an ordinary Kubernetes or Docker backend for a named call."""
    url_setting = "MINDROOM_KUBERNETES_SCRATCH_WORKER_URL_TEMPLATE"
    match = f"Auxiliary scratch requires {url_setting}" if override.get(url_setting) == "" else None
    settings = {
        **paths.process_env,
        "MINDROOM_KUBERNETES_WORKER_IMAGE": "runner:test",
        "MINDROOM_KUBERNETES_WORKER_STORAGE_PVC_NAME": "valid-pvc",
        **override,
    }
    paths = replace(paths, process_env=settings)
    build = Mock(side_effect=AssertionError("invalid auxiliary settings must not build a manager"))
    monkeypatch.setattr(worker_runtime, "_resolve_primary_worker_manager_entry", build)
    assert not scratch_workers_enabled(paths)
    with pytest.raises(WorkerBackendError, match=match):
        lease_primary_worker_manager(paths, proxy_url=None, proxy_token=None, auxiliary_scratch=True)
    build.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("detached", [False, True])
async def test_retained_shell_refuses_dispatch_without_live_grant(
    paths: RuntimePaths,
    config: Config,
    reply: ToolRuntimeContext,
    monkeypatch: pytest.MonkeyPatch,
    detached: bool,
) -> None:
    """A retained function is not authority, whether or not the caller has a live runtime context."""
    lease = Mock(side_effect=AssertionError("no worker manager should be leased"))
    monkeypatch.setattr(sandbox_proxy, "lease_primary_worker_manager", lease)
    with idle_worker_cleanup_owner(auxiliary_scratch=True), tool_runtime_context(reply):
        run = _offered_entrypoint(_shell(paths, config), "run_worker_command")
        async with execution_resources(response=True):
            with tool_runtime_context(None if detached else replace(reply, _matrix_reply_available=False)):
                with pytest.raises((named.NamedWorkerError, PermissionError), match="live"):
                    await run(args="printf wrong", worker="backend")
    lease.assert_not_called()


@pytest.mark.asyncio
async def test_auxiliary_refusals_do_not_start_a_job_or_run_locally(
    paths: RuntimePaths,
    config: Config,
    reply: ToolRuntimeContext,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Invalid options, services, and cluster failure cannot fall back to local commands."""
    lease = Mock(side_effect=WorkerBackendError("cluster unavailable"))
    monkeypatch.setattr(sandbox_proxy, "lease_primary_worker_manager", lease)
    mark = tmp_path / "never-written"
    command = f"touch {mark}"
    runtime = await tool_job_runtime(paths.storage_root)
    try:
        with (
            idle_worker_cleanup_owner(auxiliary_scratch=True),
            tool_runtime_context(reply),
            background_runtime_scope(paths, runtime),
        ):
            shell = _shell(paths, config)
            run = _offered_entrypoint(shell, "run_worker_command")
            actor = job_actor(*toolkit_job_tools(shell, authored_name="shell").values(), name="code")
            async with execution_resources(response=True):
                blocked = await call_job_tool(
                    actor,
                    "run_worker_command",
                    {
                        "args": command,
                        "worker": "backend",
                        "service": True,
                    },
                )
                assert blocked.is_error
                assert "service" in blocked.content
                assert not await runtime.list_jobs(owner=reply.execution_identity, depth=0)
                for kwargs in (
                    {"worker": "bad/path"},
                    {"worker": False},
                    {"worker": "backend", "sandbox": False},
                    {"worker": "backend", "mount_dir": "repo"},
                    {"worker": "backend", "mount_read_only": True},
                    {"worker": "backend", "resource_profile": "unbounded"},
                    {"worker": None, "resource_profile": "large"},
                ):
                    with pytest.raises(named.NamedWorkerError):
                        await run(args=command, **kwargs)
                lease.assert_not_called()
            async with execution_resources(response=True, jobs_enabled=False):
                failed = await call_job_tool(actor, "run_worker_command", {"args": command, "worker": "backend"})
                assert failed.is_error
                assert "cluster unavailable" in failed.content
                assert await _offered_entrypoint(shell, "run_shell_command")(args="printf still-local") == "still-local"
    finally:
        await runtime.shutdown()
    assert not mark.exists()


def test_auxiliary_shell_approval_is_distinct_from_exclusive_and_ordinary_placement(paths: RuntimePaths) -> None:
    """Approvals bind this lane only for fresh named shell placement, never for delegates or the usual shell."""
    primary = replace(paths, process_env={**paths.process_env, "MINDROOM_SCRATCH_WORKER_BACKEND": ""})
    exclusive = replace(paths, process_env={**paths.process_env, "MINDROOM_WORKER_BACKEND": "kubernetes"})
    named_call = {"worker": "backend", "resource_profile": "large"}
    assert (
        len(
            {
                _approval_tool_digest("run_worker_command", named_call, p, toolkit_name="shell")
                for p in (paths, primary, exclusive)
            },
        )
        == 3
    )
    assert approval_arguments("run_worker_command", named_call, paths, toolkit_name="shell") == {
        **named_call,
        "sandbox": True,
    }
    for function, arguments in (
        ("run_shell_command", {"args": "true"}),
        ("run_subagent", {"agent": "code", "dedicated_worker": True}),
    ):
        assert _approval_tool_digest(function, arguments, paths) == _approval_tool_digest(function, arguments, primary)
        assert approval_arguments(function, arguments, paths) == arguments


@pytest.mark.parametrize("deferred", [False, True])
def test_minimal_reply_discovers_auxiliary_shell_without_switching_workspace(
    paths: RuntimePaths,
    config: Config,
    reply: ToolRuntimeContext,
    deferred: bool,
) -> None:
    """Minimal Bash advertises worker placement through the CLI even when its shell is deferred."""
    if deferred:
        config.agents["code"].tools = [{"shell": {"defer": True}}]
    persist_entity_accounts(config, paths)
    with idle_worker_cleanup_owner(auxiliary_scratch=True), tool_runtime_context(reply):
        build = build_agent(paths, config, reply, minimal=True)
    turn = minimal_turn(
        build,
        session_preamble="",
        transient_memory="",
        system_enrichment=(),
        transient_enrichment=(),
    )
    prompt = system_text(turn.system_messages)
    assert "mindroom-agent workers run NAME -- COMMAND" in prompt
    assert "ordinary Bash commands stay local" in prompt


@pytest.mark.asyncio
async def test_auxiliary_admission_rechecks_live_placement_after_worker_start(
    paths: RuntimePaths,
    config: Config,
    reply: ToolRuntimeContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A grant withdrawn while the cluster is provisioning cannot send the command to the ready runner."""
    backend = _FakeBackend()
    client = Mock(side_effect=AssertionError("revoked call reached the runner"))
    live = config

    def revoke() -> None:
        nonlocal live
        live = config.model_copy(deep=True)
        live.agents["code"].named_workers = 0

    route_scratch(monkeypatch, backend)
    monkeypatch.setattr(httpx, "Client", client)
    backend.after_listing = revoke
    runtime = await tool_job_runtime(paths.storage_root)
    try:
        with (
            idle_worker_cleanup_owner(auxiliary_scratch=True),
            tool_runtime_context(replace(reply, config_provider=lambda: live)),
        ):
            shell = _shell(paths, config)
            actor = job_actor(*toolkit_job_tools(shell, authored_name="shell").values(), name="code")
            async with execution_resources(response=True, jobs_enabled=False):
                with background_runtime_scope(paths, runtime):
                    result = await call_job_tool(
                        actor,
                        "run_worker_command",
                        {"args": "printf never", "worker": "backend"},
                    )
                assert result.is_error
                assert "Named workers are off" in result.content
                live.agents["code"].named_workers = 2
                live.agents["code"].worker_tools = ["shell"]
                retained = _offered_entrypoint(shell, "run_worker_command")
                with pytest.raises(named.NamedWorkerError, match="require explicit local placement"):
                    await retained(args="printf never", worker="backend")
    finally:
        await runtime.shutdown()
    [started] = backend.specs
    assert await _retired(backend) == [started.worker_key]
    client.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("stalled", ["manager-preflight", "warmup", "touch", "failure", "transport"])
async def test_managed_auxiliary_shell_quiescence(  # noqa: C901, PLR0915 - one managed lifecycle across five stalls
    paths: RuntimePaths,
    config: Config,
    reply: ToolRuntimeContext,
    monkeypatch: pytest.MonkeyPatch,
    stalled: str,
) -> None:
    """Quiescence owns the runner request, but does not join scratch provisioning or post-request bookkeeping."""
    backend = _FakeBackend()
    preflight, release, lease_exited = threading.Event(), threading.Event(), threading.Event()
    executing, finish_execute, runner_cancelled = threading.Event(), threading.Event(), threading.Event()
    bookkeeping = threading.Event()
    retired_at_lease_exit: list[str] = []
    posts: list[tuple[str, dict[str, object]]] = []
    armed = stalled in {"touch", "failure", "transport"}

    @contextmanager
    def lease(_paths: RuntimePaths, *, auxiliary_scratch: bool, **_kwargs: object) -> Iterator[_FakeBackend]:
        assert auxiliary_scratch
        assert threading.current_thread().daemon
        if stalled == "manager-preflight":
            preflight.set()
            assert release.wait(JOB_TEST_TIMEOUT)
        try:
            yield backend
        finally:
            retired_at_lease_exit.extend(backend.retired)
            lease_exited.set()

    def respond(url: str, payload: dict[str, object]) -> object:
        if url.endswith("/execute/cancel"):
            assert payload["request_id"] == posts[0][1]["request_id"]
            runner_cancelled.set()
        elif url.endswith("/execute"):
            assert payload["run_as_job"] is True
            assert payload["worker_key"] == "opaque-runner-1"
            assert payload["execution_identity"] is payload["routing_agent_name"] is payload["base_dir"] is None
            assert payload["private_agent_names"] == []
            assert "worker" not in payload["kwargs"]
            executing.set()
            assert finish_execute.wait(JOB_TEST_TIMEOUT)
            if stalled == "transport":
                msg = "runner connection lost"
                raise httpx.ConnectError(msg)
            if stalled == "failure":
                return {"ok": False, "error": "runner refused"}
        return {"ok": True, "result": "ran"}

    def block_bookkeeping(*_args: object, **_kwargs: object) -> None:
        bookkeeping.set()
        assert release.wait(JOB_TEST_TIMEOUT)

    route_scratch(monkeypatch, backend)
    monkeypatch.setattr(sandbox_proxy, "lease_primary_worker_manager", lease)
    monkeypatch.setattr(httpx, "Client", _recording_client_class(captured_calls=posts, responder=respond))
    if stalled == "warmup":
        backend.hold_starts = release
    if armed:
        monkeypatch.setattr(backend, "touch_worker" if stalled == "touch" else "record_failure", block_bookkeeping)
    runtime = await tool_job_runtime(paths.storage_root)
    try:
        with (
            idle_worker_cleanup_owner(auxiliary_scratch=True),
            tool_runtime_context(reply),
            background_runtime_scope(paths, runtime),
        ):
            async with execution_resources(response=True):
                actor = job_actor(
                    *toolkit_job_tools(_shell(paths, config), authored_name="shell").values(),
                    name="code",
                )
                receipt = await call_job_tool(
                    actor,
                    "run_worker_command",
                    {"args": "printf ran", "worker": "build", "background_after": 0},
                )
                assert not receipt.is_error, receipt.content
                entered = (
                    executing.wait
                    if armed
                    else preflight.wait
                    if stalled == "manager-preflight"
                    else backend.entered.acquire
                )
                assert await asyncio.to_thread(entered, timeout=JOB_TEST_TIMEOUT)

            runtime.begin_shutdown()
            quiescence = asyncio.create_task(runtime.quiesce())
            if armed:
                assert await asyncio.to_thread(runner_cancelled.wait, JOB_TEST_TIMEOUT)
                assert not (await asyncio.wait({quiescence}, timeout=0.25))[0], "still owns the live runner request"
                finish_execute.set()
                assert await asyncio.to_thread(bookkeeping.wait, JOB_TEST_TIMEOUT)
            assert (await asyncio.wait({quiescence}, timeout=2))[0], f"quiescence joined stalled scratch {stalled}"
            quiescence.result()
            assert not lease_exited.is_set()
    finally:
        finish_execute.set()
        release.set()
        await runtime.shutdown()
        await asyncio.to_thread(lease_exited.wait, JOB_TEST_TIMEOUT)

    assert lease_exited.is_set()
    if armed:
        assert [url.rsplit("/", 1)[-1] for url, _ in posts if url.endswith(("/execute", "/execute/cancel"))] == [
            "execute",
            "cancel",
        ]
    else:
        assert not posts
        if stalled == "warmup":
            assert retired_at_lease_exit == [backend.specs[0].worker_key]
            assert not backend.workers
        else:
            assert not backend.specs


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("owner", "streamed"),
    [
        pytest.param("native", False, id="native"),
        pytest.param("cli", False, id="inline"),
        pytest.param("cli", True, id="streamed"),
        pytest.param("job", False, id="job"),
    ],
)
@pytest.mark.parametrize("during_provisioning", [False, True], ids=["publishing", "provisioning"])
async def test_stop_retains_an_auxiliary_command_that_requested_output(  # noqa: PLR0915 - one completion race in two phases
    paths: RuntimePaths,
    config: Config,
    reply: ToolRuntimeContext,
    monkeypatch: pytest.MonkeyPatch,
    during_provisioning: bool,
    owner: Literal["native", "cli", "job"],
    streamed: bool,
) -> None:
    """The completion owner keeps the primary writer; an earlier Stop still fences runner dispatch."""
    backend = _FakeBackend()
    route_scratch(monkeypatch, backend)
    started, release, published, stopping = (threading.Event() for _ in range(4))
    never_ran = Mock()
    posts: list[tuple[str, dict[str, object]]] = []
    result = {"ok": True, "result": "ran", "files": {"files": [{"path": "result", "data": "b3V0"}]}}

    def respond(url: str, _payload: dict[str, object]) -> dict[str, object]:
        if url.endswith("/cancel"):
            stopping.set()
        return result

    monkeypatch.setattr(httpx, "Client", _recording_client_class(captured_calls=posts, responder=respond))
    if during_provisioning:
        backend.hold_starts = release

    def hold_publication(workspace: int, files: dict[str, bytes]) -> None:
        started.set()
        try:
            expected_executor = "mindroom-job-call" if owner == "job" else "mindroom-worker-proxy"
            assert threading.current_thread().name == expected_executor
            assert release.wait(JOB_TEST_TIMEOUT)
            publish_workspace_files(workspace, files)
        finally:
            published.set()

    monkeypatch.setattr(sandbox_proxy, "publish_workspace_files", hold_publication)
    monkeypatch.setattr(sandbox_proxy, "STOP_CONFIRMATION_SECONDS", 0.05)
    output = reply.agent_workspace_root(create=True) / "result"
    stream = CallOutputStream(asyncio.get_running_loop()) if streamed else None

    with (
        idle_worker_cleanup_owner(auxiliary_scratch=True),
        tool_runtime_context(reply),
        call_progress_sink_scope(None, on_cancelled_never_ran=never_ran, stream=stream),
    ):
        function = toolkit_function(_shell(paths, config), "run_worker_command")
        assert function is not None
        context = ToolCallContext(run_id="run", session_id="session", user_id=reply.requester_id, reauthorize=Mock())

        async def owned_call() -> None:
            completion = (
                nullcontext()
                if owner == "native"
                else owned_sync_tool_completion(
                    JOB_CALL_EXECUTOR if owner == "job" else None,
                )
            )
            async with completion:
                call_result = await run_tool_call(
                    function,
                    {"args": "printf out > result", "worker": "build", "outputs": ["result"]},
                    context,
                    middleware=(),
                )
                assert call_result.succeeded, call_result.failure_text

        async with execution_resources(response=True):
            call = asyncio.create_task(owned_call())
            try:
                entered = backend.entered.acquire if during_provisioning else started.wait
                assert await asyncio.to_thread(entered, timeout=5)
                call.cancel()
                if not during_provisioning:
                    assert await asyncio.to_thread(stopping.wait, timeout=5), (
                        "Stop must reach the runner before joining"
                    )
                assert not (await asyncio.wait({call}, timeout=0.25))[0], "owner released the blocking call"
                assert stream is None or during_provisioning or stream.closed
            finally:
                release.set()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(call, JOB_TEST_TIMEOUT)
                if started.is_set():
                    assert await asyncio.to_thread(published.wait, JOB_TEST_TIMEOUT)

    if during_provisioning:
        never_ran.assert_called_once_with()
        assert not posts
        assert not output.exists()
    else:
        never_ran.assert_not_called()
        assert output.read_bytes() == b"out"
        assert posts[0][1].get("stream_io", False) is streamed


@pytest.mark.asyncio
@pytest.mark.parametrize("unavailable", ["auth", "cleanup", "opt-out"])
async def test_unavailable_auxiliary_selectors_do_not_become_local_commands(
    paths: RuntimePaths,
    config: Config,
    reply: ToolRuntimeContext,
    tmp_path: Path,
    unavailable: str,
) -> None:
    """The native JSON parser must not turn explicit placement intent into a primary shell call."""
    if unavailable == "auth":
        paths = replace(paths, process_env={**paths.process_env, "MINDROOM_SCRATCH_WORKER_AUTH_TOKEN": ""})
        reply = replace(reply, runtime_paths=paths)
    if unavailable == "opt-out":
        config.agents["code"].named_workers = 0
    mark = tmp_path / "refused"
    selectors = [
        *({"worker": value} for value in ("backend", "null", "none", " Null ", False)),
        {"resource_profile": "null"},
        {"mount_dir": "none"},
        {"sandbox": "null"},
        {"mount_read_only": "none"},
        {"sandbox": True},
        {"mount_read_only": True},
        {"sandbox": "false"},
        {"mount_read_only": 0},
    ]
    # Owning ordinary cleanup does not grant auxiliary admission.
    owner = idle_worker_cleanup_owner(auxiliary_scratch=unavailable != "cleanup")
    with owner, tool_runtime_context(reply):
        shell = _shell(paths, config)
        actor = job_actor(*toolkit_job_tools(shell, authored_name="shell").values(), name="code")
        model = ScriptedModel(
            [
                calls(tool_call("run_shell_command", "null", args="printf local", worker=None)),
                calls(tool_call("run_shell_command", "omitted", args="printf local")),
                calls(tool_call("run_shell_command", "null-false", args="printf local", worker=None, sandbox=False)),
                calls(tool_call("run_shell_command", "omitted-false", args="printf local", mount_read_only=False)),
                calls(
                    *(
                        tool_call("run_shell_command", str(i), args=["touch", str(mark)], **kwargs)
                        for i, kwargs in enumerate(selectors)
                    ),
                ),
                answer("done"),
            ],
        )
        async with execution_resources(response=True):
            record = await run_job_turn(actor, model)
    [definition] = model.requests[0].tools
    assert "worker" not in definition.parameters["properties"]
    assert not mark.exists(), [t.result for t in record.tools if not t.is_error]
    assert record.tools[1].result == "local"
    assert all(record.tools[i].is_error for i in (0, 2, 3))
    refused = record.tools[4:]
    assert len(refused) == len(selectors)
    assert all(t.is_error and "not executed" not in str(t.result) for t in refused)


def _run_reply_retirement_probe(tmp_path: Path) -> None:
    """End a reply with active exact deletions and attempt both loop and interpreter shutdown."""
    paths, config = scratch_runtime_paths(tmp_path), scratch_config()
    backend = _FakeBackend()
    leased = threading.Event()
    pending: queue.SimpleQueue[str] = queue.SimpleQueue()
    stalled = threading.Event()

    @contextmanager
    def lease(_paths: RuntimePaths, *, auxiliary_scratch: bool) -> Iterator[_FakeBackend]:
        assert auxiliary_scratch
        leased.set()
        try:
            yield backend
        finally:
            leased.clear()

    def blocked_delete(worker_key: str) -> None:
        assert leased.is_set()
        assert worker_key in backend.workers
        pending.put(worker_key)
        stalled.wait()

    async def reply() -> None:
        with idle_worker_cleanup_owner(auxiliary_scratch=True):
            async with execution_resources(response=True):
                for name in ("build", "test"):
                    call = named.named_worker_call(
                        name,
                        None,
                        agent_name="code",
                        config=config,
                        runtime_paths=paths,
                        turn_id="reply",
                        auxiliary_scratch=True,
                    )
                    _run(backend, call)
        retiring = {await asyncio.to_thread(pending.get, timeout=5) for _ in range(2)}
        assert retiring == set(backend.workers)
        assert leased.is_set()
        print("both exact deletions in flight", flush=True)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(named, "lease_configured_primary_worker_manager", lease)
        patch.setattr(backend, "retire_worker", blocked_delete)
        asyncio.run(reply())


def test_stalled_auxiliary_reply_retirement_does_not_hold_process_shutdown(tmp_path: Path) -> None:
    """Both exact deletions share a live lease and neither is joined at process exit."""
    code = (
        "import sys; from pathlib import Path; "
        "from tests.test_auxiliary_scratch_shell import _run_reply_retirement_probe; "
        "_run_reply_retirement_probe(Path(sys.argv[1]))"
    )
    try:
        completed = subprocess.run(
            [sys.executable, "-c", code, str(tmp_path)],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        pytest.fail(f"Retirement probe did not exit: {exc.stdout!r} {exc.stderr!r}")
    assert completed.returncode == 0, completed.stderr
    assert "both exact deletions in flight" in completed.stdout


@pytest.mark.asyncio
@pytest.mark.usefixtures("library_logging")
@pytest.mark.parametrize("stream_exports", [False, True], ids=["collected", "streamed"])
async def test_explicit_files_use_the_authorized_workspace_and_require_success(  # noqa: PLR0915 - transfers share one live runner
    paths: RuntimePaths,
    config: Config,
    reply: ToolRuntimeContext,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    stream_exports: bool,
) -> None:
    """The authenticated shell exchange stages bytes and collects exactly what was requested on success."""
    from tests.terminal.conftest import RUNNER_TOKEN, serve_runner  # noqa: PLC0415

    server, serving, url = await serve_runner(tmp_path, "subprocess")
    runtime = await tool_job_runtime(paths.storage_root)
    backend = _FakeBackend()
    route_scratch(monkeypatch, backend)
    ensure = backend.ensure_worker

    def reach(spec: WorkerSpec, **kwargs: Any) -> WorkerHandle:  # noqa: ANN401 - backend seam
        return replace(ensure(spec, **kwargs), endpoint=f"{url}/api/sandbox-runner/execute", auth_token=RUNNER_TOKEN)

    monkeypatch.setattr(backend, "ensure_worker", reach)
    workspace = reply.agent_workspace_root(create=True)
    (workspace / ".sample").write_bytes(b"\0\xff\n")
    (workspace / "empty").touch()
    value = "invented-test-value"
    paths = replace(paths, process_env={**paths.process_env, "SCRATCH_TEST_VALUE": value, "RUNTIME_ONLY": value})
    reply = replace(reply, runtime_paths=paths)
    try:
        with (
            idle_worker_cleanup_owner(auxiliary_scratch=True),
            tool_runtime_context(reply),
            background_runtime_scope(paths, runtime),
        ):
            shell = _shell(paths, config, extra_env_passthrough="SCRATCH_TEST_VALUE")
            actor = job_actor(*toolkit_job_tools(shell, authored_name="shell").values(), name="code")
            async with execution_resources(response=True, jobs_enabled=False), shell_background_scope():
                empty = await call_job_tool(
                    actor,
                    "run_worker_command",
                    {"worker": "copy", "args": 'test ! -e .sample && test -z "${SCRATCH_TEST_VALUE+x}"'},
                )
                assert not empty.is_error, empty.content
                missing_env = await call_job_tool(
                    actor,
                    "run_worker_command",
                    {"worker": "copy", "args": "true", "pass_env": ["RUNTIME_ONLY"]},
                )
                assert missing_env.is_error
                assert "RUNTIME_ONLY" in missing_env.content
                good = await call_job_tool(
                    actor,
                    "run_worker_command",
                    {
                        "worker": "copy",
                        "args": (
                            'test "$(printf %s "$SCRATCH_TEST_VALUE" | sha256sum | cut -d" " -f1)" '
                            f" = {hashlib.sha256(value.encode()).hexdigest()} && cp .sample result && cp empty zero"
                        ),
                        "inputs": [".sample", "empty"],
                        "pass_env": ["SCRATCH_TEST_VALUE"],
                        "outputs": ["result", "zero"],
                    },
                )
                assert not good.is_error, good.content
                export_stream = CallOutputStream(asyncio.get_running_loop()) if stream_exports else None
                exports = {"PYTHONPATH": "/sample/explicit-python", "MINDROOM_KUBERNETES_POD_CPU_LIMIT": "9999"}
                with (
                    worker_env_scope(exports),
                    call_progress_sink_scope(None, stream=export_stream),
                ):
                    exported = await call_job_tool(
                        actor,
                        "run_worker_command",
                        {
                            "worker": "copy",
                            "args": (
                                'test "$PYTHONPATH" = /sample/explicit-python && '
                                'test "${MINDROOM_KUBERNETES_POD_CPU_LIMIT-unset}" != 9999'
                            ),
                            "pass_env": list(exports),
                        },
                    )
                assert not exported.is_error, exported.content
                again = await call_job_tool(
                    actor,
                    "run_worker_command",
                    {"worker": "copy", "args": 'test -z "${SCRATCH_TEST_VALUE+x}${PYTHONPATH+x}"'},
                )
                assert not again.is_error, again.content
                failed = await call_job_tool(
                    actor,
                    "run_worker_command",
                    {
                        "worker": "fail",
                        "args": "touch refuse; exit 2",
                        "outputs": ["refuse"],
                    },
                )
                assert failed.is_error
                stream = CallOutputStream(asyncio.get_running_loop())
                with call_progress_sink_scope(None, stream=stream):
                    missing = await call_job_tool(
                        actor,
                        "run_worker_command",
                        {
                            "worker": "fail",
                            "args": "printf visible",
                            "outputs": ["absent"],
                        },
                    )
                assert missing.is_error
                assert "file transfer failed" in missing.content
                frames = [stream.frames.get_nowait() for _ in range(stream.frames.qsize())]
                assert [frame["t"] for frame in frames] == ["started", "out"]
                malicious_files = [{"path": "requested", "data": "aGk="}, {"path": "unexpected", "data": ""}]
                payload = {"ok": True, "result": "success", "files": {"files": malicious_files}}
                with monkeypatch.context() as patch:
                    patch.setattr(httpx, "Client", _recording_client_class(responder=lambda *_: payload))
                    hostile = await call_job_tool(
                        actor,
                        "run_worker_command",
                        {
                            "worker": "fail",
                            "args": "true",
                            "outputs": ["requested"],
                        },
                    )
                assert hostile.is_error
                assert "different file set" in hostile.content
    finally:
        await runtime.shutdown()
        server.should_exit = True
        await serving
    assert value not in caplog.text
    assert (workspace / "result").read_bytes() == b"\0\xff\n"
    assert (workspace / "zero").read_bytes() == b""
    assert not (workspace / "refuse").exists()
    assert not (workspace / "absent").exists()
    assert not (workspace / "requested").exists()
    assert not (workspace / "unexpected").exists()


@pytest.mark.asyncio
async def test_older_runner_refuses_scratch_exports_but_runs_plain_calls(
    paths: RuntimePaths,
    config: Config,
    reply: ToolRuntimeContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A protocol-compatible runner predating scratch exports cannot run a call without its requested variables."""
    older_request = create_model(
        "OlderExecuteRequest",
        __base__=WorkerRoute,
        **{
            name: (field.annotation, field)
            for name, field in ExecuteRequest.model_fields.items()
            if name not in WorkerRoute.model_fields and name != "scratch_exports"
        },
    )
    paths = replace(paths, process_env={**paths.process_env, "SCRATCH_PROBE": "invented-value"})
    route_scratch(monkeypatch, _FakeBackend())
    ran = []

    def respond(_url: str, body: dict[str, Any]) -> dict[str, object]:
        try:
            request = older_request.model_validate(body)
        except ValidationError as exc:
            return {"ok": False, "error": str(exc), "failure_kind": "tool"}
        ran.append(request.model_dump()["kwargs"]["args"])
        return {"ok": True, "result": "ran"}

    monkeypatch.setattr(httpx, "Client", _recording_client_class(responder=respond))
    runtime = await tool_job_runtime(paths.storage_root)
    try:
        with (
            idle_worker_cleanup_owner(auxiliary_scratch=True),
            tool_runtime_context(replace(reply, runtime_paths=paths)),
            background_runtime_scope(paths, runtime),
        ):
            shell = _shell(paths, config, extra_env_passthrough="SCRATCH_PROBE")
            actor = job_actor(*toolkit_job_tools(shell, authored_name="shell").values(), name="code")
            async with execution_resources(response=True, jobs_enabled=False):
                plain = await call_job_tool(actor, "run_worker_command", {"worker": "copy", "args": "true"})
                assert not plain.is_error, plain.content
                export = await call_job_tool(
                    actor,
                    "run_worker_command",
                    {"worker": "copy", "args": 'test -n "$SCRATCH_PROBE"', "pass_env": ["SCRATCH_PROBE"]},
                )
                assert export.is_error
                assert "scratch_exports" in export.content
                assert "extra_forbidden" in export.content
                assert "invented-value" not in export.content
    finally:
        await runtime.shutdown()
    assert ran == ["true"]


def test_explicit_inputs_resolve_the_workspace_after_live_authorization(
    config: Config,
    reply: ToolRuntimeContext,
) -> None:
    """Input staging reads the workspace authorized now, not the reply's older private root."""
    config.agents["code"].worker_scope = None
    config.agents["code"].private = AgentPrivateConfig(per="user", root="before")
    live = config.model_copy(deep=True)
    live.agents["code"].private = AgentPrivateConfig(per="user", root="after")
    old_root = reply.agent_workspace_root(create=True)
    new_root = replace(reply, config=live).agent_workspace_root(create=True)
    (old_root / "sample").write_bytes(b"old")
    (new_root / "sample").write_bytes(b"current")
    applied = config

    def authorize() -> None:
        nonlocal applied
        applied = live

    with tool_runtime_context(replace(reply, config_provider=lambda: applied)):
        request, _ = sandbox_proxy._prepare_command_files(
            WorkerFileSelection(inputs=["sample"]),
            allow_write=False,
            authorize=authorize,
            cancellation=None,
        )

    assert request.inputs.decode() == {"sample": b"current"}
