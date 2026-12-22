"""Tests for the workflow routes of the script gateway: authentication, sizes, polling, both listeners.

Level: engine harness (`WorkflowStack`) behind the real routes; the test is the attempt's script.
"""

from __future__ import annotations

import asyncio
import json
import socket
from contextlib import closing
from dataclasses import replace
from threading import get_ident
from typing import TYPE_CHECKING

import httpx
import pytest
import pytest_asyncio
from fastapi import FastAPI
from fastapi.routing import iter_route_contexts
from starlette.requests import ClientDisconnect

import mindroom.api.main as api_main
from mindroom.api.script_gateway import serve_script_gateway_listener
from mindroom.api.workflow_gateway import router as workflow_router
from mindroom.constants import RuntimePaths
from mindroom.custom_tools.workflow import _serialize_full_node_detail
from mindroom.postgres_utils import PostgresPoolSettings
from mindroom.script_runs.broker import ScriptRuntimeUnavailableError
from mindroom.script_runs.launch_contract import WORKFLOW_INITIAL_CONTINUATION
from mindroom.script_runs.models import ScriptRunState
from mindroom.workflow_runs import nodes as nodes_module
from mindroom.workflow_runs import store as store_module
from mindroom.workflow_runs.models import WorkflowNode, WorkflowNodeState, WorkflowRunState
from mindroom.workflow_runs.store import WorkflowRunStoreError
from tests.support.common import SETTLE_TIMEOUT_SECONDS
from tests.support.postgres import postgres_schema_target
from tests.workflow_helpers import WorkflowStack, set_run, tool_args, workflow_stack

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from starlette.types import Message, Receive, Scope, Send

    from mindroom.config.database import ResolvedStoreDatabase
    from mindroom.workflow_runs.models import WorkflowRun


_MEBIBYTE = 1024 * 1024
_NODE = {"key": "@0", "kind": "tool", "args": tool_args("counter", "append", line="a"), "meta": {"label": "First"}}


@pytest_asyncio.fixture
async def stack(tmp_path: Path) -> AsyncIterator[WorkflowStack]:
    """The engine harness with one started run."""
    with workflow_stack(tmp_path) as stack:
        await stack.start(args={"topic": "tides"})
        yield stack
        await stack.engine.close()


@pytest_asyncio.fixture
async def client(stack: WorkflowStack) -> AsyncIterator[httpx.AsyncClient]:
    """A client of the attempt's routes that holds the attempt's capability, as its script does."""
    async with stack.http() as client:
        yield client


@pytest.mark.asyncio
async def test_script_reads_its_run_submits_a_node_logs_and_finishes(
    stack: WorkflowStack,
    client: httpx.AsyncClient,
) -> None:
    """The routes carry one whole attempt: its arguments, a node and its receipt, a log line, the report."""
    run = await client.get("run")
    submitted = await client.post("nodes", json=_NODE)
    settled = await client.get(f"nodes/{submitted.json()['id']}", params={"wait": 5})
    result = await client.get(f"results/{submitted.json()['id']}")
    logged = await client.post("log", json={"text": "hi"})
    finished = await client.post("finish", json={"result": {"lines": 1}})
    await stack.end_attempt(ScriptRunState.EXITED)

    assert run.json() == {"run_id": stack.run_id, "attempt": 1, "args": {"topic": "tides"}}
    assert (submitted.status_code, submitted.json()["state"]) == (200, "running")
    assert settled.json() == {
        "id": "n1",
        "state": "completed",
        "cached": False,
        "result": "appended",
        "error": None,
        "result_ref": None,
        "stop_reason": None,
    }
    assert result.json() == "appended"
    assert (logged.status_code, finished.status_code) == (200, 200)
    assert stack.store.log(stack.run_id) == ["hi"]
    done = stack.store.get_run(stack.run_id)
    assert (done.state, done.result) == (WorkflowRunState.COMPLETED, {"lines": 1})
    saved = stack.store.get_node(stack.run_id, "@0")
    assert saved is not None
    assert saved.label == "First"


@pytest.mark.asyncio
async def test_gateway_run_read_does_not_block_unrelated_coroutines(
    stack: WorkflowStack,
    client: httpx.AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A slow store read leaves the loop free to run unrelated work."""
    loop, loop_thread = asyncio.get_running_loop(), get_ident()
    read = stack.store.get_run

    async def unrelated() -> None:
        await asyncio.sleep(0)

    def slow_read(run_id: str) -> WorkflowRun:
        assert get_ident() != loop_thread, "Workflow store read blocked the event loop"
        asyncio.run_coroutine_threadsafe(unrelated(), loop).result(timeout=SETTLE_TIMEOUT_SECONDS)
        return read(run_id)

    with monkeypatch.context() as patch:
        patch.setattr(stack.store, "get_run", slow_read)
        response = await client.get("run")
    assert response.json()["run_id"] == stack.run_id


@pytest.mark.asyncio
async def test_gateway_round_trips_nuls_in_progress_and_errors(
    tmp_path: Path,
    workflow_database: ResolvedStoreDatabase,
) -> None:
    """Decoded script output and errors can contain arbitrary UTF-8, including NULs."""
    text = "Checked \n\t 雪\0 samples.  " + "x" * 510
    with workflow_stack(tmp_path, database=workflow_database) as stack:
        try:
            await stack.start()
            async with stack.http() as client:
                reply = await client.post("status", json={"text": "  " + text + "  "})
                assert (reply.status_code, reply.json()) == (200, {})
                assert stack.store.get_run(stack.run_id).status_text == text
                assert (await client.post("status", json={"text": 42})).status_code == 422
                assert (await client.post("status", json={"text": None})).status_code == 200
                assert stack.store.get_run(stack.run_id).status_text is None
                assert stack.store.log(stack.run_id) == []

                assert (await client.post("log", json={"text": text})).status_code == 200
                assert stack.store.log(stack.run_id) == [text]
                assert (await client.post("finish", json={"error": text})).status_code == 200
                assert stack.store.get_run(stack.run_id).error == text
        finally:
            await stack.engine.close()


@pytest.mark.asyncio
async def test_gateway_question_preserves_nuls_in_derived_and_stamped_labels(
    tmp_path: Path,
    workflow_database: ResolvedStoreDatabase,
) -> None:
    """Valid question text is kept verbatim in both the request and the label shown in the graph."""
    question = "Keep 雪\0b?"
    with workflow_stack(tmp_path, database=workflow_database) as stack:
        try:
            stack.show()
            await stack.start()
            async with stack.http() as client:
                response = await client.post("nodes", json={"key": "@0", "kind": "ask", "args": {"question": question}})
            assert response.status_code == 200
            node = stack.store.node_by_id(stack.run_id, response.json()["id"])
            assert node is not None
            assert node.request["question"] == node.label == question

            run = stack.store.get_run(stack.run_id)
            label = "Updated 雪\0b?"
            assert stack.store.update_node(run.run_id, node.key, node.generation, run.epoch, label=label)
            assert [node.label for node in stack.store.nodes(run.run_id, light=True)] == [label]
        finally:
            await stack.engine.close()


@pytest.mark.asyncio
async def test_node_request_over_one_mebibyte_is_413_with_the_byte_count(
    stack: WorkflowStack,
    client: httpx.AsyncClient,
) -> None:
    """The limit is measured on the whole body, and the answer names its size so the SDK can say it."""
    body = json.dumps({**_NODE, "args": tool_args("counter", "append", line="x" * _MEBIBYTE)}).encode()

    refused = await client.post("nodes", content=body, headers={"Content-Type": "application/json"})

    assert (refused.status_code, refused.json()) == (413, {"limit": _MEBIBYTE})
    assert stack.status(stack.run_id)[1] == []


@pytest.mark.asyncio
async def test_finish_accepts_a_report_over_one_mebibyte_and_refuses_one_over_eight(
    stack: WorkflowStack,
    client: httpx.AsyncClient,
) -> None:
    """The report has its own limit of 8 MiB."""
    too_large = json.dumps({"result": "x" * (8 * _MEBIBYTE)}).encode()
    refused = await client.post("finish", content=too_large, headers={"Content-Type": "application/json"})
    accepted = await client.post("finish", json={"result": "x" * (2 * _MEBIBYTE)})

    assert (refused.status_code, refused.json()) == (413, {"limit": 8 * _MEBIBYTE})
    assert accepted.status_code == 200
    assert stack.store.get_run(stack.run_id).result == "x" * (2 * _MEBIBYTE)


@pytest.mark.asyncio
async def test_unknown_token_is_404(stack: WorkflowStack) -> None:
    """A wrong capability, a missing one and an unknown attempt all answer like a run that does not exist."""
    async with stack.http(token="invented-capability") as wrong:  # noqa: S106 - an invented placeholder.
        assert (await wrong.get("run")).status_code == 404
        assert (await wrong.post("nodes", json=_NODE)).status_code == 404
        assert (await wrong.get("run", headers={"Authorization": ""})).status_code == 404
    async with stack.http() as client:
        unknown = await client.get(f"/api/script-gateway/workflow/script-{'0' * 32}/run")
        assert unknown.status_code == 404
        assert (await client.get("nodes/n99")).status_code == 404
        assert (await client.get("nodes/not-a-node")).status_code == 404

    assert stack.status(stack.run_id)[1] == []


@pytest.mark.asyncio
async def test_superseded_attempt_is_409(stack: WorkflowStack, client: httpx.AsyncClient) -> None:
    """An attempt the run no longer names is told so on every route, and the SDK exits on that answer."""
    set_run(stack.store, stack.run_id, state=WorkflowRunState.STARTING)

    answers = [
        await client.get("run"),
        await client.post("nodes", json=_NODE),
        await client.get("nodes/n1"),
        await client.get("results/n1"),
        await client.post("log", json={"text": "late"}),
        await client.post("status", json={"text": "late"}),
        await client.post("finish", json={"result": "late"}),
    ]

    assert [answer.status_code for answer in answers] == [409] * 7


@pytest.mark.asyncio
async def test_call_that_the_engine_cannot_answer_yet_is_503(
    stack: WorkflowStack,
    client: httpx.AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The engine's `try again` is the gateway's 503, which the SDK retries and nobody reads as a server fault."""

    async def not_yet(engine: object, *_args: object, **_options: object) -> None:
        assert engine is stack.engine
        msg = "Try again in a moment."
        raise ScriptRuntimeUnavailableError(msg)

    monkeypatch.setattr(nodes_module, "submit_node", not_yet)

    answer = await client.post("nodes", json=_NODE)

    assert (answer.status_code, answer.json()["detail"]) == (503, "Try again in a moment.")


@pytest.mark.asyncio
async def test_malformed_requests_are_422_and_save_nothing(stack: WorkflowStack, client: httpx.AsyncClient) -> None:
    """A key that is not `lane@index`, an unknown field, a number JSON cannot carry and a later node kind are refused."""
    bodies = [
        json.dumps({**_NODE, "key": "first"}),
        json.dumps({**_NODE, "priority": 1}),
        json.dumps({**_NODE, "args": tool_args("counter", "append", line="a")})[:-2] + ', "n": NaN}}',
        json.dumps({**_NODE, "kind": "later"}),
        json.dumps({**_NODE, "args": {"toolkit": "counter"}}),
    ]

    answers = [await client.post("nodes", content=body) for body in bodies]

    assert [answer.status_code for answer in answers] == [422] * 5
    assert "later" in answers[3].json()["detail"]
    assert stack.status(stack.run_id)[1] == []


@pytest.mark.asyncio
async def test_non_finite_wait_query_is_422(stack: WorkflowStack, client: httpx.AsyncClient) -> None:
    """Non-finite poll durations are rejected before they can reach the asyncio timer heap."""
    node_id = (await client.post("nodes", json=_NODE)).json()["id"]
    await stack.until(lambda: stack.status(stack.run_id)[1][0].state is WorkflowNodeState.COMPLETED)

    answers = [await client.get(f"nodes/{node_id}", params={"wait": value}) for value in ("nan", "inf", "-inf")]

    assert [answer.status_code for answer in answers] == [422, 422, 422]


@pytest.mark.asyncio
async def test_poll_returns_when_the_node_changes_and_after_wait_otherwise(
    stack: WorkflowStack,
    client: httpx.AsyncClient,
) -> None:
    """A poll is held until the node settles, and comes back unchanged when its wait runs out first."""
    stack.resolver.hold_approvals = asyncio.Event()
    node_id = (await client.post("nodes", json=_NODE)).json()["id"]
    loop = asyncio.get_running_loop()
    # The call asks for its approval some time after it started, longer than the short poll when nothing is loaded yet.
    await stack.until(lambda: stack.status(stack.run_id)[1][0].state is WorkflowNodeState.WAITING)

    started = loop.time()
    unchanged = await client.get(f"nodes/{node_id}", params={"wait": 0.2})
    waited = loop.time() - started
    held = asyncio.create_task(client.get(f"nodes/{node_id}", params={"wait": SETTLE_TIMEOUT_SECONDS}))
    await asyncio.sleep(0.05)
    assert not held.done()
    stack.resolver.hold_approvals.set()
    changed = await held

    # The call waits for an approval, which the receipt says.
    assert (unchanged.json()["state"], waited >= 0.2) == ("waiting", True)
    assert (changed.json()["state"], changed.json()["result"]) == ("completed", "appended")
    assert loop.time() - started < SETTLE_TIMEOUT_SECONDS


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["log", "status"])
async def test_current_progress_can_finish_during_shutdown(
    tmp_path: Path,
    workflow_database: ResolvedStoreDatabase,
    route: str,
) -> None:
    """An authenticated progress request can drain without offering a queued edit or opening new work."""
    reading, release = asyncio.Event(), asyncio.Event()

    async def body() -> AsyncIterator[bytes]:
        # The authenticated route has started reading its body but has not called write_progress yet.
        reading.set()
        await release.wait()
        yield b'{"text": "last progress"}'

    with workflow_stack(tmp_path, database=workflow_database, extra_tools=("workflow",)) as stack:
        run = await stack.start('def main(args):\n    return "original"\n')
        try:
            proposal = json.loads(
                await stack.call(
                    "workflow_write",
                    action="amend",
                    run_id=run.run_id,
                    source='def main(args):\n    return "edited"\n',
                    reason="review",
                ),
            )
            assert proposal["status"] == "queued"
            before = stack.store.log(run.run_id)
            async with stack.http() as client:
                client.headers["X-Workflow-Continuation"] = WORKFLOW_INITIAL_CONTINUATION
                async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS), asyncio.TaskGroup() as requests:
                    progress = requests.create_task(client.post(route, content=body()))
                    await reading.wait()
                    stack.engine.begin_shutdown()
                    release.set()

                assert progress.result().status_code == 200
                stale = await client.post(route, json={"text": "stale"}, headers={"X-Workflow-Continuation": "stale"})
                assert (stale.status_code, stale.json()) == (409, {"detail": "superseded"})
                assert (await client.post("nodes", json=_NODE)).status_code == 503
                assert stack.store.nodes(run.run_id) == []
                assert stack.store.log(run.run_id) == ([*before, "last progress"] if route == "log" else before)
                assert stack.store.get_run(run.run_id).status_text == ("last progress" if route == "status" else None)
                [queued] = stack.store.amendments(run.run_id)
                assert (queued.id, queued.status) == (proposal["id"], "queued")
                assert (await client.post("finish", json={"result": "original"})).status_code == 200

            await stack.end_attempt(ScriptRunState.EXITED)
            done = stack.store.get_run(run.run_id)
            [decision] = stack.store.amendments(run.run_id)
            assert (done.state, done.result, done.revision) == (WorkflowRunState.COMPLETED, "original", None)
            assert (decision.id, decision.status) == (proposal["id"], "overtaken")
        finally:
            await stack.engine.close()


@pytest.mark.asyncio
async def test_shutdown_wakes_pending_receipts_but_keeps_terminal_reads(
    stack: WorkflowStack,
    client: httpx.AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A shutdown wake is a retryable 503, not a cancellation of the durable workflow."""
    terminal = (await client.post("nodes", json=_NODE)).json()["id"]
    await stack.until(lambda: stack.status(stack.run_id)[1][0].state is WorkflowNodeState.COMPLETED)
    stack.resolver.hold_approvals = asyncio.Event()
    pending = (await client.post("nodes", json={**_NODE, "key": "@1"})).json()["id"]
    await stack.until(lambda: stack.status(stack.run_id)[1][-1].state is WorkflowNodeState.WAITING)
    monkeypatch.setattr(nodes_module, "RECHECK_SECONDS", 20)

    async with asyncio.TaskGroup() as requests:
        poll = requests.create_task(client.get(f"nodes/{pending}", params={"wait": 20}))
        await stack.until(lambda: (stack.run_id, pending) in stack.engine._node_events)
        stack.engine.begin_shutdown()
        response = await asyncio.wait_for(poll, timeout=3)
    assert response.status_code == 503
    assert "process is shutting down" in response.json()["detail"]
    assert (await client.get(f"nodes/{terminal}", params={"wait": 20})).json()["state"] == "completed"
    saved = stack.store.node_by_id(stack.run_id, pending)
    assert saved is not None
    assert saved.state is WorkflowNodeState.WAITING


@pytest.mark.asyncio
async def test_shutdown_allows_nonblocking_receipt_without_waking_sleep(
    stack: WorkflowStack,
    client: httpx.AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A draining listener can read a live timer but cannot wait on it or settle it."""
    submitted = await client.post("nodes", json={"key": "@0", "kind": "sleep", "args": {"seconds": 3600}})
    submitted.raise_for_status()
    assert submitted.json()["state"] == "waiting"
    path = f"nodes/{submitted.json()['id']}"
    stack.engine.begin_shutdown()
    monkeypatch.setattr(nodes_module, "sleep_remaining", lambda _node: 0)

    immediate = await client.get(path, params={"wait": 0})
    assert immediate.status_code == 200
    assert immediate.json() == submitted.json()
    assert (await client.get(path, params={"wait": 20})).status_code == 503


@pytest.mark.asyncio
async def test_routes_without_a_bound_engine_are_503() -> None:
    """Before the runtime lends its engine, and after it withdrew it, the routes fail closed."""
    app = FastAPI()
    app.include_router(workflow_router)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gateway.test") as client:
        answer = await client.get(f"/api/script-gateway/workflow/script-{'a' * 32}/run")

    assert answer.status_code == 503


@pytest.mark.asyncio
async def test_routes_are_served_by_the_gateway_only_listener(stack: WorkflowStack, tmp_path: Path) -> None:
    """A Kubernetes worker reaches only the gateway listener, so the workflow routes are mounted there by name."""
    with closing(socket.socket(socket.AF_INET, socket.SOCK_STREAM)) as probe:
        probe.bind(("127.0.0.1", 0))
        port = int(probe.getsockname()[1])
    runtime_paths = RuntimePaths(
        config_path=tmp_path / "config.yaml",
        config_dir=tmp_path,
        env_path=tmp_path / ".env",
        storage_root=tmp_path / "storage",
        control_state_root=tmp_path / "control",
        process_env={"MINDROOM_SCRIPT_GATEWAY_PORT": str(port)},
    )
    route = f"/api/script-gateway/workflow/{stack.attempt.run_id}/run"

    async with (
        serve_script_gateway_listener(
            runtime_paths,
            host="127.0.0.1",
            broker=stack.broker,
            log_level="INFO",
            agent_cli_registry=None,
            workflow_engine=stack.engine,
        ),
        httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}") as client,
    ):
        answer = await client.get(route, headers={"Authorization": f"Bearer {stack.token}"})

    assert (answer.status_code, answer.json()["run_id"]) == (200, stack.run_id)
    assert any(
        route.path and route.path.endswith("/workflow/{script_run_id}/run")
        for route in iter_route_contexts(api_main.app.routes)
    )


@pytest.mark.asyncio
async def test_spilled_result_streams_via_gateway_and_survives_generation_changes(
    tmp_path: Path,
    workflow_database: ResolvedStoreDatabase,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stream committed parts in order, enforce the reader's size cap, and cascade pruned generations."""
    monkeypatch.setattr(store_module, "_MAX_INLINE_RESULT_BYTES", 1024)
    payload = {"output": "snow 雪\0\n" + "x" * (2 * _MEBIBYTE)}
    with workflow_stack(tmp_path, database=workflow_database) as stack:
        try:
            await stack.start()
            run = stack.store.get_run(stack.run_id)
            node = stack.store.put_node(
                WorkflowNode(
                    run_id=run.run_id,
                    key="@0",
                    kind="agent",
                    lane="",
                    idx=0,
                    digest="first",
                    request={"prompt": "Report the findings."},
                    attempt=run.attempt,
                ),
                run.epoch,
            )
            assert stack.store.settle_node(
                node.run_id,
                node.key,
                1,
                run.epoch,
                state=WorkflowNodeState.COMPLETED,
                result=payload,
                links={"stop_reason": "cost_limit"},
            )
            saved = stack.store.get_node(node.run_id, node.key)
            assert saved is not None
            assert saved.result_file == f"results/{run.run_id}/1-1.json"
            size = stack.store.result_size(saved)
            assert size > 2 * _MEBIBYTE
            with pytest.raises(WorkflowRunStoreError, match="output size limit"):
                _serialize_full_node_detail(stack.store, saved, size - 1)
            assert json.loads(_serialize_full_node_detail(stack.store, saved, size))["result"] == payload
            assert stack.store.whole_result(saved) == payload

            app = stack.app()
            parts: list[int] = []

            async def gateway(scope: Scope, receive: Receive, send: Send) -> None:
                async def record(message: Message) -> None:
                    if message["type"] == "http.response.body" and (chunk := message.get("body", b"")):
                        parts.append(len(chunk))
                    await send(message)

                await app(scope, receive, record)

            async with (
                stack.http() as client,
                httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=gateway),
                    base_url=client.base_url,
                    headers=client.headers,
                ) as streaming,
            ):
                assert (await client.get("nodes/n1")).json()["stop_reason"] == "cost_limit"
                response = await streaming.get("results/n1")
            assert response.status_code == 200
            assert response.json() == payload
            assert len(parts) >= 3
            assert max(parts) <= _MEBIBYTE
            assert sum(parts) == size

            next_payload = {"next": "y" * 8192}
            replacement = stack.store.put_node(
                replace(saved, generation=2, digest="next", result=next_payload),
                run.epoch,
            )
            assert replacement.result_file == f"results/{run.run_id}/1-2.json"
            assert stack.store.whole_result(replacement) == next_payload
            assert json.loads(b"".join(stack.store.iter_result_bytes(saved))) == payload
            assert (stack.store.directory / saved.result_file).is_file() is not stack.store.is_postgres
            set_run(stack.store, run.run_id, state=WorkflowRunState.COMPLETED, finished_at="2025-01-01T00:00:00+00:00")
            assert stack.store.prune("2025-02-01T00:00:00+00:00") == 1
            if stack.store.is_postgres:
                with stack.store.read_connection() as db:
                    assert not db.execute("SELECT part FROM workflow_result_chunks").fetchall()
            for old in (saved, replacement):
                with pytest.raises(FileNotFoundError):
                    stack.store.whole_result(old)
        finally:
            await stack.engine.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("disconnect", [False, True], ids=["complete", "disconnect"])
async def test_postgres_spill_send_does_not_hold_the_pool_slot(
    tmp_path: Path,
    postgres_journal_url: str,
    monkeypatch: pytest.MonkeyPatch,
    *,
    disconnect: bool,
) -> None:
    """The same gateway can answer a second request while a client's first body send is stalled."""
    target = postgres_schema_target(postgres_journal_url, prefix="workflow_stream")
    database = target.store_database(
        pool=PostgresPoolSettings(
            max_size=1,
            acquire_timeout_seconds=2,
            prepared_statements=False,
            statement_timeout_ms=0,
        ),
    )
    monkeypatch.setattr(store_module, "_MAX_INLINE_RESULT_BYTES", 1024)
    payload = "x" * (4 * _MEBIBYTE)  # The last part must come from a second batch.
    with workflow_stack(tmp_path, database=database) as stack:
        try:
            await stack.start()
            run = stack.store.get_run(stack.run_id)
            stack.store.put_node(
                WorkflowNode(
                    run_id=run.run_id,
                    key="@0",
                    kind="tool",
                    lane="",
                    idx=0,
                    digest="digest",
                    request={},
                    attempt=run.attempt,
                    state=WorkflowNodeState.COMPLETED,
                    result=payload,
                ),
                run.epoch,
            )
            app = stack.app()

            checked = False

            async def interleaved(scope: Scope, receive: Receive, send: Send) -> None:
                async def pause_on_first_chunk(message: Message) -> None:
                    nonlocal checked
                    if not checked and message["type"] == "http.response.body" and message.get("body"):
                        # Pause this send until the other request has used the only pool slot.
                        concurrent = await client.get("run")
                        assert (concurrent.status_code, concurrent.json()["run_id"]) == (200, run.run_id)
                        checked = True
                        if disconnect:
                            raise BrokenPipeError
                    await send(message)

                await app({**scope, "asgi": {"version": "3.0", "spec_version": "2.4"}}, receive, pause_on_first_chunk)

            async with (
                stack.http() as client,
                httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=interleaved),
                    base_url=client.base_url,
                    headers=client.headers,
                ) as streaming,
            ):
                if disconnect:
                    with pytest.raises(ClientDisconnect):
                        await streaming.get("results/n1")
                else:
                    response = await streaming.get("results/n1")
                    assert response.json() == payload
                    assert response.headers["Content-Length"] == str(len(response.content))
            assert checked
            assert stack.store.get_run(run.run_id) == run
        finally:
            await stack.engine.close()
