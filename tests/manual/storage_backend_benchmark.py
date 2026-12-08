"""Compare local SQLite and PostgreSQL 16 stores under concurrent per-session and per-workflow traffic.

From the checkout, with `mindroom[postgres]` installed and a disposable PostgreSQL database:
    uv run --extra postgres python -m tests.manual.storage_backend_benchmark --iterations 40 < postgres-dsn.txt

The DSN is read from stdin and not printed. Each trial creates and drops a dedicated schema. SQLite uses a fresh
on-disk temp directory (`TMPDIR` selects the filesystem). Timings include transaction, connection/pool, and decoding
costs, but not fixture creation. Round-trips are calibrated separately on a warmed single connection, without trace
overhead in timed trials: libpq frontend Query/Sync messages (including pool checks and transaction control), or
SQLite traced SQL statements, for which no network round-trip occurs. These are client, not server, measurements.
"""

from __future__ import annotations

import argparse
import json
import math
import sqlite3
import sys
import tempfile
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing, contextmanager
from pathlib import Path
from time import perf_counter, time
from typing import TYPE_CHECKING
from unittest.mock import patch
from uuid import uuid4

from mindroom.config.database import ResolvedStoreDatabase
from mindroom.history.types import HistoryScope
from mindroom.llm.messages import Message
from mindroom.llm.runs import RunRecord, RunStatus, ToolExecution
from mindroom.llm.usage import RunMetrics, TokenCounts
from mindroom.postgres_utils import PostgresPoolSettings
from mindroom.session_storage.agent_storage import create_state_storage, state_store_key
from mindroom.session_storage.store import ConversationStore
from mindroom.session_storage.types import ConversationSession
from mindroom.session_storage.usage_reader import read_postgres_usage, read_stored_usage
from mindroom.workflow_runs import peers
from mindroom.workflow_runs.models import WorkflowNode, WorkflowRun, new_workflow_run_id
from mindroom.workflow_runs.store import WorkflowRunStore

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

_OWNER = HistoryScope(kind="agent", scope_id="bench")
_PAYLOAD = "tool returned a compact search result. " * 16
_SEED_TURNS = 4
_USAGE_EVERY = 8

type Operation = tuple[str, Callable[[], object]]
type Workload = Callable[[int], list[Operation]]


def _percentile(samples: list[float], quantile: float) -> float:
    return sorted(samples)[math.ceil(quantile * len(samples)) - 1] * 1000


def _trial(workloads: list[Workload], iterations: int) -> dict[str, object]:
    start = threading.Barrier(len(workloads) + 1)

    def worker(workload: Workload) -> dict[str, list[float]]:
        latencies: defaultdict[str, list[float]] = defaultdict(list)
        start.wait(timeout=30)
        for step in range(iterations):
            for name, perform in workload(step):
                before = perf_counter()
                perform()
                latencies[name].append(perf_counter() - before)
        return latencies

    with ThreadPoolExecutor(max_workers=len(workloads)) as threads:
        futures = [threads.submit(worker, workload) for workload in workloads]
        before = perf_counter()
        start.wait(timeout=30)
        individual = [future.result() for future in futures]
        elapsed = perf_counter() - before
    merged: defaultdict[str, list[float]] = defaultdict(list)
    for worker_result in individual:
        for name, elapsed_ops in worker_result.items():
            merged[name].extend(elapsed_ops)
    samples = [value for elapsed_ops in merged.values() for value in elapsed_ops]
    return {
        "ops": len(samples),
        "ops/sec": round(len(samples) / elapsed, 1),
        "p50_ms": round(_percentile(samples, 0.50), 3),
        "p95_ms": round(_percentile(samples, 0.95), 3),
        "p99_ms": round(_percentile(samples, 0.99), 3),
        "op_p95_ms": {name: round(_percentile(vals, 0.95), 3) for name, vals in sorted(merged.items())},
    }


def _conversation_worker(store: ConversationStore, worker: int) -> Workload:
    session = ConversationSession(session_id=f"session-{worker}", kind="agent", owner_id="bench")
    postgres, since = store.postgres, time() - 1

    def save(step: int) -> object:
        call = f"tool-{worker}-{step}"
        return store.save_run(
            session,
            RunRecord(
                run_id=f"{worker}-{step}",
                session_id=session.session_id,
                agent_id="bench",
                status=RunStatus.completed,
                messages=[
                    Message(role="user", content="Find the project status"),
                    Message(role="tool", tool_call_id=call, content=_PAYLOAD),
                    Message(role="assistant", content="The project is on schedule."),
                ],
                tools=[ToolExecution(tool_call_id=call, tool_name="search", result=_PAYLOAD)],
                metrics=RunMetrics(tokens=TokenCounts(input_tokens=512, output_tokens=40)),
            ),
            record_usage=True,
        )

    def usage() -> object:
        if postgres is None:
            return read_stored_usage(store.path, store.names, since=since)
        return read_postgres_usage(postgres, "shared_agent:bench", since=since)

    for step in range(-_SEED_TURNS, 0):
        save(step)

    def operations(step: int) -> list[Operation]:
        result: list[Operation] = [
            ("load_session", lambda: store.load_session(session.session_id)),
            ("save_run", lambda: save(step)),
            ("update_metadata", lambda: store.update_metadata(session, lambda saved: {**(saved or {}), "step": step})),
        ]
        if step % _USAGE_EVERY == 0:
            result.append(("usage_reader", usage))
        return result

    return operations


def _workflow_worker(store: WorkflowRunStore, worker: int) -> Workload:
    run, _ = store.reserve_run(
        WorkflowRun(
            run_id=new_workflow_run_id(),
            agent_name="bench",
            owner_user_id=f"@worker-{worker}:example.test",
            room_id="!room:example.test",
            thread_root_event_id="$root",
            execution_identity={},
            persona=None,
            title="Benchmark",
            source="def main(args):\n    return args\n",
            source_digest="sample",
            args={},
            max_concurrent=8,
            max_cost_usd=None,
            resource_profile=None,
            runtime_seconds_left=600,
            origin_job_id=None,
        ),
    )
    sender = peers.NodeRef("agent@0", 0, "agent")
    script = peers.NodeRef("@script", 0, "script")

    def operations(step: int) -> list[Operation]:
        node = WorkflowNode(
            run_id=run.run_id,
            key=f"@{step}",
            kind="tool",
            lane="",
            idx=step,
            digest="sample",
            request={"kind": "tool", "args": {"name": "search"}},
            attempt=run.attempt,
        )
        return [
            ("get_run", lambda: store.get_run(run.run_id)),
            ("put_node", lambda: store.put_node(node, run.epoch)),
            (
                "peer_send",
                lambda: peers.send(store, run.run_id, op_id=f"send-{step}", sender=sender, to="script", text=_PAYLOAD),
            ),
            (
                "peer_read",
                lambda: peers.read_call(store, run.run_id, op_id=f"read-{step}", reader=script, names={"script"}),
            ),
        ]

    return operations


def _sqlite_counts(operations: list[Operation]) -> dict[str, int]:
    connect = sqlite3.connect
    count = 0

    def statement(_sql: str) -> None:
        nonlocal count
        count += 1

    def traced(*args: object, **kwargs: object) -> sqlite3.Connection:
        db = connect(*args, **kwargs)
        db.set_trace_callback(statement)
        return db

    counts = {}
    with patch.object(sqlite3, "connect", traced):
        for name, perform in operations:
            count = 0
            perform()
            counts[name] = count
    return counts


def _postgres_counts(store: ConversationStore, operations: list[Operation]) -> dict[str, int]:
    assert store.postgres is not None
    pool = store.postgres.pool
    counts = {}
    for name, perform in operations:
        with tempfile.TemporaryFile() as capture:
            with pool.connection() as raw:
                raw.pgconn.trace(capture.fileno())
            try:
                perform()
            finally:
                raw.pgconn.untrace()
            capture.seek(0)
            counts[name] = sum(
                line.split(b"\t")[3].strip() in {b"Query", b"Sync"} for line in capture if b"\tF\t" in line
            )
        if not counts[name]:
            msg = f"No PostgreSQL requests captured for {name}"
            raise RuntimeError(msg)
    return counts


@contextmanager
def _stores(
    root: Path,
    dsn: str | None,
    *,
    calibration: bool = False,
) -> Iterator[tuple[ConversationStore, WorkflowRunStore]]:
    with ExitStack() as stack:
        if dsn is None:
            conversation = create_state_storage("bench", root, _OWNER)
            workflow = stack.enter_context(closing(WorkflowRunStore(root / "workflow.sqlite3")))
        else:
            import psycopg  # noqa: PLC0415 - optional postgres extra
            from psycopg import sql  # noqa: PLC0415

            schema = f"storage_bench_{uuid4().hex}"
            admin = stack.enter_context(psycopg.connect(dsn, autocommit=True))
            stack.callback(admin.execute, sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(schema)))
            size = 1 if calibration else 8
            settings = ResolvedStoreDatabase(
                backend="postgres",
                database_url=dsn,
                postgres_schema=schema,
                pool=PostgresPoolSettings(min_size=size, max_size=size),
            )
            conversation = stack.enter_context(
                closing(
                    ConversationStore.open_postgres(
                        root / "sessions" / "bench.db",
                        settings,
                        state_store_key("bench", _OWNER),
                    ),
                ),
            )
            workflow = stack.enter_context(
                closing(WorkflowRunStore.from_database(settings, sqlite_path=root / "workflow.sqlite3")),
            )
            assert conversation.postgres is not None
            conversation.postgres.pool.wait()
        yield conversation, workflow


def main() -> None:
    """Run both backends with independent, repeatable fixtures and print JSON lines."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=40)
    parser.add_argument("--workers", type=int, nargs="+", default=[1, 8, 32])
    args = parser.parse_args()
    if args.iterations < 1 or min(args.workers) < 1:
        parser.error("iterations and worker counts must be positive")
    dsn = sys.stdin.readline().strip()
    if not dsn:
        parser.error("provide a disposable PostgreSQL DSN on stdin")
    print(
        json.dumps({"iterations": args.iterations, "seed_turns": _SEED_TURNS, "usage_every": _USAGE_EVERY}),
        flush=True,
    )
    for backend, connection in (("sqlite", None), ("postgres", dsn)):
        with tempfile.TemporaryDirectory(prefix="storage-bench-") as directory:
            root = Path(directory)
            with _stores(root / "calibration", connection, calibration=True) as (conversation, workflow):
                if connection is None:
                    # Workflow keeps thread-affine SQLite connections. Install tracing before its first worker read.
                    counts = _sqlite_counts(_conversation_worker(conversation, 0)(0))
                    with ThreadPoolExecutor(max_workers=1) as worker:
                        workloads = worker.submit(_workflow_worker, workflow, 0).result()
                        counts.update(worker.submit(_sqlite_workflow_counts, workflow, workloads(0)).result())
                else:
                    operations = _conversation_worker(conversation, 0)(0) + _workflow_worker(workflow, 0)(0)
                    counts = _postgres_counts(conversation, operations)
            metric = "statements/op (0 network RTT)" if connection is None else "wire RTT/op"
            print(json.dumps({"backend": backend, metric: counts}), flush=True)
            for workers in args.workers:
                with _stores(root / f"workers-{workers}", connection) as (conversation, workflow):
                    workloads = {
                        "session_storage": [_conversation_worker(conversation, i) for i in range(workers)],
                        "workflow_runs": [_workflow_worker(workflow, i) for i in range(workers)],
                    }
                    for name, operations in workloads.items():
                        report = _trial(operations, args.iterations)
                        print(json.dumps({"backend": backend, "workers": workers, "store": name, **report}), flush=True)


def _sqlite_workflow_counts(workflow: WorkflowRunStore, operations: list[Operation]) -> dict[str, int]:
    count = 0

    def statement(_sql: str) -> None:
        nonlocal count
        count += 1

    with workflow.read_connection() as db:
        assert isinstance(db, sqlite3.Connection)
        db.set_trace_callback(statement)
    try:
        result = {}
        for name, perform in operations:
            count = 0
            perform()
            result[name] = count
        return result
    finally:
        db.set_trace_callback(None)


if __name__ == "__main__":
    main()
