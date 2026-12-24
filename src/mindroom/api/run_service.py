"""Own detached agent tasks and recover the turns a previous server left running."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field, replace
from datetime import datetime
from functools import partial
from typing import TYPE_CHECKING
from uuid import uuid4

from fastapi.responses import JSONResponse

from mindroom.ai import ai_response
from mindroom.ai_run_metadata import reply_cost_usd
from mindroom.api.app_state import app_state
from mindroom.api.openai_compat import current_config, prepare_agent_turn, requester_allows_model, requester_authority
from mindroom.api.openai_request_parsing import RESERVED_MODEL_NAMES, TEAM_MODEL_PREFIX, openai_compatible_agent_names
from mindroom.authorization import ReplyMembershipPendingError
from mindroom.background_tasks import run_blocking_until_complete
from mindroom.budgets.pricing import model_prices
from mindroom.cancellation import request_task_cancel
from mindroom.delegation.continuation import continuation_prompt
from mindroom.delegation.cost import SubagentCost, carried_subagent_cost
from mindroom.delegation.recovery import settle_detached_subagents
from mindroom.failure_text import failure_text
from mindroom.history.interrupted_replay import render_stopped_attempt
from mindroom.history.run_checkpoint import is_recovered_run, recover_interrupted_turn
from mindroom.history.session_context import create_scope_session_storage
from mindroom.history.types import HistoryScope
from mindroom.llm.events import ReportedCall, RunFinished, ToolStarted
from mindroom.llm.provider import TextDelta
from mindroom.llm.runs import RunStatus
from mindroom.llm.usage import RunMetrics
from mindroom.logging_config import get_logger
from mindroom.redaction import redact_sensitive_text
from mindroom.response_turn import TurnSinks
from mindroom.run_metadata_keys import CONTINUED_RUNS_METADATA_KEY, MATRIX_SOURCE_EVENT_IDS_METADATA_KEY
from mindroom.tool_system.call_record import recording_tool_calls
from mindroom.tool_system.context_scope import detached_requester_context
from mindroom.tool_system.events import ToolTraceEntry, format_tool_combined
from mindroom.tool_system.runtime_context import detached_tool_scope, live_config_context
from mindroom.tool_system.tool_function import ToolOutcome, ToolValue
from mindroom.tool_system.worker_routing import build_tool_execution_identity
from mindroom.usage.settlement import price_run_usage
from mindroom.usage.turn import with_prior_usage

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from fastapi import FastAPI

    from mindroom.ai import AIStreamChunk
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths, ToolTracePreviewLimits
    from mindroom.event_journal.api_runs import ApiRun, ApiRunEvent, ApiRunStore, EndState
    from mindroom.history.run_checkpoint import InterruptedTurn
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity

__all__ = ["RunService", "agent_is_offered"]

_ACCESS_WAIT_SECONDS = 600  # Room grants may never resolve on a server running without Matrix.

logger = get_logger(__name__)


def agent_is_offered(agent: str, config: Config) -> bool:
    """Runs target only agents that can appear in the OpenAI-compatible model list."""
    return not (
        agent in RESERVED_MODEL_NAMES or agent.startswith(TEAM_MODEL_PREFIX)
    ) and agent in openai_compatible_agent_names(config)


def _call_account(events: Sequence[ApiRunEvent]) -> str:
    results = {e.data["call_id"]: e.data for e in events if e.kind == "tool_finished"}
    completed, interrupted = [], []
    for event in events:
        if event.kind != "tool_started":
            continue
        info = event.data
        result = results.get(info["call_id"])
        entry = ToolTraceEntry(
            "tool_call_started" if result is None else "tool_call_completed",
            info["tool"],
            args_preview=info["arguments"],
            result_preview=result["result"] if result else None,
            is_error=bool(result and result["failed"]),
        )
        (interrupted if result is None else completed).append(entry)
    return render_stopped_attempt(partial_text="", completed_tools=completed, interrupted_tools=interrupted)


@dataclass(slots=True)
class _LiveRun:
    row: ApiRun
    store: ApiRunStore
    last_event: int
    condition: asyncio.Condition = field(default_factory=asyncio.Condition)
    text: str = ""
    done: bool = False
    task: asyncio.Task[None] = field(init=False)
    cancelling: bool = False

    async def emit(self, kind: str, data: dict) -> None:
        async with self.condition:
            await self._append(kind, data)

    async def _append(self, kind: str, data: dict) -> None:
        number = await self.store.append(self.row.id, self.row.owner, kind, data)
        if number is not None:
            self.last_event = number
            self.condition.notify_all()

    async def prose(self, event: AIStreamChunk) -> None:
        if isinstance(event, ToolStarted | RunFinished) or (isinstance(event, TextDelta) and event.separate):
            await self.flush()
        if isinstance(event, TextDelta):
            async with self.condition:
                self.text += event.text
                self.condition.notify_all()

    async def flush(self) -> None:
        async with self.condition:
            if self.text:
                await self._append("message", {"text": self.text})
                self.text = ""


@dataclass(frozen=True, slots=True)
class _Calls:
    live: _LiveRun
    limits: ToolTracePreviewLimits

    async def started(self, tool_name: str, args: Mapping[str, object]) -> str:
        call_id = uuid4().hex
        _, trace = format_tool_combined(tool_name, dict(args), None, preview_limits=self.limits)
        arguments, _ = replace(trace, call=ReportedCall(call_id, tool_name, dict(args))).public_previews()
        await self.live.emit("tool_started", {"call_id": call_id, "tool": tool_name, "arguments": arguments})
        return call_id

    async def finished(self, call_id: str, tool_name: str, args: Mapping[str, object], result: object) -> None:
        failed = isinstance(result, BaseException) or (isinstance(result, ToolOutcome) and result.is_error)
        if isinstance(result, BaseException):
            result = f"{type(result).__name__}: {result}"
        elif isinstance(result, ToolValue):
            result = result.content
        _, trace = format_tool_combined(tool_name, dict(args), result, is_error=failed, preview_limits=self.limits)
        _, preview = replace(trace, call=ReportedCall(call_id, tool_name, dict(args))).public_previews()
        try:
            await self.live.emit(
                "tool_finished",
                {"call_id": call_id, "tool": tool_name, "failed": failed, "result": preview},
            )
        except Exception:
            logger.warning("Couldn't record a finished API run tool", call_id=call_id, exc_info=True)


@dataclass(frozen=True, slots=True)
class _Ending:
    state: EndState
    output: str | None = None
    error: str | None = None
    cost: float | None = None


def _recover(
    row: ApiRun,
    config: Config,
    paths: RuntimePaths,
    identity: ToolExecutionIdentity,
) -> tuple[InterruptedTurn, float | None, str | None]:
    scope = HistoryScope("agent", row.agent)
    store = create_scope_session_storage(scope=scope, config=config, runtime_paths=paths, execution_identity=identity)
    attempt = recover_interrupted_turn(store, row.session_id, scope, {row.id}, natively=True)
    records = [record for record in store.list_runs(row.session_id) if record.run_id in attempt.attempts]
    calls = {call.provider_attempt_id: call for record in records for call in record.provider_calls}
    cost, _, _ = price_run_usage(
        sum(attempt.usage.values(), RunMetrics()),
        calls.values(),
        model_provider=None,
        model_id=None,
        prices=model_prices(config),
        unpriced_as_zero=True,
    )
    answer = next(
        (
            r.content
            for r in reversed(records)
            if r.status is RunStatus.completed and not is_recovered_run(r) and r.content is not None
        ),
        None,
    )
    return attempt, cost, answer


@dataclass(slots=True)
class RunService:
    """Serve one journal owner, keeping accepted work independent of its requester and followers."""

    app: FastAPI
    paths: RuntimePaths
    store: ApiRunStore
    ready: bool = field(default=False, init=False)
    _owner: str = field(default_factory=lambda: uuid4().hex, init=False)
    _active: dict[str, _LiveRun] = field(default_factory=dict, init=False)
    _admission: asyncio.Lock = field(default_factory=asyncio.Lock, init=False)

    async def start(self) -> None:
        """Take over interrupted rows after the runtime has acquired the journal."""
        async with self._admission:
            for row in await self.store.take_over(self._owner):
                self._spawn(row)
            self.ready = True

    async def close(self) -> None:
        """Close admission and interrupt tasks without recording a terminal outcome."""
        self.ready = False
        async with self._admission:
            tasks = [live.task for live in self._active.values()]
            for task in tasks:
                request_task_cancel(task, process_shutdown=True)
        await asyncio.gather(*tasks, return_exceptions=True)

    async def submit(
        self,
        caller: str,
        requester: str | None,
        key: str | None,
        agent: str,
        prompt: str,
    ) -> tuple[ApiRun, bool]:
        """Start a task only for a freshly admitted row."""
        async with self._admission:
            if not self.ready:
                msg = "Run service is not ready"
                raise RuntimeError(msg)
            row, created = await self.store.submit(self._owner, caller, requester, key, agent, prompt)
            if created:
                self._spawn(row)
            return row, created

    async def cancel(self, row: ApiRun) -> ApiRun:
        """Save a cancel before signalling the task, and join its settlement."""
        if not self.ready:
            msg = "Run service is not ready"
            raise RuntimeError(msg)
        saved = await self.store.cancel(row.id, self._owner, row.caller)
        live = self._active.get(row.id)
        if saved is not None and saved.ended_at is None and live is not None and self.ready:
            if not live.cancelling:
                live.cancelling = True
                request_task_cancel(live.task, cancel_source="user_stop")
            await asyncio.shield(live.task)
        return await self.store.get(row.id, row.caller) or row

    def live(self, run_id: str) -> _LiveRun | None:
        """The unfinished text and wakeup for the task, if owned by this server."""
        return self._active.get(run_id)

    def _spawn(self, row: ApiRun) -> None:
        live = _LiveRun(row, self.store, row.last_event)
        self._active[row.id] = live
        live.task = asyncio.create_task(self._drive(live), name=f"api-run:{row.id}")

    async def _drive(self, live: _LiveRun) -> None:
        row = live.row
        try:
            try:
                ending = await self._attempt(live)
            except asyncio.CancelledError:
                if not self.ready:
                    return
                saved = await self.store.get(row.id, row.caller)
                if saved is not None and saved.cancel_requested:
                    ending = await self._attempt(live, cancelled=True)
                else:
                    ending = _Ending("failed", error="The agent's turn was cancelled")
            except Exception as exc:
                logger.exception("API run failed", run_id=row.id)
                ending = _Ending("failed", error=redact_sensitive_text(failure_text(exc)))
            # Once the turn hands over its outcome, only the journal arbitrates the cancel/answer race.
            live.cancelling = True
            if (
                self.ready
                and (
                    number := await live.store.end(
                        row.id,
                        row.owner,
                        ending.state,
                        output=ending.output,
                        error=ending.error,
                        cost_usd=ending.cost,
                    )
                )
                is not None
            ):
                live.last_event = number
                app_state(self.app).runtime.budget_monitor.response_finished(
                    row.requester_id,
                    ending.cost,
                    datetime.fromisoformat(row.created_at),
                )
        except Exception:
            logger.exception("Couldn't settle API run", run_id=row.id)
        finally:
            self._active.pop(row.id, None)
            async with live.condition:
                live.done = True
                live.condition.notify_all()

    async def _attempt(self, live: _LiveRun, *, cancelled: bool = False) -> _Ending:  # noqa: C901, PLR0911, PLR0912, PLR0915 - one restart decision before running the turn
        row = live.row
        config_provider = partial(current_config, self.app, self.paths)
        config = config_provider()
        if config is None:
            return _Ending("failed", error="Runtime configuration is unavailable")
        identity = build_tool_execution_identity(
            channel="openai_compat",
            agent_name=row.agent,
            session_id=row.session_id,
            runtime_paths=self.paths,
            requester_id=row.requester_id,
            room_id=None,
            thread_id=None,
            resolved_thread_id=None,
        )
        prompt, metadata, prior_cost, model_calls = row.input, {MATRIX_SOURCE_EVENT_IDS_METADATA_KEY: [row.id]}, None, 0
        if row.restarts or cancelled or row.cancel_requested:
            attempt, prior_cost, answer = await run_blocking_until_complete(_recover, row, config, self.paths, identity)
            receipts = carried_subagent_cost(attempt.ran, {}, SubagentCost.from_metadata(*attempt.ran.values()))
            if receipts.usd is not None:
                prior_cost = (prior_cost or 0.0) + receipts.usd
            if cancelled or row.cancel_requested:
                return _Ending("cancelled", cost=prior_cost)
            events = await live.store.events(row.id, 0)
            unknown = await self.store.unknown_calls(row, restarting=True)
            await live.emit("restarted", {"unknown_calls": unknown})
            if answer is not None:
                if answer and not any(e.kind == "message" and e.data["text"] == answer for e in events):
                    await live.emit("message", {"text": answer})
                return _Ending("completed", output=answer, cost=prior_cost)
            if row.idle_restarts > 5:
                return _Ending("failed", error="Stopped after 5 restarts in which no call finished", cost=prior_cost)
            account = _call_account(events)
            if unknown and (handles := await settle_detached_subagents(identity, config, self.paths)):
                account = f"{account}\n\n{handles}"
            if account:
                task = "Continue from the compacted history." if attempt.prompt_folded else prompt
                prompt = continuation_prompt(task, account, config)
            metadata = (
                with_prior_usage(
                    {**metadata, CONTINUED_RUNS_METADATA_KEY: attempt.attempts, **receipts.to_metadata()},
                    attempt.usage,
                )
                or metadata
            )
            model_calls = attempt.model_calls

        runtime = app_state(self.app).runtime
        try:
            async with asyncio.timeout(_ACCESS_WAIT_SECONDS):
                while True:
                    config = config_provider()
                    if config is None or not agent_is_offered(row.agent, config):
                        return _Ending("failed", error="Agent is no longer offered on /v1", cost=prior_cost)
                    authority = requester_authority(self.app, row.requester_id, config, self.paths)
                    try:
                        if isinstance(authority, JSONResponse) or not requester_allows_model(
                            row.agent,
                            authority,
                            require_resolved_membership=True,
                        ):
                            return _Ending(
                                "failed",
                                error="Requester is no longer authorized for the agent",
                                cost=prior_cost,
                            )
                    except ReplyMembershipPendingError:
                        await runtime.refresh_agent_reply_memberships_when_needed()
                        await asyncio.sleep(0.25)
                    else:
                        break
        except TimeoutError:
            return _Ending("failed", error="Room membership did not resolve for this requester", cost=prior_cost)
        with detached_requester_context(authority), live_config_context(config_provider), detached_tool_scope(identity):
            turn = await prepare_agent_turn(identity, config, self.paths, prompt, runtime)
            turn = replace(turn, matrix_run_metadata=metadata, recovered_model_calls=model_calls, show_tool_calls=False)
            with recording_tool_calls(_Calls(live, config.defaults.tool_trace_preview.to_limits())):
                result = await ai_response(
                    turn,
                    self.paths,
                    config,
                    sinks=TurnSinks(persist_interrupted=False),
                    on_update=live.prose,
                )
        await live.flush()
        cost = reply_cost_usd(result.run_metadata, completed=result.completed is not None)
        if (received := result.subagent_cost.usd) is not None:
            cost = (cost or 0.0) + received
        if result.completed is not None:
            return _Ending("completed", output=result.text, cost=cost)
        error = (
            redact_sensitive_text(failure_text(result.failed.reply.error))
            if result.failed
            else "Agent execution failed"
        )
        return _Ending("failed", error=error, cost=cost if cost is not None else prior_cost)
