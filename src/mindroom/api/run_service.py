"""Own detached agent tasks and recover the turns a previous server left running."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field, replace
from datetime import datetime
from functools import partial
from typing import TYPE_CHECKING
from uuid import uuid4

from fastapi.responses import JSONResponse

from mindroom import run_metadata_keys as keys
from mindroom.ai import ai_response
from mindroom.ai_run_metadata import reply_cost_usd
from mindroom.ai_runtime import EMPTY_RESPONSE_NOTICE
from mindroom.api.app_state import app_state
from mindroom.api.openai_compat import (
    agent_is_offered,
    current_config,
    prepare_agent_turn,
    requester_allows_model,
    requester_authority,
)
from mindroom.authorization import ReplyMembershipPendingError
from mindroom.budgets.pricing import model_prices
from mindroom.cancellation import request_task_cancel
from mindroom.delegation.continuation import continuation_prompt
from mindroom.delegation.cost import SubagentCost, carried_subagent_cost
from mindroom.delegation.recovery import settle_detached_subagents
from mindroom.delegation.state import DELEGATION_FUNCTIONS
from mindroom.event_journal.api_runs import storable_run_text
from mindroom.failure_text import failure_text
from mindroom.history.interrupted_replay import render_stopped_attempt
from mindroom.history.run_checkpoint import is_recovered_run, recover_interrupted_turn
from mindroom.history.session_context import create_scope_session_storage
from mindroom.history.types import HistoryScope
from mindroom.llm.events import ReportedCall, RunFinished, ToolStarted
from mindroom.llm.provider import TextDelta
from mindroom.llm.runs import RunStatus, joined_texts
from mindroom.llm.usage import RunMetrics
from mindroom.logging_config import get_logger
from mindroom.redaction import redact_sensitive_text
from mindroom.response_activity import ActiveResponseIdentity
from mindroom.response_turn import TurnSinks
from mindroom.session_storage.lanes import run_session_storage_operation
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
    from mindroom.session_storage.store import ConversationStore
    from mindroom.tool_system.runtime_context import DetachedRequesterContext
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity

__all__ = ["RunService"]

logger = get_logger(__name__)
_PROSE_CURSOR = "api_run_prose_after"
_ACCESS_WAIT_SECONDS = 600  # Room grants may never resolve without Matrix.


async def _wait_for_agent_access(
    app: FastAPI,
    agent: str,
    requester: str | None,
    paths: RuntimePaths,
) -> tuple[Config, DetachedRequesterContext | None] | str:
    """Wait for a retained run's room grant, which might never resolve on a server without Matrix."""
    refresh = app_state(app).runtime.refresh_agent_reply_memberships_when_needed
    try:
        async with asyncio.timeout(_ACCESS_WAIT_SECONDS):
            while True:
                config = current_config(app, paths)
                if config is None or not agent_is_offered(agent, config):
                    return "Agent is no longer offered on /v1"
                authority = requester_authority(app, requester, config, paths)
                if isinstance(authority, JSONResponse):
                    return "Requester is no longer authorized for the agent"
                try:
                    allowed = requester_allows_model(agent, authority, require_resolved_membership=True)
                except ReplyMembershipPendingError:
                    await refresh()
                    await asyncio.sleep(0.25)
                else:
                    return (config, authority) if allowed else "Requester is no longer authorized for the agent"
    except TimeoutError:
        return "Room membership did not resolve for this requester"


def _call_account(events: Sequence[ApiRunEvent]) -> str:
    results = {e.data["call_id"]: e.data for e in events if e.kind == "tool_finished"}
    completed, interrupted = [], []
    for info in (event.data for event in events if event.kind == "tool_started"):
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
    turn: asyncio.Task[_Ending] = field(init=False)
    spoke: bool = False

    async def emit(self, kind: str, data: dict) -> None:
        async with self.condition:
            if (number := await self.store.append(self.row.id, self.row.owner, kind, data)) is not None:
                self.last_event = number
                if kind == "message":
                    self.text = ""
                self.condition.notify_all()

    async def prose(self, event: AIStreamChunk) -> None:
        if isinstance(event, ToolStarted | RunFinished) or (isinstance(event, TextDelta) and event.separate):
            await self.flush()
        if isinstance(event, TextDelta):
            async with self.condition:
                self.spoke = True
                self.text += storable_run_text(event.text)
                self.condition.notify_all()
        elif isinstance(event, RunFinished) and not self.spoke and (text := event.record.content):
            self.spoke = True
            await self.emit("message", {"text": storable_run_text(text)})

    async def flush(self) -> None:
        if self.text:
            await self.emit("message", {"text": self.text})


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
    error: str | None = None
    cost: float | None = None
    budget_cost: float | None = None


async def _recover(
    row: ApiRun,
    config: Config,
    paths: RuntimePaths,
    identity: ToolExecutionIdentity,
) -> tuple[InterruptedTurn, float | None, bool, tuple[str, int] | None]:
    scope = HistoryScope("agent", row.agent)

    def read(store: ConversationStore) -> tuple[InterruptedTurn, float | None, bool, tuple[str, int] | None]:
        attempt = recover_interrupted_turn(store, row.session_id, scope, {row.id}, natively=True)
        records = [record for record in store.list_runs(row.session_id) if record.run_id in attempt.attempts]
        calls = {call.provider_attempt_id: call for record in records for call in record.provider_calls}
        cost, unknown, _ = price_run_usage(
            sum(attempt.usage.values(), RunMetrics()),
            calls.values(),
            model_provider=None,
            model_id=None,
            prices=model_prices(config),
        )
        for record in reversed(records):
            if record.status is RunStatus.completed and not is_recovered_run(record) and record.content is not None:
                return attempt, cost, unknown, (record.content, (record.metadata or {}).get(_PROSE_CURSOR, 0))
        return attempt, cost, unknown, None

    return await run_session_storage_operation(
        partial(
            create_scope_session_storage,
            scope=scope,
            config=config,
            runtime_paths=paths,
            execution_identity=identity,
        ),
        read,
        session_id=row.session_id,
    )


def _total_cost(model_cost: float | None, receipts: SubagentCost) -> float | None:
    return None if model_cost is None or receipts.unknown else model_cost + (receipts.usd or 0)


def _identity(row: ApiRun, paths: RuntimePaths) -> ToolExecutionIdentity:
    return build_tool_execution_identity(
        channel="openai_compat",
        agent_name=row.agent,
        session_id=row.session_id,
        runtime_paths=paths,
        requester_id=row.requester_id,
        room_id=None,
        thread_id=None,
        resolved_thread_id=None,
    )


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
            tasks = []
            for live in self._active.values():
                tasks.append(live.task)
                if not (live.turn.done() or live.turn.cancelling()):
                    request_task_cancel(live.turn, process_shutdown=True)
        if tasks:
            await asyncio.wait(tasks)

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
        if self.ready and (saved := await self.store.cancel(row.id, self._owner, row.caller)) is not None:
            if saved.ended_at is not None:
                return saved
            if (live := self._active.get(row.id)) is not None:
                if self.ready and not (live.turn.done() or live.turn.cancelling()):
                    request_task_cancel(live.turn, cancel_source="user_stop")
                await asyncio.wait((live.task,))
            if (current := await self.store.get(row.id, row.caller)) is not None and current.ended_at is not None:
                return current
        msg = "Run service is not ready"
        raise RuntimeError(msg)

    def live(self, run_id: str) -> _LiveRun | None:
        """The unfinished text and wakeup for the task, if owned by this server."""
        return self._active.get(run_id)

    def _spawn(self, row: ApiRun) -> None:
        live = _LiveRun(row, self.store, row.last_event)
        self._active[row.id] = live
        live.turn = asyncio.create_task(self._attempt(live), name=f"api-turn:{row.id}")
        live.task = asyncio.create_task(self._drive(live), name=f"api-run:{row.id}")

    async def _drive(self, live: _LiveRun) -> None:  # noqa: C901 - supervise one turn through settlement
        row = live.row
        responses = app_state(self.app).openai_responses
        identity = ActiveResponseIdentity(row.agent, row.requester_id)
        responses.add(identity)
        try:
            await asyncio.wait((live.turn,))
            try:
                if live.turn.cancelled():
                    if not self.ready:
                        return
                    saved = await self.store.get(row.id, row.caller)
                    if saved is None or saved.owner != row.owner or not self.ready:
                        return
                    ending = (
                        await self._cancel_ending(saved)
                        if saved.cancel_requested
                        else _Ending(
                            "failed",
                            error="The agent's turn was cancelled",
                        )
                    )
                else:
                    ending = live.turn.result()
            except Exception as exc:
                logger.exception("API run failed", run_id=row.id)
                ending = _Ending("failed", error=redact_sensitive_text(failure_text(exc)))
            if not self.ready:
                return
            events = await self.store.events(row.id, 0, live.last_event)
            finished = {event.data["call_id"] for event in events if event.kind == "tool_finished"}
            missing_cost = any(
                event.kind == "tool_started"
                and event.data["tool"] in DELEGATION_FUNCTIONS
                and event.data["call_id"] not in finished
                for event in events
            )
            if not self.ready:
                return
            number = await self.store.end(
                row.id,
                row.owner,
                ending.state,
                output=joined_texts([event.data["text"] for event in events if event.kind == "message"])
                if ending.state == "completed"
                else None,
                error=ending.error,
                cost_usd=None if missing_cost else ending.cost,
            )
            if number is not None:
                live.last_event = number
                monitor = app_state(self.app).runtime.budget_monitor
                monitor.response_finished(row.requester_id, ending.budget_cost, datetime.fromisoformat(row.created_at))
        except Exception:
            logger.exception("Couldn't settle API run", run_id=row.id)
            if self.ready:
                try:
                    number = await self.store.end(row.id, row.owner, "failed", error="Could not save the run result")
                    live.last_event = number or live.last_event
                except Exception:
                    logger.exception("Couldn't save API run failure", run_id=row.id)
        finally:
            responses.discard(identity)
            self._active.pop(row.id, None)
            async with live.condition:
                live.done = True
                live.condition.notify_all()

    async def _cancel_ending(self, row: ApiRun) -> _Ending:
        config = current_config(self.app, self.paths)
        if config is None or not agent_is_offered(row.agent, config):
            return _Ending("cancelled")
        attempt, model_cost, unknown, _ = await _recover(row, config, self.paths, _identity(row, self.paths))
        receipts = carried_subagent_cost(attempt.ran, {}, SubagentCost.from_metadata(*attempt.ran.values()))
        return _Ending("cancelled", cost=_total_cost(None if unknown else model_cost, receipts), budget_cost=model_cost)

    async def _attempt(self, live: _LiveRun) -> _Ending:  # noqa: PLR0911 - ordered terminal outcomes
        row = live.row
        unknown = []
        if row.restarts:
            unknown = await self.store.unknown_calls(row, restarting=True)
            await live.emit("restarted", {"unknown_calls": unknown})
        if row.cancel_requested:
            return await self._cancel_ending(row)
        config_provider = partial(current_config, self.app, self.paths)
        if (config := config_provider()) is None:
            return _Ending("failed", error="Runtime configuration is unavailable")
        if not agent_is_offered(row.agent, config):
            return _Ending("failed", error="Agent is no longer offered on /v1")
        identity = _identity(row, self.paths)
        attempt = await self._resume(live, config, identity, unknown)
        if isinstance(attempt, _Ending):
            return attempt
        prompt, metadata, prior_cost, prior_unknown, model_calls = attempt
        access = await _wait_for_agent_access(self.app, row.agent, row.requester_id, self.paths)
        if isinstance(access, str):
            return _Ending("failed", error=access, cost=prior_cost)
        config, authority = access
        metadata[_PROSE_CURSOR] = live.last_event
        with detached_requester_context(authority), live_config_context(config_provider), detached_tool_scope(identity):
            turn = await prepare_agent_turn(identity, config, self.paths, prompt, app_state(self.app).runtime)
            turn = replace(turn, matrix_run_metadata=metadata, recovered_model_calls=model_calls, show_tool_calls=False)
            sinks = TurnSinks(persist_interrupted=False)
            with recording_tool_calls(_Calls(live, config.defaults.tool_trace_preview.to_limits())):
                result = await ai_response(turn, self.paths, config, sinks=sinks, on_update=live.prose)
        await live.flush()
        wire = result.run_metadata
        complete = result.completed is not None
        budget_cost = reply_cost_usd(wire, completed=complete)
        unknown = prior_unknown or wire.get(keys.AI_RUN_METADATA_KEY, {}).get("cost_unknown", False)
        cost = _total_cost(None if unknown else reply_cost_usd(wire, completed=False), result.subagent_cost)
        if result.completed is not None:
            if result.completed.status is RunStatus.error:
                return _Ending("failed", error=result.text or EMPTY_RESPONSE_NOTICE, cost=cost, budget_cost=budget_cost)
            return _Ending("completed", cost=cost, budget_cost=budget_cost)
        failed = result.failed
        error = redact_sensitive_text(failure_text(failed.reply.error)) if failed else "Agent execution failed"
        return _Ending("failed", error=error, cost=cost, budget_cost=budget_cost)

    async def _resume(
        self,
        live: _LiveRun,
        config: Config,
        identity: ToolExecutionIdentity,
        unknown: list[dict[str, str]],
    ) -> tuple[str, dict, float | None, bool, int] | _Ending:
        row = live.row
        prompt, metadata = row.input, {keys.MATRIX_SOURCE_EVENT_IDS_METADATA_KEY: [row.id]}
        if not row.restarts:
            return prompt, metadata, None, False, 0
        attempt, model_cost, unknown_cost, answer = await _recover(row, config, self.paths, identity)
        receipts = carried_subagent_cost(attempt.ran, {}, SubagentCost.from_metadata(*attempt.ran.values()))
        cost = _total_cost(None if unknown_cost else model_cost, receipts)
        if answer is not None:
            text, after = answer
            text = storable_run_text(text).strip()
            for event in await self.store.events(row.id, after, row.last_event):
                if event.kind == "message":
                    text = text.removeprefix(event.data["text"].strip()).lstrip()
            if text:
                await live.emit("message", {"text": text})
            return _Ending("completed", cost=cost, budget_cost=model_cost or 0.0)
        if row.idle_restarts > 5:
            return _Ending("failed", error="Stopped after 5 restarts in which no call finished", cost=cost)
        account = _call_account(await self.store.events(row.id, 0, row.last_event))
        if unknown and (handles := await settle_detached_subagents(identity, config, self.paths)):
            account = f"{account}\n\n{handles}"
        if account:
            prompt = continuation_prompt(
                "Continue from the compacted history." if attempt.prompt_folded else prompt,
                account,
                config,
            )
        carried = {**metadata, keys.CONTINUED_RUNS_METADATA_KEY: attempt.attempts, **receipts.to_metadata()}
        return prompt, with_prior_usage(carried, attempt.usage) or metadata, cost, unknown_cost, attempt.model_calls
