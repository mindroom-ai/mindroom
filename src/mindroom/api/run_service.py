"""Own detached agent tasks and recover the turns a previous server left running."""

from __future__ import annotations

import asyncio
from contextlib import suppress
from dataclasses import dataclass, field, replace
from datetime import datetime
from functools import partial
from typing import TYPE_CHECKING, NamedTuple
from uuid import uuid4

from fastapi.responses import JSONResponse

from mindroom import detached_run
from mindroom import run_metadata_keys as keys
from mindroom.ai import ai_response
from mindroom.api.app_state import app_state
from mindroom.api.openai_compat import (
    agent_is_offered,
    api_execution_identity,
    current_config,
    prepare_agent_turn,
    requester_allows_model,
    requester_authority,
)
from mindroom.api.run_approvals import ask_for_approvals, pending_approval_ids, resume_approved_turn, wait_for_approvals
from mindroom.authorization import ReplyMembershipPendingError
from mindroom.background_tasks import run_coroutine_until_complete
from mindroom.cancellation import request_task_cancel
from mindroom.delegation.state import DELEGATION_FUNCTIONS
from mindroom.event_journal.api_runs import recorded_calls, storable_run_text
from mindroom.failure_text import failure_text
from mindroom.history.run_checkpoint import is_recovered_run
from mindroom.llm.events import ReportedCall, RunFinished, ToolStarted
from mindroom.llm.provider import TextDelta
from mindroom.llm.runs import EMPTY_PROVIDER_CALLS, RUN_SETUP_CANCELLED, RunRecord, RunStatus, joined_texts
from mindroom.llm.usage import Decoded, RunMetrics
from mindroom.logging_config import get_logger
from mindroom.redaction import redact_sensitive_text
from mindroom.response_activity import ActiveResponseIdentity
from mindroom.response_turn import ResponsePausedForApproval, TurnResume, TurnSinks
from mindroom.shell.background_scope import ShellBackgroundScope, bind_shell_background_scope
from mindroom.tool_system.call_record import format_recorded_tool_call, recording_tool_calls
from mindroom.tool_system.context_scope import detached_requester_context
from mindroom.tool_system.events import ToolTraceEntry
from mindroom.tool_system.runtime_context import detached_tool_scope, live_config_context
from mindroom.usage.turn import carry_provider_calls, predecessor_run_ids, project_turn_usage, turn_budget_quote
from mindroom.usage.turn_storage import read_prior_provider_calls

if TYPE_CHECKING:
    from collections.abc import Mapping

    from fastapi import FastAPI

    from mindroom.ai import AIStreamChunk, TurnResult
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths, ToolTracePreviewLimits
    from mindroom.delegation.cost import SubagentCost
    from mindroom.event_journal.api_runs import ApiRun, ApiRunStore, ApprovalAnswer, EndState
    from mindroom.event_journal.approval_calls import DecisionStatus
    from mindroom.llm.runs import ProviderCalls
    from mindroom.session_storage.store import ConversationStore
    from mindroom.tool_system.runtime_context import DetachedRequesterContext
    from mindroom.usage.settlement import BudgetQuote

__all__ = ["LiveRun", "RunService"]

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
            while (config := current_config(app, paths)) is not None and agent_is_offered(agent, config):
                authority = requester_authority(app, requester, config, paths)
                try:
                    if not isinstance(authority, JSONResponse) and requester_allows_model(
                        agent,
                        authority,
                        require_resolved_membership=True,
                    ):
                        return config, authority
                except ReplyMembershipPendingError:
                    await refresh()
                    await asyncio.sleep(0.25)
                    continue
                return "Requester is no longer authorized for the agent"
            return "Agent is no longer offered on /v1"
    except TimeoutError:
        return "Room membership did not resolve for this requester"


def _recorded_trace(calls: list[tuple[dict, dict | None]]) -> list[ToolTraceEntry]:
    return [
        ToolTraceEntry(
            "tool_call_started" if result is None else "tool_call_completed",
            info["tool"],
            args_preview=info["arguments"],
            result_preview=result["result"] if result else None,
            is_error=bool(result and result["failed"]),
        )
        for info, result in calls
    ]


@dataclass(slots=True)
class LiveRun:
    """Local wakeup and prose state for one owned run."""

    row: ApiRun
    store: ApiRunStore
    last_event: int
    activity: ActiveResponseIdentity
    condition: asyncio.Condition = field(default_factory=asyncio.Condition)
    text: str = ""
    task: asyncio.Task[None] = field(init=False)
    turn: asyncio.Task[_Ending] = field(init=False)
    spoke: bool = False
    shell: ShellBackgroundScope = field(default_factory=ShellBackgroundScope)

    async def emit(self, kind: str, data: dict) -> None:
        """Publish a durable event and wake the followers."""
        async with self.condition:
            if (number := await self.store.append(self.row.id, self.row.owner, kind, data)) is not None:
                self.last_event = number
                if kind == "message":
                    self.text = ""
                self.condition.notify_all()

    async def decide(
        self,
        approval_id: str,
        status: DecisionStatus,
        reason: str | None,
        requester: str | None,
    ) -> ApprovalAnswer:
        """Save an answer and wake the turn and its followers; caller holds the condition."""
        outcome, number = await self.store.decide(self.row.id, self.row.owner, approval_id, status, reason, requester)
        if number is not None:
            self.last_event = number
            self.condition.notify_all()
        return outcome

    async def _prose(self, event: AIStreamChunk) -> None:
        """Accumulate the visible prose of a stream."""
        if isinstance(event, ToolStarted | RunFinished) or (isinstance(event, TextDelta) and event.separate):
            await self.flush()
        if isinstance(event, TextDelta) and event.text:
            async with self.condition:
                self.spoke = True
                self.text += storable_run_text(event.text)
                self.condition.notify_all()

    async def flush(self, fallback: str | None = None) -> None:
        """Save a span of prose, using terminal text only if this leg streamed none."""
        if text := self.text or (None if self.spoke else fallback):
            await self.emit("message", {"text": text})


@dataclass(frozen=True, slots=True)
class _Calls:
    live: LiveRun
    limits: ToolTracePreviewLimits

    async def started(self, tool_name: str, args: Mapping[str, object]) -> str:
        call_id = uuid4().hex
        trace = format_recorded_tool_call(tool_name, args, None, self.limits)
        arguments, _ = replace(trace, call=ReportedCall(call_id, tool_name, dict(args))).public_previews()
        await self.live.emit("tool_started", {"call_id": call_id, "tool": tool_name, "arguments": arguments})
        return call_id

    async def finished(self, call_id: str, tool_name: str, args: Mapping[str, object], result: object) -> None:
        trace = format_recorded_tool_call(tool_name, args, result, self.limits)
        _, preview = replace(trace, call=ReportedCall(call_id, tool_name, dict(args))).public_previews()
        data = {"call_id": call_id, "tool": tool_name, "failed": trace.is_error, "result": preview}
        try:
            await self.live.emit("tool_finished", data)
        except Exception:
            logger.warning("Couldn't record a finished API run tool", call_id=call_id, exc_info=True)


@dataclass(frozen=True, slots=True)
class _Ending:
    state: EndState
    error: str | None = None
    cost: float | None = None
    budget_cost: BudgetQuote | None = field(default=None, repr=False)


class _Recovered(NamedTuple):
    run: detached_run.Recovered
    prior_calls: Decoded[ProviderCalls]
    cost: float | None
    answer: tuple[str, int, bool] | None
    record: RunRecord
    zero_dispatch_roots: frozenset[str]

    @property
    def paused(self) -> RunRecord | None:
        return self.record if self.record.status is RunStatus.paused else None


class _Resumed(NamedTuple):
    prompt: str
    metadata: dict
    cost: float | None = None
    model_calls: int = 0
    paused: RunRecord | None = None
    prior_calls: Decoded[ProviderCalls] = EMPTY_PROVIDER_CALLS
    zero_dispatch_roots: frozenset[str] = frozenset()


def _preflight_refusal(attempt: _Resumed, config: Config | None, error: str) -> _Ending:
    """Settle a verified pause when its resume is refused before starting AI execution."""
    quote = None
    if attempt.paused is not None and config is not None:
        quote = turn_budget_quote(
            attempt.paused,
            config,
            completed=True,
            require_dated=True,
            zero_dispatch_roots=attempt.zero_dispatch_roots,
        )
    return _Ending("failed", error=error, cost=attempt.cost, budget_cost=quote)


def _ending(result: TurnResult, attempt: _Resumed, config: Config) -> _Ending:
    completed, failed = result.completed, result.failed
    failed_record = failed.record if failed else None
    paused_failure = (
        attempt.paused is not None and failed_record is not None and failed_record.status is RunStatus.paused
    )
    # Only the exact retained snapshot proves the resume failed before a new provider dispatch.
    budget = turn_budget_quote(
        completed.record if completed else failed_record,
        config,
        completed=completed is not None or (paused_failure and failed_record is attempt.paused),
        require_dated=True,
        zero_dispatch_roots=attempt.zero_dispatch_roots,
    )
    wire = result.run_metadata.get(keys.AI_RUN_METADATA_KEY, {})
    usd = wire.get("cost", {}).get("usd")
    cost = None
    if not (wire.get("cost_unknown") or result.subagent_cost.unknown):
        cost = _total_cost(float(usd), result.subagent_cost) if usd is not None else attempt.cost
        if attempt.paused is not None and failed is not None:
            if failed_record is None:
                cost = None  # This attempt may have dispatched without saving a terminal snapshot.
            elif paused_failure:
                cost = attempt.cost
    if completed is not None and completed.status is not RunStatus.error:
        return _Ending("completed", cost=cost, budget_cost=budget)
    error = result.text if completed else "Agent execution failed"
    if failed:
        error = redact_sensitive_text(failure_text(failed.reply.error))
    return _Ending("failed", error, cost, budget)


def _zero_dispatch_checkpoint(record: RunRecord) -> bool:
    """Recognize a saved cancellation before a model request started, not an empty usage report."""
    return (
        record.status is RunStatus.cancelled
        and (record.metadata or {}).get(RUN_SETUP_CANCELLED) == record.run_id
        and not record.tools
        and not record.provider_calls
        and carry_provider_calls(record).complete
        and record.metrics is not None
        and record.metrics.to_dict().keys() == {"duration"}
    )


async def _recover(row: ApiRun, config: Config, paths: RuntimePaths, paused: RunRecord | None = None) -> _Recovered:
    identity = api_execution_identity(row.agent, row.requester_id, row.session_id, paths)

    def read(store: ConversationStore, session_id: str) -> tuple[detached_run.Recovered, RunRecord, frozenset[str]]:
        recovered = detached_run.recover(store, session_id, row.id, identity, paused)
        records = recovered.records
        zero_dispatch_roots = frozenset(record.run_id for record in records if _zero_dispatch_checkpoint(record))
        latest = records[-1] if records else RunRecord(run_id=row.id)
        # Keep the latest run's own calls on its record. Empty retries may only exist in the ledger.
        predecessors = {record.run_id for record in records[:-1]}
        for record in records:
            predecessors.update(predecessor_run_ids(record.metadata))
        predecessors.discard(latest.run_id)
        # Setup-only checkpoints have no usage row to recover.
        predecessors.difference_update(zero_dispatch_roots)
        if predecessors:
            prior = read_prior_provider_calls(
                store,
                session_id,
                predecessors,
                include_members=False,
                retained_runs=records[:-1],
            )
            latest = replace(latest, prior_provider_calls=prior)
        return recovered, latest, zero_dispatch_roots

    run, latest, zero_dispatch_roots = await detached_run.with_agent_store(identity, config, paths, read)
    prior = carry_provider_calls(latest)
    usage_record = RunRecord(
        run_id=row.id,
        metrics=sum(run.attempt.usage.values(), RunMetrics()),
        prior_provider_calls=prior,
    )
    usage = project_turn_usage(usage_record, config, scope="turn")
    answer = None
    for record in reversed(run.records):
        if record.status is RunStatus.completed and record.content is not None:
            answer = record.content, (record.metadata or {}).get(_PROSE_CURSOR, 0), not is_recovered_run(record)
            break
    total = _total_cost(None if usage.cost_unknown else usage.cost_usd, run.receipts)
    return _Recovered(run, prior, total, answer, latest, zero_dispatch_roots)


def _total_cost(model_cost: float | None, receipts: SubagentCost) -> float | None:
    return None if model_cost is None or receipts.unknown else model_cost + (receipts.usd or 0)


@dataclass(slots=True)
class RunService:
    """Serve one journal owner, keeping accepted work independent of its requester and followers."""

    app: FastAPI
    paths: RuntimePaths
    store: ApiRunStore
    ready: bool = field(default=False, init=False)
    _owner: str = field(default_factory=lambda: uuid4().hex, init=False)
    _active: dict[str, LiveRun] = field(default_factory=dict, init=False)
    _admission: asyncio.Lock = field(default_factory=asyncio.Lock, init=False)

    async def start(self) -> None:
        """Take over interrupted rows after the runtime has acquired the journal."""
        async with self._admission:
            for row in await self.store.take_over(self._owner):
                self._spawn(row)
            self.ready = True

    async def close(self) -> None:
        """Close admission and interrupt tasks without recording a terminal outcome."""
        async with self._admission:
            self.ready = False
            tasks = [live.task for live in self._active.values()]
            for live in self._active.values():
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

    async def decide(self, row: ApiRun, approval_id: str, status: DecisionStatus, reason: str | None) -> ApprovalAnswer:
        """Answer a run's approval or check an idempotent retry after it ended."""
        if not self.ready:
            return "unowned"
        if (live := self._active.get(row.id)) is not None:
            async with live.condition:
                return await live.decide(approval_id, status, reason, row.requester_id)
        outcome, _ = await self.store.decide(row.id, self._owner, approval_id, status, reason, row.requester_id)
        return outcome

    def live(self, run_id: str) -> LiveRun | None:
        """The unfinished text and wakeup for the task, if owned by this server."""
        return self._active.get(run_id)

    def _spawn(self, row: ApiRun) -> None:
        live = LiveRun(row, self.store, row.last_event, ActiveResponseIdentity(row.agent, row.requester_id))
        self._active[row.id] = live
        live.turn = asyncio.create_task(self._attempt(live), name=f"api-turn:{row.id}")
        live.task = asyncio.create_task(self._drive(live), name=f"api-run:{row.id}")

    async def _drive(self, live: LiveRun) -> None:
        row = live.row
        try:
            await asyncio.wait((live.turn,))
            await run_coroutine_until_complete(live.shell.close())
            if live.turn.cancelled():
                saved = await self.store.get(row.id, row.caller) if self.ready else None
                if saved is None or saved.owner != row.owner:
                    return
                ending = _Ending("failed", error="The agent's turn was cancelled")
                if saved.cancel_requested:
                    ending = await self._resume(live, saved, current_config(self.app, self.paths))
                    assert isinstance(ending, _Ending)
            elif (error := live.turn.exception()) is not None:
                logger.error("API run failed", run_id=row.id, exc_info=error)
                cost = None
                with suppress(Exception):
                    config = current_config(self.app, self.paths)
                    cost = (await _recover(row, config, self.paths)).cost if config else None
                ending = _Ending("failed", redact_sensitive_text(failure_text(error)), cost)
            else:
                ending = live.turn.result()
            events = await self.store.events(row.id, 0)
            missing_cost = any(
                start["tool"] in DELEGATION_FUNCTIONS and result is None for start, result in recorded_calls(events)
            )
            output = joined_texts([e.data["text"] for e in events if e.kind == "message"])
            if not self.ready:
                return
            number = await self.store.end(
                row.id,
                row.owner,
                ending.state,
                output=output if ending.state == "completed" else None,
                error=ending.error,
                cost_usd=None if missing_cost else ending.cost,
            )
            if number is not None:
                live.last_event = number
                monitor = app_state(self.app).runtime.budget_monitor
                monitor.response_finished(
                    row.requester_id,
                    ending.budget_cost,
                    datetime.fromisoformat(row.created_at),
                )
        except Exception:
            logger.exception("Couldn't settle API run", run_id=row.id)
            if self.ready:
                try:
                    number = await self.store.end(row.id, row.owner, "failed", error="Could not save the run result")
                    live.last_event = number or live.last_event
                except Exception:
                    logger.exception("Couldn't save API run failure", run_id=row.id)
        finally:
            app_state(self.app).openai_responses.discard(live.activity)
            self._active.pop(row.id, None)
            async with live.condition:
                live.condition.notify_all()

    async def _attempt(self, live: LiveRun) -> _Ending:
        row = live.row
        paths, state = self.paths, app_state(self.app)
        config_provider = partial(current_config, self.app, paths)
        identity = api_execution_identity(row.agent, row.requester_id, row.session_id, paths)
        attempt = await self._resume(live, row, config_provider())
        if isinstance(attempt, _Ending):
            return attempt
        attempt.metadata[_PROSE_CURSOR] = live.last_event
        while True:
            paused = attempt.paused
            answers = await wait_for_approvals(live, paused) if paused else ()
            if live.shell.closed:
                live.shell = ShellBackgroundScope()
            live.spoke = False
            state.openai_responses.add(live.activity)
            access = await _wait_for_agent_access(self.app, row.agent, row.requester_id, paths)
            if isinstance(access, str):
                return _preflight_refusal(attempt, config_provider() if paused else None, access)
            config, authority = access
            with (
                detached_requester_context(authority),
                live_config_context(config_provider),
                detached_tool_scope(identity),
                bind_shell_background_scope(live.shell),
            ):
                turn = await prepare_agent_turn(identity, config, paths, attempt.prompt, state.runtime)
                model = turn.active_model_name
                try:
                    resume = (
                        await resume_approved_turn(paused, answers, config, paths, identity, model) if paused else None
                    )
                except RuntimeError as error:
                    logger.exception("API run failed", run_id=row.id)
                    return _preflight_refusal(attempt, config, redact_sensitive_text(failure_text(error)))
                turn = replace(
                    turn,
                    matrix_run_metadata=paused.metadata if paused else attempt.metadata,
                    recovered_model_calls=attempt.model_calls,
                    show_tool_calls=False,
                    run_id=paused.run_id if paused else None,
                    supports_native_tool_approval=authority is not None,
                )
                try:
                    with recording_tool_calls(_Calls(live, config.defaults.tool_trace_preview.to_limits())):
                        result = await ai_response(
                            turn,
                            paths,
                            config,
                            sinks=TurnSinks(persist_interrupted=False, prior_provider_calls=attempt.prior_calls),
                            on_update=live._prose,
                            resume=TurnResume(paused=resume, include_folded_tool_outputs=resume is None),
                        )
                except ResponsePausedForApproval as suspension:
                    state.openai_responses.discard(live.activity)
                    recovered = await _recover(row, config, paths)
                    pending = recovered.paused
                    assert pending is not None
                    await live.flush(pending.handover_after(paused.content if paused else None))
                    await ask_for_approvals(live, suspension.paused, config, paths)
                    attempt = attempt._replace(
                        cost=recovered.cost,
                        paused=pending,
                        zero_dispatch_roots=recovered.zero_dispatch_roots,
                    )
                else:
                    break
        record = result.completed.record if result.completed and not attempt.paused else None
        await live.flush(record.content if record else None)
        return _ending(result, attempt, config)

    async def _resume(  # noqa: C901, PLR0911, PLR0912 - ordered recovery outcomes
        self,
        live: LiveRun,
        row: ApiRun,
        config: Config | None,
    ) -> _Resumed | _Ending:
        # A cancel must not announce a restart the turn already announced.
        restart = row.state == "running" and row.restarts and row.last_event == live.row.last_event
        events = await self.store.events(row.id, 0, row.last_event) if restart or row.state == "waiting" else ()
        calls = recorded_calls(events)
        unknown = [{"call_id": start["call_id"], "tool": start["tool"]} for start, result in calls if result is None]
        if restart:
            await live.emit("restarted", {"unknown_calls": unknown})
        if config is None or not agent_is_offered(row.agent, config):
            return _Ending("failed", "Agent is no longer offered on /v1")
        prompt, metadata = row.input, {keys.MATRIX_SOURCE_EVENT_IDS_METADATA_KEY: [row.id]}
        if not (row.restarts or row.cancel_requested or row.state == "waiting"):
            return _Resumed(prompt, metadata)
        recovered = await _recover(row, config, self.paths)
        paused = recovered.paused
        zero_roots = recovered.zero_dispatch_roots

        def quote(record: RunRecord) -> BudgetQuote | None:
            return turn_budget_quote(record, config, completed=True, require_dated=True, zero_dispatch_roots=zero_roots)

        if row.cancel_requested:
            budget = None
            # A running cancellation may have dispatched beyond its last saved record.
            if row.state == "waiting" and paused is not None:
                request = next((event for event in reversed(events) if event.kind == "approval_requested"), None)
                if request is not None and request.data["approval_id"] in pending_approval_ids(paused):
                    budget = quote(paused)
            return _Ending("cancelled", cost=recovered.cost, budget_cost=budget)
        last = next((event.kind for event in reversed(events) if event.kind != "restarted"), None)
        # Any later event means the approved calls may have started, so their answers no longer apply.
        ids = tuple(pending_approval_ids(paused)) if paused else ()
        if paused and not (
            last in {"approval_requested", "approval_decided"}
            and ids
            and len(await self.store.approval_answers(row.id, ids)) == len(ids)
        ):
            recovered, paused = await _recover(row, config, self.paths, paused), None
        if row.state == "waiting" and paused is None:
            return _Ending("failed", "Could not recover the run's approval pause", cost=recovered.cost)
        if paused is None and recovered.answer is not None:
            text, after, completed = recovered.answer
            text = storable_run_text(text).strip()
            for event in events:
                if event.number > after and event.kind == "message":
                    text = text.removeprefix(event.data["text"].strip()).lstrip()
            if text:
                await live.emit("message", {"text": text})
            if completed:
                record = recovered.record
                budget = None
                if record.status is RunStatus.completed and record.content is not None:
                    budget = quote(record)
                return _Ending("completed", cost=recovered.cost, budget_cost=budget)
        if row.idle_restarts > 5:
            return _Ending("failed", error="Stopped after 5 restarts in which no call finished", cost=recovered.cost)
        if paused:
            return _Resumed(prompt, metadata, recovered.cost, paused=paused, zero_dispatch_roots=zero_roots)
        identity = api_execution_identity(row.agent, row.requester_id, row.session_id, self.paths)
        prompt, carry = await detached_run.continuation(
            recovered.run,
            prompt,
            _recorded_trace(calls),
            identity,
            config,
            self.paths,
        )
        metadata.update(carry)
        return _Resumed(
            prompt,
            metadata,
            recovered.cost,
            model_calls=recovered.run.attempt.model_calls,
            prior_calls=recovered.prior_calls,
            zero_dispatch_roots=zero_roots,
        )
