"""Python SDK for durable workflows, background scripts, and inline tool calls.

Uses only the standard library and MindRoom's lightweight clients.
In a durable workflow, MindRoom calls `main(args)` and saves the run's nodes.
In a background script or `mindroom-agent python`, tool calls are not saved as workflow nodes.
"""

from __future__ import annotations

import base64
import difflib
import functools
import hashlib
import json
import math
import os
import sys
import threading
import traceback
import types
import urllib.parse
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import suppress
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Never, Self, TypedDict, Unpack, cast, overload

from mindroom.script_runs.launch_contract import (
    ENTRY_ENV,
    RUN_ID_ENV,
    WORKFLOW_FINISH_ACK_LOST_EXIT_CODE,
    WORKFLOW_GATEWAY_UNREACHABLE_EXIT_CODE,
    WORKFLOW_INITIAL_CONTINUATION,
    WORKFLOW_SUPERSEDED_EXIT_CODE,
)
from mindroom.script_runs.transport import (
    GatewayDecodeError,
    GatewayHTTPError,
    GatewayRetryBudget,
    GatewayTransportError,
    ScriptGatewayTransport,
    warn_gateway_retry,
)
from mindroom.script_sdk import MindRoomToolCallError, MindRoomTools

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence
    from contextlib import AbstractContextManager
    from typing import Any

    from mindroom.agent_cli.workflow_bridge import CallRecorder, CliBackend

__all__ = [
    "AgentError",
    "AgentResult",
    "PartialFailure",
    "Session",
    "ShellResult",
    "ToolError",
    "WorkflowError",
    "agent",
    "ask_user",
    "describe_tool",
    "foreach",
    "inbox",
    "list_tools",
    "log",
    "now",
    "parallel",
    "phase",
    "random",
    "record_inline_calls",
    "run",
    "run_workflow",
    "search_tools",
    "send",
    "shell",
    "sleep",
    "sleep_until",
    "spawn",
    "state",
    "status",
    "tool",
]

_CLI_TOKEN_ENV = "MINDROOM_AGENT_CLI_TOKEN"  # noqa: S105 - environment variable name
_NODE_WAIT_SECONDS = 25
_HTTP_TIMEOUT_SECONDS = 40.0
_INITIAL_HANDSHAKE_GRACE_SECONDS = 40.0
_INITIAL_HANDSHAKE_PROBE_TIMEOUT_SECONDS = 10.0
_MAX_SERVER_FAULTS = 5
_ERROR_BYTES = 4096
_SETTLED_STATES = frozenset({"completed", "failed", "cancelled", "indeterminate"})
_OPTION_ALIASES = {
    "prompt": "task",
    "agent": "agent_name",
    "system": "system_prompt",
    "mindroom_output_path": "output_path",
}
_MODULE_LEVEL_CALL = "Call agent() inside main(args). MindRoom calls main; remove your own call."
_RAW_THREAD_CALL = (
    "Call agent() from main or inside foreach()/parallel(). "
    "Raw threads are not tracked, so resume could not match their calls."
)
_ROOT_MODULE = "__workflow__"
_NO_MAIN = "Define def main(args): and return the report. MindRoom calls it."
_BAD_OPTIONS = "options must be a list of strings, such as ['Yes', 'No']."
# How many lanes of one foreach() or parallel() run at once in the script; the run's own limit is the gateway's.
_MAX_ACTIVE_LANES = 256
_MAX_RUN_DEPTH = 8
# How many failures a PartialFailure names in its message; `errors` holds them all.
_MAX_NAMED_FAILURES = 5
_NOT_FUNCTIONS = (
    "parallel() takes functions. Write parallel([lambda: agent(a), lambda: agent(b)]) or use foreach(items, fn)."
)
_NOT_FUNCTIONS_INLINE = (
    "parallel() takes zero-arg callables. "
    "Write parallel([lambda: tool('a.x'), lambda: tool('b.y')]) or use foreach(items, fn)."
)
_SAME_LOOP_VARIABLE = (
    "These functions capture the same loop variable, so each would see its last value. "
    "Use foreach(prompts, lambda p: agent(p))."
)
_BAD_LIMIT = "max_concurrent must be a whole number of at least 1."


class WorkflowError(RuntimeError):
    """Base error; `kind` governs replay safety and the message says what to do next.

    `cause` is optional diagnostic metadata: `"timeout"` on an indeterminate agent call explains why it stopped.
    With `kind == "indeterminate"`, always check for side effects before retrying, regardless of `cause`.
    """

    def __init__(self, message: str, *, kind: str = "failed", cause: str | None = None) -> None:
        super().__init__(message)
        self.kind = kind
        self.cause = cause


class _SavedSourceMissingError(WorkflowError):
    """A lookup missed without consuming a call key, even in validation."""


class AgentError(WorkflowError):
    """kind: failed | cancelled | skipped | denied | timeout | schema | refused | interrupted | indeterminate."""

    _recorded_skip = False


class ToolError(WorkflowError):
    """Tool failures include failed, denied, cancelled, unavailable, and result_unavailable.

    For indeterminate calls, check their effects before retrying.
    Inline `call_id` and `status`, when known, describe the call, not result delivery.
    """

    def __init__(
        self,
        message: str,
        *,
        kind: str = "failed",
        cause: str | None = None,
        call_id: str | None = None,
        status: str | None = None,
    ) -> None:
        super().__init__(message, kind=kind, cause=cause)
        self.call_id = call_id
        self.status = status


class PartialFailure(WorkflowError):  # noqa: N818 - the name the workflow's author catches.
    """Some calls of a foreach() or parallel() failed.

    `ok` is a list of succeeded results in input order.
    `results` is a list in input order with None at failed positions. None can also be a real result, so check
    `i in e.errors`. `errors` is a `dict[int, BaseException]` keyed by 0-based position for failures only;
    iterate `for i, exc in e.errors.items()`, not `zip(e.items, e.errors)`.
    `items` is the original foreach() input list in input order, retaining the original items at failed positions,
    or None for parallel().
    """

    _skipped_group: str | None = None

    def __init__(self, results: list[object], errors: dict[int, BaseException], items: list[object] | None) -> None:
        named = [f"[{position}] {_describe(errors[position])}" for position in sorted(errors)[:_MAX_NAMED_FAILURES]]
        more = len(errors) - len(named)
        listed = "; ".join(named) + (f"; and {more} more" if more else "")
        super().__init__(f"{len(errors)} of {len(results)} calls failed: {listed}", kind="partial")
        self.results, self.errors, self.items = results, errors, items
        self.ok = [result for position, result in enumerate(results) if position not in errors]


def _describe(error: BaseException) -> str:
    kind = f"({error.kind})" if isinstance(error, WorkflowError) else ""
    return f"{type(error).__name__}{kind}: {error}"


@dataclass(frozen=True, slots=True)
class AgentResult:
    """An agent answer and its persisted stop reason, if one was recorded for the call."""

    answer: object
    stop_reason: str | None = None


@dataclass(frozen=True, slots=True)
class ShellResult:
    """How a `shell()` command ended: `ok` is `exit_code == 0`; `exit_code` is the integer exit status.

    `output` is combined formatted text (last 50 KiB per stream, subject to tailing): stdout then `Stderr:` on
    exit 0; `Exit code N` then `Output:`/`Stderr:` on non-zero exit; `Stopped after Ns.` followed by any output
    sections on timeout. Empty streams are omitted and tail notices may appear.
    """

    ok: bool
    exit_code: int
    output: str


@dataclass(slots=True)
class _Lane:
    """One sequence of calls whose keys count up, so a resumed run matches each call to its saved node."""

    path: str
    next_index: int = 0
    phase: str | None = None
    branch_label: str | None = None


class _GatewayExit(SystemExit):
    """The gateway stopped the entire attempt, not just an SDK lane or a candidate."""


class _Rejected(SystemExit):
    """Cancel the candidate's lanes and restore the parked original."""


class _HandedOff(BaseException):
    """Unwind the old continuation under its original, now fenced revision."""


@dataclass(slots=True)
class _Continuation:
    revision: str | None
    filename: str
    args: object
    decision: Future[bool] | None = None
    successor: _Continuation | None = None
    outcome: Future[None] = field(default_factory=Future)

    @property
    def validating(self) -> bool:
        return self.decision is not None and not self.decision.done()

    @property
    def header(self) -> str:
        return f"v:{self.revision}" if self.validating else self.revision or WORKFLOW_INITIAL_CONTINUATION


class _Local(threading.local):
    lane: _Lane | None = None
    continuation: _Continuation | None = None
    # The enclosing fan-out whose admission place this thread holds, given up while its call waits.
    lanes: _Lanes | None = None
    parked: bool = False
    loading: bool = False


_local = _Local()
_lanes_cond = threading.Condition()


def _has_script_entry(entry: str) -> bool:
    return bool(os.environ.get(RUN_ID_ENV)) and os.environ.get(ENTRY_ENV) == entry


def _durable_mode() -> bool:
    return _local.lane is not None or _local.loading or _has_script_entry("workflow")


def _require_durable(function: str) -> None:
    if not _durable_mode():
        msg = f"{function}() is only available inside durable workflows (use the workflow tool)."
        raise WorkflowError(msg)


def _current_lane(function: str | None = None) -> _Lane:
    if function is not None:
        _require_durable(function)
    lane = _local.lane
    if lane is None:
        on_main_thread = _local.loading or threading.current_thread() is threading.main_thread()
        raise WorkflowError(_MODULE_LEVEL_CALL if on_main_thread else _RAW_THREAD_CALL)
    return lane


def _next_key() -> str:
    lane = _current_lane()
    index, lane.next_index = lane.next_index, lane.next_index + 1
    return f"{lane.path}@{index}"


class _Gateway:
    """Blocking client of the attempt's workflow routes on the script gateway."""

    def __init__(self) -> None:
        self._transport = ScriptGatewayTransport(timeout_seconds=_HTTP_TIMEOUT_SECONDS)
        self._prefix = f"workflow/{urllib.parse.quote(self._transport.run_id, safe='')}"
        self._retry_lock = threading.Lock()
        self.supports_skip_cut = False
        self._stopped = threading.Event()
        self._exit_code: int | None = None
        # A successful reply in one lane needn't end another lane's failure streak.
        self._next_warning_at = -math.inf

    def _request(
        self,
        method: str,
        route: str,
        body: dict[str, object] | None = None,
        *,
        headers: dict[str, str] | None = None,
        wait: int | None = None,
        initial_handshake: bool = False,
    ) -> object:
        headers = {} if headers is None else headers
        continuation = _local.continuation
        faults = 0
        diagnosis: str | None = None
        retry = (
            GatewayRetryBudget(grace_seconds=_INITIAL_HANDSHAKE_GRACE_SECONDS)
            if initial_handshake
            else GatewayRetryBudget()
        )
        probe_timeout = _INITIAL_HANDSHAKE_PROBE_TIMEOUT_SECONDS if initial_handshake else _HTTP_TIMEOUT_SECONDS
        while True:
            with self._retry_lock:
                self._raise_if_stopped()
                if (remaining := retry.remaining) <= 0:
                    self._stop(route, diagnosis or "reconnect deadline elapsed", initial_handshake=initial_handshake)
            healthy = diagnosis is None and remaining >= _HTTP_TIMEOUT_SECONDS
            poll = "" if wait is None else f"?wait={wait if healthy else 0}"
            headers.update({} if continuation is None else {"X-Workflow-Continuation": continuation.header})
            try:
                result = self._transport.request_json(
                    method,
                    f"{self._prefix}/{route}{poll}",
                    body,
                    headers=headers,
                    timeout_seconds=min(probe_timeout, remaining),
                )
            except GatewayHTTPError as exc:
                if self._handoff(exc, continuation):
                    # Time spent validating is working time, not a lost gateway connection.
                    retry = GatewayRetryBudget()
                    diagnosis = None
                    faults = 0
                    continue
                # A disconnect can leave the status intact but lose the control reply. Repeat the boundary.
                unreadable_control = exc.status == 412 and continuation is not None
                # A plain 500 that repeats is a fault of MindRoom, not a restart; other 5xx are retryable.
                faults = faults + 1 if exc.status == 500 else 0
                if (exc.status < 500 and not unreadable_control) or faults > _MAX_SERVER_FAULTS:
                    self._raise_refusal(_refusal(exc, route=route), route)
                diagnosis = (
                    "Unreadable workflow amendment response (HTTP 412)" if unreadable_control else f"HTTP {exc.status}"
                )
            except GatewayTransportError as exc:
                faults = 0
                diagnosis = str(exc)
            except GatewayDecodeError:
                self._raise_refusal(WorkflowError("MindRoom returned an invalid JSON response."), route)
            else:
                with self._retry_lock:
                    self._raise_if_stopped()
                return result
            # A restarting gateway looks like this; the node's outcome is saved there, so asking again is safe.
            with self._retry_lock:
                self._raise_if_stopped()
                if retry.remaining <= 0:
                    self._stop(route, diagnosis, initial_handshake=initial_handshake)
                self._next_warning_at = warn_gateway_retry(diagnosis, self._next_warning_at)
            retry.pause(self._stopped.wait)

    def _raise_refusal(self, error: BaseException, route: str) -> Never:
        if route != "finish" and isinstance(error, WorkflowError) and not isinstance(error, _SavedSourceMissingError):
            self._reject_unreadable()
        raise error from None

    def _reject_unreadable(self) -> None:
        """Reject before user code can catch a final retrieval error; a recorded failure is not a read error."""
        if (active := _local.continuation) is not None and active.validating:
            with suppress(WorkflowError):
                self.finish(error="Candidate could not read an original outcome.")
            # No rejection acknowledgement: stop rather than letting the candidate proceed.
            with self._retry_lock:
                self._stop("finish", "could not acknowledge validation rejection", initial_handshake=False)

    def _handoff(self, exc: GatewayHTTPError, continuation: _Continuation | None) -> bool:
        if exc.status != 412 or continuation is None:
            return False
        match (exc.payload or {}).get("detail"):
            case {"amendment": "offer", "revision": str(revision), "source": str(source)}:
                _validate_amendment(self, continuation, revision, source)
            case {"amendment": "applied"} if continuation.decision is not None:
                continuation.decision.set_result(True)
            case {"amendment": "rejected"}:
                raise _Rejected
            case _:
                return False
        return True

    def _raise_if_stopped(self) -> None:
        if (code := self._exit_code) is not None:
            raise _GatewayExit(code)

    def _stop(self, route: str, diagnosis: str, *, initial_handshake: bool) -> Never:
        """Fence all lanes and report the terminal failure once, under the retry lock."""
        self._exit_code = (
            WORKFLOW_FINISH_ACK_LOST_EXIT_CODE if route == "finish" else WORKFLOW_GATEWAY_UNREACHABLE_EXIT_CODE
        )
        self._stopped.set()
        message = (
            "Initial workflow gateway handshake timed out"
            if initial_handshake
            else "Script gateway reconnect deadline exhausted"
        )
        terminal = f"{message}: {diagnosis}"
        print(terminal, file=sys.stderr, flush=True)
        # Also end stdout with this diagnostic, even if user code left an unfinished line there.
        print(f"\n{terminal}", flush=True)
        raise _GatewayExit(self._exit_code)

    def run_info(self, *, fresh_attempt: bool = False) -> dict[str, object]:
        response = self._request("GET", "run", headers={"X-Workflow-Skip-Cut": "true"}, initial_handshake=fresh_attempt)
        info = cast("dict[str, object]", response)
        self.supports_skip_cut = info.get("skip_cut") is True
        return info

    def source(self, name: str, *, key: str) -> bytes:
        route = f"sources/{urllib.parse.quote(name, safe='')}?{urllib.parse.urlencode({'key': key})}"
        payload = cast("dict[str, object]", self._request("GET", route))
        try:
            raw = base64.b64decode(str(payload["source_b64"]), validate=True)
            sha256 = str(payload["sha256"])
            if hashlib.sha256(raw).hexdigest() == sha256:
                return raw
        except (KeyError, TypeError, ValueError):
            pass
        self._reject_unreadable()
        msg = f"Saved workflow '{name}' failed digest check."
        raise WorkflowError(msg)

    def submit(self, key: str, kind: str, args: dict[str, object], meta: dict[str, object]) -> dict[str, object]:
        body: dict[str, object] = {"key": key, "kind": kind, "args": args, "meta": meta}
        return cast("dict[str, object]", self._request("POST", "nodes", body))

    def poll(self, node_id: str, *, state: str | None = None) -> dict[str, object]:
        """Return the node's receipt, held by the gateway until the node changes or the wait is over."""
        route = f"nodes/{urllib.parse.quote(node_id, safe='')}"
        headers = None if state is None else {"X-Workflow-State": state}
        return cast("dict[str, object]", self._request("GET", route, headers=headers, wait=_NODE_WAIT_SECONDS))

    def result(self, node_id: str) -> object:
        return self._request("GET", f"results/{urllib.parse.quote(node_id, safe='')}")

    def log(self, text: str) -> None:
        self._request("POST", "log", {"text": text})

    def status(self, text: str | None) -> None:
        self._request("POST", "status", {"text": text})

    def finish(self, *, result: object = None, error: str | None = None, skipped_group: str | None = None) -> None:
        body: dict[str, object] = {"result": result} if error is None else {"error": error}
        if skipped_group is not None:
            body["skipped_group"] = skipped_group
        self._request("POST", "finish", body)


def _refusal(exc: GatewayHTTPError, *, route: str) -> BaseException:
    """Turn a refusal into what the script should see; a superseded attempt must stop acting."""
    if exc.status == 409:
        return _GatewayExit(WORKFLOW_SUPERSEDED_EXIT_CODE)
    details = exc.payload or {}
    if exc.status == 404 and (route == "nodes" or route.startswith("sources/")):
        match details.get("detail"):
            case {"source": "unpinned-missing", "message": str(message)}:
                return _SavedSourceMissingError(message)
    if exc.status == 413:
        raw_size = details.get("bytes")
        size = raw_size if isinstance(raw_size, int) and not isinstance(raw_size, bool) else exc.sent_bytes
        raw_limit = details.get("limit")
        if isinstance(raw_limit, int) and raw_limit > 0:
            limit = f"{raw_limit // (1024 * 1024)} MiB" if raw_limit % (1024 * 1024) == 0 else f"{raw_limit:,} bytes"
        else:
            limit = "1 MiB"
        if route == "finish":
            return WorkflowError(
                f"Report is {size:,} bytes, limit {limit}. Write the full output to a workspace file and return a summary or the path.",
            )
        return WorkflowError(
            f"Request is {size:,} bytes, limit {limit}. Write the inputs to a workspace file and pass the path.",
        )
    return WorkflowError(f"MindRoom refused the request ({exc.status}): {exc.detail or exc.reason}")


@functools.cache
def _gateway() -> _Gateway:
    return _Gateway()


def _call(
    kind: str,
    args: dict[str, object],
    *,
    key: str | None = None,
    label: str | None = None,
    name: str | None = None,
    cached: bool = True,
    timeout: float | None = None,
    include_stop_reason: bool = False,
) -> object:
    """Run one node: submit it under *key* or the lane's next key, wait until it settles, return its result or raise."""
    lane = _current_lane()
    meta = {"cached": cached, "phase": lane.phase, "label": label, "name": name, "timeout": timeout}
    gateway = _gateway()
    node_key = _next_key() if key is None else key
    receipt = gateway.submit(node_key, kind, args, {k: value for k, value in meta.items() if value is not None})
    node_id = str(receipt["id"])
    # A waiting call is no active lane of its fan-out: the next lane starts in its place,
    # and the call takes a place again before it goes on.
    owner, waiting = _local.lanes, False
    while receipt["state"] not in _SETTLED_STATES or waiting:
        if owner is not None and waiting != (receipt["state"] == "waiting"):
            waiting = not waiting
            _local.parked = waiting
            (owner.park if waiting else owner.unpark)()
        if receipt["state"] not in _SETTLED_STATES:
            receipt = gateway.poll(node_id, state=str(receipt["state"]))
    if receipt["state"] == "completed":
        result = gateway.result(node_id) if receipt.get("result_ref") else receipt.get("result")
        if kind in {"agent", "turn"} and "schema" not in args:
            result = str(result)
        if include_stop_reason:
            raw = receipt.get("stop_reason")
            return AgentResult(answer=result, stop_reason=raw if isinstance(raw, str) and raw else None)
        return result
    errs = {"agent": AgentError, "turn": AgentError, "session": AgentError, "tool": ToolError}
    raise _failure(receipt, errs.get(kind, WorkflowError))


def _failure(receipt: dict[str, object], error_type: type[WorkflowError]) -> WorkflowError:
    """Return what a call whose node ended without a result raises: its message, and its kind to branch on."""
    details = cast("dict[str, object]", receipt.get("error") or {})
    message = str(details.get("message") or f"The call ended {receipt['state']}.")
    raw_cause = details.get("cause")
    error = error_type(
        message,
        kind=str(details.get("kind") or receipt["state"]),
        cause=raw_cause if isinstance(raw_cause, str) and raw_cause else None,
    )
    if isinstance(error, AgentError) and error.kind == "skipped":
        error._recorded_skip = True
    return error


def _check_options(function: str, given: Iterable[str], allowed: frozenset[str]) -> None:
    """Refuse an option *function* does not take, naming the one the caller most likely meant."""
    for option in given:
        if option in allowed:
            continue
        alias = _OPTION_ALIASES.get(option)
        guesses = [alias] if alias in allowed else difflib.get_close_matches(option, sorted(allowed), n=1)
        hint = f" Did you mean {guesses[0]}?" if guesses else ""
        msg = f"{function}() has no option '{option}'.{hint}"
        raise WorkflowError(msg)


def _check_include_stop_reason(include_stop_reason: bool) -> None:
    """Reject non-bool flags before starting a node or consuming a session turn."""
    if not isinstance(include_stop_reason, bool):
        msg = "include_stop_reason must be a bool."
        raise WorkflowError(msg)


class _AgentCallOptions(TypedDict, total=False):
    """Optional agent keywords shared by the overloads."""

    agent_name: str | None
    title: str | None
    name: str | None
    model: str | None
    system_prompt: str | None
    schema: object
    tools: list[str] | None
    skills: list[str] | None
    knowledge: list[str] | None
    profile: str | None
    minimal: bool
    timeout: float | None
    max_cost_usd: float | None
    output_path: str | None
    dedicated_worker: bool | None
    resource_profile: str | None
    sandbox: bool | None
    mount_dir: str | None
    mount_read_only: bool | None


@overload
def agent(task: str, *, include_stop_reason: Literal[True], **options: Unpack[_AgentCallOptions]) -> AgentResult: ...


@overload
def agent(task: str, *, include_stop_reason: bool = False, **options: Unpack[_AgentCallOptions]) -> object: ...


def agent(
    task: str,
    *,
    agent_name: str | None = None,
    title: str | None = None,
    name: str | None = None,
    model: str | None = None,
    system_prompt: str | None = None,
    schema: object = None,
    tools: list[str] | None = None,
    skills: list[str] | None = None,
    knowledge: list[str] | None = None,
    profile: str | None = None,
    minimal: bool = False,
    timeout: float | None = None,
    max_cost_usd: float | None = None,
    output_path: str | None = None,
    dedicated_worker: bool | None = None,
    resource_profile: str | None = None,
    sandbox: bool | None = None,
    mount_dir: str | None = None,
    mount_read_only: bool | None = None,
    include_stop_reason: bool = False,
    **unknown: object,
) -> object:
    """Give a fresh agent the `task` and return its answer.

    Returns text, or parsed JSON matching `schema` (a JSON Schema dict).
    With `include_stop_reason=True`, returns an `AgentResult` containing the answer and persisted stop reason.
    With `schema` the agent is asked again, up to 5 turns, until its answer matches; then AgentError(kind="schema"),
    or kind "indeterminate" when one of its turns started a tool call. `schema` excludes `output_path`.
    The agent is a fresh copy of the workflow's owner with its tools, unless `agent_name` selects another agent.
    `system_prompt`, `tools`, `skills`, `knowledge` or `profile` (a `subagents/<profile>.md` file) shape the copy.
    `model` is a configured model name, optionally with a reasoning level (`name@level`).
    `max_cost_usd` limits known spend for the node, including schema retries and any subagents.
    `title` labels the node; `name` is its peer address and fallback label. Neither selects an agent.
    `output_path` also writes the returned answer to that caller-workspace file on the primary;
    `dedicated_worker`, `resource_profile`, `sandbox`, `mount_dir`, and `mount_read_only` match run_subagent.
    Raises AgentError when the turn fails, is cancelled, is denied, or times out after `timeout` seconds.
    """
    _check_options("agent", unknown, _AGENT_OPTIONS)
    lane = _current_lane("agent")
    call = {"prompt": str(task), **_agent_options(locals(), named=True)}
    label = (_clean_label(str(title)) if title is not None else None) or (lane.branch_label if name is None else None)
    if schema is not None:
        call["schema"] = schema
    _check_include_stop_reason(include_stop_reason)
    return _call("agent", call, label=label, name=name, timeout=timeout, include_stop_reason=include_stop_reason)


_SHARED_OPTIONS = (
    "agent_name",
    "model",
    "system_prompt",
    "tools",
    "skills",
    "knowledge",
    "profile",
    "minimal",
    "max_cost_usd",
    "output_path",
    "dedicated_worker",
    "resource_profile",
    "sandbox",
    "mount_dir",
    "mount_read_only",
)

_SPAWN_OPTIONS = frozenset((*_SHARED_OPTIONS, "name"))
_AGENT_OPTIONS = _SPAWN_OPTIONS | {"task", "title", "schema", "timeout", "include_stop_reason"}
_WIRE_OPTION_NAMES = {"agent_name": "agent", "system_prompt": "system"}


def _agent_options(
    values: dict[str, object],
    *,
    named: bool = False,
) -> dict[str, object]:
    """Return the non-default wire options from *values*; empty lists are kept.

    Existing defaults (`minimal=False`, lone `dedicated_worker=False`, lone `sandbox=False`/`mount_read_only=False`)
    are omitted so replay digests stay unchanged, while contradictory combinations (such as
    `dedicated_worker=False, sandbox=True` or `sandbox=False, mount_dir="repo"`) travel to the engine and are refused.
    """
    keys = (*_SHARED_OPTIONS, "name") if named else _SHARED_OPTIONS
    has_mount = values.get("mount_dir") is not None
    keep_false = {
        "minimal": False,
        "dedicated_worker": any(
            values.get(opt) is not None for opt in ("resource_profile", "sandbox", "mount_dir", "mount_read_only")
        ),
        "sandbox": has_mount or values.get("mount_read_only") is True or values.get("dedicated_worker") is True,
        "mount_read_only": has_mount or values.get("sandbox") is True,
    }
    out: dict[str, object] = {}
    for key in keys:
        value = values[key]
        if value is not None and (value is not False or keep_false.get(key, True)):
            out[_WIRE_OPTION_NAMES.get(key, key)] = value
    return out


class Session:
    """An agent that keeps its conversation across `ask()` turns."""

    def __init__(self, key: str, name: str) -> None:
        self._key, self._name, self._turn, self._lock = key, name, 0, threading.Lock()

    def fork(self, name: str | None = None) -> Session:
        """Branch at the current settled turn without running the agent or copying its output path."""
        _current_lane("fork")
        key = _next_key()
        label = f"{self._name}-fork-{key}" if name is None else str(name)
        with self._lock:
            _call("session", {"fork": self._key, "turn": self._turn, "name": label}, key=key, name=label)
        return Session(key, label)

    @overload
    def ask(
        self,
        message: str,
        *,
        schema: object = None,
        timeout: float | None = None,
        include_stop_reason: Literal[True],
    ) -> AgentResult: ...

    @overload
    def ask(
        self,
        message: str,
        *,
        schema: object = None,
        timeout: float | None = None,
        include_stop_reason: bool = False,
    ) -> object: ...

    def ask(
        self,
        message: str,
        *,
        schema: object = None,
        timeout: float | None = None,
        include_stop_reason: bool = False,
    ) -> object:
        """Send the next message and return its answer, or an `AgentResult` with `include_stop_reason=True`."""
        _current_lane()
        _check_include_stop_reason(include_stop_reason)
        with self._lock:
            self._turn += 1
            turn = self._turn
        call: dict[str, object] = {"session": self._key, "turn": turn, "message": str(message)}
        if schema is not None:
            call["schema"] = schema
        return _call("turn", call, name=self._name, timeout=timeout, include_stop_reason=include_stop_reason)


def spawn(
    name: str,
    *,
    agent_name: str | None = None,
    model: str | None = None,
    system_prompt: str | None = None,
    tools: list[str] | None = None,
    skills: list[str] | None = None,
    knowledge: list[str] | None = None,
    profile: str | None = None,
    minimal: bool = False,
    max_cost_usd: float | None = None,
    output_path: str | None = None,
    dedicated_worker: bool | None = None,
    resource_profile: str | None = None,
    sandbox: bool | None = None,
    mount_dir: str | None = None,
    mount_read_only: bool | None = None,
    **unknown: object,
) -> Session:
    """Create a session that remembers its conversation across `ask()` turns.

    `name` is the session's peer address and label. The agent, persona, output and worker options
    match `agent()`; `max_cost_usd` applies to each `ask()` node. Supply the message, schema and timeout to each turn.
    """
    _check_options("spawn", unknown, _SPAWN_OPTIONS)
    _current_lane("spawn")
    given = _agent_options(locals())
    label, key = str(name), _next_key()
    _call("session", {"name": label, **given}, key=key, name=label)
    return Session(key, label)


def foreach(
    items: Iterable[object],
    fn: Callable[..., object],
    *,
    max_concurrent: int | None = None,
    name: str | None = None,
    item_label: Callable[[Any], object] | None = None,
) -> list[object]:
    """Call fn(item) for every item in parallel and return the results in item order.

    When calls fail, the others still finish, then PartialFailure is raised.
    Finished items are remembered by value, so adding or reordering items on resume reuses them.
    Items that are not JSON values are remembered by position. `name` labels the group in the run view.
    Items are not used as labels by default. `item_label` labels branches in durable runs only;
    return only safe display text because labels are visible in the room.
    """
    if item_label is not None and not callable(item_label):
        msg = "foreach() item_label must be callable."
        raise WorkflowError(msg)
    durable = _durable_mode()
    if durable:
        _current_lane()
    elif not callable(fn):
        msg = "foreach() takes a callable as its second argument."
        raise WorkflowError(msg)
    values = list(items)
    calls = [functools.partial(fn, item) for item in values]
    if not durable:
        return _inline_fan_out(calls, values, max_concurrent)
    seen: dict[str, int] = {}
    names = [_item_key(item, position, seen) for position, item in enumerate(values)]
    labels: list[str | None] = [None] * len(values)
    if item_label is not None:
        for position, item in enumerate(values):
            if (label := item_label(item)) is not None:
                labels[position] = _clean_label(str(label))
    return _fan_out("foreach", calls, names, values, max_concurrent, name=name, branch_labels=labels)


def parallel(
    fns: Iterable[Callable[[], object]] | Callable[[], object],
    *extra: Callable[[], object],
    max_concurrent: int | None = None,
    name: str | None = None,
) -> list[object]:
    """Run zero-arg callables from an iterable or as separate arguments (`parallel(fn1, fn2)`).

    Returns results in order or raises PartialFailure like foreach. `name` labels the group in the run view.
    """
    durable = _durable_mode()
    if durable:
        _current_lane()
    calls = _parallel_calls(fns, extra, _NOT_FUNCTIONS if durable else _NOT_FUNCTIONS_INLINE)
    captured: dict[tuple[object, ...], object] = {}
    for call in calls:
        # Two functions with one body, the very same variables and no value bound to either differ in nothing.
        cells, bound = getattr(call, "__closure__", None) or (), getattr(call, "__defaults__", None) or ()
        same = captured.setdefault((getattr(call, "__code__", None), *map(id, cells), None, *map(id, bound)), call)
        if cells and same is not call:
            raise WorkflowError(_SAME_LOOP_VARIABLE)
    if not durable:
        return _inline_fan_out(calls, None, max_concurrent)
    names = [f"p{position}" for position in range(len(calls))]
    labels = _parallel_branch_labels(calls)
    return _fan_out("parallel", calls, names, None, max_concurrent, name=name, branch_labels=labels)


def _parallel_calls(
    fns: Iterable[Callable[[], object]] | Callable[[], object],
    extra: tuple[Callable[[], object], ...],
    not_functions: str,
) -> list[Callable[[], object]]:
    if extra:
        if not callable(fns):
            raise WorkflowError(not_functions)
        calls = [fns, *extra]
    elif callable(fns):
        calls = [fns]
    elif isinstance(fns, (str, bytes, bytearray)):
        raise WorkflowError(not_functions)
    else:
        try:
            iterator = iter(fns)
        except TypeError:
            raise WorkflowError(not_functions) from None
        calls = list(iterator)
    if not all(callable(call) for call in calls):
        raise WorkflowError(not_functions)
    return calls


def _clean_label(value: str) -> str | None:
    return value.strip() or None


def _parallel_branch_labels(calls: Sequence[Callable[[], object]]) -> list[str | None]:
    labels: list[str | None] = []
    for call in calls:
        name = getattr(call, "__name__", None)
        label = name.lstrip("_").replace("_", " ") if isinstance(name, str) and name != "<lambda>" else ""
        labels.append(_clean_label(label))
    available = [label for label in labels if label is not None]
    return labels if len(available) == len(set(available)) else [None] * len(calls)


def _item_key(item: object, position: int, seen: dict[str, int]) -> str:
    """Return the name of a foreach item's lane: a hash of its JSON value, numbered from its second occurrence on.

    An item that is no JSON value is named by its *position*, so a resume matches it only while it stays there.
    """
    try:
        text = json.dumps(item, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError):
        return f"p{position}"
    name = hashlib.sha256(text.encode()).hexdigest()[:12]
    seen[name] = count = seen.get(name, 0) + 1
    return name if count == 1 else f"{name}#{count}"


def _validate_concurrency(max_concurrent: int | None) -> None:
    if max_concurrent is not None and (type(max_concurrent) is not int or max_concurrent < 1):
        raise WorkflowError(_BAD_LIMIT)


def _inline_fan_out(
    calls: Sequence[Callable[[], object]],
    items: list[object] | None,
    max_concurrent: int | None,
) -> list[object]:
    _validate_concurrency(max_concurrent)
    if not calls:
        return []
    results: list[object] = [None] * len(calls)
    errors: dict[int, BaseException] = {}
    with ThreadPoolExecutor(max_workers=min(len(calls), max_concurrent or 16, 32)) as pool:
        futures = [pool.submit(call) for call in calls]
        for position, future in enumerate(futures):
            try:
                results[position] = future.result()
            except Exception as exc:
                errors[position] = exc
    if errors:
        raise PartialFailure(results, errors, items)
    return results


def _fan_out(
    op: str,
    calls: Sequence[Callable[[], object]],
    names: Sequence[str],
    items: list[object] | None,
    max_concurrent: int | None,
    *,
    name: str | None,
    branch_labels: Sequence[str | None],
) -> list[object]:
    """Run *calls* each in a lane of its own, at most `max_concurrent` at a time, and return their results in order.

    The group node comes first and names every lane, so a resume sees which items came, went or moved. Every call
    ends before a failure is raised, as one PartialFailure. An attempt that MindRoom told to exit, as it does when
    the run was cancelled or moved on, is no failure of an item: it stops the fan-out and leaves it as it is.
    """
    _validate_concurrency(max_concurrent)
    lane, key = _current_lane(), _next_key()
    members = [f"{lane.path}/{key.rpartition('@')[2]}:{member}" for member in names]
    positional = items is not None and any(member.startswith("p") for member in names)
    args: dict[str, object] = {"op": op, "positional": True} if positional else {"op": op}
    group_label = str(name) if name is not None else lane.branch_label
    evidence = _stable_inputs(items) if items is not None else {}
    if max_concurrent is not None:
        evidence["max_concurrent"] = max_concurrent
    _submit_group(key, args, lane, members, label=group_label or None, evidence=evidence)
    if not calls:
        return []
    active = min(len(calls), max_concurrent or _MAX_ACTIVE_LANES, _MAX_ACTIVE_LANES)
    lanes = _Lanes(
        threading.Semaphore(active),
        [None] * len(calls),
        _local.lanes,
        len(calls),
        len(calls),
        continuation=_local.continuation,
    )
    threads: list[threading.Thread] = []
    try:
        for position, call in enumerate(calls):
            # Waits for a lane to end, or to wait for a person/peer, so 1,000 items are never 1,000 threads at work.
            lanes.places.acquire()
            if lanes.stopped:
                lanes.places.release()
                break
            with _lanes_cond:
                lanes.unstarted -= 1
                lanes.working += 1
            work = (position, call, _Lane(members[position], phase=lane.phase, branch_label=branch_labels[position]))
            threads.append(threading.Thread(target=lanes.run, args=work, daemon=True))
            threads[-1].start()
        for thread in threads:
            thread.join()
    finally:
        lanes.restore_parent()
    if lanes.stopped:
        raise lanes.stopped[0]
    if lanes.errors:
        failure = PartialFailure(lanes.results, lanes.errors, items)
        if all(_recorded_skip(error) for error in lanes.errors.values()):
            failure._skipped_group = key
        raise failure
    return lanes.results


def _recorded_skip(error: BaseException) -> bool:
    return (isinstance(error, AgentError) and error._recorded_skip) or (
        isinstance(error, PartialFailure) and error._skipped_group is not None
    )


@dataclass(slots=True)
class _Lanes:
    """The lanes of one fan-out while they run: the places they share, their results, and what failed or stopped it."""

    places: threading.Semaphore
    results: list[object]
    parent: _Lanes | None = None
    live: int = 0
    unstarted: int = 0
    working: int = 0
    continuation: _Continuation | None = None
    parent_state: str = "held"
    errors: dict[int, BaseException] = field(default_factory=dict)
    stopped: list[BaseException] = field(default_factory=list)

    def park(self, *, finished: bool = False, was_parked: bool = False) -> None:
        """Release this lane's place while waiting or ending; cascade to parent when all child lanes are parked."""
        if not was_parked:
            self.places.release()
        with _lanes_cond:
            self.working -= 0 if was_parked else 1
            self.live -= 1 if finished else 0
            idle = self.working == 0 and self.unstarted == 0 and self.live > 0
            cascade = bool(self.parent and self.parent_state == "held" and idle)
            if cascade:
                self.parent_state = "parked"
        if cascade and self.parent is not None:
            self.parent.park()

    def unpark(self) -> None:
        """Reacquire enclosing fan-out place (if cascaded) and then this fan-out's place before resuming."""
        self.restore_parent()
        self.places.acquire()
        with _lanes_cond:
            self.working += 1

    def restore_parent(self) -> None:
        """Reacquire the enclosing fan-out place if this fan-out parked it."""
        with _lanes_cond:
            while self.parent_state == "acquiring":
                _lanes_cond.wait()
            reacquire = self.parent is not None and self.parent_state == "parked"
            if reacquire:
                self.parent_state = "acquiring"
        if reacquire and self.parent is not None:
            self.parent.unpark()
            with _lanes_cond:
                self.parent_state = "held"
                _lanes_cond.notify_all()

    def run(self, position: int, call: Callable[[], object], lane: _Lane) -> None:
        """Run one call in *lane* on this thread, and keep its result or its failure under its position."""
        _local.lane, _local.lanes, _local.parked, _local.continuation = lane, self, False, self.continuation
        try:
            self.results[position] = call()
        except SystemExit as error:
            self.stopped.append(error)
        except BaseException as error:
            # Every other failure is the item's, a bug of the script included.
            self.errors[position] = error
            if not isinstance(error, (AgentError, ToolError, PartialFailure)):
                # No call of the lane shows this failure, so a node of its own does.
                report: dict[str, object] = {"type": type(error).__name__, "message": str(error)[:_ERROR_BYTES]}
                try:
                    _gateway().submit(_next_key(), "error", report, {"phase": lane.phase} if lane.phase else {})
                except SystemExit as stop:
                    self.stopped.append(stop)
        finally:
            was_parked, _local.parked = _local.parked, False
            self.park(finished=True, was_parked=was_parked)


def ask_user(question: str, options: list[str] | None = None) -> str:
    """Show the question in the thread and return the answer; only the calling branch waits.

    `options` is a list of strings; the answer is one of them. Without options the answer is free text.
    The question waits as long as it takes, across restarts.
    """
    _require_durable("ask_user")
    if options is not None and not (
        isinstance(options, list) and options and all(isinstance(option, str) and option.strip() for option in options)
    ):
        raise WorkflowError(_BAD_OPTIONS)
    return str(_call("ask", {"question": str(question), "options": options}))


def sleep(seconds: float) -> None:
    """Pause this branch for a duration, preserving its deadline across restarts."""
    _require_durable("sleep")
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not 0 <= seconds < math.inf:
        msg = "seconds must be a finite non-negative number."
        raise WorkflowError(msg)
    _call("sleep", {"seconds": seconds})


def sleep_until(when: str | datetime) -> None:
    """Pause this branch until an aware datetime or an ISO-8601 timestamp with a time zone.

    A moving deadline like `datetime.now(UTC) + ...` can rearm the timer on ordinary replay.
    During protected recovery, even with only a queued amendment, changing that deadline can stop the original script.
    Use `sleep(300)`, a fixed timestamp, or a deadline derived from the recorded workflow `now()`.
    """
    _require_durable("sleep_until")
    msg = "sleep_until() requires an ISO-8601 timestamp with a time zone."
    try:
        instant = datetime.fromisoformat(when) if isinstance(when, str) else when
        aware = isinstance(instant, datetime) and instant.utcoffset() is not None
    except (ValueError, OverflowError) as exc:
        raise WorkflowError(msg) from exc
    if not aware:
        raise WorkflowError(msg)
    _call("sleep", {"when": when.isoformat() if isinstance(when, datetime) else when})


def shell(
    command: str,
    *,
    timeout: int = 3600,
    tail: int = 2000,
    cached: bool = True,
    worker: str | None = None,
    resource_profile: str | None = None,
    sandbox: bool | None = None,
    mount_dir: str | None = None,
    mount_read_only: bool | None = None,
    workdir: str | None = None,
    name: str | None = None,
) -> ShellResult:
    """Run a command with the owner's shell tool; returns ShellResult(ok, exit_code, output) and never raises on a non-zero exit.

    See ShellResult for the combined stdout/stderr layout. To keep stderr out of successful output, redirect it
    in the command with `2>/tmp/err.log` or `2>/dev/null`. Redirect stdout to a file if you need more than the tail.
    With cached=False the command runs again on every resume.
    `workdir` changes only this command's starting directory, not the workspace.
    `name` labels the command in the run view and is ignored outside durable workflows.
    """
    extra = {
        key: value
        for key, value in (
            ("worker", worker),
            ("resource_profile", resource_profile),
            ("sandbox", sandbox),
            ("mount_dir", mount_dir),
            ("mount_read_only", mount_read_only),
            ("workdir", workdir),
        )
        if value is not None
    }
    arguments: dict[str, object] = {"args": command, "kill_after": timeout, "tail": tail, **extra}
    if _durable_mode():
        authored_name = str(name) if name is not None else None
        branch_label = _current_lane().branch_label if name is None else None
        label = f"{branch_label} · shell" if branch_label else authored_name
        result = _tool_call("shell", "run_shell_command", arguments, cached=cached, label=label, name=authored_name)
    else:
        # Attached code uses the explicit worker grant; detached scripts keep their existing shell wire format.
        function = (
            "run_worker_command" if worker is not None and not _has_script_entry("script") else "run_shell_command"
        )
        if worker is None:
            if (
                resource_profile is not None
                or mount_dir is not None
                or any(flag is not None and flag is not False for flag in (sandbox, mount_read_only))
            ):
                msg = "Shell placement options require a named worker; set worker too."
                raise ToolError(msg, kind="failed")
            # Explicit false defaults without a worker used to mean ordinary placement.
            arguments.pop("sandbox", None)
            arguments.pop("mount_read_only", None)
        result = tool("shell", function, cached=cached, **arguments)
    if isinstance(result, dict) and type(exit_code := result.get("exit_code")) is int and "output" in result:
        return ShellResult(ok=exit_code == 0, exit_code=exit_code, output=str(result["output"]))
    msg = "The shell call did not report a final exit status; it may have started or continued in the background."
    details = result.get("output") if isinstance(result, dict) else result
    if isinstance(details, str) and details:
        msg += "\n" + details.encode(errors="replace")[:_ERROR_BYTES].decode(errors="ignore")
    raise ToolError(msg, kind="indeterminate")


def tool(
    toolkit: str,
    function: str | None = None,
    tool_arguments: Mapping[str, object] | None = None,
    /,
    *,
    cached: bool = True,
    **arguments: object,
) -> object:
    """Call an owner's tool by `tool("fn", ...)`, `tool("kit.fn", ...)`, or `tool("kit", "fn", ...)`.

    Inline Python accepts a single-function toolkit name only when it does not also name a different function.
    Keyword `cached` controls durable replay and is ignored inline and in background scripts.
    Use the optional third positional mapping for a tool argument named `cached` in any mode.
    Other keys cannot be repeated in both the mapping and tool keywords.
    """
    mode = "durable" if _durable_mode() else "background" if _has_script_entry("script") else "inline"
    if tool_arguments is not None:
        if repeated := arguments.keys() & tool_arguments.keys():
            msg = f"tool() got duplicate tool arguments: {', '.join(sorted(repeated))}"
            raise TypeError(msg)
        arguments = {**tool_arguments, **arguments}
    if mode == "inline":
        return _inline_backend().tool(toolkit, function, arguments)
    if not isinstance(toolkit, str):
        msg = "tool() toolkit must be a string"
        raise TypeError(msg)
    owner: str | None = toolkit
    if function is None:
        kit, dot, fn = toolkit.rpartition(".")
        if not fn or (dot and not kit):
            msg = "tool() requires a nonempty function name or valid qualification outside inline Python"
            raise TypeError(msg)
        owner, function = kit or None, fn
    if mode == "durable":
        return _tool_call(owner, function, arguments, cached=cached)
    try:
        client = MindRoomTools(structured_shell=True)
    except RuntimeError as exc:
        raise ToolError(str(exc), kind="unavailable") from exc
    try:
        return client.call(owner, function, **arguments)
    except MindRoomToolCallError as exc:
        raise ToolError(str(exc), kind=_script_tool_error_kind(exc)) from exc


def _tool_call(
    toolkit: str | None,
    function: str,
    arguments: dict[str, object],
    *,
    cached: bool,
    label: str | None = None,
    name: str | None = None,
) -> object:
    # Keep the tool identity ahead of arguments in bounded request previews.
    request: dict[str, object] = {} if toolkit is None else {"toolkit": toolkit}
    request.update(function=function, arguments=arguments)
    return _call("tool", request, cached=cached, label=label, name=name)


def _script_tool_error_kind(exc: MindRoomToolCallError) -> str:
    if exc.state in {None, "indeterminate"}:
        return "indeterminate"
    refusal = exc.__cause__
    if isinstance(refusal, GatewayHTTPError) and refusal.status in {401, 403, 404}:
        return "unavailable"
    return {
        "approval_denied": "denied",
        "cancelled": "cancelled",
        "capability_revoked": "unavailable",
        "invalid_tool_result": "result_unavailable",
        "result_too_large": "result_unavailable",
    }.get(exc.kind, "failed")


def record_inline_calls() -> AbstractContextManager[CallRecorder]:
    """Install the call recorder for the inline CLI runner, not for durable scripts."""
    from mindroom.agent_cli.workflow_bridge import record_calls  # noqa: PLC0415 - Only inline runs install this.

    return record_calls()


def _inline_backend(*, discovery: bool = False) -> CliBackend:
    if discovery and (_durable_mode() or _has_script_entry("script")):
        msg = "Tool discovery helpers are only available in inline Python or CLI execution."
        raise WorkflowError(msg)
    if not os.environ.get(_CLI_TOKEN_ENV):
        msg = "Tool calls are unavailable in this environment (e.g. sandbox mode has no MindRoom tool bridge)."
        raise ToolError(msg, kind="unavailable")
    from mindroom.agent_cli.workflow_bridge import CliBackend  # noqa: PLC0415 - durable workflows never load the CLI.

    return CliBackend(ToolError)


def list_tools(toolkit: str | None = None, *, limit: int = 100) -> list[dict[str, object]]:
    """List up to limit tools in the inline/CLI catalog, optionally from just one toolkit."""
    return _inline_backend(discovery=True).list_tools(toolkit, limit=limit)


def search_tools(query: str, *, toolkit: str | None = None, limit: int = 20) -> list[dict[str, object]]:
    """Search the inline/CLI catalog by name or description (limit clamped to 100)."""
    return _inline_backend(discovery=True).search_tools(query, toolkit=toolkit, limit=limit)


def describe_tool(toolkit: str, function: str | None = None) -> dict[str, object] | list[dict[str, object]]:
    """Read one tool's description and schema, or all descriptors for a multi-function toolkit.

    Pass an exact function name, TOOLKIT.FUNCTION, or TOOLKIT with a separate function for one descriptor.
    A bare toolkit name takes precedence over a matching function name.
    """
    return _inline_backend(discovery=True).describe_tool(toolkit, function)


class _Phase:
    """What `phase()` returns, so `with phase(title):` ends the phase with its block."""

    def __init__(self, lane: _Lane, previous: str | None) -> None:
        self._lane = lane
        self._previous = previous

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self._lane.phase = self._previous


def phase(title: str) -> _Phase:
    """Group the calls that follow under `title` in the graph; also works as `with phase(title):`."""
    lane = _current_lane("phase")
    previous, lane.phase = lane.phase, str(title)
    return _Phase(lane, previous)


def log(text: str) -> None:
    """Show a progress line on the run."""
    _current_lane("log")
    _gateway().log(str(text))


def status(text: str | None) -> None:
    """Replace the run's live progress text, or clear it with None or an empty string."""
    _current_lane("status")
    normalized = None if text is None else str(text).strip() or None
    _gateway().status(normalized)


def now() -> datetime:
    """Return the current UTC time, remembered across resume."""
    _require_durable("now")
    return datetime.fromisoformat(str(_call("value", {"op": "now"})))


def random() -> float:
    """Return a random float in [0, 1), remembered across resume."""
    _require_durable("random")
    return float(cast("float", _call("value", {"op": "random"})))


def send(to: str, text: str) -> dict[str, object]:
    """Message an agent of this run by name; "*" reaches every agent that has not finished."""
    _current_lane("send")
    return cast("dict[str, object]", _call("send", {"to": str(to), "text": str(text)}))


def inbox(wait_seconds: float = 0) -> dict[str, object]:
    """Return only unread mail sent to "script" (advancing the cursor) as {messages, note?}; waits end on mail or after wait_seconds with note. Prefer short waits (10 to 30 s) in a bounded loop."""
    _current_lane("inbox")
    if isinstance(wait_seconds, bool) or not math.isfinite(wait := float(wait_seconds)) or wait < 0:
        msg = "wait_seconds must be a finite non-negative number."
        raise WorkflowError(msg)
    return cast("dict[str, object]", _call("inbox", {"wait_seconds": wait}))


class _VersionedState(TypedDict):
    found: bool
    value: object
    version: int


class state:  # noqa: N801 - public SDK namespace.
    """The run's shared values, also readable and writable by its agents."""

    @staticmethod
    def get(key: str, default: object = None) -> object:
        """Return the shared JSON value stored under *key* directly, or *default* when absent."""
        _current_lane("state")
        entry = cast("dict[str, object]", _call("state", {"op": "get", "key": str(key)}))
        return entry["value"] if entry.get("found") else default

    @staticmethod
    def get_versioned(key: str) -> _VersionedState:
        """Return {found, value, version}; an absent key has value None and version 0."""
        _current_lane("state")
        # A distinct call digest prevents replaying a historical state.get result that has no version.
        return cast("_VersionedState", _call("state", {"op": "get_versioned", "key": str(key)}))

    @staticmethod
    @overload
    def set(key: str, value: object, *, expected_version: None = None) -> None: ...

    @staticmethod
    @overload
    def set(key: str, value: object, *, expected_version: int) -> dict[str, object]: ...

    @staticmethod
    def set(key: str, value: object, *, expected_version: int | None = None) -> dict[str, object] | None:
        """Write a JSON value under *key* and return None when unconditional.

        With *expected_version*, create only if absent (0) or update only on a match (>0).
        Return {key, saved, version} on success or {key, saved: False, conflict: True, version} on conflict.
        On conflict, call state.get_versioned(key) again before retrying.
        """
        _current_lane("state")
        json.dumps(value, allow_nan=False)
        # A distinct operation makes older gateways reject CAS instead of writing unconditionally.
        args = {"op": "set" if expected_version is None else "set_versioned", "key": str(key), "value": value}
        if expected_version is not None:
            args["expected_version"] = expected_version
        result = _call("state", args)
        return None if expected_version is None else cast("dict[str, object]", result)


def _stable_inputs(value: object) -> dict[str, object]:
    """Record stable group inputs without imposing JSON serialization on ordinary Python values."""
    seen: set[int] = set()

    def encode(item: object) -> object:
        kind = type(item)
        if item is None or kind is bool or kind is int or kind is float or kind is str:
            return item
        if not (kind is list or kind is tuple or kind is dict) or id(item) in seen:
            raise TypeError
        seen.add(id(item))
        if type(item) is dict:
            return ["dict", [[encode(key), encode(value)] for key, value in item.items()]]
        return [kind.__name__, [encode(value) for value in cast("list[object] | tuple[object, ...]", item)]]

    try:
        stable = json.dumps(encode(value), separators=(",", ":"), allow_nan=False, ensure_ascii=False).encode()
    except (TypeError, ValueError, RecursionError):
        return {"opaque_inputs": True, "inputs": "ordered:opaque"}
    return {"inputs": "ordered:" + hashlib.sha256(stable).hexdigest()}


def _submit_group(
    key: str,
    args: dict[str, object],
    lane: _Lane,
    members: list[str],
    *,
    label: str | None = None,
    evidence: dict[str, object],
) -> None:
    meta: dict[str, object] = {
        "cached": True,
        "phase": lane.phase,
        "members": members,
        "label": label,
        **evidence,
    }
    group = _gateway().submit(
        key,
        "group",
        args,
        {field_name: value for field_name, value in meta.items() if value is not None},
    )
    if args.get("op") == "run":
        lane.next_index += 1
    if group["state"] != "completed":
        # The key holds a call that may have run, which no lane of a group there may run again unasked.
        raise _failure(group, ToolError)


def _load_main(raw: bytes, filename: str, module_name: str) -> Callable[[object], object]:
    """Execute *raw* as *module_name* with `__file__ = filename`, no active lane, and return its `main`."""
    module = types.ModuleType(module_name)
    module.__file__ = filename
    sys.modules[module_name] = module
    _local.lane = None
    _local.loading = True
    try:
        # No lane exists while the module body runs, so an SDK call there fails before it submits a node.
        exec(compile(raw, filename, "exec"), module.__dict__)  # noqa: S102
    finally:
        _local.loading = False
    main = module.__dict__.get("main")
    if not callable(main):
        raise WorkflowError(_NO_MAIN)
    return main


def run(name: str, args: object = None) -> object:
    """Run the saved workflow `workflows/<name>.py` inside this run and return what its main(args) returns."""
    lane = _current_lane("run")
    if lane.path.count(":run") >= _MAX_RUN_DEPTH:
        msg = f"Nested run() depth limit ({_MAX_RUN_DEPTH}) exceeded."
        raise WorkflowError(msg)
    key = f"{lane.path}@{lane.next_index}"
    child_path = f"{lane.path}/{key.rpartition('@')[2]}:run"
    _submit_group(
        key,
        {"op": "run", "name": name},
        lane,
        [child_path],
        evidence=_stable_inputs(args),
    )
    raw = _gateway().source(name, key=key)
    module_name = f"__workflow_run_{name}_{child_path}__"
    saved_lane = _local.lane
    try:
        main = _load_main(raw, f"workflows/{name}.py", module_name)
        _local.lane = _Lane(child_path, phase=lane.phase)
        return main(args)
    finally:
        _local.lane = saved_lane
        sys.modules.pop(module_name, None)


def _execute_main(gateway: _Gateway, read_source: Callable[[], bytes], script: _Continuation) -> None:
    """Load pristine arguments and a root lane bound to this continuation, including during cleanup."""
    previous, _local.continuation = _local.continuation, script
    try:
        main = _load_main(read_source(), script.filename, _ROOT_MODULE)
        _local.lane = _Lane("")
        try:
            result = main(deepcopy(script.args))
        finally:
            _local.lane = None
        gateway.finish(result=result)
    except (_GatewayExit, _HandedOff, _Rejected):
        raise
    except BaseException as error:
        if script.validating:
            gateway.finish(error="Candidate failed before validation completed.")
        if not isinstance(error, Exception) or script.successor is not None:
            raise
        text = traceback.format_exc()
        group = error._skipped_group if isinstance(error, PartialFailure) and gateway.supports_skip_cut else None
        if group is None:
            sys.stderr.write(text)
        gateway.finish(error=text.encode()[-_ERROR_BYTES:].decode(errors="ignore"), skipped_group=group)
        if group is not None:
            sys.stderr.write(text)
        raise SystemExit(1) from None
    finally:
        _local.continuation = previous


def _validate_amendment(gateway: _Gateway, original: _Continuation, revision: str, source: str) -> None:
    """Park the root while a candidate replays; no two continuations can dispatch SDK effects."""
    decision: Future[bool] = Future()
    script = _Continuation(revision, original.filename, original.args, decision)

    def candidate() -> None:
        try:
            _execute_main(gateway, source.encode, script)
        except _Rejected:
            decision.set_result(False)
        except BaseException as error:
            if not decision.done():
                decision.set_exception(error)
            else:
                script.outcome.set_exception(error)
        else:
            script.outcome.set_result(None)

    module = sys.modules[_ROOT_MODULE]
    try:
        threading.Thread(target=candidate, name="workflow-amendment", daemon=True).start()
        if decision.result():
            original.successor = script
            raise _HandedOff
    finally:
        if original.successor is None:
            sys.modules[_ROOT_MODULE] = module


def run_workflow(source_path: str, *, fresh_attempt: bool = False) -> None:
    """Load the script, call its `main(args)` and report what it returned or raised.

    MindRoom's launcher calls this once per attempt; a script never does.
    """
    gateway = _gateway()
    info = gateway.run_info(fresh_attempt=fresh_attempt)
    revision = info.get("revision")
    script = _Continuation(revision if isinstance(revision, str) else None, source_path, info["args"])
    try:
        _execute_main(gateway, Path(source_path).read_bytes, script)
    except BaseException:
        if script.successor is None:
            raise
    finally:
        try:
            # Join each retired continuation, without leaving a chain of parked candidate threads.
            while script.successor is not None:
                script = script.successor
                try:
                    script.outcome.result()
                except BaseException:
                    if script.successor is None:
                        raise
        finally:
            sys.modules.pop(_ROOT_MODULE, None)
