"""Authoring validation, event normalization, and access/identity helpers for script_check triggers."""

from __future__ import annotations

import ast
import builtins
import difflib
import dis
import hashlib
import json
import symtable
import sys
from dataclasses import dataclass
from itertools import accumulate
from types import CodeType
from typing import TYPE_CHECKING, Any, Literal, NoReturn

from mindroom.approval.tool_approval import tool_may_require_approval
from mindroom.matrix.room_reconciliation import read_room_member_joined
from mindroom.reactive_triggers.models import (
    ScriptCheckCheckpoint,
    ScriptCheckSourceSpec,
    TriggerEvent,
)
from mindroom.redaction import redact_sensitive_text
from mindroom.requester_identity import equivalent_requester_ids, is_human_requester_id
from mindroom.script_runs.manager import (
    unsupported_private_script_worker_scope_message,
    unsupported_script_worker_backend_message,
    workflow_placement,
)

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

    import nio

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.matrix.room_reconciliation import RoomStateSnapshot
    from mindroom.reactive_triggers.models import ReactiveTriggerRecord

__all__ = [
    "MAX_SCRIPT_CHECK_RESULT_BYTES",
    "MAX_SCRIPT_CHECK_STATE_BYTES",
    "SCRIPT_CHECK_AGENT_ERROR",
    "SCRIPT_CHECK_BOOTSTRAP_SOURCE",
    "SCRIPT_CHECK_MODULE_LOAD_TOOL_ERROR",
    "SCRIPT_CHECK_RUNTIME_GLOBALS",
    "SCRIPT_CHECK_STATE_PRELUDE",
    "agent_supports_script_check",
    "build_script_check_dry_run_event",
    "check_script_check_access",
    "clamp_script_check_poll_interval",
    "classify_script_check_error_code",
    "is_deterministic_script_check_failure",
    "is_owner_joined_in_state",
    "normalize_script_check_event",
    "parse_script_check_tool_target",
    "read_owner_joined",
    "sanitize_script_check_error_message",
    "sanitize_script_check_output_excerpt",
    "script_check_exception_type",
    "script_check_health_summary",
    "script_check_health_wake_eligible",
    "validate_script_check_source",
    "validate_script_check_state",
]

_MAX_SCRIPT_CHECK_SOURCE_BYTES = 64 * 1024
MAX_SCRIPT_CHECK_STATE_BYTES = 32 * 1024
MAX_SCRIPT_CHECK_RESULT_BYTES = 64 * 1024
_MAX_SCRIPT_CHECK_ERROR_MESSAGE_CHARS = 500
_SCRIPT_CHECK_TOOL_SIGNATURE_ERROR = "Use tool(toolkit, function, **kwargs) or tool('toolkit.function', **kwargs)."
_SCRIPT_CHECK_EVENT_KIND = "script_check.match"
SCRIPT_CHECK_RUNTIME_GLOBALS = frozenset({"__name__", "tool", "state", "agent", "json"})
_DYNAMIC_NAME_LOOKUP = frozenset({"globals", "vars", "exec", "eval", "__import__"})
_DETERMINISTIC_ERROR_CODES = frozenset(
    {
        "tool_denied",
        "approval_required",
        "invalid_result",
        "invalid_state",
        "tool_call_invalid",
    },
)
_DETERMINISTIC_EXCEPTIONS = frozenset(
    {
        "NameError",
        "UnboundLocalError",
        "SyntaxError",
        "IndentationError",
        "TabError",
        "ImportError",
        "ModuleNotFoundError",
        "TypeError",
        "AttributeError",
    },
)

_ENVELOPE_STR_LIMITS = {"title": 500, "summary": 2000, "text": 8000, "actor": 256, "dedupe_key": 256}
_ENVELOPE_KEYS = frozenset(_ENVELOPE_STR_LIMITS) | {"data"}


def _reject(msg: str) -> NoReturn:
    raise ValueError(msg)


def parse_script_check_tool_target(args: tuple[object, ...]) -> tuple[str, str]:
    """Resolve the positional target of a script_check tool call."""
    match args:
        case (str(target),):
            toolkit, _, function = target.rpartition(".")
        case (str(toolkit), str(function)):
            pass
        case _:
            _reject(_SCRIPT_CHECK_TOOL_SIGNATURE_ERROR)
    if not toolkit.strip() or not function.strip():
        _reject(_SCRIPT_CHECK_TOOL_SIGNATURE_ERROR)
    return toolkit, function


def sanitize_script_check_error_message(message: str | None) -> str | None:
    """Redact and bound a private tick diagnostic before it is stored or logged."""
    if message is None or not (text := message.strip()):
        return None
    return redact_sensitive_text(text, max_length=_MAX_SCRIPT_CHECK_ERROR_MESSAGE_CHARS)


def sanitize_script_check_output_excerpt(output: str) -> str | None:
    """Redact full worker output, then select a diagnostic for the poller to bound."""
    lines = redact_sensitive_text(output).splitlines()
    headers = ("Stderr:", "Output:")
    if len(lines) < 2 or not lines[0].startswith("Status: ") or lines[1] not in headers:
        return next((line for line in reversed(lines) if line.strip()), None)

    # The supervisor puts stderr first on failure, but stdout first on success.
    stderr_first = lines[1] == "Stderr:"
    delimiter = "Output:" if stderr_first else "Stderr:"
    body = lines[2:]
    split_at = next((index for index, line in enumerate(body) if line == delimiter), len(body))
    first, second = body[:split_at], body[split_at + 1 :]
    sections = (first, second) if stderr_first else (second, first)
    return next(
        (line for section in sections for line in reversed(section) if line.strip() and line not in headers),
        lines[0],
    )


def validate_script_check_source(source_bytes: bytes) -> tuple[str, str]:
    """Validate script_check Python bytes and return ``(source_text, sha256_hex)``."""
    if len(source_bytes) > _MAX_SCRIPT_CHECK_SOURCE_BYTES:
        _reject(f"script_check source exceeds maximum size of {_MAX_SCRIPT_CHECK_SOURCE_BYTES} bytes")
    try:
        source_text = source_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        msg = f"script_check source must be valid UTF-8: {exc}"
        raise ValueError(msg) from exc
    if not source_text.strip():
        _reject("script_check source must not be empty")
    try:
        tree = ast.parse(source_text, filename="<script_check>")
        code = compile(tree, "<script_check>", "exec", dont_inherit=True)
    except (SyntaxError, ValueError) as exc:
        msg = f"Invalid Python syntax in script_check source: {exc}"
        raise ValueError(msg) from exc
    _validate_check_function(tree)
    _validate_tool_calls(tree)
    _validate_defined_names(source_text, tree, code)
    return source_text, hashlib.sha256(source_bytes).hexdigest()


def _validate_check_function(tree: ast.Module) -> None:
    check_node: ast.FunctionDef | ast.AsyncFunctionDef | None = None
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "check":
            check_node = node
    match check_node:
        case None:
            _reject("script_check source must define a top-level synchronous 'def check():' function")
        case ast.AsyncFunctionDef():
            _reject("script_check check() must be synchronous (use 'def check():', not 'async def check():')")
        case ast.FunctionDef(args=args):
            if args.posonlyargs or args.args or any(d is None for d in args.kw_defaults):
                _reject("script_check check() must take no required or positional arguments; use global tool()/state")


def _validate_tool_calls(tree: ast.Module) -> None:
    # If the script can replace the injected helper, leave call validation to runtime.
    for node in ast.walk(tree):
        match node:
            case (
                ast.FunctionDef(name="tool")
                | ast.AsyncFunctionDef(name="tool")
                | ast.ClassDef(name="tool")
                | ast.arg(arg="tool")
                | ast.Name(id="tool", ctx=ast.Store() | ast.Del())
                | ast.ExceptHandler(name="tool")
                | ast.MatchAs(name="tool")
                | ast.MatchStar(name="tool")
                | ast.MatchMapping(rest="tool")
            ):
                return
            case ast.alias(name=name, asname=alias) if name == "*" or (alias or name.partition(".")[0]) == "tool":
                return
    for node in ast.walk(tree):
        match node:
            case ast.Call(func=ast.Name(id="tool")) if not any(isinstance(arg, ast.Starred) for arg in node.args):
                _validate_tool_call_signature(node)


def _validate_tool_call_signature(call: ast.Call) -> None:
    message = f"Line {call.lineno}: {_SCRIPT_CHECK_TOOL_SIGNATURE_ERROR}"
    if any(isinstance(arg, ast.Dict | ast.List | ast.Tuple | ast.Set) for arg in call.args):
        _reject(message)
    match call.args:
        case [ast.Constant(value=value)]:
            try:
                parse_script_check_tool_target((value,))
            except ValueError as exc:
                msg = (
                    f"{message} Single-function action tools repeat the name: "
                    "tool('thread_tags', 'thread_tags', ...) or tool('thread_tags.thread_tags', ...)."
                )
                raise ValueError(msg) from exc
        case [_]:
            pass  # A dynamic target is validated at runtime.
        case [_, _]:
            if any(
                isinstance(arg, ast.Constant) and not (isinstance(arg.value, str) and arg.value.strip())
                for arg in call.args
            ):
                _reject(message)
        case _:
            _reject(message)


def _validate_defined_names(source_text: str, tree: ast.Module, code: CodeType) -> None:
    if any(
        (isinstance(node, ast.ImportFrom) and any(alias.name == "*" for alias in node.names))
        or (isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id in _DYNAMIC_NAME_LOOKUP)
        for node in ast.walk(tree)
    ):
        return

    annotations: list[ast.expr] = []
    loads = [
        node
        for node in _walk_without_unevaluated_annotations(tree, annotations)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
    ]
    module = symtable.symtable(_without_annotation_expressions(source_text, annotations), "<script_check>", "exec")
    defined = (
        set(dir(builtins))
        | SCRIPT_CHECK_RUNTIME_GLOBALS
        | {
            "__builtins__",
            "__doc__",
            "__package__",
            "__loader__",
            "__spec__",
            "__annotations__",
        }
    )
    referenced = set()
    local_references = set()
    tables = [module]
    while tables:
        table = tables.pop()
        if table.get_type() == "annotation":  # Deferred annotation scopes (Python 3.14+).
            continue
        tables.extend(table.get_children())
        for symbol in table.get_symbols():
            name = symbol.get_name()
            if name.startswith("."):
                continue
            if (table is module or symbol.is_declared_global()) and (symbol.is_assigned() or symbol.is_imported()):
                defined.add(name)
            if symbol.is_referenced():
                (referenced if symbol.is_global() else local_references).add(name)

    missing = referenced - defined
    candidates = sorted((node.lineno, node.col_offset, node.id) for node in loads if node.id in missing)
    if not candidates:
        return
    # When a name is also read locally, use bytecode positions to confirm a global load.
    global_loads = _global_load_positions(code) if missing & local_references else set()
    first = next((site for site in candidates if site[2] not in local_references or site in global_loads), None)
    line, _, name = first or candidates[0]
    prefix = f"Line {line}: " if first is not None else ""
    similar = difflib.get_close_matches(name, sorted(defined), n=1, cutoff=0.75)
    hint = f"Did you mean {similar[0]!r}?" if similar else f"If it is a module, add `import {name}`."
    _reject(f"{prefix}undefined name {name!r}. {hint} Pre-bound globals: json, state, tool.")


def _global_load_positions(code: CodeType) -> set[tuple[int, int, str]]:
    positions = set()
    pending = [code]
    while pending:
        scope = pending.pop()
        pending.extend(item for item in scope.co_consts if isinstance(item, CodeType))
        for instruction in dis.get_instructions(scope):
            # LOAD_NAME in a class body can also read a valid class binding.
            if instruction.opname == "LOAD_GLOBAL" or (scope is code and instruction.opname == "LOAD_NAME"):
                pos = instruction.positions
                if pos is not None and pos.lineno is not None and pos.col_offset is not None:
                    positions.add((pos.lineno, pos.col_offset, instruction.argval))
    return positions


def _walk_without_unevaluated_annotations(tree: ast.Module, annotations: list[ast.expr]) -> Iterator[ast.AST]:
    deferred = sys.version_info >= (3, 14) or any(
        isinstance(stmt, ast.ImportFrom)
        and stmt.level == 0
        and stmt.module == "__future__"
        and any(alias.name == "annotations" for alias in stmt.names)
        for stmt in tree.body
    )
    pending: list[tuple[ast.AST, bool]] = [(tree, False)]
    while pending:
        node, in_function = pending.pop()
        yield node
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            in_function = True
        elif isinstance(node, ast.ClassDef):
            in_function = False
        for field, value in ast.iter_fields(node):
            annotation_field = (field == "annotation" and isinstance(node, ast.AnnAssign | ast.arg)) or (
                field == "returns" and isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
            )
            skip_annotation = annotation_field and (deferred or (in_function and isinstance(node, ast.AnnAssign)))
            if skip_annotation or (field == "value" and isinstance(node, ast.TypeAlias)):
                if isinstance(value, ast.expr):
                    annotations.append(value)
                continue
            if isinstance(value, ast.AST):
                pending.append((value, in_function))
            elif isinstance(value, list):
                pending.extend((child, in_function) for child in value if isinstance(child, ast.AST))


def _without_annotation_expressions(source: str, annotations: list[ast.expr]) -> str:
    # CPython 3.13 can count names inside local annotations as global references. Replace only the
    # annotation expressions so symbol analysis sees the original bindings but none of those references.
    if not annotations:
        return source
    text = source.encode("utf-8")
    offsets = list(accumulate(map(len, text.splitlines(keepends=True)), initial=0))
    parts: list[bytes] = []
    previous_end = 0
    for node in sorted(annotations, key=lambda item: (item.lineno, item.col_offset)):
        assert node.end_lineno is not None
        assert node.end_col_offset is not None
        start = offsets[node.lineno - 1] + node.col_offset
        end = offsets[node.end_lineno - 1] + node.end_col_offset
        parts.extend((text[previous_end:start], b"None"))
        previous_end = end
    parts.append(text[previous_end:])
    return b"".join(parts).decode("utf-8")


def _ensure_json_str_keys(value: object, *, label: str) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                _reject(f"script_check {label} objects must use string keys")
            _ensure_json_str_keys(item, label=label)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _ensure_json_str_keys(item, label=label)


def _validate_json_object(value: object, *, label: str, max_bytes: int) -> dict[str, Any]:
    if not isinstance(value, dict):
        _reject(f"script_check {label} must be a dict, got {type(value).__name__}")
    _ensure_json_str_keys(value, label=label)
    try:
        encoded = json.dumps(value, allow_nan=False, separators=(",", ":")).encode("utf-8")
    except (TypeError, ValueError) as exc:
        msg = f"script_check {label} must be strict finite JSON: {exc}"
        raise ValueError(msg) from exc
    if len(encoded) > max_bytes:
        _reject(f"script_check {label} exceeds maximum size of {max_bytes} bytes")
    parsed = json.loads(encoded)
    assert isinstance(parsed, dict)
    return parsed


def validate_script_check_state(state: object) -> dict[str, Any]:
    """Validate strict finite JSON state object within MAX_SCRIPT_CHECK_STATE_BYTES."""
    return _validate_json_object(state, label="state", max_bytes=MAX_SCRIPT_CHECK_STATE_BYTES)


def _extract_envelope_strings(payload: dict[str, Any]) -> dict[str, str | None]:
    envelope: dict[str, str | None] = {}
    for field, max_len in _ENVELOPE_STR_LIMITS.items():
        raw_val = payload.get(field)
        if raw_val is None:
            envelope[field] = None
            continue
        if not isinstance(raw_val, str):
            _reject(f"script_check result field '{field}' must be a string")
        if len(raw_val) > max_len:
            _reject(f"script_check result field '{field}' exceeds maximum length of {max_len}")
        stripped = raw_val.strip()
        if field == "dedupe_key" and not stripped:
            _reject("script_check result field 'dedupe_key' must not be empty")
        envelope[field] = stripped or None
    return envelope


def _extract_event_data(payload: dict[str, Any]) -> dict[str, Any]:
    extra = {k: v for k, v in payload.items() if k not in _ENVELOPE_KEYS}
    if "data" not in payload:
        return extra
    raw_data = payload["data"]
    if raw_data is not None and not isinstance(raw_data, dict):
        _reject("script_check result field 'data' must be a dict")
    if extra:
        _reject(f"script_check result cannot combine 'data' with extra top-level keys: {', '.join(sorted(extra))}")
    return {} if raw_data is None else raw_data


def normalize_script_check_event(
    trigger_id: str,
    run_id: str,
    raw_result: object,
    *,
    now: float,
) -> TriggerEvent | None:
    """Normalize a check() return value into a TriggerEvent or None."""
    if raw_result is None:
        return None
    payload = _validate_json_object(raw_result, label="result", max_bytes=MAX_SCRIPT_CHECK_RESULT_BYTES)
    env = _extract_envelope_strings(payload)
    event_data = _extract_event_data(payload)
    dedupe_key = env["dedupe_key"]
    if dedupe_key is not None:
        event_id = f"sc:key:{hashlib.sha256(f'{trigger_id}:{dedupe_key}'.encode()).hexdigest()[:32]}"
    else:
        event_id = f"sc:tick:{run_id}"
    return TriggerEvent(
        source_type="script_check",
        source_id=trigger_id,
        kind=_SCRIPT_CHECK_EVENT_KIND,
        event_id=event_id,
        timestamp=now,
        actor=env["actor"],
        title=env["title"],
        summary=env["summary"],
        text=env["text"],
        data=event_data,
    )


def clamp_script_check_poll_interval(raw: int | None, *, min_seconds: int) -> int:
    """Validate and clamp a script_check poll_interval_seconds value."""
    if raw is not None and (isinstance(raw, bool) or not isinstance(raw, int)):
        msg = "poll_interval_seconds must be an integer."
        raise TypeError(msg)
    return max(min_seconds, min(300 if raw is None else raw, 86400))


def script_check_health_summary(checkpoint: ScriptCheckCheckpoint | None) -> dict[str, object] | None:
    """Return owner-visible script_check health counters without exposing code, identity, or state."""
    if checkpoint is None:
        return None
    return {
        "consecutive_errors": checkpoint.consecutive_errors,
        "auto_wake_count": checkpoint.auto_wake_count,
        "last_error_code": checkpoint.last_error_code,
        "last_error_message": checkpoint.last_error_message,
        "last_run_at": checkpoint.last_run_at,
    }


def build_script_check_dry_run_event(
    trigger_id: str,
    *,
    actor: str | None,
    text: str | None,
    sample_data: Mapping[str, Any] | None,
    now: float,
) -> TriggerEvent:
    """Build a synthetic script_check TriggerEvent for dry-run triage without running Python."""
    data = dict(sample_data) if sample_data is not None else {}
    raw_title = data.get("title")
    raw_summary = data.get("summary")
    return TriggerEvent(
        source_type="script_check",
        source_id=trigger_id,
        kind=_SCRIPT_CHECK_EVENT_KIND,
        event_id="dry_run",
        timestamp=now,
        actor=actor,
        title=raw_title if isinstance(raw_title, str) else None,
        summary=raw_summary if isinstance(raw_summary, str) else None,
        text=text,
        data=data,
    )


@dataclass(frozen=True, slots=True)
class _ScriptCheckAccessFailure:
    """Shared failure details for script_check policy, capability, owner, and placement checks."""

    code: str
    category: Literal["policy", "agent", "placement"]
    message: str


def _script_check_agent_failure(config: Config, agent_name: str) -> _ScriptCheckAccessFailure | None:
    if agent_name not in config.agents:
        return _ScriptCheckAccessFailure(
            "agent_script_check_unavailable",
            "agent",
            f"Agent {agent_name!r} requires 'triggers' plus 'script' or 'workflow' tools for script_check triggers.",
        )
    resolved = set(config.resolve_agent(agent_name).tools.tool_names)
    if "triggers" not in resolved or not ({"script", "workflow"} & resolved):
        return _ScriptCheckAccessFailure(
            "agent_script_check_unavailable",
            "agent",
            f"Agent {agent_name!r} requires 'triggers' plus 'script' or 'workflow' tools for script_check triggers.",
        )
    if "script" not in resolved and tool_may_require_approval(
        config,
        "workflow_write",
        agent_name=agent_name,
        fixed_arguments={"action": "start"},
    ):
        return _ScriptCheckAccessFailure(
            "workflow_approval_required",
            "agent",
            (
                f"Agent {agent_name!r} relies on 'workflow' without 'script', and 'workflow_write' (action='start') may "
                "require tool approval. Grant 'script' or auto-approve 'workflow_write' launch to use script_check triggers."
            ),
        )
    return None


def agent_supports_script_check(config: Config, agent_name: str) -> bool:
    """Return whether ``agent_name`` is configured with triggers plus script or eligible workflow tools."""
    return _script_check_agent_failure(config, agent_name) is None


def check_script_check_access(
    config: Config,
    runtime_paths: RuntimePaths,
    agent_name: str,
    *,
    owner_user_id: str | None = None,
    require_placement: bool = True,
) -> _ScriptCheckAccessFailure | None:
    """Verify policy, optional human owner, executing-agent capability, and optional placement."""
    pol = config.triggers
    failure: _ScriptCheckAccessFailure | None = None
    if not pol.is_reactive_active:
        failure = (
            _ScriptCheckAccessFailure(
                "external_triggers_disabled",
                "policy",
                "External triggers are disabled by configuration.",
            )
            if not pol.enabled
            else _ScriptCheckAccessFailure(
                "reactive_triggers_disabled",
                "policy",
                "Reactive triggers are disabled by configuration.",
            )
        )
    elif not pol.script_check_enabled:
        failure = _ScriptCheckAccessFailure(
            "script_check_disabled",
            "policy",
            "Scheduled script_check triggers are disabled by policy.",
        )
    elif owner_user_id is not None and not is_human_requester_id(owner_user_id, config, runtime_paths):
        failure = _ScriptCheckAccessFailure(
            "owner_not_human",
            "policy",
            "Only human users can own script_check triggers.",
        )
    elif (agent_failure := _script_check_agent_failure(config, agent_name)) is not None:
        failure = agent_failure
    elif require_placement:
        placement = workflow_placement(config, runtime_paths)
        if placement not in {"worker", "local"}:
            failure = _ScriptCheckAccessFailure("placement_unavailable", "placement", placement)
        elif placement == "worker":
            if backend_error := unsupported_script_worker_backend_message(runtime_paths):
                failure = _ScriptCheckAccessFailure("unsupported_worker_backend", "placement", backend_error)
            elif scope_error := unsupported_private_script_worker_scope_message(config, agent_name):
                failure = _ScriptCheckAccessFailure("unsupported_worker_scope", "placement", scope_error)
    return failure


def is_owner_joined_in_state(
    room_state: RoomStateSnapshot,
    *,
    owner_user_id: str,
    config: Config,
    runtime_paths: RuntimePaths,
) -> bool:
    """Return whether any equivalent Matrix ID for ``owner_user_id`` is joined in ``room_state``."""
    return any(
        room_state.events.get(("m.room.member", user_id), {}).get("membership") == "join"
        for user_id in equivalent_requester_ids(owner_user_id, config, runtime_paths)
    )


async def read_owner_joined(
    client: nio.AsyncClient,
    room_id: str,
    *,
    owner_user_id: str,
    config: Config,
    runtime_paths: RuntimePaths,
) -> bool | None:
    """Check live membership for the owner and equivalent IDs, preferring the recorded owner ID."""
    user_ids = equivalent_requester_ids(owner_user_id, config, runtime_paths)
    return await read_room_member_joined(
        client,
        room_id,
        sorted(user_ids, key=lambda user_id: (user_id != owner_user_id, user_id)),
    )


SCRIPT_CHECK_MODULE_LOAD_TOOL_ERROR = "tool() is not allowed during module load; call tool() inside check()."
SCRIPT_CHECK_AGENT_ERROR = (
    "agent() is not allowed inside script_check triggers; return a dict payload from check() to wake the target agent."
)
_SCRIPT_CHECK_STATE_LOAD_ERROR = "state mutations are not allowed during module load; mutate state inside check()."
_DETERMINISTIC_RUNTIME_ERRORS = frozenset(
    f"RuntimeError: {message}"
    for message in (
        SCRIPT_CHECK_AGENT_ERROR,
        SCRIPT_CHECK_MODULE_LOAD_TOOL_ERROR,
        _SCRIPT_CHECK_TOOL_SIGNATURE_ERROR,
        _SCRIPT_CHECK_STATE_LOAD_ERROR,
    )
)


def script_check_exception_type(error_message: str | None) -> str | None:
    """Return only an allowlisted exception type, never diagnostic text."""
    message = error_message or ""
    if message in _DETERMINISTIC_RUNTIME_ERRORS:
        return "RuntimeError"
    head = message.partition("\n")[0].partition(":")[0]
    if head in _DETERMINISTIC_EXCEPTIONS:
        return head
    # CPython's exception-only syntax diagnostics put the location and caret before the exception type.
    if message.lstrip().startswith('File "'):
        tail = message.rstrip().rsplit("\n", 1)[-1].partition(":")[0]
        if tail in {"SyntaxError", "IndentationError", "TabError"}:
            return tail
    return None


def classify_script_check_error_code(error_message: str) -> str:
    """Classify known check contract failures consistently across both runtimes."""
    if error_message.startswith("ValueError: script_check result "):
        return "invalid_result"
    if error_message.startswith("ValueError: script_check state "):
        return "invalid_state"
    return "script_error"


def is_deterministic_script_check_failure(error_code: str, error_message: str | None) -> bool:
    """Recognize script defects without waking on transient failures or unknown errors."""
    return error_code in _DETERMINISTIC_ERROR_CODES or (
        error_code == "script_error" and script_check_exception_type(error_message) is not None
    )


def script_check_health_wake_eligible(rule: ReactiveTriggerRecord) -> bool:
    """Only wake the executing agent, in the source room, on a non-draft target."""
    return (
        isinstance(rule.source, ScriptCheckSourceSpec)
        and rule.source.agent == rule.target.agent
        and rule.source.room_id == rule.target.room_id
        and not rule.target.draft_only
    )


SCRIPT_CHECK_STATE_PRELUDE = (
    f"""\
_MAX_STATE_BYTES = {MAX_SCRIPT_CHECK_STATE_BYTES}
_MAX_RESULT_BYTES = {MAX_SCRIPT_CHECK_RESULT_BYTES}
_STATE_LOAD_ERROR = {_SCRIPT_CHECK_STATE_LOAD_ERROR!r}
"""
    """\
import json as _check_json

class _Missing: pass
_MISSING = _Missing()

def _check_str_keys(value, label):
    if isinstance(value, dict):
        for k, v in value.items():
            if not isinstance(k, str): raise ValueError(f"script_check {label} objects must use string keys")
            _check_str_keys(v, label)
    elif isinstance(value, (list, tuple)):
        for item in value: _check_str_keys(item, label)

def _encode_json(value, label, max_bytes):
    _check_str_keys(value, label)
    try:
        raw = _check_json.dumps(value, allow_nan=False, separators=(",", ":")).encode("utf-8")
    except ValueError as exc:
        raise ValueError(f"script_check {label} is not strict JSON: {exc}")
    if len(raw) > max_bytes: raise ValueError(f"script_check {label} exceeds maximum size of {max_bytes} bytes")
    return raw

class _CheckState:
    def __init__(self, initial):
        raw = _encode_json(dict(initial), "state", _MAX_STATE_BYTES)
        self._data = _check_json.loads(raw)
        self._initial_raw = _encode_json(self._data, "state", _MAX_STATE_BYTES)
        self._active, self.changed = False, False

    def _require_active(self):
        if not self._active:
            raise RuntimeError(_STATE_LOAD_ERROR)

    def _copy(self, value): return _check_json.loads(_check_json.dumps(value, allow_nan=False))
    def _read(self, value): return value if self._active else self._copy(value)
    def __contains__(self, key): return key in self._data
    def __getitem__(self, key): return self._read(self._data[key])
    def __setitem__(self, key, value): self.set(key, value)

    def __delitem__(self, key):
        self._require_active()
        if key not in self._data: raise KeyError(key)
        self._data.pop(key)
        self.changed = True

    def __len__(self): return len(self._data)
    def __bool__(self): return bool(self._data)
    def __repr__(self): return repr(self._data)
    def __eq__(self, other): return self._data == (other._data if isinstance(other, _CheckState) else other)
    def get(self, key, default=None): return default if key not in self._data else self._read(self._data[key])
    # No __iter__: Monty would interpret the keys as pairs when evaluating dict(state).
    def keys(self): return list(self._data.keys())
    def values(self): return [self._read(v) for v in self._data.values()]
    def items(self): return [(k, self._read(v)) for k, v in self._data.items()]
    def copy(self): return self._copy(self._data)
    def snapshot(self): return _check_json.loads(_encode_json(self._data, "state", _MAX_STATE_BYTES))

    def has_changed(self):
        # Detect in-place edits, including key reordering, that bypass the mutators.
        return (self.changed is True) or (_encode_json(self._data, "state", _MAX_STATE_BYTES) != self._initial_raw)

    def set(self, key, value):
        self._require_active()
        if not isinstance(key, str): raise ValueError("script_check state keys must be strings")
        _encode_json({**self._data, key: value}, "state", _MAX_STATE_BYTES)
        self._data[key] = value
        self.changed = True

    def update(self, *args, **kwargs):
        self._require_active()
        if len(args) > 1: raise TypeError(f"update expected at most 1 argument, got {len(args)}")
        updates = {}
        if args:
            other = args[0]
            updates.update(other._data if isinstance(other, _CheckState) else other)
        if kwargs: updates.update(kwargs)
        if not updates: return
        for key in updates:
            if not isinstance(key, str): raise ValueError("script_check state keys must be strings")
        _encode_json({**self._data, **updates}, "state", _MAX_STATE_BYTES)
        self._data.update(updates)
        self.changed = True

    def setdefault(self, key, default=None):
        self._require_active()
        if key not in self._data: self.set(key, default)
        return self._data[key]

    def delete(self, key):
        self._require_active()
        if key in self._data:
            self._data.pop(key)
            self.changed = True

    def pop(self, key, default=_MISSING):
        self._require_active()
        if key in self._data:
            value = self._data.pop(key)
            self.changed = True
            return value
        if default is _MISSING: raise KeyError(key)
        return default

    def clear(self):
        self._require_active()
        if self._data:
            self._data.clear()
            self.changed = True
"""
)

SCRIPT_CHECK_BOOTSTRAP_SOURCE = (
    SCRIPT_CHECK_STATE_PRELUDE
    + f"""\
import hashlib, hmac, sys, traceback
from mindroom.script_runs.transport import ScriptGatewayTransport
from mindroom.script_sdk import MindRoomToolCallError, MindRoomTools

_MODULE_LOAD_TOOL_ERROR = {SCRIPT_CHECK_MODULE_LOAD_TOOL_ERROR!r}
_TOOL_SIGNATURE_ERROR = {_SCRIPT_CHECK_TOOL_SIGNATURE_ERROR!r}
_AGENT_ERROR = {SCRIPT_CHECK_AGENT_ERROR!r}
"""
    + """\
_MAX_ERROR_CHARS = 8000

def _main():
    transport = ScriptGatewayTransport(timeout_seconds=10.0)
    run_id = transport.run_id
    payload = transport.request_json("GET", f"runs/{run_id}/check-input")
    if not isinstance(payload, dict): raise RuntimeError("Invalid check-input response.")
    source, digest, initial_state = payload.get("source"), payload.get("source_digest"), payload.get("state")
    if not isinstance(source, str) or not isinstance(digest, str) or not isinstance(initial_state, dict):
        raise RuntimeError("Malformed check-input payload.")
    if not hmac.compare_digest(hashlib.sha256(source.encode("utf-8")).hexdigest(), digest):
        raise RuntimeError("script_check source digest mismatch.")
    in_check, tools = False, MindRoomTools(http_timeout_seconds=10.0, poll_interval_seconds=0.1)
    state = _CheckState(initial_state)

    def tool(*args, **arguments):
        if not in_check: raise RuntimeError(_MODULE_LOAD_TOOL_ERROR)
        if len(args) == 1 and isinstance(args[0], str):
            toolkit_name, _, function_name = args[0].rpartition(".")
        elif len(args) == 2 and all(isinstance(arg, str) for arg in args):
            toolkit_name, function_name = args
        else:
            raise RuntimeError(_TOOL_SIGNATURE_ERROR)
        if not toolkit_name.strip() or not function_name.strip(): raise RuntimeError(_TOOL_SIGNATURE_ERROR)
        return tools.call(toolkit_name, function_name, **arguments)

    def agent(*_args, **_kwargs):
        raise RuntimeError(_AGENT_ERROR)

    try:
        ns = {"__name__": "__script_check__", "tool": tool, "state": state, "agent": agent, "json": _check_json}
        exec(compile(source, "<script_check>", "exec"), ns)
        check_fn = ns.get("check")
        if not callable(check_fn): raise RuntimeError("script_check source must define a callable check() function.")
        in_check = state._active = True
        try:
            result = check_fn()
        finally:
            in_check = state._active = False
        if result is not None: _encode_json(result, "result", _MAX_RESULT_BYTES)
        final_state = state.snapshot()
        body = {"result": result, "state": final_state, "state_changed": state.has_changed(), "error": None}
        transport.request_json("POST", f"runs/{run_id}/check-result", body)
    except Exception as exc:
        err = ("".join(traceback.format_exception_only(type(exc), exc)).strip() or repr(exc))[:_MAX_ERROR_CHARS]
        try:
            body = {"result": None, "state": {}, "state_changed": False, "error": err}
            if isinstance(exc, MindRoomToolCallError) and exc.state == "failed":
                body["error_call_id"] = exc.call_id
            transport.request_json("POST", f"runs/{run_id}/check-result", body)
        except Exception:
            pass
        print(err, file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    _main()
"""
)
