"""Run a scheduled check in one disposable Monty session with brokered host calls."""

from __future__ import annotations

import ast
import asyncio
import json
from typing import TYPE_CHECKING

from mindroom.monty_runtime import drive_monty, resolve_monty_binary
from mindroom.reactive_triggers.script_check import (
    MAX_SCRIPT_CHECK_RESULT_BYTES,
    MAX_SCRIPT_CHECK_STATE_BYTES,
    SCRIPT_CHECK_STATE_PRELUDE,
    check_script_check_access,
    parse_script_check_tool_target,
    validate_script_check_source,
)
from mindroom.reactive_triggers.script_check_health import SCRIPT_CHECK_AGENT_ERROR, SCRIPT_CHECK_MODULE_LOAD_TOOL_ERROR
from mindroom.script_runs.broker import script_check_receipt_error_code
from mindroom.script_runs.launch_contract import MAX_SCRIPT_TOOL_REQUEST_BYTES
from mindroom.script_runs.models import ScriptCallState, ScriptToolGrant
from mindroom.script_sdk import json_wire_arguments

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    import pydantic_monty as monty

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.reactive_triggers.models import ScriptCheckRuntime
    from mindroom.script_runs.broker import ScriptToolBroker
    from mindroom.script_runs.models import ScriptRunRecord

__all__ = [
    "MontyScriptCheckError",
    "MontyScriptCheckUnavailableError",
    "resolve_script_check_source",
    "run_monty_script_check",
]

type _ToolCall = Callable[[str, ScriptToolGrant, dict[str, object]], Awaitable[object]]
# Match the compact ASCII JSON body sent by ScriptGatewayTransport.
_TOOL_REQUEST_ENCODER = json.JSONEncoder(allow_nan=False, separators=(",", ":"))
_MONTY_INSTALL_HINT = "Install the MindRoom python-sandbox extra to use Monty script checks."
_BINDINGS = """\
import json

state = _CheckState(_initial_state)

def tool(*args, **kwargs):
    return _host_tool(*args, **kwargs)
"""
# Encode in the guest so ordinary results cannot exceed the transfer budget.
_CHECK_FEED = """\
state._active = True
_result = check()
_encoded_state = _encode_json(state.snapshot(), "state", _MAX_STATE_BYTES)
{
    "result": _encode_json(_result, "result", _MAX_RESULT_BYTES),
    "state": _encoded_state,
    "state_changed": state.has_changed(),
}
"""


class MontyScriptCheckError(ValueError):
    """A Monty check failed without a usable result."""

    def __init__(self, message: str, *, tool_error_code: str | None = None) -> None:
        super().__init__(message)
        self.tool_error_code = tool_error_code


class MontyScriptCheckUnavailableError(MontyScriptCheckError):
    """The optional package or executable for Monty checks is unavailable."""


async def _call_tool(snapshot: monty.AsyncFunctionSnapshot, call: _ToolCall) -> monty.ExternalResult:
    try:
        toolkit, function = parse_script_check_tool_target(snapshot.args)
        value = await call(str(snapshot.call_id), ScriptToolGrant(toolkit, function), snapshot.kwargs)
    except (TypeError, ValueError, RuntimeError) as exc:
        return {"exception": RuntimeError(str(exc))}
    return {"return_value": value}


async def _drive_feed(snapshot: monty.AsyncSnapshot, call: _ToolCall | None = None) -> object:
    async def reply(request: monty.AsyncFunctionSnapshot) -> monty.ExternalResult:
        if request.function_name == "_host_tool":
            if call is None:
                return {"exception": RuntimeError(SCRIPT_CHECK_MODULE_LOAD_TOOL_ERROR)}
            return await _call_tool(request, call)
        if request.function_name == "agent":
            return {"exception": RuntimeError(SCRIPT_CHECK_AGENT_ERROR)}
        return {"exception": NameError(f"Unknown name: {request.function_name}")}

    unsupported = MontyScriptCheckError("Unsupported suspension in script_check.")
    return await drive_monty(snapshot, reply, unsupported=unsupported)


async def _run_monty(
    source: str,
    state: dict[str, object],
    *,
    timeout_seconds: int,
    call: _ToolCall | None = None,
) -> object:
    try:
        import pydantic_monty as monty  # noqa: PLC0415 - optional extra

        binary_path = resolve_monty_binary()
    except (ImportError, FileNotFoundError) as exc:
        raise MontyScriptCheckUnavailableError(_MONTY_INSTALL_HINT) from exc

    limits: monty.ResourceLimits = {
        "max_memory": 64 * 1024**2,  # Same guest heap limit as python_sandbox.
        "max_feed_duration_secs": float(timeout_seconds),
        "max_suspensions": 200,
    }

    def discard_print(_stream: str, _text: str) -> None:
        pass

    try:
        async with (
            asyncio.timeout(timeout_seconds),
            monty.AsyncMonty(
                binary_path=binary_path,
                min_processes=0,
                pre_warm=0,
                max_processes=1,
                max_checkouts_per_worker=1,
                request_timeout=float(timeout_seconds),
            ) as pool,
            pool.checkout(limits=limits) as session,
        ):
            await _drive_feed(
                await session.feed_start(
                    SCRIPT_CHECK_STATE_PRELUDE + _BINDINGS,
                    inputs={"_initial_state": state, "__name__": "__script_check__"},
                    print_callback=discard_print,
                ),
            )
            await _drive_feed(await session.feed_start(source + "\npass\n", print_callback=discard_print))
            if call is not None:
                return await _drive_feed(await session.feed_start(_CHECK_FEED, print_callback=discard_print), call)
    except (monty.MontySyntaxError, monty.MontyRuntimeError) as exc:
        if isinstance(exc.exception(), TimeoutError):
            raise TimeoutError from exc
        # Diagnostics retained after a tick must not contain traceback source lines.
        raise MontyScriptCheckError(exc.display(format="traceback" if call is None else "type-msg")) from exc
    except monty.MontyCrashedError as exc:
        if exc.timed_out:
            raise TimeoutError from exc
        msg = "Monty script check worker exited unexpectedly."
        raise MontyScriptCheckError(msg) from exc
    except TimeoutError:
        raise
    except (OSError, RuntimeError, monty.MontyError) as exc:
        msg = "Could not run the Monty script check worker."
        raise MontyScriptCheckError(msg) from exc
    return None


async def _probe_monty_script_check_source(source: str, *, timeout_seconds: int) -> None:
    """Check syntax and module loading without either host tool access or running check()."""
    try:
        await _run_monty(source, {}, timeout_seconds=timeout_seconds)
    except TimeoutError as exc:
        msg = "Monty script check exceeded its time limit during module load."
        raise MontyScriptCheckError(msg) from exc


async def _prefer_worker_in_auto(source: str, *, timeout_seconds: int) -> bool:
    tree = ast.parse(source)
    state_loads: set[ast.Name] = set()
    supported_state_uses: set[ast.expr] = set()
    nested_imports: list[str] = []
    module_statements = set(tree.body)
    for node in ast.walk(tree):
        match node:
            case ast.Name(id="state", ctx=ast.Load()):
                state_loads.add(node)
            case ast.Attribute(value=value) | ast.Subscript(value=value):
                supported_state_uses.add(value)
            case ast.Compare(ops=ops, comparators=comparators):
                supported_state_uses.update(
                    right for op, right in zip(ops, comparators, strict=True) if isinstance(op, (ast.In, ast.NotIn))
                )
            case ast.Import() | ast.ImportFrom() if node not in module_statements:
                nested_imports.append(ast.unparse(node))
    if state_loads - supported_state_uses:
        return True
    if nested_imports:
        # Probe imports separately so their bindings do not change module loading.
        try:
            await _probe_monty_script_check_source("\n".join(nested_imports), timeout_seconds=timeout_seconds)
        except MontyScriptCheckError:
            return True
    return False


async def resolve_script_check_source(
    config: Config,
    runtime_paths: RuntimePaths,
    agent_name: str,
    read_source: Callable[[], Awaitable[bytes]],
) -> tuple[str, str, ScriptCheckRuntime]:
    """Resolve and validate authoring source, trying Monty first in auto mode."""
    policy = config.triggers
    selected = policy.script_check_runtime
    if selected == "worker" and (failure := check_script_check_access(config, runtime_paths, agent_name)):
        raise ValueError(failure.message)
    source, digest = validate_script_check_source(await read_source())
    if selected == "worker":
        return source, digest, "worker"
    if (
        selected == "auto"
        and check_script_check_access(config, runtime_paths, agent_name) is None
        and await _prefer_worker_in_auto(source, timeout_seconds=policy.script_check_timeout_seconds)
    ):
        return source, digest, "worker"
    try:
        await _probe_monty_script_check_source(source, timeout_seconds=policy.script_check_timeout_seconds)
    except MontyScriptCheckError as exc:
        hint = f"Monty could not load this check:\n{exc}"
        if selected == "monty":
            msg = f"{hint}\nUse Monty-compatible Python or choose script_check_runtime: worker if placement permits."
            raise ValueError(msg) from exc
        if failure := check_script_check_access(config, runtime_paths, agent_name):
            msg = f"{hint}\n{failure.message}"
            raise ValueError(msg) from exc
        return source, digest, "worker"
    return source, digest, "monty"


def _decode_guest_json(value: object, *, label: str, limit: int) -> object:
    if not isinstance(value, bytes) or len(value) > limit:
        msg = f"Invalid Monty script check {label} payload."
        raise MontyScriptCheckError(msg)
    try:
        return json.loads(value)
    except ValueError as exc:
        msg = f"Invalid JSON in Monty script check {label} payload."
        raise MontyScriptCheckError(msg) from exc


async def run_monty_script_check(
    run: ScriptRunRecord,
    source: str,
    initial_state: dict[str, object],
    broker: ScriptToolBroker,
) -> dict[str, object]:
    """Run one check and await its tools through the existing broker."""
    # Monty transports builtin exceptions by type and message; keep receipt classification on the host.
    last_tool_error: tuple[str, str] | None = None

    async def call(call_id: str, grant: ScriptToolGrant, arguments: dict[str, object]) -> object:
        nonlocal last_tool_error
        last_tool_error = None
        request = {
            "run_id": run.run_id,
            "call_id": call_id,
            "toolkit_name": grant.toolkit_name,
            "function_name": grant.function_name,
            "arguments": arguments,
        }
        size = 0
        for chunk in _TOOL_REQUEST_ENCODER.iterencode(request):
            size += len(chunk)
            if size > MAX_SCRIPT_TOOL_REQUEST_BYTES:
                msg = "Script call request is too large."
                raise RuntimeError(msg)
        # Normalize only after bounding the payload; the SDK does a full JSON round trip.
        wire_arguments = json_wire_arguments(arguments, call_id=call_id)
        receipt = await broker.execute_for_script_check(run, call_id=call_id, grant=grant, arguments=wire_arguments)
        if receipt.state is ScriptCallState.COMPLETED:
            return receipt.result
        detail = receipt.error.get("message") if isinstance(receipt.error, dict) else receipt.error
        message = str(detail or "Script check tool call failed.")
        if error_code := script_check_receipt_error_code(receipt):
            last_tool_error = (message, error_code)
        raise RuntimeError(message)

    try:
        output = await _run_monty(source, initial_state, timeout_seconds=run.max_runtime_seconds, call=call)
    except MontyScriptCheckError as exc:
        if last_tool_error is not None:
            message, error_code = last_tool_error
            if str(exc) == f"RuntimeError: {message}":
                raise MontyScriptCheckError(message, tool_error_code=error_code) from None
        raise
    assert isinstance(output, dict)
    return {
        "result": _decode_guest_json(output["result"], label="result", limit=MAX_SCRIPT_CHECK_RESULT_BYTES),
        "state": _decode_guest_json(output["state"], label="state", limit=MAX_SCRIPT_CHECK_STATE_BYTES),
        "state_changed": output["state_changed"],
    }
