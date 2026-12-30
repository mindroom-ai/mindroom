"""Pure error classification and health policy for script check triggers."""

from __future__ import annotations

from mindroom.reactive_triggers.models import ReactiveTriggerRecord, ScriptCheckCheckpoint, ScriptCheckSourceSpec

__all__ = [
    "SCRIPT_CHECK_AGENT_ERROR",
    "SCRIPT_CHECK_AUTO_WAKE_LIMIT",
    "SCRIPT_CHECK_MODULE_LOAD_TOOL_ERROR",
    "SCRIPT_CHECK_STATE_LOAD_ERROR",
    "SCRIPT_CHECK_TOOL_SIGNATURE_ERROR",
    "classify_script_check_error_code",
    "is_deterministic_script_check_failure",
    "script_check_exception_type",
    "script_check_health_summary",
    "script_check_health_wake_eligible",
]

SCRIPT_CHECK_AUTO_WAKE_LIMIT = 2
SCRIPT_CHECK_MODULE_LOAD_TOOL_ERROR = "tool() is not allowed during module load; call tool() inside check()."
SCRIPT_CHECK_AGENT_ERROR = (
    "agent() is not allowed inside script_check triggers; return a dict payload from check() to wake the target agent."
)
SCRIPT_CHECK_STATE_LOAD_ERROR = "state mutations are not allowed during module load; mutate state inside check()."
SCRIPT_CHECK_TOOL_SIGNATURE_ERROR = "Use tool(toolkit, function, **kwargs) or tool('toolkit.function', **kwargs)."
_DETERMINISTIC_ERROR_CODES = frozenset(
    {"tool_denied", "approval_required", "invalid_result", "invalid_state", "tool_call_invalid"},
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
_DETERMINISTIC_RUNTIME_ERRORS = frozenset(
    f"RuntimeError: {message}"
    for message in (
        SCRIPT_CHECK_AGENT_ERROR,
        SCRIPT_CHECK_MODULE_LOAD_TOOL_ERROR,
        SCRIPT_CHECK_TOOL_SIGNATURE_ERROR,
        SCRIPT_CHECK_STATE_LOAD_ERROR,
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
