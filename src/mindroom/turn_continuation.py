"""Same-turn continuation decisions after a stopped tool call."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from mindroom.llm.events import ReportedCall
    from mindroom.llm.runs import ToolExecution

__all__ = [
    "TURN_CONTINUATION_LIMIT",
    "AttemptContinuation",
    "continuation_decision_from_tools",
    "stopped_calls",
    "strip_model_switch_notice",
]

TURN_CONTINUATION_LIMIT = 4
_MODEL_SWITCH_FUNCTION_NAME = "thread_model"
_MODEL_SWITCH_NOTICE = (
    "[SYSTEM NOTICE - MODEL SWITCH TOOL CALL COMPLETED]\n"
    "The previous model step switched this thread to `{model}` with timing `after-toolcall`. "
    "Continue the same task with `{model}` now. Do not repeat the model switch."
)
# When the switch preceded tagging, the notice is inside CDATA, before any model-only attachment notes.
_MODEL_SWITCH_NOTICE_PATTERN = re.compile(
    r"(?:\A|\n\n|(?<=<!\[CDATA\[))"
    + re.escape(_MODEL_SWITCH_NOTICE)
    .replace(r"\{model\}", r"(?P<model>[^\n`]+)", 1)
    .replace(r"\{model\}", r"(?P=model)")
    + r"(?=\Z|(?:\n\n.*?)?\]\]></msg>\Z)",
    re.DOTALL,
)


@dataclass(frozen=True)
class AttemptContinuation:
    """The next attempt in the same turn, optionally on a new model."""

    prompt: str
    model_name: str | None = None
    requested_model_name: str | None = None


@dataclass(frozen=True)
class _TurnContinuationDecision:
    """How one response path should handle a model switch that stopped its run to take effect at once.

    ``continuation`` is set when the caller should rebuild the agent and run again, and ``limit_message`` when the
    turn spent its continuations and ends with that text instead.
    """

    continuation: AttemptContinuation | None = None
    limit_message: str | None = None


def _json_object(result: object) -> dict[str, object] | None:
    """Decode one tool result as a JSON object."""
    if not isinstance(result, str):
        return None
    try:
        decoded = json.loads(result)
    except json.JSONDecodeError:
        return None
    if not isinstance(decoded, dict):
        return None
    return cast("dict[str, object]", decoded)


def _switched_model(call: ReportedCall) -> tuple[str, str] | None:
    """Return the effective and requested models for a successful switch for the current response."""
    if call.tool_name != _MODEL_SWITCH_FUNCTION_NAME:
        return None
    payload = _json_object(call.result)
    if payload is None:
        return None
    model_name = payload.get("model")
    if (
        payload.get("tool") == "thread_model"
        and payload.get("action") == "switch"
        and payload.get("status") == "ok"
        and payload.get("when") == "after-toolcall"
        and isinstance(model_name, str)
    ):
        requested = payload.get("requested_model")
        return model_name, requested if isinstance(requested, str) else model_name
    return None


def _model_switch_continuation_prompt(original_prompt: str, *, model_name: str) -> str:
    """Append the hidden instruction that resumes a stopped model-switch call."""
    prefix = f"{original_prompt}\n\n" if original_prompt else ""
    return prefix + _MODEL_SWITCH_NOTICE.format(model=model_name)


def strip_model_switch_notice(prompt: str) -> str:
    """Remove an earlier attempt's generated notice, without touching a quoted heading or the message tag."""
    return _MODEL_SWITCH_NOTICE_PATTERN.sub("", prompt, count=1)


def _model_switch_limit_message(*, model_name: str) -> str:
    """Return visible fallback text when repeated model switches do not converge."""
    return (
        "Model switching did not produce a final answer after "
        f"{TURN_CONTINUATION_LIMIT} continuation attempts. "
        f"The last request selected `{model_name}` with timing `after-toolcall`."
    )


def stopped_calls(tools: Iterable[ToolExecution]) -> list[ReportedCall]:
    """Return the calls among a run's ``tools`` that the run stopped after, for ``continuation_decision_from_tools``.

    Only such a call leaves the turn unanswered; any other call was answered in its run, so the model answered after it.
    """
    return [tool.call for tool in tools if tool.stop_after_call]


def continuation_decision_from_tools(
    tools: Sequence[ReportedCall] | None,
    *,
    original_prompt: str,
    continuation_count: int,
    goal_started: bool = False,
) -> _TurnContinuationDecision:
    """Return the continuation decision for a completed model response.

    ``tools`` are the calls the run stopped after (``stopped_calls``), which the model has not answered. Only a
    successful switch for the current response stops its run; the last one in provider call order names the model
    the turn continues on. At the continuation limit, the reply ends with its limit message instead.
    """
    switched = [model for model in map(_switched_model, tools or ()) if model is not None]
    if goal_started:
        if continuation_count >= TURN_CONTINUATION_LIMIT:
            return _TurnContinuationDecision(
                limit_message="Goal mode was approved, but this turn reached its continuation limit.",
            )
        # The activated goal is supplied as ephemeral context, not written into the user's prompt.
        return _TurnContinuationDecision(continuation=AttemptContinuation(prompt=original_prompt))
    if not switched:
        return _TurnContinuationDecision()
    model_name, requested_model_name = switched[-1]
    if continuation_count >= TURN_CONTINUATION_LIMIT:
        return _TurnContinuationDecision(limit_message=_model_switch_limit_message(model_name=model_name))
    return _TurnContinuationDecision(
        continuation=AttemptContinuation(
            prompt=_model_switch_continuation_prompt(original_prompt, model_name=model_name),
            model_name=model_name,
            requested_model_name=requested_model_name,
        ),
    )
