"""Correct responses the output limit cut off, and stop the run when it keeps happening.

A response stopped at the model's output limit is incomplete, so a tool call in it may be partial or missing, and
partial arguments may still parse; none of its calls may run. Each call is answered with a result telling the model why,
so the next request can split the work. If there are no calls or text, a runtime notice requests usable output.
Both paths share the same per-run retry budget.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from mindroom.agent_loop.tools import failed_answer
from mindroom.llm.errors import ModelOutputLimitError
from mindroom.llm.message_meta import MessageMeta
from mindroom.llm.messages import Message
from mindroom.logging_config import get_logger

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mindroom.llm.provider import StopReason

logger = get_logger(__name__)

# Every cut-off response spends the model's whole output budget, so a run gets this many corrective requests and the
# next cut-off ends it.
_OUTPUT_LIMIT_RETRIES = 2
_CUT_OFF_TOOL_CALL_RESULT = (
    "Not run: your previous response hit the output limit and was cut off before it was complete, "
    "so none of its tool calls ran. Split large content across several smaller tool calls, "
    "for example by writing a long file in parts, then continue."
)
_EMPTY_OUTPUT_LIMIT_NOTICE = (
    "Your previous response hit the output token limit before producing any text or tool calls. "
    "Keep reasoning brief and emit a concrete tool call or a concise answer now."
)


def cut_off_tool_answers(message: Message) -> list[Message]:
    """Answer each call without assuming its arguments were completely generated."""
    return [
        failed_answer(call.get("id"), (call.get("function") or {}).get("name"), _CUT_OFF_TOOL_CALL_RESULT)
        for call in message.tool_calls or ()
    ]


@dataclass(slots=True)
class OutputLimitPolicy:
    """Count all cut-off responses that require correction within one run."""

    _cut_off_responses: int = 0

    def answer_tool_calls(self, messages: Sequence[Message], stop_reason: StopReason | None) -> list[Message] | None:
        """Answer a truncated batch without running its calls."""
        if stop_reason != "output_limit":
            return None
        if not self._take_retry():
            msg = (
                f"The output limit cut off {self._cut_off_responses} of this model's responses in this run "
                "before completion, so the run stopped. Ask for the work in smaller steps, "
                "or raise the model's output token limit."
            )
            raise ModelOutputLimitError(msg)
        logger.warning("tool_calls_cut_off_by_output_limit", cut_off_responses=self._cut_off_responses)
        return cut_off_tool_answers(messages[-1])

    def retry_empty_output(self, _messages: Sequence[Message]) -> Message | None:
        """Return the runtime notice for an empty or reasoning-only response, if a retry remains."""
        if not self._take_retry():
            return None
        logger.warning("empty_response_cut_off_by_output_limit", cut_off_responses=self._cut_off_responses)
        # Like an approval receipt, the correction replays in place in unbounded history but is not a conversation slot.
        return Message(
            role="user",
            content=_EMPTY_OUTPUT_LIMIT_NOTICE,
            is_turn_context=True,
            meta=MessageMeta(runtime_event="notice"),
        )

    def _take_retry(self) -> bool:
        self._cut_off_responses += 1
        return self._cut_off_responses <= _OUTPUT_LIMIT_RETRIES


__all__ = ["OutputLimitPolicy", "cut_off_tool_answers"]
