"""The final model request of a response that counts toward skill learning, kept for the review to fork.

Like Hermes' review fork, the review replays that request with its request settings unchanged and appends the review
prompt. Its tools are the definitions the request offered, so the provider can reuse the conversation's cached
prefix, which it reads tools first. Only the ordinary response path records requests, and it builds its
provider for that one response, so the review owns the provider once the response has ended.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from mindroom.history.session_runs import is_locked_run

if TYPE_CHECKING:
    from mindroom.agent_loop.model_loop import LoopEndHook, LoopState
    from mindroom.llm.provider import ModelProvider, ModelRequest
    from mindroom.tool_system.tool_function import ToolFunction


@dataclass(frozen=True)
class CapturedRequest:
    """One run's last model request, its messages continued with the model's final answer.

    ``functions`` are the run's offered functions, whose policy says which of the request's tools wait for a decision.
    """

    model: ModelProvider
    model_name: str
    run_id: str
    request: ModelRequest
    functions: tuple[ToolFunction, ...]
    room_model_locked: bool = False


@dataclass
class SkillReviewCapture:
    """Keep the final request of a response's latest attempt; a review forks it only for the response's final run."""

    latest: CapturedRequest | None = None


def capture_final_request(
    capture: SkillReviewCapture,
    model: ModelProvider,
    *,
    model_name: str,
) -> LoopEndHook:
    """Return the loop-end hook that records one primary attempt's final request for the skill review.

    Each attempt names its own configured ``model_name``, because a same-turn continuation can switch models within one
    response. The request keeps the run's own messages and the tool definitions it offered, with what a pre-request
    hook projected for it, such as the wait budget job admission accepts: the provider's prompt cache holds the
    conversation under those definitions.
    """

    def record(state: LoopState, request: ModelRequest) -> None:
        # The run keeps using its messages after the loop, so copies keep the conversation exactly as it ended.
        messages = tuple(copy.copy(message) for message in state.messages)
        capture.latest = CapturedRequest(
            model=model,
            model_name=model_name,
            run_id=state.run.run_id,
            request=replace(request, messages=messages),
            functions=tuple(state.offered.functions.values()),
            room_model_locked=is_locked_run(state.record),
        )

    return record


__all__ = ["CapturedRequest", "SkillReviewCapture", "capture_final_request"]
