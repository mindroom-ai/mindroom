"""Content-free observation of a completed judgment evaluation."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from mindroom.judgment.answers import JudgmentFailure
    from mindroom.llm.usage import ProviderCall

__all__ = ["JudgmentObserver", "JudgmentSummary", "bind_judgment_observer", "current_judgment_observer"]


@dataclass(frozen=True, slots=True, kw_only=True)
class JudgmentSummary:
    """The outcome and usage of one evaluation, without the evidence or rubric it read."""

    question_id: str
    kind: Literal["boolean", "choice", "batch"]
    backend: str
    outcome: Literal["answered", "abstained", "failed", "cancelled"]
    latency_ms: int
    state_bytes: int
    model_name: str | None = None
    model_id: str | None = None
    decision: bool | str | None = None
    probability: float | None = None
    threshold: float | None = None
    failure: JudgmentFailure | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    batch_answered: int | None = None
    batch_abstained: int | None = None
    provider_calls: tuple[ProviderCall, ...] = ()


type JudgmentObserver = Callable[[JudgmentSummary], None]
_CURRENT_OBSERVER: ContextVar[JudgmentObserver | None] = ContextVar("judgment_observer", default=None)


def current_judgment_observer() -> JudgmentObserver | None:
    """Return the observer for judgments in this task's current scope."""
    return _CURRENT_OBSERVER.get()


@contextmanager
def bind_judgment_observer(observer: JudgmentObserver | None) -> Iterator[None]:
    """Bind the observer for a runtime operation and restore the previous scope on exit."""
    token = _CURRENT_OBSERVER.set(observer)
    try:
        yield
    finally:
        _CURRENT_OBSERVER.reset(token)
