"""Framework-independent participation state shared by one response turn."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict, Field

from mindroom.judgment.state import JudgmentQuestion
from mindroom.logging_config import get_logger

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from mindroom.judgment.state import JudgmentMessage

__all__ = ["PARTICIPATION_QUESTION", "ParticipationDecider", "ParticipationDecision", "ParticipationGate"]

logger = get_logger("mindroom.participation")


PARTICIPATION_QUESTION = JudgmentQuestion(
    id="participation",
    instructions=(
        "The assistant has already participated in this multi-human thread. "
        "Do the latest messages call for a reply from the assistant now?"
    ),
    when_true=(
        "Someone addresses the assistant (including by name in plain text), answers a question the assistant asked, "
        "requests a next step on its work, or raises an unanswered question or consequential error the assistant "
        "can usefully address."
    ),
    when_false=(
        "A message is aimed at another person, humans are talking to each other, the assistant is mentioned only "
        "in passing, or the message is just thanks, an unfinished thought, or already answered."
    ),
)


class ParticipationDecision(BaseModel):
    """Validated, immutable participation outcome."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    action: Literal["respond", "stay_silent", "error"]
    reason: str = Field(min_length=1, max_length=500)


# A decider returns its decision, or why the reply model must decide instead.
type ParticipationDecider = Callable[[tuple[JudgmentMessage, ...]], Awaitable[ParticipationDecision | str]]


@dataclass
class ParticipationGate:
    """One decision shared by retries and continuations of a response turn."""

    instructions: str = ""
    decider: ParticipationDecider | None = field(default=None, repr=False)
    # A live callback returns None on opt-out; an empty string still permits judgment without extra guidance.
    live_instructions: Callable[[], str | None] | None = field(default=None, repr=False)
    # Runs once a decision approves the reply, before anything that waits on the decision may show it.
    on_approved: Callable[[], Awaitable[None]] | None = field(default=None, repr=False)
    # Whether ``on_approved`` raised: the turn then answers nothing, and its sources stay pending for a retry.
    publication_failed: bool = field(default=False, init=False)
    _decision: ParticipationDecision | None = field(default=None, init=False)
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False, repr=False)
    decided: asyncio.Event = field(default_factory=asyncio.Event)

    @property
    def decision(self) -> ParticipationDecision | None:
        """The immutable result, assigned once by the owning response turn."""
        return self._decision

    @property
    def approved(self) -> bool:
        """Whether the turn may generate a reply and execute tools."""
        return self.decision is not None and self.decision.action == "respond"

    @property
    def is_silent(self) -> bool:
        """Whether a settled turn must not generate a reply, including failed checks."""
        return self.decision is not None and self.decision.action != "respond"

    @property
    def is_declined(self) -> bool:
        """Whether a valid judgment deliberately chose not to reply."""
        return self.decision is not None and self.decision.action == "stay_silent"

    def decline(self, reason: str) -> bool:
        """Settle a failed turn quietly unless already decided; never authorize a reaction."""
        self._settle(ParticipationDecision(action="error", reason=reason))
        return self.is_silent

    def approve_existing_response(self) -> None:
        """Restore approval for a turn that already owns a visible response."""
        self._settle(ParticipationDecision(action="respond", reason="existing_visible_response"))

    def _settle(self, decision: ParticipationDecision) -> None:
        if self._decision is None:
            self._decision = decision
            self.decided.set()
            logger.info("Participation decided", action=decision.action, reason=decision.reason)

    async def check(self, decide: Callable[[], Awaitable[ParticipationDecision]]) -> bool:
        """Run a lazy decider once; concurrent callers share the settled result."""
        async with self._lock:
            if self.decision is None:
                decision = await decide()
                if decision.action == "respond" and self.decision is None and self.on_approved is not None:
                    try:
                        await self.on_approved()
                    except Exception:
                        self.publication_failed = True
                        raise
                self._settle(decision)
            return self.approved

    async def wait_for_approval(self) -> bool:
        """Wait until the turn is decided and return whether it may become visible."""
        await self.decided.wait()
        return self.approved
