"""Bind agent-level queued-message decisions to the shared judgment backend."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

from mindroom.config.judgment import LLMJudgmentConfig
from mindroom.config.judgment_resolution import mid_turn, mid_turn_judgment
from mindroom.judgment.evaluator import create_judgment_evaluator
from mindroom.logging_config import get_logger
from mindroom.mid_turn import MID_TURN_QUESTION, MidTurnGate, message_text_for_judgment

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.hooks import MessageEnvelope
    from mindroom.judgment.state import JudgmentRequest
    from mindroom.turn_restrictions import TurnRestrictions


logger = get_logger(__name__)


def create_mid_turn_gate(
    config: Config,
    runtime_paths: RuntimePaths,
    envelope: MessageEnvelope,
    *,
    prompt: str,
    has_media: bool,
    on_defer: Callable[[str, str, TurnRestrictions], Awaitable[None]] | None = None,
    active_turn_restrictions: Callable[[], TurnRestrictions] | None = None,
) -> MidTurnGate | None:
    """Bind one response's decision owner without performing inference."""
    settings = mid_turn(config, envelope.agent_name)
    if settings is None:
        return None
    backend = mid_turn_judgment(config, settings)
    if backend is None:
        return None
    evaluate = create_judgment_evaluator(
        backend,
        config,
        runtime_paths,
        owner=f"{runtime_paths.storage_root}:{envelope.agent_name}",
        question_id=MID_TURN_QUESTION.id,
        threshold=settings.threshold,
    )
    if evaluate is None:
        return None
    threshold = None if isinstance(backend, LLMJudgmentConfig) else settings.threshold

    async def may_finish(request: JudgmentRequest) -> bool | None:
        result = await evaluate(request)
        probability = 1 - result.probability if result.probability is not None else None
        finish = None
        if result.failure is None and result.decision is not None:
            if threshold is None:
                finish = result.decision is False
            elif probability is not None:
                finish = probability >= threshold
        logger.info(
            "Mid-turn continuation evaluated",
            finish_current_turn=finish,
            continuation_probability=probability,
            continuation_threshold=threshold,
            failure=result.failure,
        )
        return finish

    return MidTurnGate(
        active_text=None if has_media or message_text_for_judgment(envelope) is None else prompt,
        evaluate=may_finish,
        requester_id=envelope.origin.active_human_requester_id,
        instructions=settings.instructions,
        active_turn_restrictions=(
            active_turn_restrictions if active_turn_restrictions is not None else lambda: envelope.origin.restrictions
        ),
        on_defer=(
            partial(on_defer, settings.defer_reaction)
            if on_defer is not None and settings.defer_reaction is not None
            else None
        ),
    )
