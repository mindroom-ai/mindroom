"""Bind agent-level queued-message decisions to the shared judgment backend."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

from mindroom.ai_policy import current_ai_policy_scope, rebind_ai_policy_scope, refresh_active_ai_policy_scope
from mindroom.config.judgment import LLMJudgmentConfig
from mindroom.config.judgment_resolution import mid_turn, mid_turn_judgment
from mindroom.judgment.evaluator import create_judgment_evaluator
from mindroom.logging_config import get_logger
from mindroom.mid_turn import MID_TURN_QUESTION, MidTurnGate, message_text_for_judgment

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from mindroom.config.main import Config
    from mindroom.config.mid_turn import MidTurnConfig
    from mindroom.constants import RuntimePaths
    from mindroom.hooks.context import MessageEnvelope
    from mindroom.judgment.answers import JudgmentResult
    from mindroom.judgment.state import JudgmentRequest

__all__ = ["create_mid_turn_gate"]

logger = get_logger(__name__)


def _continuation_verdict(result: JudgmentResult[bool], threshold: float | None) -> bool | None:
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


def create_mid_turn_gate(
    config: Config,
    runtime_paths: RuntimePaths,
    envelope: MessageEnvelope,
    *,
    prompt: str,
    has_media: bool,
    on_defer: Callable[[str, str], Awaitable[None]] | None = None,
    config_provider: Callable[[], Config] | None = None,
) -> MidTurnGate | None:
    """Bind one response's decision owner without performing inference."""
    settings = mid_turn(config, envelope.agent_name)
    if settings is None:
        return None
    # A later decision can run from a different task; its evaluator still belongs to this reply's policy scope.
    bound_scope = current_ai_policy_scope()

    def bind_evaluator(
        current_config: Config,
        current_settings: MidTurnConfig | None,
    ) -> tuple[Callable[[JudgmentRequest], Awaitable[JudgmentResult[bool]]] | None, float | None]:
        if current_settings is None or (backend := mid_turn_judgment(current_config, current_settings)) is None:
            return None, None
        with rebind_ai_policy_scope(bound_scope), refresh_active_ai_policy_scope(current_config):
            evaluate = create_judgment_evaluator(
                backend,
                current_config,
                runtime_paths,
                owner=f"{runtime_paths.storage_root}:{envelope.agent_name}",
                question_id=MID_TURN_QUESTION.id,
                threshold=current_settings.threshold,
            )
        return evaluate, None if isinstance(backend, LLMJudgmentConfig) else current_settings.threshold

    cached_config = config
    cached_evaluate, cached_threshold = bind_evaluator(config, settings)
    if cached_evaluate is None:
        return None

    async def may_finish(request: JudgmentRequest) -> bool | None:
        nonlocal cached_config, cached_evaluate, cached_threshold
        if config_provider is not None and (current_config := config_provider()) is not cached_config:
            cached_evaluate, cached_threshold = bind_evaluator(
                current_config,
                mid_turn(current_config, envelope.agent_name),
            )
            cached_config = current_config
        evaluate, threshold = cached_evaluate, cached_threshold
        if evaluate is None:
            return None
        return _continuation_verdict(await evaluate(request), threshold)

    return MidTurnGate(
        active_text=None if has_media or message_text_for_judgment(envelope) is None else prompt,
        evaluate=may_finish,
        requester_id=envelope.origin.active_human_requester_id,
        # Keep the reply's framing and acknowledgement stable while changing where new decisions are evaluated.
        instructions=settings.instructions,
        on_defer=(
            partial(on_defer, settings.defer_reaction)
            if on_defer is not None and settings.defer_reaction is not None
            else None
        ),
    )
