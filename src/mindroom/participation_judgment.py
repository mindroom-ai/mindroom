"""Bind the shared participation rubric to a configured judgment backend."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mindroom.ai_policy import current_ai_policy_scope, rebind_ai_policy_scope, refresh_active_ai_policy_scope
from mindroom.config.judgment_resolution import participation as live_participation
from mindroom.config.judgment_resolution import participation_judgment
from mindroom.entity_resolution import current_internal_sender_ids
from mindroom.judgment.evaluator import create_judgment_evaluator
from mindroom.judgment.state import JudgmentMessage, fit_judgment_request
from mindroom.participation import PARTICIPATION_QUESTION, ParticipationDecider, ParticipationDecision
from mindroom.requester_identity import mindroom_user_id

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from mindroom.config.judgment import JudgmentConfig
    from mindroom.config.main import Config
    from mindroom.config.participation import ParticipationConfig
    from mindroom.constants import RuntimePaths
    from mindroom.judgment.answers import JudgmentResult
    from mindroom.judgment.state import JudgmentRequest

__all__ = ["create_participation_decider", "live_participation_settings"]


def live_participation_settings(
    participation: ParticipationConfig,
    initial_config: Config,
    current_config: Config,
    agent_name: str,
) -> ParticipationConfig | None:
    """Refresh participation on reload only when it was configured at admission and the agent still exists."""
    if (
        current_config is initial_config
        or agent_name not in current_config.agents
        or live_participation(initial_config, agent_name) is None
    ):
        return participation
    return live_participation(current_config, agent_name)


def create_participation_decider(
    participation: ParticipationConfig,
    config: Config,
    runtime_paths: RuntimePaths,
    *,
    agent_name: str,
    config_provider: Callable[[], Config] | None = None,
) -> ParticipationDecider | None:
    """Map the common yes/no/abstain outcome to the participation lifecycle."""
    bound_scope = current_ai_policy_scope()

    def bind(
        current_config: Config,
        settings: ParticipationConfig,
    ) -> tuple[JudgmentConfig, Callable[[JudgmentRequest], Awaitable[JudgmentResult[bool]]], str] | None:
        if (backend := participation_judgment(current_config, settings)) is None:
            return None
        with rebind_ai_policy_scope(bound_scope), refresh_active_ai_policy_scope(current_config):
            evaluate = create_judgment_evaluator(
                backend,
                current_config,
                runtime_paths,
                owner=f"{runtime_paths.storage_root}:{agent_name}",
                question_id=PARTICIPATION_QUESTION.id,
                threshold=settings.threshold,
            )
        # The judge knows the agent's name, so a message naming it reads as addressed to it.
        display_name = (
            current_config.entity_display_name(agent_name)
            if agent_name in current_config.agents
            else config.entity_display_name(agent_name)
        )
        instructions = f"The assistant is {display_name}. {settings.instructions}"
        return (backend, evaluate, instructions.strip()) if evaluate is not None else None

    initial = bind(config, participation) if config_provider is None else None
    if config_provider is None and initial is None:
        return None

    async def decide(messages: tuple[JudgmentMessage, ...]) -> ParticipationDecision | str:
        if not messages:
            return "missing_essential_input"
        current_config = config
        judge = initial
        if config_provider is not None:
            current_config = config_provider()
            settings = live_participation_settings(participation, config, current_config, agent_name)
            if settings is None:
                return ParticipationDecision(action="error", reason="participation_disabled")
            judge = bind(current_config, settings)
        if judge is None:
            return "no_judgment_backend"
        backend, evaluate, instructions = judge
        agents = current_internal_sender_ids(current_config, runtime_paths) - {
            mindroom_user_id(current_config, runtime_paths),
        }
        request = fit_judgment_request(
            PARTICIPATION_QUESTION,
            messages[:-1],
            messages[-1],
            instructions=instructions,
            max_context_messages=len(messages) - 1,
            agent_ids=agents,
        )
        if request is None:
            return "essential_input_redacted"
        result = await evaluate(request)
        return (
            ParticipationDecision(
                action="respond" if result.decision else "stay_silent",
                reason=f"judgment_backend={backend.provider};decision={result.decision}",
            )
            if result.decision is not None
            else request.incomplete_reason or result.failure or "abstained"
        )

    return decide
