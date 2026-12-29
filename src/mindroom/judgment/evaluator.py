"""Bind judgment backends and record comparable outcome metrics for any task."""

from __future__ import annotations

import asyncio
from contextlib import nullcontext
from dataclasses import dataclass
from functools import partial
from time import perf_counter
from typing import TYPE_CHECKING, Literal

from mindroom.ai_policy import (
    check_tags_allowed,
    current_ai_policy_scope,
    rebind_ai_policy_scope,
    refresh_active_ai_policy_scope,
)
from mindroom.budgets.pricing import model_prices
from mindroom.config.judgment import GeminiDecisionsJudgmentConfig, LLMJudgmentConfig, OpenAIDecisionsJudgmentConfig
from mindroom.credentials.environment import get_secret_from_env
from mindroom.credentials.sync import get_api_key_for_provider, get_api_key_for_service
from mindroom.judgment._provider_calls import capture_provider_calls
from mindroom.judgment.answers import ChoiceDecision, JudgmentError, JudgmentResult
from mindroom.judgment.client import JudgmentClient
from mindroom.judgment.execution import SHARED_CAPACITY
from mindroom.judgment.gemini_decisions import GEMINI_DECISIONS
from mindroom.judgment.llm import judge_choice_with_llm, judge_with_llm
from mindroom.judgment.observation import JudgmentSummary, current_judgment_observer
from mindroom.judgment.openai_decisions import OPENAI_DECISIONS
from mindroom.judgment.typesafe import SYSTEM_ONE
from mindroom.logging_config import get_logger
from mindroom.usage.settlement import price_provider_calls

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from mindroom.config.judgment import JudgmentConfig, ProbabilityJudgmentConfig
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.judgment.answers import JudgmentFailure
    from mindroom.judgment.execution import JudgmentCapacity
    from mindroom.judgment.observation import JudgmentObserver
    from mindroom.judgment.state import JudgmentRequest
    from mindroom.llm.usage import ProviderCall

__all__ = ["BatchEvaluator", "create_batch_evaluator", "create_choice_evaluator", "create_judgment_evaluator"]

logger = get_logger(__name__)

type _JudgmentEvaluator[T] = Callable[[JudgmentRequest], Awaitable[JudgmentResult[T]]]
# A batch has one question id per question, so its logs name the batch instead.
_BATCH = "batch"


def create_judgment_evaluator(
    settings: JudgmentConfig,
    config: Config,
    runtime_paths: RuntimePaths,
    *,
    owner: str,
    question_id: str,
    threshold: float,
    summary_question_id: str | None = None,
) -> _JudgmentEvaluator[bool] | None:
    """Bind a boolean backend without starting an inference request."""
    with refresh_active_ai_policy_scope(config):
        if isinstance(settings, LLMJudgmentConfig):
            evaluate = partial(
                judge_with_llm,
                settings=settings,
                config=config,
                runtime_paths=runtime_paths,
                owner=owner,
            )
        elif _probability_blocked(settings, config):
            evaluate = _policy_blocked_evaluator
        else:
            client = _probability_client(settings, runtime_paths, question_id=question_id, threshold=threshold)
            if client is None:
                return None
            evaluate = partial(client.judge, owner=owner, allow_network=True)
        return _logged_evaluator(
            evaluate,
            settings,
            question_id=question_id,
            threshold=None if isinstance(settings, LLMJudgmentConfig) else threshold,
            summary_question_id=summary_question_id,
            config=config,
        )


def create_choice_evaluator(
    settings: JudgmentConfig,
    config: Config,
    runtime_paths: RuntimePaths,
    *,
    owner: str,
    question_id: str,
    threshold: float,
) -> _JudgmentEvaluator[ChoiceDecision] | None:
    """Bind a choice backend without starting an inference request."""
    with refresh_active_ai_policy_scope(config):
        if isinstance(settings, LLMJudgmentConfig):
            evaluate = partial(
                judge_choice_with_llm,
                settings=settings,
                config=config,
                runtime_paths=runtime_paths,
                owner=owner,
            )
        elif _probability_blocked(settings, config):
            evaluate = _policy_blocked_evaluator
        else:
            client = _probability_client(settings, runtime_paths, question_id=question_id, threshold=threshold)
            if client is None:
                return None
            evaluate = partial(client.judge_choice, owner=owner, allow_network=True)
        return _logged_evaluator(
            evaluate,
            settings,
            question_id=question_id,
            threshold=None if isinstance(settings, LLMJudgmentConfig) else threshold,
            kind="choice",
            config=config,
        )


@dataclass(frozen=True, slots=True)
class BatchEvaluator:
    """A bound batch backend: ``fits`` says whether a request's wire body fits, ``evaluate`` judges it."""

    evaluate: _JudgmentEvaluator[tuple[float | None, ...]]
    fits: Callable[[JudgmentRequest], bool]


def create_batch_evaluator(
    settings: ProbabilityJudgmentConfig,
    runtime_paths: RuntimePaths,
    *,
    owner: str,
    capacity: JudgmentCapacity,
    summary_question_id: str,
    threshold: float,
) -> BatchEvaluator | None:
    """Bind a probability backend's batched predicates under their own capacity."""
    client = _probability_client(settings, runtime_paths, question_id=_BATCH, threshold=threshold, capacity=capacity)
    if client is None:
        return None
    return BatchEvaluator(
        evaluate=_logged_evaluator(
            partial(client.judge_many, owner=owner, allow_network=True),
            settings,
            question_id=_BATCH,
            threshold=threshold,
            kind="batch",
            summary_question_id=summary_question_id,
        ),
        fits=client.batch_fits,
    )


def _probability_blocked(settings: ProbabilityJudgmentConfig, config: Config | None) -> bool:
    alias = settings.provider
    if config is not None:
        alias = next((name for name, candidate in config.judgments.items() if candidate is settings), None) or next(
            (name for name, candidate in config.judgments.items() if candidate == settings),
            settings.provider,
        )
    destination = f"judgments.{alias}"
    return (
        check_tags_allowed(
            config.ai_policy if config is not None else None,
            purpose="judgment",
            destination=destination,
            tags=settings.tags,
            site=destination,
            consequence="abstained",
        )
        is not None
    )


async def _policy_blocked_evaluator[T](request: JudgmentRequest) -> JudgmentResult[T]:
    return JudgmentResult(
        decision=None,
        probability=None,
        failure="policy_blocked",
        model_id=None,
        latency_ms=0,
        input_tokens=None,
        output_tokens=None,
        state_bytes=request.state_bytes,
    )


def _probability_client(
    settings: ProbabilityJudgmentConfig,
    runtime_paths: RuntimePaths,
    *,
    question_id: str,
    threshold: float,
    capacity: JudgmentCapacity = SHARED_CAPACITY,
) -> JudgmentClient | None:
    credentials_service = None
    if isinstance(settings, OpenAIDecisionsJudgmentConfig | GeminiDecisionsJudgmentConfig):
        credentials_service = settings.credentials_service
        if isinstance(settings, GeminiDecisionsJudgmentConfig):
            wire, provider = GEMINI_DECISIONS, "google"
        else:
            wire, provider = OPENAI_DECISIONS, "openai"
        key = (
            get_api_key_for_provider(provider, runtime_paths)
            if credentials_service is None
            else get_api_key_for_service(credentials_service, runtime_paths)
        )
    else:
        wire, key = SYSTEM_ONE, get_secret_from_env("TYPESAFE_API_KEY", runtime_paths=runtime_paths)
    key = (key or "").strip()
    if not key:
        logger.info(
            "Judgment fallback",
            question=question_id,
            backend=settings.provider,
            failure="missing_credential",
            credentials_service=credentials_service,
        )
        return None
    return JudgmentClient(
        api_key=key,
        wire=wire,
        threshold=threshold,
        timeout_seconds=settings.timeout_seconds,
        capacity=capacity,
    )


def _logged_decision(decision: object) -> object:
    """A batch's decision as counts, so one rerank logs two numbers instead of one probability per candidate."""
    if isinstance(decision, tuple):
        return {"probabilities": len(decision), "refused": sum(probability is None for probability in decision)}
    return decision


def _summarize_decision(
    decision: object,
    failure: JudgmentFailure | Literal["cancelled"] | None,
) -> tuple[bool | str | None, int | None, int | None, Literal["answered", "abstained", "failed", "cancelled"]]:
    answered, refused = None, None
    if isinstance(decision, tuple):
        refused = sum(value is None for value in decision)
        answered = len(decision) - refused
    choice: bool | str | None = decision if isinstance(decision, bool) else None
    if isinstance(decision, ChoiceDecision):
        choice = decision.option
    outcome: Literal["answered", "abstained", "failed", "cancelled"]
    if failure == "cancelled":
        outcome = "cancelled"
    elif failure is not None:
        outcome = "failed"
    else:
        outcome = "abstained" if decision is None or answered == 0 else "answered"
    return choice, answered, refused, outcome


def _logged_evaluator[T](
    evaluate: _JudgmentEvaluator[T],
    settings: JudgmentConfig,
    *,
    question_id: str,
    threshold: float | None,
    kind: Literal["boolean", "choice", "batch"] = "boolean",
    summary_question_id: str | None = None,
    config: Config | None = None,
) -> _JudgmentEvaluator[T]:
    bound_scope = current_ai_policy_scope()
    model_alias = settings.model if isinstance(settings, LLMJudgmentConfig) else None

    def _emit(
        request: JudgmentRequest,
        *,
        result: JudgmentResult[T] | None,
        failure: JudgmentFailure | Literal["cancelled"] | None,
        latency_ms: int,
        observer: JudgmentObserver | None,
        calls: tuple[ProviderCall, ...],
    ) -> None:
        logger.info(
            "Judgment evaluated",
            question=question_id,
            backend=settings.provider,
            model=None if result is None else result.model_id,
            model_alias=model_alias,
            decision=None if result is None else _logged_decision(result.decision),
            probability=None if result is None else result.probability,
            threshold=threshold,
            failure=failure,
            latency_ms=latency_ms,
            input_tokens=None if result is None else result.input_tokens,
            output_tokens=None if result is None else result.output_tokens,
            state_bytes=request.state_bytes if result is None else result.state_bytes,
            incomplete_reason=request.incomplete_reason,
        )

        if observer is None:
            return
        choice, answered, refused, outcome = _summarize_decision(None if result is None else result.decision, failure)
        priced_calls, _ = price_provider_calls(calls, model_prices(config) if config is not None else {})
        summary = JudgmentSummary(
            question_id=summary_question_id or question_id,
            kind=kind,
            backend=settings.provider,
            outcome=outcome,
            latency_ms=latency_ms,
            state_bytes=request.state_bytes if result is None else result.state_bytes,
            model_name=model_alias,
            model_id=None if result is None else result.model_id,
            decision=choice,
            probability=None if result is None else result.probability,
            threshold=threshold,
            failure=None if failure == "cancelled" else failure,
            input_tokens=None if result is None else result.input_tokens,
            output_tokens=None if result is None else result.output_tokens,
            batch_answered=answered,
            batch_abstained=refused,
            provider_calls=priced_calls,
        )
        try:
            observer(summary)
        except Exception:
            logger.warning("Judgment observer failed")

    async def logged(request: JudgmentRequest) -> JudgmentResult[T]:
        observer = current_judgment_observer()
        started = perf_counter()
        result: JudgmentResult[T] | None = None
        failure: JudgmentFailure | Literal["cancelled"] | None = None
        with capture_provider_calls() if observer is not None else nullcontext(()) as calls:
            try:
                with (
                    rebind_ai_policy_scope(bound_scope),
                    refresh_active_ai_policy_scope(config) if config is not None else nullcontext(),
                ):
                    if not isinstance(settings, LLMJudgmentConfig) and _probability_blocked(settings, config):
                        result = await _policy_blocked_evaluator(request)
                    else:
                        result = await evaluate(request)
            except asyncio.CancelledError:
                failure = "cancelled"
                raise
            except Exception as error:
                failure = error.failure if isinstance(error, JudgmentError) else "provider_error"
                raise
            finally:
                _emit(
                    request,
                    result=result,
                    failure=failure if result is None else result.failure,
                    latency_ms=round((perf_counter() - started) * 1000) if result is None else result.latency_ms,
                    observer=observer,
                    calls=tuple(calls),
                )

        return result

    return logged
