"""Pure compaction summarization engine: model loading, cache-warm fork attempt, and XML chunking."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field, replace
from functools import partial
from typing import TYPE_CHECKING, Literal, NamedTuple

from mindroom.ai_policy import AIPolicyError, is_model_allowed, refresh_active_ai_policy_scope
from mindroom.failure_text import failure_text
from mindroom.history.replay import estimate_summary_text_tokens
from mindroom.history.summary_call import (
    DEFAULT_SUMMARY_RETRY_POLICY,
    CompactionForkToolCallError,
    CompactionSummaryIncompleteError,
    CompactionSummaryOutputLimitError,
    SummaryBudgetExceededError,
    generate_compaction_summary,
    is_summary_timeout,
    request_compaction_summary,
)
from mindroom.history.summary_focus import focused_summary_budget, format_compaction_focus
from mindroom.history.summary_fork import prepare_fork_request
from mindroom.history.summary_input import build_summary_input, minimum_summary_input_tokens, whole_run_input_tokens
from mindroom.history.types import COMPACTION_SUMMARY_MIN_INPUT_TOKENS
from mindroom.llm.errors import (
    AuthenticationFailed,
    ContextWindowExceeded,
    ModelSafeguardRefusal,
    ProviderError,
    WarmCacheUnavailableError,
)
from mindroom.logging_config import get_logger
from mindroom.native_compaction import checkpoint_tail, iter_readable_checkpoints, replay_basis
from mindroom.providers import registry as provider_registry
from mindroom.providers.names import serving_model_key
from mindroom.timing import timed
from mindroom.token_counting.counts import count

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Sequence

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.history.summary_call import SummaryUsageRecorder
    from mindroom.history.summary_fork import SummaryFork
    from mindroom.history.types import HistoryScope, ResolvedHistoryExecutionPlan, ResolvedHistorySettings
    from mindroom.llm.provider import ModelIdentity, ModelProvider, ModelSelected
    from mindroom.llm.runs import AnyRunRecord
    from mindroom.llm.usage import MessageMetrics, ProviderCall
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity

logger = get_logger(__name__)

_FORK_FALLBACK_REASONS: tuple[tuple[type[Exception], str], ...] = (
    (ModelSafeguardRefusal, "safeguard_refusal"),
    (CompactionForkToolCallError, "tool_call"),
    (CompactionSummaryOutputLimitError, "output_limit"),
    (SummaryBudgetExceededError, "exceeds_max_summary_tokens"),
    (CompactionSummaryIncompleteError, "incomplete"),
    (ContextWindowExceeded, "context_window_exceeded"),
    (ProviderError, "provider_error"),
)
_FOCUS_BUDGET_ERROR = "Not enough summary input budget; shorten focus and try again."


@dataclass(frozen=True)
class SummaryModel:
    """One routing provider with its configured alias and summary input budget."""

    model: ModelProvider
    name: str
    input_budget_tokens: int
    keeps_thinking_setting: bool = False

    def estimate(self, text: str) -> int:
        """Count a conservative input size for this model."""
        return count(self.model.token_counter, text, upper_bound=True)


@dataclass(frozen=True)
class Summarizer:
    """Immutable summary model and request settings shared across every chunk of one compaction."""

    model: SummaryModel
    prompt: str
    timeout_seconds: float
    history_settings: ResolvedHistorySettings
    session_id: str
    scope: HistoryScope
    on_usage: SummaryUsageRecorder | None
    fallbacks: tuple[SummaryModel, ...] = ()
    on_model_attempt: Callable[[str], None] | None = None
    before_request: Callable[[], None] | None = None
    clock: Callable[[], float] = time.time
    focus_tokens: int = 0
    reserved_fallbacks: frozenset[tuple[str, str]] = frozenset()
    allow_warm_fork: bool = True

    def check_request_allowed(self) -> None:
        """Let the caller stop compaction before paying for a summary attempt."""
        if self.before_request is not None:
            self.before_request()

    def _begin_attempt(self, model_name: str) -> None:
        """Check that the caller is still active and record the model dispatching the request."""
        self.check_request_allowed()
        self._note_model_attempt(model_name)

    def _note_model_attempt(self, model_name: str) -> None:
        if self.on_model_attempt is not None:
            self.on_model_attempt(model_name)


@dataclass
class ChunkState:
    """Mutable state shared across summary chunks in one compaction."""

    current_model: SummaryModel
    fallbacks: tuple[SummaryModel, ...] = ()
    fork: SummaryFork | None = None
    shrunk_budget_tokens: int | None = None
    fork_only: bool = False
    limit_xml_retry: bool = field(default=False, init=False)
    failed_models: set[tuple[str, str]] = field(default_factory=set, init=False)

    def record_failure(self, identity: ModelIdentity, error: Exception) -> None:
        """Exclude the failed route and any provider-reported refused model from later fallback chains."""
        self.failed_models.add(_model_key(identity))
        if isinstance(error, ModelSafeguardRefusal) and error.model_id is not None:
            self.failed_models.add(serving_model_key(error.provider, error.model_id))


@dataclass(frozen=True)
class SummaryChunk:
    """One produced summary chunk, the stored runs it covers, and the serving model."""

    summary: str
    included_runs: list[AnyRunRecord]
    model_name: str
    model_id: str


class _SummarySource(NamedTuple):
    previous_summary: str | None
    runs: Sequence[AnyRunRecord]


@timed("system_prompt_assembly.history_prepare.compaction_model_init")
def _load_compaction_model(
    config: Config,
    runtime_paths: RuntimePaths,
    model_name: str,
    *,
    execution_identity: ToolExecutionIdentity | None = None,
) -> ModelProvider:
    return provider_registry.build_model_provider(
        config,
        runtime_paths,
        model_name,
        execution_identity=execution_identity,
    )


def _model_key(identity: ModelIdentity) -> tuple[str, str]:
    return serving_model_key(identity.provider, identity.id)


def load_summarizer(
    execution_plan: ResolvedHistoryExecutionPlan,
    history_settings: ResolvedHistorySettings,
    *,
    config: Config,
    runtime_paths: RuntimePaths,
    session_id: str,
    scope: HistoryScope,
    on_usage: SummaryUsageRecorder | None,
    focus: str | None = None,
    on_model_attempt: Callable[[str], None] | None = None,
    active_model: ModelProvider | None = None,
    active_config: Config | None = None,
    execution_identity: ToolExecutionIdentity | None = None,
) -> Summarizer:
    """Load summary models on a worker thread, reusing the turn's provider only for its bound alias."""
    plan = execution_plan
    assert plan.summary_input_budget_tokens is not None
    steer = format_compaction_focus(focus)
    input_budget = focused_summary_budget(plan.summary_input_budget_tokens, steer)
    if steer and input_budget < COMPACTION_SUMMARY_MIN_INPUT_TOKENS:
        raise SummaryBudgetExceededError(_FOCUS_BUDGET_ERROR)
    primary = plan.compaction_model_name
    active_config = active_config or config
    models: dict[tuple[str, str], SummaryModel] = {}
    primary_error: Exception | None = None
    load = partial(_load_compaction_model, config, runtime_paths, execution_identity=execution_identity)
    with refresh_active_ai_policy_scope(config):
        candidates = _compaction_candidates(plan, config, active_config, active_model, steer, input_budget)
        for index, (name, budget, bound) in enumerate(candidates):
            try:
                provider = bound if bound is not None else load(name)
            except Exception as exc:
                if index == 0:
                    # Keep an AI policy denial fail-closed; only a dedicated summary model can be replaced at load.
                    if plan.active_model_name == primary or len(candidates) == 1 or isinstance(exc, AIPolicyError):
                        raise
                    primary_error = exc
                logger.warning(
                    "Compaction model failed to load; trying any remaining candidates",
                    session_id=session_id,
                    scope=scope.key,
                    compaction_model=primary,
                    model_name=name,
                    error=failure_text(exc),
                )
                continue
            # Deduplicate serving routes only after their aliases load and pass policy checks.
            key = _model_key(provider.identity)
            if (prior := models.get(key)) is not None:
                if prior.name == primary and name == history_settings.compaction_config.fallback_model:
                    logger.warning(
                        "Compaction fallback resolves to the primary serving model; skipping duplicate fallback",
                        compaction_model=primary,
                        fallback_model=name,
                    )
                continue
            cfg = (active_config if bound is not None else config).models.get(name)
            keeps = bool(cfg and cfg.reasoning and cfg.reasoning.default == "off")
            models[key] = SummaryModel(provider, name, budget, keeps)
    if not models:
        assert primary_error is not None
        raise primary_error
    first, *fallbacks = models.values()
    return Summarizer(
        first,
        config.get_prompt("COMPACTION_SUMMARY_PROMPT") + steer,
        plan.compaction_timeout_seconds,
        history_settings,
        session_id,
        scope,
        on_usage,
        fallbacks=tuple(fallbacks),
        on_model_attempt=on_model_attempt,
        focus_tokens=plan.summary_input_budget_tokens - input_budget,
        # The outer loop owns these routes' input budgets, retries, and later chunks.
        reserved_fallbacks=frozenset(_model_key(fallback.model.identity) for fallback in fallbacks),
        # A promoted fallback can reuse a warm request only if it kept the turn's provider binding.
        allow_warm_fork=primary_error is None or first.model is active_model,
    )


def _compaction_candidates(
    plan: ResolvedHistoryExecutionPlan,
    config: Config,
    active_config: Config,
    active_model: ModelProvider | None,
    steer: str,
    input_budget: int,
) -> list[tuple[str, int, ModelProvider | None]]:
    candidates: list[tuple[str, int, ModelProvider | None]] = [(plan.compaction_model_name, input_budget, None)]
    # Without an implicit candidate, a known window is too small; an unknown window does not cap the authored budget.
    active_budget = next(
        (c.input_budget_tokens for c in plan.compaction_fallbacks if not c.authored),
        0 if plan.active_context_window is not None else None,
    )
    for candidate in plan.compaction_fallbacks:
        name = candidate.model_name
        budget = candidate.input_budget_tokens
        bound = active_model
        if candidate.authored:
            # Other aliases and config generations must resolve their own credentials through the registry.
            if (
                bound is not None
                and active_config is config
                and name == plan.active_model_name
                and plan.compaction_model_name != plan.active_model_name
            ):
                if not is_model_allowed(config.ai_policy, config.models, name, purpose="chat"):
                    continue
                budget = min(budget, active_budget) if active_budget is not None else budget
            else:
                bound = None
        elif bound is None:
            continue
        budget = focused_summary_budget(budget, steer)
        if budget >= COMPACTION_SUMMARY_MIN_INPUT_TOKENS:
            candidates.append((name, budget, bound))
    return candidates


async def _check_summary_budget(summary: str, max_summary_tokens: int | None, model: ModelProvider | None) -> None:
    if max_summary_tokens is None or model is None:
        return
    tokens = await asyncio.to_thread(estimate_summary_text_tokens, summary, model, upper_bound=True)
    if tokens > max_summary_tokens:
        msg = f"The summary exceeds the history budget ({tokens} estimated tokens; {max_summary_tokens} available)."
        raise SummaryBudgetExceededError(msg)


def _after_native_checkpoint(previous_summary: str | None, runs: Sequence[AnyRunRecord]) -> _SummarySource | None:
    """Split off what the latest readable native checkpoint summarizes, computing ``replay_basis`` lazily.

    A provider checkpoint stands in only while its recorded basis still matches ``previous_summary`` and the prior
    runs (an approval-paused run sorts after the turns it waited for, and retiring a summary keeps its runs). Its own
    run stays from the checkpoint on so the resulting summary always folds that run, and editing or redacting it
    removes the summary too.
    """
    basis_by_index: dict[int, str] = {}
    for index, position, after, recorded_basis, summary in iter_readable_checkpoints(runs):
        covered = index + after
        if (expected := basis_by_index.get(covered)) is None:
            expected = basis_by_index[covered] = replay_basis(previous_summary, runs[:covered])
        if recorded_basis == expected:
            if after:
                return _SummarySource(summary, runs[covered:])
            tail = replace(runs[index], messages=checkpoint_tail(runs[index].messages, position))
            return _SummarySource(summary, [tail, *runs[index + 1 :]])
    return None


def _elapsed_ms(started: float) -> int:
    return int((asyncio.get_running_loop().time() - started) * 1000)


def _serving_model(
    summarizer: Summarizer,
    model: SummaryModel,
    selections: list[ModelSelected],
) -> tuple[str, ModelIdentity]:
    if not selections:
        return model.name, model.model.identity
    selected = selections[-1]
    if selected.model_name != model.name:
        summarizer._note_model_attempt(selected.model_name)
    return selected.model_name, selected.identity


def _fork_fallback_reason(state: ChunkState, identity: ModelIdentity, error: Exception) -> str:
    # Fork eligibility matches the primary identity, but dispatch can select an inner fallback.
    if isinstance(error, (AuthenticationFailed, ModelSafeguardRefusal)):
        state.record_failure(identity, error)
    reason = (
        "timeout"
        if is_summary_timeout(error)
        else next((r for kind, r in _FORK_FALLBACK_REASONS if isinstance(error, kind)), "empty_or_invalid")
    )
    state.limit_xml_retry = reason in {"safeguard_refusal", "timeout"}
    return reason


async def _try_fork_summary(
    summarizer: Summarizer,
    state: ChunkState,
    runs: Sequence[AnyRunRecord],
    max_summary_tokens: int | None,
    model: ModelProvider | None,
) -> SummaryChunk | None:
    fork, state.fork = state.fork, None
    assert fork is not None
    fork_request, skip_reason = (
        await asyncio.to_thread(
            prepare_fork_request,
            fork,
            summary_prompt=summarizer.prompt,
            summary_model_identity=state.current_model.model.identity,
            fork_only=state.fork_only,
            clock=summarizer.clock,
        )
        if state.fork_only or summarizer.allow_warm_fork
        else (None, "different_provider_binding")
    )
    fields = {"session_id": summarizer.session_id, "scope": summarizer.scope.key, "mid_turn": fork.mid_turn}
    if fork_request is None:
        logger.info(
            "Compaction fork skipped",
            **fields,
            compaction_strategy="skipped" if state.fork_only else "xml",
            fork_skip_reason=skip_reason,
            model_name=state.current_model.name,
        )
        return None
    overrides = fork_request.overrides
    exclusions = (
        overrides.excluded_fallbacks if state.fork_only else summarizer.reserved_fallbacks.union(state.failed_models)
    )
    # A fork-only call cannot make progress when even the minimum replay wrapper will not fit.
    await _check_summary_budget("", max_summary_tokens if state.fork_only else None, model)

    last_usage: MessageMetrics | None = None
    started = asyncio.get_running_loop().time()

    async def on_usage(
        identity: ModelIdentity,
        usage: MessageMetrics,
        *,
        provider_calls: tuple[ProviderCall, ...] = (),
    ) -> None:
        nonlocal last_usage
        if usage.reported:
            last_usage = usage
        if summarizer.on_usage is not None:
            await summarizer.on_usage(identity, usage, provider_calls=provider_calls)

    selections: list[ModelSelected] = []

    def log_outcome(event: str, *, info: bool = False, **extra: object) -> tuple[str, ModelIdentity]:
        name, identity = _serving_model(summarizer, state.current_model, selections)
        tok = last_usage.tokens if last_usage else None
        toks = {k: getattr(tok, k, None) for k in ("input_tokens", "cache_read_tokens", "cache_write_tokens")}
        log = logger.info if info else logger.warning
        log(event, **fields, **toks, duration_ms=_elapsed_ms(started), **extra, model_name=name)
        return name, identity

    summarizer._begin_attempt(state.current_model.name)
    try:
        summary = await request_compaction_summary(
            model=fork.sizer.model,
            request=replace(fork_request, overrides=replace(overrides, excluded_fallbacks=exclusions)),
            timeout_seconds=summarizer.timeout_seconds,
            on_usage=on_usage,
            reject_tool_calls=True,
            on_model_selected=selections.append,
        )
        await _check_summary_budget(summary, max_summary_tokens, model)
    except WarmCacheUnavailableError as exc:
        log_outcome("Compaction fork skipped", info=True, compaction_strategy="skipped", fork_skip_reason=str(exc))
        return None
    except Exception as exc:
        if isinstance(exc, AuthenticationFailed) and (state.fork_only or not state.fallbacks):
            raise
        if state.fork_only:
            log_outcome("Compaction fork failed", compaction_strategy="fork", error=failure_text(exc))
            raise
        identity = selections[-1].identity if selections else fork.sizer.model.identity
        log_outcome(
            "Compaction fork failed; falling back to XML summary",
            compaction_strategy="xml",
            fork_fallback_reason=_fork_fallback_reason(state, identity, exc),
            error=failure_text(exc),
        )
        return None

    serving_name, identity = log_outcome("Compaction fork completed", info=True, compaction_strategy="fork")
    return SummaryChunk(summary, list(runs), serving_name, identity.id)


async def _build_from_sources(
    sources: Sequence[_SummarySource],
    settings: ResolvedHistorySettings,
    max_tokens: int,
    est: Callable[[str], int],
) -> tuple[str, list[AnyRunRecord], _SummarySource]:
    for src in sources:
        text, built = await asyncio.to_thread(
            build_summary_input,
            previous_summary=src.previous_summary,
            compacted_runs=src.runs,
            history_settings=settings,
            max_input_tokens=max_tokens,
            token_estimator=est,
        )
        if built or (not src.runs and sources[-1].runs and await asyncio.to_thread(est, text) <= max_tokens):
            return text, built, src
    return "", [], sources[-1]


type _XmlInput = tuple[str, list[AnyRunRecord], _SummarySource]
type _XmlBuilder = Callable[[int, Callable[[str], int]], Awaitable[_XmlInput]]
type _XmlBudget = Literal["each_chunk", "last_chunk", "none"]


async def _switch_to_xml_fallback(
    st: ChunkState,
    build: _XmlBuilder,
    current: _XmlInput | None,
) -> _XmlInput | None:
    while st.fallbacks:
        model, st.fallbacks = st.fallbacks[0], st.fallbacks[1:]
        if _model_key(model.model.identity) in st.failed_models:
            continue
        if current is not None and await asyncio.to_thread(model.estimate, current[0]) <= model.input_budget_tokens:
            xml = current
        else:
            xml = await build(model.input_budget_tokens, model.estimate)
        if xml[0]:
            st.current_model = model
            st.shrunk_budget_tokens = None
            st.limit_xml_retry = False
            return xml
    return None


async def summarize_chunk(
    summarizer: Summarizer,
    previous_summary: str | None,
    runs: Sequence[AnyRunRecord],
    *,
    state: ChunkState | None = None,
    max_summary_tokens: int | None = None,
    model: ModelProvider | None = None,
    xml_budget: _XmlBudget = "each_chunk",
) -> SummaryChunk | None:
    """Try the warm fork once, else summarize an XML prefix unless the caller requires a fork."""
    st = state if state is not None else ChunkState(summarizer.model, summarizer.fallbacks)
    if (
        st.fork is not None
        and runs
        and (chunk := await _try_fork_summary(summarizer, st, runs, max_summary_tokens, model)) is not None
    ):
        return chunk
    if st.fork_only:
        return None
    return await _summarize_xml_chunk(
        summarizer,
        previous_summary,
        runs,
        st,
        max_summary_tokens=max_summary_tokens,
        model=model,
        xml_budget=xml_budget,
    )


async def _start_xml_chunk(
    st: ChunkState,
    build: _XmlBuilder,
    source: _SummarySource,
    summarizer: Summarizer,
) -> tuple[int, _XmlInput]:
    # Prefer a distinct XML fallback after a refusal or authentication failure in the fork.
    if (
        _model_key(st.current_model.model.identity) in st.failed_models
        and (fork_fallback := await _switch_to_xml_fallback(st, build, None)) is not None
    ):
        return st.current_model.input_budget_tokens, fork_fallback

    estimator = st.current_model.estimate
    full_budget = budget = st.current_model.input_budget_tokens
    if st.shrunk_budget_tokens is not None and source.runs:
        first_tokens = await asyncio.to_thread(
            whole_run_input_tokens,
            previous_summary=source.previous_summary,
            first_run=source.runs[0],
            history_settings=summarizer.history_settings,
            token_estimator=estimator,
        )
        budget = min(budget, max(st.shrunk_budget_tokens, first_tokens))
    initial = await build(budget, estimator)
    if not initial[0]:
        # A later model may fit the same accumulated summary and remaining runs without losing work.
        if (fallback := await _switch_to_xml_fallback(st, build, None)) is not None:
            return st.current_model.input_budget_tokens, fallback
        if summarizer.focus_tokens and (await build(full_budget + summarizer.focus_tokens, estimator))[0]:
            raise SummaryBudgetExceededError(_FOCUS_BUDGET_ERROR)
    return budget, initial


async def _summarize_xml_chunk(  # noqa: PLR0915
    summarizer: Summarizer,
    previous_summary: str | None,
    runs: Sequence[AnyRunRecord],
    st: ChunkState,
    *,
    max_summary_tokens: int | None,
    model: ModelProvider | None,
    xml_budget: _XmlBudget,
) -> SummaryChunk | None:
    original = _SummarySource(previous_summary, runs)
    sources = [src for src in (_after_native_checkpoint(previous_summary, runs), original) if src is not None]
    build = partial(_build_from_sources, sources, summarizer.history_settings)

    budget, xml = await _start_xml_chunk(st, build, sources[0], summarizer)
    if not xml[0]:
        return None
    default_retry = DEFAULT_SUMMARY_RETRY_POLICY
    retry = replace(default_retry, max_attempts=1) if st.limit_xml_retry else default_retry
    st.limit_xml_retry = False

    async def minimum_tokens() -> int:
        estimator = st.current_model.estimate
        if not xml[2].runs:
            return await asyncio.to_thread(estimator, xml[0])
        source = xml[2]
        return await asyncio.to_thread(
            minimum_summary_input_tokens,
            previous_summary=source.previous_summary,
            first_run=source.runs[0],
            token_estimator=estimator,
        )

    min_tokens = await minimum_tokens()
    attempt = 1
    attempted_models: set[tuple[str, str]] = set()
    while True:
        summary_input, included_runs, source = xml
        summary_model = st.current_model
        estimator = summary_model.estimate
        input_est = await asyncio.to_thread(estimator, summary_input)
        covered = len(original.runs) - len(source.runs)
        folded_count = covered + len(included_runs)
        check_replay_fit = xml_budget == "each_chunk" or (xml_budget == "last_chunk" and folded_count == len(runs))
        fields = {
            "session_id": summarizer.session_id,
            "scope": summarizer.scope.key,
            "model_name": summary_model.name,
            "attempt": attempt,
            "native_checkpoint": source is not original,
            "native_checkpoint_runs": covered,
            "candidate_runs": len(source.runs),
            "included_runs": len(included_runs),
            "summary_input_estimate": input_est,
            "summary_input_budget_tokens": budget,
            "timeout_seconds": summarizer.timeout_seconds,
        }
        summarizer._begin_attempt(summary_model.name)
        started = asyncio.get_running_loop().time()
        logger.info("Compaction summary chunk request", **fields)
        selections: list[ModelSelected] = []
        try:
            try:
                summary = await generate_compaction_summary(
                    model=summary_model.model,
                    summary_input=summary_input,
                    summary_prompt=summarizer.prompt,
                    timeout_seconds=summarizer.timeout_seconds,
                    keep_thinking_setting=summary_model.keeps_thinking_setting,
                    on_usage=summarizer.on_usage,
                    allow_transient_fallback=attempt >= retry.max_attempts,
                    excluded_fallbacks=summarizer.reserved_fallbacks.union(st.failed_models),
                    on_model_selected=selections.append,
                )
            finally:
                serving_name, serving_identity = _serving_model(summarizer, summary_model, selections)
                fields["model_name"] = serving_name
            await _check_summary_budget(summary, max_summary_tokens if check_replay_fit else None, model)
        except Exception as exc:
            attempted_models.update(_model_key(selection.identity) for selection in selections)
            logger.warning(
                "Compaction summary chunk failed",
                **fields,
                duration_ms=_elapsed_ms(started),
                error=failure_text(exc),
            )
            decision = retry.retry_budget(
                attempt=attempt,
                budget=budget,
                input_tokens=input_est,
                minimum_progress_input_tokens=min_tokens,
                error=exc,
            )
            if decision is not None:
                if decision.kind == "same-budget-transient":
                    await asyncio.sleep(retry.same_input_retry_delay_seconds)
                    attempt += 1
                    continue
                rebuilt = await build(decision.budget, estimator)
                if rebuilt[0] and await asyncio.to_thread(estimator, rebuilt[0]) < input_est:
                    xml = rebuilt
                    budget = st.shrunk_budget_tokens = decision.budget
                    attempt += 1
                    continue

            # Don't reenter exhausted inner routes from a later outer model's provider chain.
            st.failed_models.update(attempted_models)
            st.record_failure(summary_model.model.identity, exc)
            attempted_models.clear()
            current = xml if budget == summary_model.input_budget_tokens else None
            fallback_xml = await _switch_to_xml_fallback(st, build, current)
            if fallback_xml is None:
                raise
            fb, xml = st.current_model, fallback_xml
            logger.info(
                "Compaction summary failed; switching to fallback model",
                session_id=summarizer.session_id,
                scope=summarizer.scope.key,
                attempt=attempt,
                failed_model=serving_name,
                fallback_model=fb.name,
                fallback_summary_input_budget_tokens=fb.input_budget_tokens,
            )
            budget = fb.input_budget_tokens
            attempt, retry = 1, default_retry
            min_tokens = await minimum_tokens()
            continue
        logger.info(
            "Compaction summary chunk completed",
            **fields,
            compaction_strategy="xml",
            duration_ms=_elapsed_ms(started),
        )
        return SummaryChunk(summary, list(runs[:folded_count]), serving_name, serving_identity.id)


async def summarize_runs(
    summarizer: Summarizer,
    previous_summary: str | None,
    runs: Sequence[AnyRunRecord],
    *,
    fork: SummaryFork | None = None,
    max_summary_tokens: int | None = None,
    model: ModelProvider | None = None,
    enforce_xml_budget: bool = False,
) -> tuple[str, str]:
    """Return the cumulative summary and its final serving model name without writing anything.

    When ``enforce_xml_budget`` is False (run-local mid-turn compaction), ``max_summary_tokens`` still gates the warm
    fork so an oversized fork falls back to XML while the final run-local request is checked against ``fit_limit``.
    """
    state = ChunkState(summarizer.model, summarizer.fallbacks, fork=fork)
    summary, remaining = previous_summary, list(runs)
    serving_name = summarizer.model.name
    while remaining:
        chunk = await summarize_chunk(
            summarizer,
            summary,
            remaining,
            state=state,
            max_summary_tokens=max_summary_tokens,
            model=model,
            xml_budget="last_chunk" if enforce_xml_budget else "none",
        )
        if chunk is None:
            msg = "No compactable content fit the summary input budget."
            raise RuntimeError(msg)
        summary, serving_name = chunk.summary, chunk.model_name
        remaining = remaining[len(chunk.included_runs) :]
    assert summary is not None
    return summary, serving_name


__all__ = [
    "ChunkState",
    "Summarizer",
    "SummaryChunk",
    "SummaryModel",
    "load_summarizer",
    "summarize_chunk",
    "summarize_runs",
]
