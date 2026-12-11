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
from mindroom.providers.identity import model_identity
from mindroom.providers.names import serving_model_key
from mindroom.timing import timed
from mindroom.token_counting.counts import count

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterator, Sequence

    from mindroom.config.main import Config
    from mindroom.config.models import ModelConfig
    from mindroom.constants import RuntimePaths
    from mindroom.history.summary_call import SummaryUsageRecorder
    from mindroom.history.summary_fork import SummaryFork
    from mindroom.history.types import HistoryScope, ResolvedHistoryExecutionPlan, ResolvedHistorySettings
    from mindroom.llm.provider import ModelIdentity, ModelProvider, ModelSelected
    from mindroom.llm.runs import AnyRunRecord
    from mindroom.llm.usage import MessageMetrics, ProviderCall

logger = get_logger(__name__)

_FORK_FALLBACK_REASONS: tuple[tuple[type[Exception], str], ...] = (
    (CompactionForkToolCallError, "tool_call"),
    (CompactionSummaryOutputLimitError, "output_limit"),
    (SummaryBudgetExceededError, "exceeds_max_summary_tokens"),
    (CompactionSummaryIncompleteError, "incomplete"),
    (ContextWindowExceeded, "context_window_exceeded"),
    (ProviderError, "provider_error"),
)


@dataclass(frozen=True)
class SummaryModel:
    """One routing provider with its configured alias and summary input budget."""

    model: ModelProvider
    name: str
    input_budget_tokens: int
    keeps_thinking_setting: bool = False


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
    xml_max_attempts: int | None = None
    fork_only: bool = False
    failed_models: set[tuple[str, str]] = field(default_factory=set, init=False)
    fork_refusal: ModelSafeguardRefusal | None = field(default=None, init=False)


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
def _load_compaction_model(config: Config, runtime_paths: RuntimePaths, model_name: str) -> ModelProvider:
    return provider_registry.build_model_provider(config, runtime_paths, model_name)


def _keeps_thinking_setting(config: Config, name: str) -> bool:
    cfg = config.models.get(name)
    return bool(cfg and cfg.reasoning and cfg.reasoning.default == "off")


def _model_key(identity: ModelIdentity) -> tuple[str, str]:
    return serving_model_key(identity.provider, identity.id)


def _compaction_fallback_is_distinct(
    config: Config,
    *,
    primary_model_name: str,
    fallback_model_name: str,
    primary_identity: ModelIdentity | None = None,
    fallback_identity: ModelIdentity | None = None,
    authored: bool = True,
) -> bool:
    primary = config.models.get(primary_model_name)
    fallback = config.models.get(fallback_model_name)
    if primary_identity is None and primary is not None:
        primary_identity = model_identity(primary)
    if fallback_identity is None and fallback is not None:
        fallback_identity = model_identity(fallback)
    if primary_identity is None or fallback_identity is None:
        distinct = fallback_model_name != primary_model_name
    else:
        distinct = _model_key(primary_identity) != _model_key(fallback_identity)
    if distinct:
        return True
    if authored:
        logger.warning(
            "Compaction fallback resolves to the primary serving model; skipping duplicate fallback",
            compaction_model=primary_model_name,
            fallback_model=fallback_model_name,
        )
    return False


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
) -> Summarizer:
    """Load summary models on a worker thread, reusing the turn's bound provider for its destination."""
    plan = execution_plan
    assert plan.summary_input_budget_tokens is not None
    steer = format_compaction_focus(focus)
    input_budget = focused_summary_budget(plan.summary_input_budget_tokens, steer)
    if steer and input_budget < COMPACTION_SUMMARY_MIN_INPUT_TOKENS:
        msg = "Not enough summary input budget; shorten focus and try again."
        raise SummaryBudgetExceededError(msg)
    primary = plan.compaction_model_name
    active_config = active_config or config
    models: list[SummaryModel] = []
    primary_error: Exception | None = None
    with refresh_active_ai_policy_scope(config):
        candidates = _compaction_candidates(plan, config, active_config, active_model, steer, input_budget)
        for name, budget, bound in candidates:
            try:
                provider = bound if bound is not None else _load_compaction_model(config, runtime_paths, name)
                keeps = (
                    _keeps_thinking_setting(active_config, plan.active_model_name)
                    if bound is not None
                    else _keeps_thinking_setting(config, name)
                )
                models.append(SummaryModel(provider, name, budget, keeps))
            except Exception as exc:
                if name == primary:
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
    if not models:
        assert primary_error is not None
        raise primary_error
    return Summarizer(
        models[0],
        config.get_prompt("COMPACTION_SUMMARY_PROMPT") + steer,
        plan.compaction_timeout_seconds,
        history_settings,
        session_id,
        scope,
        on_usage,
        fallbacks=tuple(models[1:]),
        on_model_attempt=on_model_attempt,
        focus_tokens=plan.summary_input_budget_tokens - input_budget,
        # Only the outer chain has the turn's authenticated, pinned provider for this destination.
        reserved_fallbacks=frozenset(_model_key(model.identity) for _, _, model in candidates if model is not None),
    )


def _matches_bound_destination(target: ModelConfig, pinned: ModelConfig, identity: ModelIdentity) -> bool:
    # Compare provider and model ID canonically, but keep connection settings an exact match.
    _, _, *target_options = target.configured_destination()
    _, _, *pinned_options = pinned.configured_destination()
    target_key = _model_key(model_identity(target))
    pinned_key = _model_key(model_identity(pinned))
    return target_key == pinned_key == _model_key(identity) and target_options == pinned_options


def _compaction_candidates(
    plan: ResolvedHistoryExecutionPlan,
    config: Config,
    active_config: Config,
    active_model: ModelProvider | None,
    steer: str,
    input_budget: int,
) -> list[tuple[str, int, ModelProvider | None]]:
    candidates: list[tuple[str, int, ModelProvider | None]] = [(plan.compaction_model_name, input_budget, None)]
    active = active_config.models.get(plan.active_model_name)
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
            target = config.models.get(name)
            if (
                bound is not None
                and plan.compaction_model_name != plan.active_model_name
                and active is not None
                and target is not None
                and _matches_bound_destination(target, active, bound.identity)
            ):
                if not is_model_allowed(config.ai_policy, config.models, name, purpose="chat"):
                    continue
                if active_budget is not None:
                    budget = min(budget, active_budget)
            else:
                bound = None
        elif bound is None:
            continue
        budget = focused_summary_budget(budget, steer)
        if budget >= COMPACTION_SUMMARY_MIN_INPUT_TOKENS and all(
            _compaction_fallback_is_distinct(
                config,
                primary_model_name=earlier,
                fallback_model_name=name,
                authored=candidate.authored,
                primary_identity=earlier_bound.identity if earlier_bound is not None else None,
                fallback_identity=bound.identity if bound is not None else None,
            )
            for earlier, _, earlier_bound in candidates
        ):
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


def _fallback_candidates(st: ChunkState, exc: Exception) -> Iterator[SummaryModel]:
    st.failed_models.add(_model_key(st.current_model.model.identity))
    if isinstance(exc, ModelSafeguardRefusal) and exc.model_id is not None:
        st.failed_models.add(serving_model_key(exc.provider, exc.model_id))
    while st.fallbacks:
        model, *remaining = st.fallbacks
        st.fallbacks = tuple(remaining)
        if _model_key(model.model.identity) not in st.failed_models:
            yield model


def _handle_fork_failure(
    exc: Exception,
    state: ChunkState,
    identity: ModelIdentity,
    log_outcome: Callable[..., None],
) -> None:
    if isinstance(exc, ModelSafeguardRefusal):
        event, reason, cap_xml = "Compaction fork refused; falling back to XML summary", "safeguard_refusal", True
        # Switch before the XML request, once we can check which candidate can fit its input.
        state.failed_models.add(_model_key(identity))
        state.fork_refusal = exc
    else:
        cap_xml = is_summary_timeout(exc)
        fallback = next((r for e, r in _FORK_FALLBACK_REASONS if isinstance(exc, e)), "empty_or_invalid")
        event, reason = "Compaction fork failed; falling back to XML summary", "timeout" if cap_xml else fallback
    log_outcome(event, compaction_strategy="xml", fork_fallback_reason=reason, error=failure_text(exc))
    if cap_xml:
        state.xml_max_attempts = 1


async def _try_fork_summary(
    summarizer: Summarizer,
    state: ChunkState,
    fork: SummaryFork,
    runs: Sequence[AnyRunRecord],
    *,
    max_summary_tokens: int | None,
    model: ModelProvider | None,
    fork_only: bool = False,
) -> SummaryChunk | None:
    fork_request, skip_reason = await asyncio.to_thread(
        prepare_fork_request,
        fork,
        summary_prompt=summarizer.prompt,
        summary_model_identity=state.current_model.model.identity,
        fork_only=fork_only,
        clock=summarizer.clock,
    )
    fields: dict[str, object] = {
        "session_id": summarizer.session_id,
        "scope": summarizer.scope.key,
        "model_name": state.current_model.name,
        "mid_turn": fork.mid_turn,
    }
    if fork_request is None:
        logger.info(
            "Compaction fork skipped",
            **fields,
            compaction_strategy="skipped" if fork_only else "xml",
            fork_skip_reason=skip_reason,
        )
        return None
    # A fork-only call cannot make progress when even the minimum replay wrapper will not fit.
    await _check_summary_budget("", max_summary_tokens if fork_only else None, model)

    reported_usage: list[MessageMetrics] = []
    started = asyncio.get_running_loop().time()

    async def on_usage(
        identity: ModelIdentity,
        usage: MessageMetrics,
        *,
        provider_calls: tuple[ProviderCall, ...] = (),
    ) -> None:
        if usage.reported:
            reported_usage.append(usage)
        if summarizer.on_usage is not None:
            await summarizer.on_usage(identity, usage, provider_calls=provider_calls)

    def log_outcome(event: str, *, info: bool = False, **extra: object) -> None:
        tok = reported_usage[-1].tokens if reported_usage else None
        toks = {k: getattr(tok, k, None) for k in ("input_tokens", "cache_read_tokens", "cache_write_tokens")}
        log = logger.info if info else logger.warning
        log(event, **fields, **toks, duration_ms=_elapsed_ms(started), **extra)

    summarizer._begin_attempt(state.current_model.name)
    try:
        summary = await request_compaction_summary(
            model=fork.sizer.model,
            request=fork_request,
            timeout_seconds=summarizer.timeout_seconds,
            on_usage=on_usage,
            reject_tool_calls=True,
        )
        await _check_summary_budget(summary, max_summary_tokens, model)
    except WarmCacheUnavailableError as exc:
        log_outcome("Compaction fork skipped", info=True, compaction_strategy="skipped", fork_skip_reason=str(exc))
        return None
    except (AuthenticationFailed, asyncio.CancelledError):
        raise
    except Exception as exc:
        if fork_only:
            log_outcome("Compaction fork failed", compaction_strategy="fork", error=failure_text(exc))
            raise
        _handle_fork_failure(exc, state, fork.sizer.model.identity, log_outcome)
        return None

    log_outcome("Compaction fork completed", info=True, compaction_strategy="fork")
    return SummaryChunk(summary, list(runs), state.current_model.name, fork.sizer.model.identity.id)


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


async def _find_xml_fallback(
    st: ChunkState,
    error: Exception,
    build: _XmlBuilder,
    current: _XmlInput | None,
) -> tuple[SummaryModel, Callable[[str], int], _XmlInput] | None:
    for model in _fallback_candidates(st, error):
        estimator = partial(count, model.model.token_counter, upper_bound=True)
        if current is not None and await asyncio.to_thread(estimator, current[0]) <= model.input_budget_tokens:
            return model, estimator, current
        rebuilt = await build(model.input_budget_tokens, estimator)
        if rebuilt[0]:
            return model, estimator, rebuilt
    return None


async def summarize_chunk(
    summarizer: Summarizer,
    previous_summary: str | None,
    runs: Sequence[AnyRunRecord],
    *,
    state: ChunkState | None = None,
    max_summary_tokens: int | None = None,
    model: ModelProvider | None = None,
    xml_budget: Literal["each_chunk", "last_chunk", "none"] = "each_chunk",
) -> SummaryChunk | None:
    """Try the warm fork once, else summarize an XML prefix unless the caller requires a fork."""
    st = state if state is not None else ChunkState(summarizer.model, summarizer.fallbacks)
    fork_only = st.fork_only
    if st.fork is not None and runs:
        fork, st.fork = st.fork, None
        chunk = await _try_fork_summary(
            summarizer,
            st,
            fork,
            runs,
            max_summary_tokens=max_summary_tokens,
            model=model,
            fork_only=fork_only,
        )
        if chunk is not None:
            return chunk
    if fork_only:
        return None
    chunk = await _summarize_xml_chunk(summarizer, previous_summary, runs, st)
    if chunk is not None and (
        xml_budget == "each_chunk" or (xml_budget == "last_chunk" and len(chunk.included_runs) == len(runs))
    ):
        await _check_summary_budget(chunk.summary, max_summary_tokens, model)
    return chunk


async def _raise_if_focus_exhausted_xml_budget(
    summarizer: Summarizer,
    summary_model: SummaryModel,
    build: _XmlBuilder,
    estimator: Callable[[str], int],
) -> None:
    if summarizer.focus_tokens <= 0:
        return
    unfocused_input, _, _ = await build(summary_model.input_budget_tokens + summarizer.focus_tokens, estimator)
    if unfocused_input:
        msg = "Not enough summary input budget; shorten focus and try again."
        raise SummaryBudgetExceededError(msg)


async def _start_xml_chunk(
    st: ChunkState,
    build: _XmlBuilder,
    source: _SummarySource,
    settings: ResolvedHistorySettings,
) -> tuple[int, Callable[[str], int], _XmlInput]:
    refusal, st.fork_refusal = st.fork_refusal, None
    fork_fallback = await _find_xml_fallback(st, refusal, build, None) if refusal is not None else None
    if fork_fallback is not None:
        st.current_model, estimator, initial = fork_fallback
        st.xml_max_attempts = st.shrunk_budget_tokens = None
        return st.current_model.input_budget_tokens, estimator, initial

    estimator = partial(count, st.current_model.model.token_counter, upper_bound=True)
    budget = st.current_model.input_budget_tokens
    if st.shrunk_budget_tokens is not None and source.runs:
        first_tokens = await asyncio.to_thread(
            whole_run_input_tokens,
            previous_summary=source.previous_summary,
            first_run=source.runs[0],
            history_settings=settings,
            token_estimator=estimator,
        )
        budget = min(budget, max(st.shrunk_budget_tokens, first_tokens))
    return budget, estimator, await build(budget, estimator)


def _report_xml_dispatch(
    summarizer: Summarizer,
    model: SummaryModel,
    selections: list[ModelSelected],
) -> tuple[str, str]:
    if not selections:
        return model.name, model.model.identity.id
    selected = selections[-1]
    if selected.model_name != model.name:
        summarizer._note_model_attempt(selected.model_name)
    return selected.model_name, selected.identity.id


async def _summarize_xml_chunk(  # noqa: PLR0915
    summarizer: Summarizer,
    previous_summary: str | None,
    runs: Sequence[AnyRunRecord],
    st: ChunkState,
) -> SummaryChunk | None:
    original = _SummarySource(previous_summary, runs)
    sources = [src for src in (_after_native_checkpoint(previous_summary, runs), original) if src is not None]
    settings = summarizer.history_settings
    build = partial(_build_from_sources, sources, settings)

    budget, estimator, (summary_input, included_runs, source) = await _start_xml_chunk(st, build, sources[0], settings)
    summary_model = st.current_model
    if not summary_input:
        await _raise_if_focus_exhausted_xml_budget(summarizer, summary_model, build, estimator)
        return None
    retry = replace(
        DEFAULT_SUMMARY_RETRY_POLICY,
        max_attempts=st.xml_max_attempts or DEFAULT_SUMMARY_RETRY_POLICY.max_attempts,
    )

    async def minimum_tokens() -> int:
        if not source.runs:
            return await asyncio.to_thread(estimator, summary_input)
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
        input_est = await asyncio.to_thread(estimator, summary_input)
        covered = len(original.runs) - len(source.runs)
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
                serving_name, serving_id = _report_xml_dispatch(summarizer, summary_model, selections)
                fields["model_name"] = serving_name
        except Exception as exc:
            attempted_models.update(_model_key(selection.identity) for selection in selections)
            ms = _elapsed_ms(started)
            logger.warning("Compaction summary chunk failed", **fields, duration_ms=ms, error=failure_text(exc))
            decision = (
                None
                if isinstance(exc, ModelSafeguardRefusal)
                else retry.retry_budget(
                    attempt=attempt,
                    budget=budget,
                    input_tokens=input_est,
                    minimum_progress_input_tokens=min_tokens,
                    error=exc,
                )
            )
            if decision is not None:
                if decision.kind == "same-budget-transient":
                    await asyncio.sleep(retry.same_input_retry_delay_seconds)
                    attempt += 1
                    continue
                rebuilt = await build(decision.budget, estimator)
                if rebuilt[0] and await asyncio.to_thread(estimator, rebuilt[0]) < input_est:
                    summary_input, included_runs, source = rebuilt
                    budget = st.shrunk_budget_tokens = decision.budget
                    attempt += 1
                    continue

            # The provider's own fallback chain may have already exhausted an outer candidate.
            st.failed_models.update(attempted_models)
            attempted_models.clear()
            current = (summary_input, included_runs, source) if budget == summary_model.input_budget_tokens else None
            fallback = await _find_xml_fallback(st, exc, build, current)
            if fallback is None:
                raise
            fb, estimator, (summary_input, included_runs, source) = fallback
            logger.info(
                "Compaction summary failed; switching to fallback model",
                session_id=summarizer.session_id,
                scope=summarizer.scope.key,
                attempt=attempt,
                failed_model=serving_name,
                fallback_model=fb.name,
                fallback_summary_input_budget_tokens=fb.input_budget_tokens,
            )
            summary_model = st.current_model = fb
            budget = fb.input_budget_tokens
            attempt, retry = 1, DEFAULT_SUMMARY_RETRY_POLICY
            st.shrunk_budget_tokens = st.xml_max_attempts = None
            min_tokens = await minimum_tokens()
            continue
        ms = _elapsed_ms(started)
        logger.info("Compaction summary chunk completed", **fields, compaction_strategy="xml", duration_ms=ms)
        st.xml_max_attempts = None
        folded = list(runs[: covered + len(included_runs)])
        return SummaryChunk(summary, folded, serving_name, serving_id)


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
