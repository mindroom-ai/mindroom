"""Pure compaction summarization engine: model loading, cache-warm fork attempt, and XML chunking."""

from __future__ import annotations

import asyncio
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from functools import partial
from itertools import pairwise
from typing import TYPE_CHECKING, Literal, NamedTuple

from markdown_it import MarkdownIt

from mindroom.ai_policy import (
    AIPolicyError,
    current_ai_policy_scope,
    rebind_ai_policy_scope,
    refresh_active_ai_policy_scope,
)
from mindroom.failure_text import failure_text
from mindroom.history.policy import same_compaction_connection
from mindroom.history.replay import (
    HistorySummaryBudgetError,
    estimate_summary_text_tokens,
    estimate_summary_wrapper_tokens,
)
from mindroom.history.request_size import request_sizer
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
from mindroom.history.summary_focus import focused_summary_budget, format_compaction_focus, format_summary_body_budget
from mindroom.history.summary_fork import prepare_fork_request
from mindroom.history.summary_input import build_summary_input, minimum_summary_input_tokens, whole_run_input_tokens
from mindroom.history.types import COMPACTION_SUMMARY_MIN_INPUT_TOKENS, replayed_summary_text
from mindroom.llm.errors import (
    CODEX_INCLUDED_USAGE_BLOCKED,
    NOT_REROUTABLE_CODES,
    AuthenticationFailed,
    CodexIncludedUsageExhausted,
    ContextWindowExceeded,
    ModelSafeguardRefusal,
    ProviderError,
    WarmCacheUnavailableError,
)
from mindroom.llm.request_identity import latest_fallback_model
from mindroom.logging_config import get_logger
from mindroom.native_compaction import checkpoint_tail, iter_readable_checkpoints, replay_basis
from mindroom.prompts import COMPACTION_SUMMARY_PROMPT
from mindroom.providers import registry as provider_registry
from mindroom.providers.pipeline.fallback import fallback_request, is_cooling
from mindroom.timing import timed
from mindroom.token_counting.counts import count, utf8_byte_bound
from mindroom.token_counting.families import family_token_upper_bound
from mindroom.tool_system.runtime_context import live_runtime_config

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence

    from mindroom.ai_policy import AIPolicyScope
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.history.summary_call import SummaryUsageRecorder
    from mindroom.history.summary_fork import SummaryFork
    from mindroom.history.types import HistoryScope, ResolvedHistoryExecutionPlan, ResolvedHistorySettings
    from mindroom.llm.provider import ModelIdentity, ModelProvider
    from mindroom.llm.runs import AnyRunRecord
    from mindroom.llm.usage import MessageMetrics, ProviderCall
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity

logger = get_logger(__name__)

_FORK_ALTERNATE_ROUTE_ERRORS = (AuthenticationFailed, CodexIncludedUsageExhausted)
_FORK_FALLBACK_REASONS: tuple[tuple[type[Exception], str], ...] = (
    (ModelSafeguardRefusal, "safeguard_refusal"),
    (CompactionForkToolCallError, "tool_call"),
    (CompactionSummaryOutputLimitError, "output_limit"),
    (SummaryBudgetExceededError, "exceeds_max_summary_tokens"),
    (HistorySummaryBudgetError, "exceeds_max_summary_tokens"),
    (CompactionSummaryIncompleteError, "incomplete"),
    (ContextWindowExceeded, "context_window_exceeded"),
    (ProviderError, "provider_error"),
)
_FOCUS_BUDGET_ERROR = "Not enough summary input budget; shorten focus and try again."
_SUMMARY_STRUCTURE_CORRECTION = (
    "\n\nThe previous response missed the requested format. Return only the summary, "
    "with text under each Markdown heading."
)


class _CompactionSummaryStructureError(CompactionSummaryIncompleteError):
    """The completed summary did not meet the built-in format requirement."""


@dataclass(frozen=True)
class SummaryModel:
    """One routing provider with its configured alias and summary input budget."""

    model: ModelProvider | None
    name: str
    input_budget_tokens: int
    keeps_thinking_setting: bool = False
    eligible: Callable[[], bool] | None = None
    loader: Callable[[], ModelProvider] | None = None

    def load(self) -> SummaryModel:
        """Load an unbound route before estimating or sending its first chunk."""
        if self.loader is None:
            return self
        return replace(self, model=self.loader(), loader=None)

    def estimate(self, text: str) -> int:
        """Count a conservative input size for this model."""
        assert self.model is not None
        return count(self.model.token_counter, text, upper_bound=True)


@dataclass(frozen=True)
class Summarizer:
    """Immutable summary model and request settings shared across every chunk of one compaction."""

    model: SummaryModel
    # The configured primary's budget after focus, even if a fallback was promoted.
    primary_input_budget_tokens: int = field(kw_only=True)
    # The smallest planned budget, even if that route isn't available to this attempt.
    checkpoint_input_budget_tokens: int | None = field(default=None, kw_only=True)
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
    focus_directive: str = ""
    allow_warm_fork: bool = True
    fallback_fork: Callable[[SummaryModel, SummaryFork], SummaryFork | None] | None = None

    @property
    def _request_prompt(self) -> str:
        """Return the configured prompt followed by any per-request focus."""
        return self.prompt + self.focus_directive

    def check_request_allowed(self) -> None:
        """Let the caller stop compaction before paying for a summary attempt."""
        if self.before_request is not None:
            self.before_request()

    def _begin_attempt(self, model_name: str) -> None:
        """Check that the caller is still active and record the model dispatching the request."""
        self.check_request_allowed()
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
    warm_failure: Exception | None = field(default=None, init=False)

    def _xml_models(self) -> Iterator[SummaryModel]:
        """Try backups first after a failed warm fork, skipping the primary if XML cannot fix the failure."""
        current = self.current_model
        if self.warm_failure is None:
            yield current
        while self.fallbacks:
            fallback, self.fallbacks = self.fallbacks[0], self.fallbacks[1:]
            yield fallback
        if self.warm_failure is not None and not isinstance(self.warm_failure, _FORK_ALTERNATE_ROUTE_ERRORS):
            yield current


@dataclass(frozen=True)
class SummaryChunk:
    """One produced summary chunk, the stored runs it covers, and the serving model."""

    summary: str
    included_runs: list[AnyRunRecord]
    model_name: str
    model_id: str
    whole_run_xml: bool


class _SummarySource(NamedTuple):
    previous_summary: str | None
    runs: Sequence[AnyRunRecord]


class _BuiltInput(NamedTuple):
    text: str
    included_runs: list[AnyRunRecord]
    source: _SummarySource
    whole_run_xml: bool


@timed("system_prompt_assembly.history_prepare.compaction_model_init")
def _load_compaction_model(
    config: Config,
    runtime_paths: RuntimePaths,
    model_name: str,
    *,
    execution_identity: ToolExecutionIdentity | None = None,
    policy_scope: AIPolicyScope | None = None,
) -> ModelProvider:
    with rebind_ai_policy_scope(policy_scope):
        return provider_registry.build_single_model_provider(
            config,
            runtime_paths,
            model_name,
            execution_identity=execution_identity,
        )


def _warn_model_load_failure(session_id: str, scope: HistoryScope, primary: str, name: str, error: Exception) -> None:
    logger.warning(
        "Compaction model failed to load; trying any remaining candidates",
        session_id=session_id,
        scope=scope.key,
        compaction_model=primary,
        model_name=name,
        error=failure_text(error),
    )


_SUMMARY_CONFIG_GUARD: ContextVar[tuple[str, Callable[[Config], None]] | None] = ContextVar(
    "summary_config_guard",
    default=None,
)


@contextmanager
def summary_config_guard(session_id: str, validate: Callable[[Config], None]) -> Iterator[None]:
    """Validate the route snapshot before loading a summarizer for this session, including after reload."""
    token = _SUMMARY_CONFIG_GUARD.set((session_id, validate))
    try:
        yield
    finally:
        _SUMMARY_CONFIG_GUARD.reset(token)


def _fallback_fork(
    config: Config,
    runtime_paths: RuntimePaths,
    active_name: str,
    identity: ToolExecutionIdentity | None,
    candidate: SummaryModel,
    fork: SummaryFork,
) -> SummaryFork | None:
    name = candidate.name
    route = config.models[name]
    if (window := route.context_window) is None:
        return None
    key = provider_registry.model_cooldown_key(config, name, runtime_paths=runtime_paths, execution_identity=identity)

    def ready() -> bool:
        live = live_runtime_config() or config
        return (
            active_name in live.models
            and name in live.fallback_references(active_name)
            and (cfg := live.models[name]).configured_destination() == route.configured_destination()
            and (cfg.reasoning, cfg.context_window) == (route.reasoning, window)
            and not is_cooling(key)
            and (candidate.eligible is None or candidate.eligible())
        )

    if not ready():
        return None
    provider = candidate.load().model
    assert provider is not None
    sent = fallback_request(provider, fork.request, model_name=name)

    async def on_send(body: Mapping[str, object]) -> None:
        if not ready():
            reason = "fallback_no_longer_eligible"
            raise WarmCacheUnavailableError(reason)
        await sent.on_send(body)

    return replace(
        fork,
        sizer=request_sizer(provider, config, name),
        request=replace(sent, on_send=on_send),
        context_window=window,
    )


def load_summarizer(  # noqa: C901 - Keep route planning and initial provider promotion together.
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
    """Load the first usable summary model on a worker thread and plan the remaining routes."""
    if (guard := _SUMMARY_CONFIG_GUARD.get()) is not None and guard[0] == session_id:
        guard[1](config)
    plan = execution_plan
    assert plan.summary_input_budget_tokens is not None
    steer = format_compaction_focus(focus)
    primary_budget = focused_summary_budget(plan.summary_input_budget_tokens, steer)
    if steer and primary_budget < COMPACTION_SUMMARY_MIN_INPUT_TOKENS:
        raise SummaryBudgetExceededError(_FOCUS_BUDGET_ERROR)
    primary = plan.compaction_model_name
    active_config = active_config or config
    active_route = active_config.models.get(plan.active_model_name)
    models: list[SummaryModel] = []
    primary_error: Exception | None = None
    with refresh_active_ai_policy_scope(config):
        for name, window_budget, use_bound_active_route in [
            (primary, plan.summary_input_budget_tokens, False),
            *(
                (candidate.model_name, candidate.input_budget_tokens, candidate.use_bound_active_route)
                for candidate in plan.compaction_fallbacks
            ),
        ]:
            budget = focused_summary_budget(window_budget, steer)
            if name != primary and budget < COMPACTION_SUMMARY_MIN_INPUT_TOKENS:
                continue
            bound = active_model if use_bound_active_route else None
            route_config = active_config if bound is not None else config
            route_name = plan.active_model_name if bound is not None else name
            cfg = route_config.models.get(route_name)
            eligibility = None
            if name != primary:
                # If a bound provider is unavailable, never load a live replacement on a different connection.
                if use_bound_active_route and bound is None and not same_compaction_connection(cfg, active_route):
                    continue
                eligibility = partial(
                    provider_registry.fallback_eligibility(
                        route_config,
                        runtime_paths,
                        execution_identity=execution_identity,
                    ),
                    route_name,
                )
                if not models and not eligibility():
                    continue
            keeps = bool(cfg and cfg.reasoning and cfg.reasoning.default == "off")
            loader = (
                None
                if bound is not None
                else partial(
                    _load_compaction_model,
                    route_config,
                    runtime_paths,
                    name,
                    execution_identity=execution_identity,
                    policy_scope=current_ai_policy_scope(),
                )
            )
            candidate = SummaryModel(bound, name, budget, keeps, eligibility, loader)
            if not models:
                try:
                    candidate = candidate.load()
                except Exception as exc:
                    if name == primary:
                        if isinstance(exc, AIPolicyError):
                            raise
                        primary_error = exc
                    _warn_model_load_failure(session_id, scope, primary, name, exc)
                    continue
            models.append(candidate)
    if not models:
        assert primary_error is not None
        raise primary_error
    first, *fallbacks = models
    # A warm fork sends on the turn's provider; separate logins can have identical upstream identities.
    return Summarizer(
        first,
        config.get_prompt("COMPACTION_SUMMARY_PROMPT"),
        plan.compaction_timeout_seconds,
        history_settings,
        session_id,
        scope,
        on_usage,
        primary_input_budget_tokens=primary_budget,
        checkpoint_input_budget_tokens=focused_summary_budget(
            min([plan.summary_input_budget_tokens, *(fb.input_budget_tokens for fb in plan.compaction_fallbacks)]),
            steer,
        ),
        fallbacks=tuple(fallbacks),
        on_model_attempt=on_model_attempt,
        focus_tokens=plan.summary_input_budget_tokens - primary_budget,
        focus_directive=steer,
        fallback_fork=partial(_fallback_fork, config, runtime_paths, plan.active_model_name, execution_identity)
        if not plan.explicit_compaction_model and plan.can_summarize_on_active_connection
        else None,
        # A promoted fallback can reuse a warm request only if it kept the turn's provider binding.
        allow_warm_fork=(
            plan.can_summarize_on_active_connection and (primary_error is None or first.model is active_model)
        ),
    )


async def _check_summary_budget(summary: str, max_summary_tokens: int | None, model: ModelProvider | None) -> None:
    if max_summary_tokens is None or model is None:
        return
    tokens = await asyncio.to_thread(estimate_summary_text_tokens, summary, model, upper_bound=True)
    if tokens > max_summary_tokens:
        msg = f"The summary exceeds the history budget ({tokens} estimated tokens; {max_summary_tokens} available)."
        raise SummaryBudgetExceededError(msg, summary_tokens=tokens, available_tokens=max_summary_tokens)


def _has_populated_sections(summary: str) -> bool:
    """Require body content under at least two titled top-level headings."""
    populated = 0
    needs_body = False
    for previous, token in pairwise(MarkdownIt("commonmark").parse(summary)):
        if previous.type == "heading_open":
            if previous.level == 0:
                needs_body = bool(token.content.strip())
        elif needs_body and token.type in {"inline", "fence", "code_block"} and token.content.strip():
            populated += 1
            if populated == 2:
                return True
            needs_body = False
    return False


async def _validate_summary(
    summary: str,
    prompt: str,
    max_summary_tokens: int | None,
    model: ModelProvider | None,
    validate_final_summary: Callable[[str], None] | None,
) -> None:
    if prompt == COMPACTION_SUMMARY_PROMPT and not await asyncio.to_thread(_has_populated_sections, summary):
        msg = "The compaction response must contain at least two populated Markdown sections."
        raise _CompactionSummaryStructureError(msg)
    await _check_summary_budget(summary, max_summary_tokens, model)
    if validate_final_summary is not None:
        await asyncio.to_thread(validate_final_summary, summary)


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


def _fork_fallback_reason(error: Exception) -> str:
    return (
        "timeout"
        if is_summary_timeout(error)
        else next((r for kind, r in _FORK_FALLBACK_REASONS if isinstance(error, kind)), "empty_or_invalid")
    )


async def _try_fork_summary(  # noqa: C901, PLR0912, PLR0915 - keep fork outcome and downgrade rules together
    summarizer: Summarizer,
    state: ChunkState,
    runs: Sequence[AnyRunRecord],
    max_summary_tokens: int | None,
    model: ModelProvider | None,
    validate_final_summary: Callable[[str], None] | None,
    *,
    summary_body_tokens: int | None,
) -> SummaryChunk | None:
    fork, state.fork = state.fork, None
    assert fork is not None
    alias = latest_fallback_model(fork.request.messages)
    candidate = state.current_model
    assert candidate.model is not None
    fork_request, skip_reason = None, "different_provider_binding"
    identity = candidate.model.identity if summarizer.allow_warm_fork else None
    try:
        if alias is not None:
            identity, skip_reason = None, "fallback_unavailable"
            route = next((fb for fb in state.fallbacks if fb.name == alias), None)
            if summarizer.fallback_fork is not None and not state.fork_only and route is not None:
                candidate = route
                if (resolved := await asyncio.to_thread(summarizer.fallback_fork, route, fork)) is not None:
                    fork, identity = resolved, resolved.sizer.model.identity
        if identity is not None:
            prepare = partial(
                prepare_fork_request,
                fork,
                summary_model_identity=identity,
                fork_only=state.fork_only,
                clock=summarizer.clock,
            )
            directive = format_summary_body_budget(summary_body_tokens)
            fork_request, skip_reason = await asyncio.to_thread(
                prepare,
                summary_prompt=summarizer._request_prompt + directive,
            )
            if directive and skip_reason in {"exceeds_context_window", "near_native_trigger"}:
                fork_request, skip_reason = await asyncio.to_thread(prepare, summary_prompt=summarizer._request_prompt)
    except Exception as exc:
        if alias is None:
            raise
        # Whatever stops the fallback before it is sent anything, the configured model can still summarize.
        _warn_model_load_failure(summarizer.session_id, summarizer.scope, summarizer.model.name, alias, exc)
        fork_request, skip_reason = None, "fallback_unavailable"
    fields = {"session_id": summarizer.session_id, "scope": summarizer.scope.key, "mid_turn": fork.mid_turn}
    if fork_request is None:
        logger.info(
            "Compaction fork skipped",
            **fields,
            compaction_strategy="skipped" if state.fork_only else "xml",
            fork_skip_reason=skip_reason,
            model_name=candidate.name,
        )
        return None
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

    def log_outcome(event: str, *, info: bool = False, **extra: object) -> None:
        tok = last_usage.tokens if last_usage else None
        toks = {k: getattr(tok, k, None) for k in ("input_tokens", "cache_read_tokens", "cache_write_tokens")}
        log = logger.info if info else logger.warning
        log(event, **fields, **toks, duration_ms=_elapsed_ms(started), **extra, model_name=candidate.name)

    if alias is None and candidate.eligible is not None and not candidate.eligible():
        return None
    summarizer._begin_attempt(candidate.name)
    committed_work = asyncio.Event()
    try:
        summary = await request_compaction_summary(
            model=fork.sizer.model,
            request=fork_request,
            timeout_seconds=summarizer.timeout_seconds,
            on_usage=on_usage,
            reject_tool_calls=True,
            committed_work=committed_work,
        )
        await _validate_summary(summary, summarizer.prompt, max_summary_tokens, model, validate_final_summary)
    except Exception as exc:
        if committed_work.is_set():
            raise
        if isinstance(exc, WarmCacheUnavailableError) or (alias is not None and isinstance(exc, AIPolicyError)):
            log_outcome(
                "Compaction fork skipped",
                info=True,
                compaction_strategy="skipped" if state.fork_only else "xml",
                fork_skip_reason=str(exc)
                if isinstance(exc, WarmCacheUnavailableError)
                else "fallback_no_longer_eligible",
            )
            return None
        # An allowance check that blocks the fallback's own login says nothing about the configured model.
        spare_blocked = (
            alias is not None and isinstance(exc, ProviderError) and exc.code == CODEX_INCLUDED_USAGE_BLOCKED
        )
        if _terminal_summary_error(exc) and not spare_blocked:
            raise
        if alias is None and isinstance(exc, CodexIncludedUsageExhausted):
            # A separate compaction alias can list the provider that just ran the fork as a bound backup.
            state.fallbacks = tuple(fb for fb in state.fallbacks if fb.model is not fork.sizer.model)
        if (
            alias is None
            and isinstance(exc, _FORK_ALTERNATE_ROUTE_ERRORS)
            and (state.fork_only or not any(fb.eligible is None or fb.eligible() for fb in state.fallbacks))
        ):
            raise
        if state.fork_only:
            log_outcome("Compaction fork failed", compaction_strategy="fork", error=failure_text(exc))
            raise
        if alias is None:
            state.warm_failure = exc
        log_outcome(
            "Compaction fork failed; falling back to XML summary",
            compaction_strategy="xml",
            fork_fallback_reason=_fork_fallback_reason(exc),
            error=failure_text(exc),
        )
        return None

    log_outcome("Compaction fork completed", info=True, compaction_strategy="fork")
    return SummaryChunk(summary, list(runs), candidate.name, fork.sizer.model.identity.id, whole_run_xml=False)


def _terminal_summary_error(error: Exception) -> bool:
    return isinstance(error, AIPolicyError) or (isinstance(error, ProviderError) and error.code in NOT_REROUTABLE_CODES)


type _XmlBudget = Literal["each_chunk", "last_chunk", "none"]


def _fitting_summary_guidance(body_tokens: int | None, input_headroom: int) -> str:
    directive = format_summary_body_budget(body_tokens)
    return directive if utf8_byte_bound(directive) <= input_headroom else ""


async def summarize_chunk(  # noqa: C901, PLR0912, PLR0915 - model selection and per-model retries
    summarizer: Summarizer,
    previous_summary: str | None,
    runs: Sequence[AnyRunRecord],
    *,
    state: ChunkState | None = None,
    max_summary_tokens: int | None = None,
    model: ModelProvider | None = None,
    xml_budget: _XmlBudget = "each_chunk",
    validate_final_summary: Callable[[str], None] | None = None,
) -> SummaryChunk | None:
    """Try the warm fork once, else summarize an XML prefix unless the caller requires a fork."""
    st = state if state is not None else ChunkState(summarizer.model, summarizer.fallbacks)
    wrapper_tokens = (
        await asyncio.to_thread(estimate_summary_wrapper_tokens, model)
        if model is not None and max_summary_tokens is not None
        else None
    )

    async def refresh_xml_wrapper() -> None:
        nonlocal wrapper_tokens
        if xml_budget != "none" and model is not None and max_summary_tokens is not None and wrapper_tokens is None:
            wrapper_tokens = await asyncio.to_thread(estimate_summary_wrapper_tokens, model)

    def replay_body_tokens(*, ceiling: int | None = None, require_room: bool = True) -> int | None:
        if max_summary_tokens is None or (max_summary_tokens > 0 and wrapper_tokens is None):
            return None  # A cold counter cannot rule out a draft fitting a positive cap.
        room = max(0, max_summary_tokens - (wrapper_tokens or 0))
        if require_room and room == 0:
            msg = "The summary exceeds the history budget: the replay wrapper leaves no room for text."
            raise SummaryBudgetExceededError(msg, summary_tokens=wrapper_tokens, available_tokens=max_summary_tokens)
        return room if ceiling is None else min(room, ceiling)

    fork_body_tokens = replay_body_tokens(require_room=xml_budget != "none" or st.fork_only)
    if fork_body_tokens == 0:
        # The fork enforces the history cap; run-local XML instead checks the rewritten request.
        st.fork = None
    if st.fork is not None and runs:
        chunk = await _try_fork_summary(
            summarizer,
            st,
            runs,
            max_summary_tokens,
            model,
            validate_final_summary,
            summary_body_tokens=fork_body_tokens,
        )
        if chunk is not None:
            return chunk
    if st.fork_only:
        return None

    original = _SummarySource(previous_summary, runs)
    sources = [src for src in (_after_native_checkpoint(previous_summary, runs), original) if src is not None]

    async def build(budget: int, estimate: Callable[[str], int]) -> _BuiltInput:
        for source in sources:
            xml = await asyncio.to_thread(
                build_summary_input,
                previous_summary=source.previous_summary,
                compacted_runs=source.runs,
                history_settings=summarizer.history_settings,
                max_input_tokens=budget,
                token_estimator=estimate,
            )
            if xml.included_runs or (
                not source.runs and runs and await asyncio.to_thread(estimate, xml.text) <= budget
            ):
                return _BuiltInput(xml.text, xml.included_runs, source, xml.whole_runs and source is original)
        return _BuiltInput("", [], original, False)

    first = st.current_model
    last_error: Exception | None = (
        st.warm_failure if isinstance(st.warm_failure, _FORK_ALTERNATE_ROUTE_ERRORS) else None
    )
    correct_structure = isinstance(st.warm_failure, _CompactionSummaryStructureError)
    for route in st._xml_models():
        if route is first and isinstance(st.warm_failure, ModelSafeguardRefusal) and last_error is not None:
            # A distinct route was actually tried; don't send the history back to the refusing route.
            break
        if route.eligible is not None and not route.eligible():
            continue
        try:
            candidate = await asyncio.to_thread(route.load) if route.loader is not None else route
        except Exception as exc:
            _warn_model_load_failure(summarizer.session_id, summarizer.scope, summarizer.model.name, route.name, exc)
            continue
        provider = candidate.model
        assert provider is not None
        input_budget = candidate.input_budget_tokens
        # Leave room beside a carried summary for its XML envelope, escaping, and fresh history.
        carry_target = max(1, input_budget // 4)
        smaller_route = input_budget < summarizer.primary_input_budget_tokens
        budget = input_budget
        estimate = candidate.estimate
        shrunk_budget = st.shrunk_budget_tokens if candidate is first else None
        if shrunk_budget is not None and sources[0].runs:
            whole_run = await asyncio.to_thread(
                whole_run_input_tokens,
                previous_summary=sources[0].previous_summary,
                first_run=sources[0].runs[0],
                history_settings=summarizer.history_settings,
                token_estimator=estimate,
            )
            budget = min(budget, max(shrunk_budget, whole_run))
        xml = await build(budget, estimate)
        if not xml.text:
            continue
        retry = DEFAULT_SUMMARY_RETRY_POLICY
        if (
            candidate is first
            and st.warm_failure is not None
            and (isinstance(st.warm_failure, ModelSafeguardRefusal) or is_summary_timeout(st.warm_failure))
        ):
            retry = replace(retry, max_attempts=1)

        source = xml.source
        min_tokens = (
            await asyncio.to_thread(
                minimum_summary_input_tokens,
                previous_summary=source.previous_summary,
                first_run=source.runs[0],
                token_estimator=estimate,
            )
            if source.runs
            else await asyncio.to_thread(estimate, xml.text)
        )
        # A previous route may have warmed the destination tokenizer, even without a replay rejection.
        await refresh_xml_wrapper()
        tighter_guidance = None
        for attempt in range(1, retry.max_attempts + 1):
            summary_input, included_runs, source, whole_run_xml = xml
            input_est = await asyncio.to_thread(estimate, summary_input)
            covered = len(runs) - len(source.runs)
            folded_count = covered + len(included_runs)
            final_chunk = folded_count == len(runs)
            ceiling = carry_target if not final_chunk or smaller_route else None
            body_tokens = replay_body_tokens(ceiling=ceiling) if xml_budget != "none" else None
            headroom = budget - input_est
            directive = tighter_guidance or _fitting_summary_guidance(body_tokens, headroom)
            if correct_structure and utf8_byte_bound(directive + _SUMMARY_STRUCTURE_CORRECTION) <= headroom:
                directive += _SUMMARY_STRUCTURE_CORRECTION
            check_replay_fit = xml_budget == "each_chunk" or (xml_budget == "last_chunk" and final_chunk)
            fields = {
                "session_id": summarizer.session_id,
                "scope": summarizer.scope.key,
                "model_name": candidate.name,
                "attempt": attempt,
                "native_checkpoint": source is not original,
                "native_checkpoint_runs": covered,
                "candidate_runs": len(source.runs),
                "included_runs": len(included_runs),
                "summary_input_estimate": input_est,
                "summary_input_budget_tokens": budget,
                "timeout_seconds": summarizer.timeout_seconds,
            }
            if candidate.eligible is not None and not candidate.eligible():
                break
            summarizer._begin_attempt(candidate.name)
            started = asyncio.get_running_loop().time()
            logger.info("Compaction summary chunk request", **fields)
            committed_work = asyncio.Event()
            try:
                summary = await generate_compaction_summary(
                    model=provider,
                    summary_input=summary_input,
                    summary_prompt=summarizer._request_prompt + directive,
                    timeout_seconds=summarizer.timeout_seconds,
                    keep_thinking_setting=candidate.keeps_thinking_setting,
                    on_usage=summarizer.on_usage,
                    committed_work=committed_work,
                )
                await _validate_summary(
                    summary,
                    summarizer.prompt,
                    max_summary_tokens if check_replay_fit else None,
                    model,
                    validate_final_summary if final_chunk else None,
                )
            except Exception as exc:
                if committed_work.is_set():
                    raise
                fields["duration_ms"] = _elapsed_ms(started)
                logger.warning("Compaction summary chunk failed", **fields, error=failure_text(exc))
                correct_structure = isinstance(exc, _CompactionSummaryStructureError)
                if isinstance(exc, AIPolicyError) and candidate.eligible is not None:
                    break
                if _terminal_summary_error(exc):
                    raise
                # A failed tighter retry leaves the replay rejection as this route's error.
                if not tighter_guidance:
                    last_error = exc
                if (
                    check_replay_fit
                    and attempt < retry.max_attempts
                    and isinstance(exc, SummaryBudgetExceededError)
                    and exc.available_tokens is not None
                ):
                    await refresh_xml_wrapper()
                    body_tokens = replay_body_tokens(ceiling=ceiling, require_room=False)
                decision = retry.retry_budget(
                    attempt=attempt,
                    budget=budget,
                    input_tokens=input_est,
                    minimum_progress_input_tokens=min_tokens,
                    error=exc,
                    body_tokens=body_tokens,
                )
                if decision is not None:
                    if decision.kind == "tighter-guidance":
                        tighter_guidance = _fitting_summary_guidance(decision.body_tokens, headroom)
                        if not tighter_guidance:
                            break
                        continue
                    if decision.kind == "same-budget-transient":
                        await asyncio.sleep(retry.same_input_retry_delay_seconds)
                        continue
                    rebuilt = await build(decision.budget, estimate)
                    if rebuilt.text and await asyncio.to_thread(estimate, rebuilt.text) < input_est:
                        xml, budget = rebuilt, decision.budget
                        shrunk_budget = budget
                        continue

                break
            fields["duration_ms"] = _elapsed_ms(started)
            logger.info("Compaction summary chunk completed", **fields, compaction_strategy="xml")
            st.current_model, st.shrunk_budget_tokens = candidate, shrunk_budget
            st.warm_failure = None
            return SummaryChunk(summary, list(runs[:folded_count]), candidate.name, provider.identity.id, whole_run_xml)

    if last_error is not None:
        raise last_error
    unfocused_budget = first.input_budget_tokens + summarizer.focus_tokens
    if summarizer.focus_tokens and (await build(unfocused_budget, first.estimate)).text:
        raise SummaryBudgetExceededError(_FOCUS_BUDGET_ERROR)
    return None


async def summarize_runs(
    summarizer: Summarizer,
    previous_summary: str | None,
    runs: Sequence[AnyRunRecord],
    *,
    fork: SummaryFork | None = None,
    max_summary_tokens: int | None = None,
    model: ModelProvider | None = None,
    enforce_xml_budget: bool = False,
    validate_final_summary: Callable[[str], None] | None = None,
    on_intermediate_chunk: Callable[[SummaryChunk], Awaitable[bool]] | None = None,
) -> tuple[str, str]:
    """Return the cumulative summary and its final serving model name.

    The callback sees nonterminal chunks in order until it declines one; the in-memory summary still progresses.

    When ``enforce_xml_budget`` is False (run-local mid-turn compaction), ``max_summary_tokens`` still gates the warm
    fork so an oversized fork falls back to XML. ``validate_final_summary`` can reject a complete summary before
    the candidate loop returns, allowing another model to retry the last chunk against the actual rewritten request.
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
            validate_final_summary=validate_final_summary,
        )
        if chunk is None:
            msg = "No compactable content fit the summary input budget."
            raise RuntimeError(msg)
        summary, serving_name = chunk.summary, chunk.model_name
        remaining = remaining[len(chunk.included_runs) :]
        if remaining and on_intermediate_chunk is not None:
            # A restart can select another route or start with a cold tokenizer.
            route = state.current_model
            budget = summarizer.checkpoint_input_budget_tokens
            next_input = await asyncio.to_thread(
                build_summary_input,
                previous_summary=replayed_summary_text(summary),
                compacted_runs=remaining[:1],
                max_input_tokens=route.input_budget_tokens if budget is None else budget,
                history_settings=summarizer.history_settings,
                token_estimator=lambda text, route=route: max(route.estimate(text), family_token_upper_bound(text)),
            )
            if not next_input.included_runs or not await on_intermediate_chunk(chunk):
                on_intermediate_chunk = None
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
    "summary_config_guard",
]
