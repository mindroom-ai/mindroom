"""Compare idle summaries against cold-turn pruning on fixed synthetic histories, entirely offline."""

from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from mindroom.config.main import Config
from mindroom.config.models import CompactionConfig, IdleCompactionConfig, ModelConfig
from mindroom.history.idle_compaction import (
    _idle_replay_budget,
    idle_compaction_window,
    idle_session_blocked,
    resolve_idle_compaction_threshold,
)
from mindroom.history.policy import resolve_history_preparation_inputs
from mindroom.history.replay import current_summary_text, scope_visible_runs
from mindroom.history.request_messages import request_layout
from mindroom.history.request_size import RequestSizer
from mindroom.history.storage import read_scope_state
from mindroom.history.summary_fork import SummaryFork, build_scope_fork, prepare_fork_request
from mindroom.history.tool_pruning import (
    PRUNED_TOOL_OUTPUT_VERSION,
    apply_pruned_tool_outputs,
    can_prune_tool_outputs,
    select_cold_turn_prune_ids,
)
from mindroom.history.types import (
    HistoryPolicy,
    ResolvedHistorySettings,
    ScopeSummary,
    owner_scope,
    with_force_compaction,
    with_pruned_tool_outputs,
)
from mindroom.llm.message_meta import MessageMeta, ModelProvenance
from mindroom.llm.messages import Message, stored_tool_call
from mindroom.llm.provider import Capabilities, ModelRequest, NativeCompactionReplay, TokenCounter
from mindroom.llm.request_identity import request_prefixes
from mindroom.llm.runs import RunRecord, RunStatus
from mindroom.llm.usage import MessageMetrics, TokenCounts
from mindroom.model_usage import provider_reports_cache_tokens_outside_input
from mindroom.native_compaction import native_checkpoint_state, replay_basis
from mindroom.providers.identity import model_identity
from mindroom.providers.prompt_cache_policy import configured_prompt_cache_policy
from mindroom.providers.synthetic_adapter import SyntheticProvider, SyntheticSettings
from mindroom.session_storage.types import ConversationSession

if TYPE_CHECKING:
    from mindroom.history.types import HistoryPreparationInputs

_T0 = 1_800_000_000
_WINDOW = 32_000
_THRESHOLD = 4_000
_EQUALITY_THRESHOLD = 178  # Fixed post-prune size of the boundary fixture.
_LARGE = "Bin A: 0123. " * 2_000
_SMALL = "Nominal."
_OWNER = "stockroom"
_ASSUMED_SUMMARY = "The team counted the stock in bin A, found no discrepancy, and can now check bin B."


def _tokens(text: str) -> int:
    return len(text) // 4


class _SizingModel(SyntheticProvider):
    """Use one deterministic counter for both route policies, not a provider tokenizer or client."""

    @property
    def token_counter(self) -> TokenCounter:
        """Estimate one token per four characters."""
        return TokenCounter(estimate=_tokens)


@dataclass(frozen=True, slots=True)
class _Attempt:
    name: str
    provider: str
    fork: SummaryFork
    session: ConversationSession
    inputs: HistoryPreparationInputs


@dataclass(frozen=True, slots=True)
class _Measurement:
    name: str
    provider: str
    idle_threshold: int
    warm_tokens: int
    eligible_warm_attempt: bool = False
    cold_prune_exclusion: str | None = None
    prune_ids: tuple[str, ...] = ()
    cold_local_estimate_tokens: int | None = None
    cold_pruned_tokens: int | None = None
    below_idle_threshold: bool = False
    resume_without_idle_tokens: int | None = None
    resume_after_idle_tokens: int | None = None
    idle_summary_input_tokens: int | None = None
    idle_summary_output_tokens: int | None = None


def _run(label: str, model: _SizingModel, *, result: str, user_text: str = _SMALL) -> RunRecord:
    call_id = f"call-{label}"
    return RunRecord(
        run_id=label,
        session_id="inventory",
        agent_id=_OWNER,
        model=model.identity.id,
        model_provider=model.identity.provider,
        status=RunStatus.completed,
        created_at=_T0,
        messages=[
            Message(role="user", content=user_text),
            Message(role="assistant", tool_calls=[stored_tool_call(call_id, "stock_count", "{}")]),
            Message(role="tool", id=f"result-{label}", tool_name="stock_count", tool_call_id=call_id, content=result),
            Message(role="assistant", content="Stock checked.", created_at=_T0),
        ],
    )


def _make_attempt(provider: str, name: str, extra_kwargs: dict[str, str | bool]) -> _Attempt:
    configured = ModelConfig(
        provider=provider,
        id="synthetic-inventory",
        context_window=_WINDOW,
        extra_kwargs=extra_kwargs,
    )
    policy = configured_prompt_cache_policy(configured)
    native = name == "native_route"
    model = _SizingModel(
        identity=model_identity(configured),
        settings=SyntheticSettings(),
        capabilities=Capabilities(
            prompt_cache=policy,
            native_compaction=native,
            native_compaction_on_demand=native,
            strict_thinking_prefix=(lambda _request: True) if name == "strict_prefix" else None,
        ),
    )
    session = ConversationSession(
        session_id="inventory",
        kind="agent",
        owner_id=_OWNER,
        created_at=_T0,
        updated_at=_T0,
        runs=[
            _run(
                "older",
                model,
                result=_SMALL if name in {"latest_tool", "conversation_text"} else _LARGE,
                user_text=_LARGE if name == "conversation_text" else _SMALL,
            ),
            _run("latest", model, result=_LARGE if name in {"latest_tool", "already_pruned"} else _SMALL),
        ],
        summary=ScopeSummary(
            text="The stockroom opened for the morning count.",
            updated_at=datetime.fromtimestamp(_T0, UTC),
            row_id=1,
        ),
    )
    if name == "already_pruned":
        session.metadata = with_pruned_tool_outputs(None, {"result-older": PRUNED_TOOL_OUTPUT_VERSION})
    elif name == "forced_compaction":
        session.metadata = with_force_compaction(None)
    elif name == "paused_run":
        session.runs.append(
            RunRecord(run_id="paused", session_id=session.session_id, agent_id=_OWNER, status=RunStatus.paused),
        )
    settings = ResolvedHistorySettings(
        policy=HistoryPolicy(mode="all"),
        max_tool_calls_from_history=None,
        has_authored_compaction_config=True,
        compaction_config=CompactionConfig(
            threshold_tokens=16_000,
            reserve_tokens=1_000,
            idle=IdleCompactionConfig(
                threshold_tokens=_EQUALITY_THRESHOLD if name == "threshold_equality" else _THRESHOLD,
            ),
        ),
    )
    config = Config(models={"inventory": configured})
    inputs = resolve_history_preparation_inputs(config=config, history_settings=settings, active_model_name="inventory")
    runs = scope_visible_runs(session)
    # The native control represents a managed warm fork with coverage, but no existing checkpoint.
    native_basis = replay_basis(current_summary_text(session), runs) if native else None
    native_replay = (
        NativeCompactionReplay(route="synthetic-native", threshold=16_000, basis=native_basis) if native else None
    )

    def build_fork() -> SummaryFork:
        return build_scope_fork(
            sizer=RequestSizer(model, provider),
            template=ModelRequest(messages=(), native_compaction=native_replay),
            system_messages=(Message(role="system", content="Help with inventory."),),
            context_window=_WINDOW,
            reserve_tokens=settings.compaction_config.reserve_tokens,
            scope=owner_scope(session),
            summary=session.summary,
            runs=runs,
            pruned_tool_outputs=read_scope_state(session).pruned_tool_output_map(),
            native_basis=native_basis,
        )

    fork = build_fork()
    prefix = replace(fork.request, messages=fork.request.messages[:-1])
    answer = runs[-1].messages[-1]
    answer.meta = MessageMeta(
        model=ModelProvenance(model.identity.id, model.identity.provider),
        request_identity=request_prefixes(model, prefix)[-1],
        cache_routing=model.cache_route_key,
    )
    if native_replay is not None:
        answer.meta = replace(answer.meta, native_compaction=native_checkpoint_state((), native_replay))
    # One case represents a provider reporting more context than the local estimator counts.
    reported = model.request_tokens(prefix) + (6_000 if name == "lost_usage_anchor" else 0)
    cache_read = int(
        provider_reports_cache_tokens_outside_input(
            provider=model.identity.provider,
            configured_provider=provider,
            model_id=model.identity.id,
        ),
    )
    answer.metrics = MessageMetrics(
        tokens=TokenCounts(input_tokens=reported - cache_read, cache_read_tokens=cache_read),
    )
    return _Attempt(name, provider, build_fork(), session, inputs)


def synthetic_attempts() -> list[_Attempt]:
    """Build fresh, fixed in-memory examples for the two configured fixed-TTL routes."""
    paired = (
        "older_tool",
        "latest_tool",
        "conversation_text",
        "threshold_equality",
        "already_pruned",
        "lost_usage_anchor",
    )
    return [
        *(
            _make_attempt("anthropic", name, {"extended_cache_time": False})
            for name in (*paired, "native_route", "strict_prefix", "paused_run")
        ),
        *(_make_attempt("ollama", name, {"keep_alive": "10m"}) for name in (*paired, "forced_compaction")),
    ]


def measure_attempt(attempt: _Attempt) -> _Measurement:
    """Measure at the idle fire time, then project a separate request once that cache is cold."""
    fork, session, inputs = attempt.fork, attempt.session, attempt.inputs
    sizer, warm_request = fork.sizer, fork.request
    runs = scope_visible_runs(session)
    idle = inputs.history_settings.compaction_config.idle
    assert idle is not None
    threshold = resolve_idle_compaction_threshold(inputs.execution_plan, idle)
    policy = sizer.model.capabilities.prompt_cache
    assert threshold is not None
    assert policy is not None
    assert policy.fixed_ttl
    window = idle_compaction_window(session.updated_at, runs, policy=policy, idle_seconds_override=None, now=_T0)
    assert window is not None
    fire_at, _ = window
    warm = sizer.size(warm_request, now=fire_at)
    row = _Measurement(attempt.name, attempt.provider, threshold, warm.tokens)
    if (
        idle_session_blocked(session)
        or _idle_replay_budget(
            fork,
            session,
            runs,
            inputs,
            threshold,
            now=fire_at,
            timing=(None, None),
        )
        is None
    ):
        return row

    cold_at = _T0 + policy.cold_ttl_seconds + 1
    cold_request = deepcopy(warm_request)
    cold = sizer.size(cold_request, now=cold_at)
    followup = Message(role="user", content="What should we count next?")
    resume = replace(cold_request, messages=(*cold_request.messages, followup))
    cold_resume = sizer.size(resume, now=cold_at)
    assert cold_resume.cache.is_cold
    assert inputs.history_settings.replays_whole_history

    exclusion = None
    ids: tuple[str, ...] = ()
    if resume.native_compaction is not None:
        exclusion = "native_route"
    elif not can_prune_tool_outputs(sizer.model, resume, session.runs, allowed=True):
        exclusion = "strict_prefix"
    else:
        ids = select_cold_turn_prune_ids(runs, already_pruned=read_scope_state(session).pruned_tool_output_map())

    projected, effective = cold_request, cold
    if ids:
        marks = dict.fromkeys(ids, PRUNED_TOOL_OUTPUT_VERSION)
        projected = replace(cold_request, messages=tuple(apply_pruned_tool_outputs(cold_request.messages, marks)))
        effective = sizer.size_after_pruning(cold_request, cold, projected)
        pruned_resume = replace(projected, messages=(*projected.messages, followup))
        cold_resume = sizer.size_after_pruning(resume, cold_resume, pruned_resume)

    summary_input = summary_output = compact_resume = None
    if exclusion != "native_route":
        summary_request, _ = prepare_fork_request(
            fork,
            summary_prompt="Preserve the stock count and next step in a short summary.",
            summary_model_identity=sizer.model.identity,
            now=fire_at,
            fork_only=True,
        )
        assert summary_request is not None
        system = tuple(message for message in warm_request.messages if message.role == "system")
        summarized = replace(
            resume,
            messages=(*system, *request_layout(summary=_ASSUMED_SUMMARY, history=()), followup),
        )
        summary_input = sizer.size(summary_request, now=fire_at).tokens
        summary_output = _tokens(_ASSUMED_SUMMARY)
        compact_resume = sizer.model.request_tokens(summarized)

    return replace(
        row,
        eligible_warm_attempt=True,
        cold_prune_exclusion=exclusion,
        prune_ids=ids,
        cold_local_estimate_tokens=sizer.model.request_tokens(projected),
        cold_pruned_tokens=effective.tokens,
        below_idle_threshold=bool(ids) and effective.tokens < threshold,
        resume_without_idle_tokens=cold_resume.tokens,
        resume_after_idle_tokens=compact_resume,
        idle_summary_input_tokens=summary_input,
        idle_summary_output_tokens=summary_output,
    )


def main() -> None:
    """Print the fixed synthetic comparison as JSON; do not read config, state, or user inputs."""
    attempts = [measure_attempt(attempt) for attempt in synthetic_attempts()]
    eligible = sum(row.eligible_warm_attempt for row in attempts)
    crossed = [row for row in attempts if row.below_idle_threshold]
    print(
        json.dumps(
            {
                "source": "fixed synthetic examples, not production prevalence or billing",
                "summary": {
                    "eligible_warm_attempts": eligible,
                    "below_idle_threshold": len(crossed),
                    "fraction_below_idle_threshold": len(crossed) / eligible if eligible else None,
                    "avoided_summary_input_tokens": sum(row.idle_summary_input_tokens or 0 for row in crossed),
                    "avoided_summary_output_tokens": sum(row.idle_summary_output_tokens or 0 for row in crossed),
                },
                "attempts": [asdict(row) for row in attempts],
            },
            indent=2,
        ),
    )


if __name__ == "__main__":
    main()
