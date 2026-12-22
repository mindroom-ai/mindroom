"""Prove that current stored replay still extends the exact paid-cache anchor."""

from __future__ import annotations

from contextlib import suppress
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from mindroom.history.request_messages import request_layout, scope_history_messages
from mindroom.history.request_size import replay_boundary
from mindroom.history.storage import read_scope_state
from mindroom.history.warm_frames import lookup_fork_frame, warm_activity_window
from mindroom.llm.errors import WarmCacheUnavailableError
from mindroom.llm.prompt_cache import assess_request_prompt_cache
from mindroom.llm.provider import answering_identity
from mindroom.native_compaction import recorded_native_settings
from mindroom.providers.names import is_unpinned_openrouter_route
from mindroom.providers.pipeline.prompt_hold import resolve_pinned_prompt_hold

if TYPE_CHECKING:
    import os
    from collections.abc import Callable, Mapping, Sequence
    from pathlib import Path

    from mindroom.history.session_context import ScopeSessionContext
    from mindroom.history.types import HistoryScope, ScopeSummary
    from mindroom.history.warm_frames import WarmCacheLease, WarmFrameKey
    from mindroom.llm.messages import Message
    from mindroom.llm.provider import ModelProvider, ModelRequest
    from mindroom.llm.runs import AnyRunRecord

__all__ = [
    "WarmReplay",
    "build_scope_replay_request",
    "compaction_fork_request",
    "pin_warm_answer_dispatch",
    "resolve_warm_replay",
]


@dataclass(frozen=True, slots=True)
class WarmReplay:
    """Transient request and the sidecar versions it actually used; never stored in a lease."""

    request: ModelRequest
    sidecars: tuple[tuple[Path, os.stat_result], ...]


def _version(path: Path | None) -> os.stat_result | None:
    if path is not None:
        with suppress(OSError):
            return path.stat()
    return None


def resolve_warm_replay(
    context: ScopeSessionContext,
    model: ModelProvider,
    lease: WarmCacheLease,
    runs: Sequence[AnyRunRecord],
    *,
    now: float,
) -> WarmReplay | None:
    """Reconstruct the last sent input, using the same held projection and native boundary as request sizing."""
    session = context.session
    frame = lookup_fork_frame(lease.key)
    if session is None or frame is None or not lease.is_current():
        return None
    base = build_scope_replay_request(
        *frame,
        context.scope,
        session.summary,
        runs,
        read_scope_state(session).pruned_tool_output_map(),
    )
    full = compaction_fork_request(base, warm_only=True)
    full = replace(full, overrides=replace(full.overrides, wait_for_connectivity=False))
    hold = full.prompt_hold
    hold_version = _version(hold)
    resolved = resolve_pinned_prompt_hold(model, full)
    boundary = replay_boundary(model, full)
    index = next(
        (i for i in range(len(full.messages) - 1, boundary, -1) if full.messages[i].role == "assistant"),
        -1,
    )
    if index <= 0:
        return None
    answer = full.messages[index]
    native, recorded = full.native_compaction, recorded_native_settings(answer)
    # Wire identity can ignore a managed trigger threshold; retain the settings the answer actually saw.
    if (
        not lease.matches(answer)
        or answering_identity(answer, model.identity) != model.identity
        or (replace(native, basis=None) if native else None) != (replace(recorded, basis=None) if recorded else None)
    ):
        return None
    if not assess_request_prompt_cache(
        model,
        full,
        now=now,
        boundary=boundary,
        activity=lambda msg: warm_activity_window(
            lease.key,
            msg,
            credential_version=model.capabilities.prompt_cache_credential_version,
        ),
    ).is_warm:
        return None
    sent_at = next((at for at, msg in enumerate(resolved.messages) if msg is answer), 0)
    if not sent_at or resolved.messages[sent_at - 1].role not in {"user", "tool"}:
        return None
    replay = replace(resolved, messages=resolved.messages[:sent_at], prompt_hold=None, prompt_hold_pin=None)
    sidecars = []
    if hold is not None and hold_version is not None and full.prompt_hold_pin and full.prompt_hold_pin[0] is not None:
        sidecars.append((hold, hold_version))
    if full.entrypoint_snapshot is not None:
        path, inode = full.entrypoint_snapshot
        if (snapshot := _version(path)) is not None and snapshot.st_ino == inode:
            sidecars.append((path, snapshot))
    return WarmReplay(replay, tuple(sidecars))


def build_scope_replay_request(
    template: ModelRequest,
    system_messages: Sequence[Message],
    scope: HistoryScope,
    summary: ScopeSummary | None,
    runs: Sequence[AnyRunRecord],
    pruned_tool_outputs: Mapping[str, int] | None = None,
) -> ModelRequest:
    """Rebuild whole-history replay without sizing it or appending any new input."""
    history = scope_history_messages(
        runs,
        scope=scope,
        num_history_runs=None,
        num_history_messages=None,
        max_tool_calls_from_history=None,
        pruned_tool_outputs=pruned_tool_outputs,
    )
    return replace(template, messages=(*system_messages, *request_layout(summary=summary, history=history)))


def compaction_fork_request(base: ModelRequest, *, warm_only: bool) -> ModelRequest:
    """Keep the frame's replay and cache routing, with no retries or writes to the prompt hold."""
    hold_pin = list(base.prompt_hold_pin or ()) if base.prompt_hold is not None else None
    return replace(
        base,
        messages=tuple(message for message in base.messages if not message.ephemeral),
        overrides=replace(
            base.overrides,
            transient_retries="caller",
            allow_fallbacks=False,
            warm_cache_only=base.overrides.warm_cache_only or warm_only,
        ),
        prompt_hold_pin=hold_pin,
        refused_routes=None,
        rejected_inline_files=None,
        retry_budget=None,
    )


def pin_warm_answer_dispatch(
    model: ModelProvider,
    answer: Message,
    request: ModelRequest,
    clock: Callable[[], float],
    *,
    frame_key: WarmFrameKey | None = None,
) -> tuple[ModelRequest | None, str | None]:
    """Recheck the proven cache's lifetime and routing at send time; refuse gateway model lists."""
    if answer.meta.fallback_model is not None or answering_identity(answer, model.identity) != model.identity:
        return None, "different_model"
    # Aggregate counts cannot size the context, but zero cache activity still rules out a warm fork.
    usage = answer.metrics
    cache = usage.tokens if usage.context_unavailable else usage.context
    if cache is not None and not (cache.cache_read_tokens or cache.cache_write_tokens):
        return None, "cache_not_populated"
    policy = model.capabilities.prompt_cache
    activity = warm_activity_window(
        frame_key,
        answer,
        credential_version=model.capabilities.prompt_cache_credential_version,
    )
    # A warm assessment proved both.
    assert policy is not None
    assert activity is not None
    earliest, latest = activity
    expires = earliest + policy.warm_ttl_seconds
    dispatched = False

    async def on_send(body: Mapping[str, object]) -> None:
        nonlocal dispatched
        if dispatched:
            reason = "warm_fork_already_dispatched"
            raise WarmCacheUnavailableError(reason)
        if not latest <= clock() < expires:
            reason = "cache_cold"
            raise WarmCacheUnavailableError(reason)
        if answer.meta.cache_routing != model.cache_route_key:
            reason = "routing_key_mismatch"
            raise WarmCacheUnavailableError(reason)
        # OpenRouter can select a different model independently of MindRoom's fallback chain.
        model_id = model.identity.id
        if body.get("model", model_id) != model_id or is_unpinned_openrouter_route(model_id, body):
            reason = "model_not_pinned"
            raise WarmCacheUnavailableError(reason)
        await request.on_send(body)
        dispatched = True

    return replace(request, on_send=on_send), None
