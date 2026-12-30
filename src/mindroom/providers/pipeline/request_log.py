"""Token telemetry for every provider request, and the opt-in full request log.

A request that reaches ``ModelRequest.on_send`` gets a provider attempt id. It joins the ``LLM usage`` log line and
optional ``ProviderCall`` with the ``debug.log_llm_requests`` JSONL records (where it is called ``request_log_id``).
Requests that never reach dispatch have no id, sink entry, or JSONL records.
"""

from __future__ import annotations

import json
from contextlib import suppress
from dataclasses import dataclass, field, replace
from datetime import datetime
from time import monotonic, time
from typing import TYPE_CHECKING, Any, cast
from uuid import uuid4

from mindroom.background_tasks import run_blocking_until_complete
from mindroom.constants import llm_request_log_dir
from mindroom.llm.errors import MALFORMED_TOOL_CALL, ModelSafeguardRefusal, ProviderError, ProviderUnavailable
from mindroom.llm.provider import (
    ReasoningDelta,
    ReasoningReset,
    ReportedUsage,
    StreamProgress,
    TextDelta,
    ToolCallReady,
    TurnCompleted,
    UsageReported,
)
from mindroom.llm.request_context import REQUEST_ATTRIBUTION_FIELDS, current_llm_request_log_context, json_safe
from mindroom.llm.usage import ProviderCall
from mindroom.logging_config import failure_log_fields, get_logger
from mindroom.model_usage import metrics_context_tokens
from mindroom.providers.extra_kwargs import strip_sensitive_tool_maps
from mindroom.providers.names import ROUTE_PROVIDERS, is_openrouter_gemini_model
from mindroom.providers.pipeline.wrapped import no_payload_veto
from mindroom.redaction import redact_sensitive_data
from mindroom.tool_system.context_bound_streams import closing_async_stream

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Mapping, Sequence
    from pathlib import Path

    from mindroom.config.models import DebugConfig
    from mindroom.llm.provider import (
        ModelIdentity,
        ModelProvider,
        ModelRequest,
        ProviderCallSink,
        StopReason,
        StreamEvent,
    )
    from mindroom.llm.usage import MessageMetrics, ProviderCallOutcome, TokenCounts

__all__ = ["RequestLog", "logged_stream"]

logger = get_logger(__name__)


@dataclass(frozen=True, slots=True, kw_only=True)
class RequestLog:
    """Log settings for a model config key and its authored provider."""

    model_name: str
    configured_provider: str
    debug: DebugConfig | Callable[[], DebugConfig]
    storage_root: Path
    codex_usage_scope: str | None = None
    claude_explicit_profile: bool = False
    payload_vetoed: Callable[[], bool] = no_payload_veto
    warning_payload_veto: Callable[[], bool] | None = None

    def warning_payload_vetoed(self) -> bool:
        """Check the diagnostic policy, which can be stricter than the full request log's policy."""
        return (self.warning_payload_veto or self.payload_vetoed)()

    def _log_failure(self, event: str, error: Exception, *, inner: ModelProvider | None = None, **context: str) -> None:
        # Neither the policy callback nor a logging processor may replace the provider's outcome.
        with suppress(Exception):
            fields = failure_log_fields(error, vetoed=self.warning_payload_vetoed(), traceback="implicit")
            if inner is not None:
                context.update(model_name=self.model_name, model_id=inner.identity.id)
            logger.exception(event, **context, **fields)

    def _enabled_debug(self) -> DebugConfig | None:
        """Return the current logging settings unless either the global switch or an agent veto forbids writes."""
        source = self.debug
        debug = cast("Callable[[], DebugConfig]", source)() if callable(source) else source
        return debug if debug.log_llm_requests and not self.payload_vetoed() else None

    def _write_if_enabled(self, write: Callable[[DebugConfig], None]) -> None:
        """Recheck live settings when the executor starts, before the writer does any work."""
        if (debug := self._enabled_debug()) is not None:
            write(debug)


def _attribution(context: Mapping[str, Any]) -> dict[str, Any]:
    """Return the fields of the request context that attribute a request to its turn, leaving its prompts out."""
    return {name: context[name] for name in REQUEST_ATTRIBUTION_FIELDS if name in context}


_WRAPPED_TOOL_RESULT_KEYS = frozenset({"result", "error"})


def _is_openrouter_gemini_request(provider: str, body: Mapping[str, Any], model_id: str) -> bool:
    """Return whether the adapter wrapped this body's tool results, by the ``model`` the body sends, even null or empty."""
    effective_model = body.get("model", model_id)
    return (
        provider == ROUTE_PROVIDERS["openrouter"]
        and isinstance(effective_model, str)
        and is_openrouter_gemini_model(effective_model)
    )


def _decode_wrapped_tool_text(text: str) -> dict[str, str | list[str]] | None:
    """Return the decoded ``{"result": ...}`` or ``{"error": ...}`` dict for a wrapped tool string, else None.

    Its value is the result's text, or the list of the texts of a result with several text parts.
    """
    if not text.startswith("{"):
        return None
    try:
        decoded = json.loads(text)
    except (ValueError, RecursionError):
        return None
    if not isinstance(decoded, dict) or len(decoded) != 1:
        return None
    ((key, inner),) = decoded.items()
    is_text = isinstance(inner, str) or (isinstance(inner, list) and all(isinstance(item, str) for item in inner))
    if key not in _WRAPPED_TOOL_RESULT_KEYS or not is_text:
        return None
    return {key: inner}


def _unwrap_tool_results_for_redaction(body: Any) -> list[tuple[int, int | None]]:  # noqa: ANN401 - json_safe copy
    """Decode JSON-wrapped tool strings in a detached ``json_safe`` body copy so redaction runs once on plain text.

    OpenRouter Gemini tool results travel as JSON-encoded ``{"result": ...}`` / ``{"error": ...}`` strings whose
    escaped quotes and newlines hide or distort credential patterns during text redaction. Decoding before
    ``redact_sensitive_data`` and re-encoding afterwards redacts once without corrupting the logged JSON envelope.
    """
    if not isinstance(body, dict):
        return []
    messages = body.get("messages")
    if not isinstance(messages, list):
        return []
    wrapped_positions: list[tuple[int, int | None]] = []
    for msg_idx, message in enumerate(messages):
        if not isinstance(message, dict) or message.get("role") != "tool":
            continue
        content = message.get("content")
        if isinstance(content, str):
            if (decoded := _decode_wrapped_tool_text(content)) is not None:
                message["content"] = decoded
                wrapped_positions.append((msg_idx, None))
        elif isinstance(content, list):
            for part_idx, part in enumerate(content):
                if (
                    isinstance(part, dict)
                    and part.get("type") == "text"
                    and isinstance(part.get("text"), str)
                    and (decoded := _decode_wrapped_tool_text(part["text"])) is not None
                ):
                    part["text"] = decoded
                    wrapped_positions.append((msg_idx, part_idx))
    return wrapped_positions


def _rewrap_redacted_tool_results(payload: Any, wrapped_positions: Sequence[tuple[int, int | None]]) -> None:  # noqa: ANN401
    """Re-encode decoded tool dicts in a redacted request record back into their wire JSON-string form."""
    if not wrapped_positions or not isinstance(payload, dict):
        return
    body = payload.get("body")
    if not isinstance(body, dict):
        return
    messages = body.get("messages")
    if not isinstance(messages, list):
        return
    for msg_idx, part_idx in wrapped_positions:
        if msg_idx >= len(messages) or not isinstance(message := messages[msg_idx], dict):
            continue
        if part_idx is None:
            content = message.get("content")
            if isinstance(content, dict):
                message["content"] = json.dumps(content, ensure_ascii=False)
        else:
            content = message.get("content")
            if isinstance(content, list) and part_idx < len(content) and isinstance(part := content[part_idx], dict):
                text = part.get("text")
                if isinstance(text, dict):
                    part["text"] = json.dumps(text, ensure_ascii=False)


class _LoggedRequestRecord(dict[str, Any]):
    """Request-log dict carrying positions of decoded tool envelopes to re-encode after redaction.

    Carrying them on the record keeps ``_write_line(path, payload)`` at the two arguments test monkeypatches replace.
    """

    def __init__(
        self,
        data: Mapping[str, Any],
        *,
        wrapped_tool_positions: Sequence[tuple[int, int | None]],
    ) -> None:
        super().__init__(data)
        self.wrapped_tool_positions = tuple(wrapped_tool_positions)


def _write_request_record(
    path: Path,
    body: Mapping[str, Any],
    log: RequestLog,
    *,
    provider: str,
    model_id: str,
    model_params: dict[str, Any],
    deferred_tool_names: list[str],
    request_log_id: str,
    context: Mapping[str, Any],
) -> None:
    """Build and append the request record, in the thread that writes it.

    Serializing the whole conversation and tool schemas takes long enough to stall the event loop, so the record is
    built in the writer thread; the adapter sends the body only after the write, so nothing edits it meanwhile.
    """
    safe_body = json_safe(strip_sensitive_tool_maps(body))
    wrapped_positions = (
        _unwrap_tool_results_for_redaction(safe_body) if _is_openrouter_gemini_request(provider, body, model_id) else []
    )
    record: dict[str, Any] = {
        "timestamp": datetime.now().astimezone().isoformat(),
        **context,
        "request_log_id": request_log_id,
        "model_name": log.model_name,
        "model_id": model_id,
        "body": safe_body,
        "deferred_tool_names": deferred_tool_names,
        "model_params": model_params,
    }
    if wrapped_positions:
        record = _LoggedRequestRecord(record, wrapped_tool_positions=wrapped_positions)
    _write_line(path, record)


def _daily_log_path(log_dir: str | None, storage_root: Path, now: datetime) -> Path:
    """Return the day's request-log file in the request-log directory."""
    return llm_request_log_dir(log_dir, storage_root) / f"llm-requests-{now.date().isoformat()}.jsonl"


def _write_line(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    redacted = redact_sensitive_data(payload)
    if isinstance(payload, _LoggedRequestRecord) and payload.wrapped_tool_positions:
        _rewrap_redacted_tool_results(redacted, payload.wrapped_tool_positions)
    # One write per record: with a separate newline write, a large record reaches the file in more than one
    # write(2) (text chunks of about 8 KiB before Python 3.14, the 128 KiB buffer on 3.14), so another model call's
    # record could land between them on the same line. Each record gets its own O_APPEND handle, and on a local
    # file system the kernel appends each write(2) whole, so one write per record keeps every record on its own line.
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(redacted) + "\n")


def _release_log_path(path: Path) -> None:
    from mindroom.providers.pipeline.request_log_retention import release_active_log_path  # noqa: PLC0415

    release_active_log_path(path, today=datetime.now().astimezone().date())


def _log_usage(
    inner: ModelProvider,
    log: RequestLog,
    usage: MessageMetrics | None,
    served_provider: str | None,
    stop_reason: StopReason | None,
    raw_stop_reason: str | None,
    context: Mapping[str, Any],
    provider_attempt_id: str | None,
) -> None:
    identity = inner.identity
    payload: dict[str, Any] = {
        "model_name": log.model_name,
        "model_id": identity.id,
        "provider": identity.provider,
        "usage_available": usage is not None,
    }
    if provider_attempt_id is not None:
        payload["provider_attempt_id"] = provider_attempt_id
    if stop_reason is not None:
        payload["stop_reason"] = stop_reason
    if (served_provider is not None or raw_stop_reason is not None) and not log.warning_payload_vetoed():
        if served_provider is not None:
            payload["served_provider"] = served_provider
        if raw_stop_reason is not None:
            payload["raw_stop_reason"] = raw_stop_reason
    payload |= _attribution(context)
    if usage is not None:
        counts = usage.tokens
        # The context fields describe what the request held, which after a Claude native compaction is only the final
        # iteration; the counters bill every iteration.
        held = metrics_context_tokens(
            usage,
            provider=identity.provider,
            configured_provider=log.configured_provider,
            model_id=identity.id,
        )
        payload |= {
            "input_tokens": counts.input_tokens,
            "context_input_tokens": held.tokens if held is not None else None,
            "output_tokens": counts.output_tokens,
            "reasoning_tokens": counts.reasoning_tokens,
            "cache_read_tokens": counts.cache_read_tokens,
            "cache_write_tokens": counts.cache_write_tokens,
            "uncached_input_tokens": held.uncached_input_tokens if held is not None else None,
            "cache_read_ratio": round(held.cache_read_input_tokens / held.tokens, 6) if held is not None else 0.0,
        }
    logger.info("LLM usage", **payload)


def _served_provider(provider_data: Mapping[str, Any] | None) -> str | None:
    """Return the upstream OpenRouter reports serving one response, such as ``DeepSeek``."""
    model_extra = (provider_data or {}).get("model_extra")
    served = model_extra.get("provider") if isinstance(model_extra, dict) else None
    return served if isinstance(served, str) else None


@dataclass(slots=True)
class _RequestAttempt:
    """Adapter-local facts, recorded before outer stages can rewrite events or combine usage across attempts."""

    provider_attempt_id: str | None = None
    started_at: float = 0.0
    started_monotonic: float = 0.0
    time_to_first_token_ms: float | None = None
    active_log_path: Path | None = None
    reported: ReportedUsage = field(default_factory=ReportedUsage)
    request_tokens: tuple[TokenCounts, ...] | None = None
    served_provider: str | None = None
    stop_reason: StopReason | None = None
    raw_stop_reason: str | None = None
    saw_response: bool = False
    unmetered_work: bool = False
    outcome: ProviderCallOutcome = "interrupted"

    def observe(
        self,
        event: StreamEvent,
        sink: ProviderCallSink | None,
        identity: ModelIdentity,
        log: RequestLog,
    ) -> StreamEvent:
        """Snapshot mutable usage and attach live-only evidence when it describes a single attempt."""
        if isinstance(event, ReasoningReset):
            return event
        self.saw_response = True
        if isinstance(event, UsageReported):
            self.reported.observe(replace(event, usage=replace(event.usage)))
            self.request_tokens = event.request_tokens
            self.unmetered_work = False
            if not self.reported.sums_attempts:
                # Price this live-only report without treating it as an interrupted or timed attempt.
                call = self._snapshot(
                    sink,
                    identity,
                    log,
                    self.reported.received,
                    outcome="completed",
                    duration_ms=0.0,
                )
                return replace(event, in_flight_call=call)
        elif isinstance(event, TurnCompleted):
            refused = event.stop_reason in {"refusal", "content_filter"}
            self.outcome = "failed" if refused else "completed"
            if refused:
                self._bill_refusal(event.message.metrics)
            self.served_provider = _served_provider(event.message.provider_data)
            self.stop_reason = event.stop_reason
            self.raw_stop_reason = event.raw_stop_reason
        else:
            output = isinstance(event, TextDelta | ReasoningDelta | ToolCallReady)
            if output or (isinstance(event, StreamProgress) and (event.commits or event.produced_work)):
                self.unmetered_work = True
            if output and self.provider_attempt_id is not None and self.time_to_first_token_ms is None:
                self.time_to_first_token_ms = (monotonic() - self.started_monotonic) * 1000
        return event

    def _bill_refusal(self, usage: MessageMetrics) -> None:
        received = self.reported.received
        if usage.reported and (received is None or not received.reported):
            self.reported.observe(UsageReported(usage))
            self.unmetered_work = False

    def fail(self, error: Exception) -> None:
        """Separate a transport interruption from an explicit failure that may still have incurred spend."""
        disconnected = isinstance(error, ConnectionError | TimeoutError) or (
            isinstance(error, ProviderUnavailable) and error.status_code is None and not error.explicit_rejection
        )
        if self.saw_response and disconnected:
            return
        self.outcome = "failed"
        if isinstance(error, ModelSafeguardRefusal):
            self._bill_refusal(error.usage)
        if isinstance(error, ProviderError) and error.code == MALFORMED_TOOL_CALL and self.reported.received is None:
            self.unmetered_work = True

    def _snapshot(
        self,
        sink: ProviderCallSink | None,
        identity: ModelIdentity,
        log: RequestLog,
        usage: MessageMetrics | None,
        *,
        outcome: ProviderCallOutcome,
        cost_unknown: bool = False,
        duration_ms: float | None = None,
    ) -> ProviderCall | None:
        if sink is None or self.provider_attempt_id is None:
            return None
        return ProviderCall(
            provider_attempt_id=self.provider_attempt_id,
            provider=identity.provider,
            model_name=log.model_name,
            model_id=identity.id,
            run_id=sink.run_id,
            parent_run_id=sink.parent_run_id,
            workflow_run_id=sink.workflow_run_id,
            started_at=self.started_at,
            duration_ms=(monotonic() - self.started_monotonic) * 1000 if duration_ms is None else duration_ms,
            time_to_first_token_ms=self.time_to_first_token_ms,
            outcome=outcome,
            tokens=usage.tokens if usage is not None else None,
            cost_unknown=cost_unknown,
            request_tokens=self.request_tokens,
            codex_usage_scope=log.codex_usage_scope,
            claude_explicit_profile=log.claude_explicit_profile,
        )

    async def finish(
        self,
        *,
        inner: ModelProvider,
        log: RequestLog,
        sink: ProviderCallSink | None,
        context: Mapping[str, Any],
    ) -> None:
        active_log_path, self.active_log_path = self.active_log_path, None
        try:
            received = self.reported.received
            call = self._snapshot(
                sink,
                inner.identity,
                log,
                received,
                outcome=self.outcome,
                cost_unknown=self.unmetered_work or (self.outcome == "completed" and self.reported.pending is not None),
            )
            if sink is not None and call is not None:
                try:
                    sink.record(call)
                except Exception as error:
                    attempt_id = call.provider_attempt_id
                    log._log_failure("Failed to record provider call", error, provider_attempt_id=attempt_id)
            # Preserve the request log's historical no-usage marker for all-zero reports.
            usage = received if received is not None and received.reported else None
            _log_usage(
                inner,
                log,
                usage,
                self.served_provider,
                self.stop_reason,
                self.raw_stop_reason,
                context,
                self.provider_attempt_id,
            )
            if active_log_path is not None and usage is not None and log._enabled_debug() is not None:
                response: dict[str, Any] = {
                    "timestamp": datetime.now().astimezone().isoformat(),
                    "record": "response",
                    "request_log_id": self.provider_attempt_id,
                    **_attribution(context),
                    "model_name": log.model_name,
                    "model_id": inner.identity.id,
                    "usage": {
                        "input_tokens": usage.tokens.input_tokens,
                        "output_tokens": usage.tokens.output_tokens,
                        "cache_read_tokens": usage.tokens.cache_read_tokens,
                        "cache_write_tokens": usage.tokens.cache_write_tokens,
                    },
                }

                def write_response(_debug: DebugConfig) -> None:
                    _write_line(active_log_path, response)

                await run_blocking_until_complete(log._write_if_enabled, write_response)
        except Exception as error:
            log._log_failure("Failed to emit LLM response telemetry", error, inner=inner)
        finally:
            if active_log_path is not None:
                try:
                    await run_blocking_until_complete(_release_log_path, active_log_path)
                except RuntimeError:
                    _release_log_path(active_log_path)  # The executor may have already shut down.


async def logged_stream(inner: ModelProvider, request: ModelRequest, *, log: RequestLog) -> AsyncIterator[StreamEvent]:
    """Stream ``request``, recording each dispatch whether or not the full request log is enabled."""
    context = current_llm_request_log_context()
    attempt = _RequestAttempt()

    async def on_send(body: Mapping[str, Any]) -> None:
        nonlocal attempt
        await request.on_send(body)
        if attempt.provider_attempt_id is not None:
            # A replacement dispatch in the same adapter stream ends the preceding attempt here, not at stream EOF.
            previous, attempt = attempt, _RequestAttempt()
            await previous.finish(inner=inner, log=log, sink=request.provider_call_sink, context=context)
        attempt.provider_attempt_id = request_log_id = uuid4().hex
        attempt.started_at = time()
        attempt.started_monotonic = monotonic()
        if log._enabled_debug() is None:
            return
        current_attempt = attempt

        def write(debug: DebugConfig) -> None:
            # Keep Zstandard out of the provider import path until request logging is used.
            from mindroom.providers.pipeline.request_log_retention import (  # noqa: PLC0415
                acquire_active_log_path,
                schedule_request_log_maintenance,
            )

            now = datetime.now().astimezone()
            log_path = _daily_log_path(debug.llm_request_log_dir, log.storage_root, now)
            # A symlinked directory is fine, but a leaf symlink must not redirect writes or retention elsewhere.
            if log_path.is_symlink():
                logger.warning("Skipping symlinked LLM request log", path=str(log_path))
                return
            canonical_path = acquire_active_log_path(log_path.resolve())
            try:
                # Prune even if the append itself fails because the disk is full.
                schedule_request_log_maintenance(
                    canonical_path.parent,
                    today=now.date(),
                    retention_days=debug.llm_request_log_retention_days,
                    policy_generation=debug.llm_request_log_policy_generation,
                )
                _write_request_record(
                    canonical_path,
                    body,
                    log,
                    provider=inner.identity.provider,
                    model_id=inner.identity.id,
                    model_params=inner.model_params,
                    deferred_tool_names=sorted(request.deferred_tools.names),
                    request_log_id=request_log_id,
                    context=context,
                )
            except BaseException:
                _release_log_path(canonical_path)
                raise
            current_attempt.active_log_path = canonical_path

        try:
            await run_blocking_until_complete(log._write_if_enabled, write)
        except Exception as error:
            log._log_failure("Failed to persist LLM request log", error, inner=inner)

    try:
        events = inner.stream(replace(request, on_send=on_send))
        async with closing_async_stream(events):
            async for event in events:
                yield attempt.observe(event, request.provider_call_sink, inner.identity, log)
    except Exception as error:
        attempt.fail(error)
        raise
    finally:
        await attempt.finish(inner=inner, log=log, sink=request.provider_call_sink, context=context)
