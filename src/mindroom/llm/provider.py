"""The protocol every model provider adapter implements, and the request and stream values it exchanges.

Adapters are stream-only; ``complete`` drains a stream for callers that want one finished turn.
Per-request state travels in ``ModelRequest`` rather than on the adapter, so adapters stay immutable.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal, Protocol

from mindroom.llm.errors import ModelSafeguardRefusal, incomplete_stream_error
from mindroom.llm.prompt_cache import FIXED_5M_PROMPT_CACHE, PromptCachePolicy
from mindroom.llm.usage import add_usage

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
    from pathlib import Path

    from pydantic import BaseModel

    from mindroom.llm.errors import ProviderError
    from mindroom.llm.live_vision import LiveVision
    from mindroom.llm.messages import Message
    from mindroom.llm.request_identity import RequestDigestMemo
    from mindroom.llm.usage import MessageMetrics, ProviderCall, RunMetrics, TokenCounts

type MediaKind = Literal["audio", "image", "file", "video"]
type PromptCacheTtl = Literal["5m", "1h"]
type StopReason = Literal["end", "tool_use", "output_limit", "refusal", "content_filter", "incomplete", "compaction"]
type ToolChoice = Literal["none"]
# How a route enforces an output schema: natively, by a JSON-schema response format, by a forced call of the
# ``structured_output_tools`` tool, whose arguments are the answer, or only by JSON mode.
type StructuredOutput = Literal["native", "json_schema", "forced_tool", "json_mode"]


@dataclass(frozen=True, slots=True, kw_only=True)
class ModelIdentity:
    """Who answers a request.

    ``id`` is the effective model id and ``provider`` the route's provider name: runs store it as ``model_provider``,
    usage rows and prices key by it with ``id``, and errors name it.
    ``endpoint`` identifies the server requests reach, when the route has one: its base URL, plus the project and
    region on Vertex AI Claude; capabilities learned from provider errors and native-compaction routes are keyed by it.
    """

    id: str
    provider: str
    endpoint: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class Capabilities:
    """What a provider route supports, so policy code stops probing adapter classes.

    ``url_media`` holds the media kinds whose URLs the route sends for the provider to fetch; the pipeline downloads
    the URLs of every other kind (``providers/pipeline/remote_media.py``). ``media_protocol`` separates learned media
    restrictions for providers that offer multiple wires at the same endpoint. ``system_updates`` is set on a route that
    sends a system prompt update (``providers/pipeline/prompt_hold.py``) as a system message where it stands in the
    conversation, which its model follows over the earlier system prompt; it tells whether a request caches its system
    prompt, without which an update keeps no prefix. ``sticky_replay_recovery`` returns a copy of a failed request
    without provider-encrypted replay state when a sticky-upstream failure calls for resending it that way, else None;
    the answer to that retry records the route's ``replay_reset_scope``, from which the route's replay and its size
    read where encrypted state starts over (``native_compaction.native_replay``). ``strict_thinking_prefix`` tells
    whether rewriting earlier in-turn messages on a request would invalidate active signed thinking blocks (for
    example on prefix-checked Claude routes without ``drop_block``). ``prompt_cache`` brackets the route's cache lifetime,
    or is None when caching is disabled or unsupported. ``strict_tool_continuation`` marks live sessions that accept
    only the tool results while waiting for calls, not new user input in that same request.
    ``explicitly_stored_continuation`` marks routes explicitly configured to store responses for continuation.
    """

    structured_output: StructuredOutput = "json_mode"
    omitted_media: frozenset[MediaKind] = frozenset()
    url_media: frozenset[MediaKind] = frozenset()
    media_protocol: str | None = None
    # Azure can serve the same model body through different deployments and API versions.
    media_azure_route: tuple[str | None, str | None] | None = None
    # Learn against the model sent on the wire, and only if the route pins that model.
    media_model_id: str | None = None
    media_learning: bool = True
    live_screen: bool = False
    native_tool_search: bool = False
    # A local source only, and only an exact wire rejection can teach a route-wide limit.
    native_client_video: bool = False
    native_compaction: bool = False
    native_compaction_on_demand: bool = False
    native_compaction_client_triggered: bool = False
    # The route can replay its cached native prefix without sending the automatic trigger.
    native_compaction_trigger_optional: bool = False
    # Model config can send an automatic trigger even without typed native replay.
    authored_native_compaction: bool = False
    explicitly_stored_continuation: bool = False
    provider_default_sampling: bool = False
    strict_tool_continuation: bool = False
    system_updates: Callable[[ModelRequest], bool] | None = None
    strict_thinking_prefix: Callable[[ModelRequest], bool] | None = None
    sticky_replay_recovery: Callable[[ModelRequest, ProviderError], ModelRequest | None] | None = None
    replay_reset_scope: str | None = None
    prompt_cache: PromptCachePolicy | None = FIXED_5M_PROMPT_CACHE

    @property
    def may_bind_prefix(self) -> bool:
        """Return whether tool continuation or signed thinking can bind a request, even if inactive now."""
        return self.strict_tool_continuation or self.strict_thinking_prefix is not None


@dataclass(frozen=True, slots=True, kw_only=True)
class TokenCounter:
    """How a route estimates the tokens of text its model receives; ``mindroom.token_counting`` reads it for every count.

    ``estimate`` counts locally, never over the network, and returns None while its encoder is still loading.
    ``pdf_page_tokens`` is the most the model charges for a PDF page, when that is less than the media allowance.
    ``image_patch_size`` is the width and height in pixels of a one-token image tile when the route prices by tiles.
    """

    estimate: Callable[[str], int | None]
    pdf_page_tokens: int | None = None
    image_patch_size: int | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class ToolSpec:
    """A model-facing tool definition; ``parameters`` is the final JSON schema.

    ``description`` and ``strict`` are None when the tool never set them, so wires that send the field inside each
    function definition omit it.
    """

    name: str
    description: str | None
    parameters: Mapping[str, Any]
    strict: bool | None


# The one tool a ``forced_tool`` route is made to call for a request's output schema.
STRUCTURED_OUTPUT_TOOL = "structured_output"


def json_output_prompt(schema: type[BaseModel]) -> str:
    """Return the system-message prompt that asks a JSON-mode model for an object matching ``schema``."""
    json_schema = json.dumps(schema.model_json_schema(), indent=2, ensure_ascii=False)
    return (
        "Answer with one JSON object that matches this JSON schema, and nothing else: no code fence, no text around it."
        f"\n<json_schema>\n{json_schema}\n</json_schema>"
    )


def structured_output_tools(
    structured_output: StructuredOutput,
    schema: type[BaseModel] | None,
) -> tuple[ToolSpec, ...]:
    """Return the tools a request adds for its output ``schema`` on a route that enforces it as ``structured_output``.

    A ``forced_tool`` route gets the one tool it must call to answer, whose arguments are the answer in ``schema``;
    any other route, and a request without a schema, gets none.
    """
    if schema is None or structured_output != "forced_tool":
        return ()
    return (
        ToolSpec(
            name=STRUCTURED_OUTPUT_TOOL,
            description="Give your answer as this tool's arguments.",
            parameters=schema.model_json_schema(),
            strict=None,
        ),
    )


type TransientRetries = Literal["pipeline", "caller"]


@dataclass(frozen=True, slots=True, kw_only=True)
class RequestOverrides:
    """Per-request knobs that override the adapter's configured defaults; a None temperature leaves it untouched.

    ``transient_retries`` selects who handles transient retryable failures (the SDK clients' configurable retries stay
    off): ``"pipeline"`` (default) lets the pipeline's retry stage reissue the request and advances the fallback chain
    once exhausted; ``"caller"`` bypasses the pipeline retry stage and defers retryable errors to the caller's own
    retry loop. ``allow_fallbacks=False`` pins the request to its selected route, skipping the fallback chain and
    cooldown ordering. ``warm_cache_only`` lets the pipeline send only on the
    selected model and with the route's expected cache policy. ``prompt_cache=False`` turns configured prompt caching off
    for the request. ``prompt_cache_ttl`` overrides only automatic Claude cache markers; None inherits the route TTL.
    ``omit_thinking_setting`` sends a Claude request no thinking setting, neither the authored one nor
    the default ``drop_block`` binding, so a model that thinks by default, such as every Claude 5 model, still thinks;
    every other route keeps its authored setting. ``plain_text`` suppresses Gemini's automatic JSON mode on
    requests that disable tool selection, and removes structured output settings for Ollama and OpenAI-family routes.
    """

    temperature: float | None = None
    transient_retries: TransientRetries = "pipeline"
    allow_fallbacks: bool = True
    prompt_cache: bool = True
    prompt_cache_ttl: PromptCacheTtl | None = None
    omit_thinking_setting: bool = False
    wait_for_connectivity: bool = False
    warm_cache_only: bool = False
    plain_text: bool = False


@dataclass(frozen=True, slots=True, kw_only=True)
class DeferredTools:
    """The tools a request keeps out of the rendered prompt until tool search finds them.

    A route with native tool search defers ``names`` server-side. The build sets ``portable``, and only with ``names``,
    for a route without it: portable tool search (``mindroom.llm.tool_search``) leaves them off the request, and the
    model reaches them through ``call_tool``.
    """

    names: frozenset[str] = frozenset()
    portable: bool = False


@dataclass(frozen=True, slots=True, kw_only=True)
class NativeCompactionReplay:
    """The provider-managed compaction route one request replays.

    ``route`` identifies the model, endpoint, and history generation whose stored checkpoints may be
    replayed; ``threshold`` is the input-token trigger MindRoom asks for, or None to keep the authored
    provider policy (or omit the trigger on Responses) while still replaying that route's checkpoints.
    ``basis`` names the history the request
    replays (``native_compaction.replay_basis``): empty when it leaves some out, None when unknown.
    """

    route: str
    threshold: int | None
    basis: str | None = None


async def _unobserved(body: Mapping[str, Any]) -> None:
    """Ignore the body of a request the request log does not record."""
    del body


@dataclass(slots=True)
class VideoReadBudget:
    """Local video work shared by requests in one live run, never written to history."""

    calls: int = 0
    exhausted: bool = False


@dataclass(frozen=True, slots=True, kw_only=True)
class ProviderCallSink:
    """Record a finished provider attempt and attribute it to the run that sent it, if any."""

    record: Callable[[ProviderCall], None]
    run_id: str | None = None
    parent_run_id: str | None = None
    workflow_run_id: str | None = None


@dataclass(slots=True)
class AttemptDeadlineError:
    """An adapter's pending terminal error, read only when the attempt's owner times out."""

    error: ProviderError | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class ModelRequest:
    """One provider request.

    ``output_schema`` asks for an answer matching the pydantic class, in the wire format the adapter renders for it.
    ``tool_free_text`` distinguishes a tool-free reply or summary from a JSON decision that disables tool selection.
    ``deferred_tools`` are the tools kept out of the rendered prompt and how tool search reaches them.
    ``portable_replay`` replays history explicitly instead of continuing provider-stored state, and
    ``native_compaction`` turns on provider-side compaction for routes that support it.
    ``strip_encrypted_replay`` replays the history without provider-encrypted state, which the pipeline sets on the
    resend after a sticky-upstream failure (``Capabilities.sticky_replay_recovery``), with the ``retry_budget``
    the retry stage has left for a request it already sent that way.
    ``force_fresh_allowance`` bypasses a cached Codex grant on retries without changing the sent body.
    ``optional_tail_id`` marks the last input message as omittable when a fallback route cannot fit it, unless
    ``requires_optional_tail`` says the request was made solely to answer that input.
    The adapter awaits ``on_send`` with the body it hands its SDK just before sending it, without request options such
    as headers, query parameters, or timeouts; the request log composes it with its dispatch hook. An optional
    ``provider_call_sink`` receives content-free attempt telemetry and does not affect the rendered request.
    ``refused_routes`` carries non-rendered cooldown keys for routes that refused in the current model loop;
    independent requests leave it unset.
    ``prompt_hold`` is the file that holds the system prompt of the request's conversation, which the pipeline sends
    in place of the request's own while the conversation's prompt cache is warm (``providers/pipeline/prompt_hold.py``);
    None sends the request's own. A request with a ``prompt_hold_pin``, the list every request of a fork or a resumed
    run shares, never writes that file: the run's first request puts what it read there, and all send the same prompt.
    """

    messages: Sequence[Message]
    tools: Sequence[ToolSpec] = ()
    tool_choice: ToolChoice | None = None
    tool_free_text: bool = False
    output_schema: type[BaseModel] | None = None
    overrides: RequestOverrides = RequestOverrides()
    deferred_tools: DeferredTools = DeferredTools()
    portable_replay: bool = False
    native_compaction: NativeCompactionReplay | None = None
    compact_on_demand: bool = False
    strip_encrypted_replay: bool = False
    fallback_model: str | None = None
    # The retry stage's internal budget, typed ``object`` to keep ``providers.pipeline`` out of this module.
    retry_budget: object | None = None
    live_vision: LiveVision | None = field(default=None, compare=False, repr=False)
    # Recheck live dispatch admission without recording a new logical send.
    check_dispatch: Callable[[], None] | None = field(default=None, compare=False, repr=False)
    on_send: Callable[[Mapping[str, Any]], Awaitable[None]] = field(default=_unobserved, compare=False, repr=False)
    provider_call_sink: ProviderCallSink | None = field(default=None, compare=False, repr=False)
    deadline_error: AttemptDeadlineError | None = field(default=None, compare=False, repr=False)
    force_fresh_allowance: bool = field(default=False, compare=False, repr=False)
    refused_routes: set[str] | None = field(default=None, compare=False, repr=False)
    # Sizing and answering share message digest pieces only while one model loop owns the request.
    _request_digest_memo: RequestDigestMemo | None = field(default=None, compare=False, repr=False)
    # Model-loop-local inline file omissions, keyed by dispatch route and fallback alias (None for the primary).
    rejected_inline_files: dict[tuple[str, str | None], frozenset[str]] | None = field(
        default=None,
        compare=False,
        repr=False,
    )
    # Non-wire handle shared by this run's requests, not derived from the messages sent.
    _video_budget: VideoReadBudget | None = field(default=None, compare=False, repr=False)
    # Summary forks keep the tool declarations for cache reuse but cannot run the returned client video calls.
    _reject_client_video_calls: bool = field(default=False, compare=False, repr=False)
    # A targeted media retry needs its unchanged dispatch route stamped on success.
    stamp_inline_retry_route: bool = field(default=False, compare=False, repr=False)
    cache_anchor_id: str | None = field(default=None, compare=False, repr=False)
    prompt_hold: Path | None = None
    prompt_hold_pin: list[dict[str, Any] | None] | None = None
    optional_tail_id: str | None = None
    requires_optional_tail: bool = False

    def __post_init__(self) -> None:
        """Guard against ephemeral input added after history planning by resumes or mid-turn notices."""
        if self.live_vision is not None and (
            self.fallback_model is not None
            or self.overrides.warm_cache_only
            or self.native_compaction is not None
            or self.compact_on_demand
        ):
            object.__setattr__(self, "live_vision", None)
        if (self.native_compaction is not None or self.compact_on_demand) and self.has_ephemeral_messages:
            object.__setattr__(self, "native_compaction", None)
            object.__setattr__(self, "compact_on_demand", False)

    @property
    def has_ephemeral_messages(self) -> bool:
        """Whether a checkpoint of this request would persist turn-local input."""
        return any(message.ephemeral for message in self.messages)

    def without_optional_tail(self) -> ModelRequest:
        """Drop the optional input, even if another stage has rewritten the surrounding messages."""
        if self.optional_tail_id is None:
            return self
        messages = tuple(message for message in self.messages if message.id != self.optional_tail_id)
        return replace(self, messages=messages, optional_tail_id=None)

    def without_tools(self) -> ModelRequest:
        """Suppress local, deferred and provider-native tools without touching held prompts."""
        return replace(
            self,
            tools=(),
            deferred_tools=DeferredTools(),
            tool_choice="none",
            tool_free_text=True,
            prompt_hold=None,
        )


@dataclass(frozen=True, slots=True)
class TextDelta:
    """A piece of visible assistant text; ``separate`` starts a new prose segment in a run."""

    text: str
    separate: bool = False


@dataclass(frozen=True, slots=True)
class ReasoningDelta:
    """A piece of the assistant's reasoning text."""

    text: str
    # When the model began this reasoning, on the ``time.monotonic`` clock, from a provider that may send reasoning
    # only once the model has finished it; None starts the thought when its first piece arrives.
    started_at: float | None = None


@dataclass(frozen=True, slots=True)
class ReasoningReset:
    """Discard the open reasoning segment of an attempt abandoned before it committed output."""


@dataclass(frozen=True, slots=True)
class ToolCallReady:
    """A complete tool call in the stored shape ``{"id", "type": "function", "function": {"name", "arguments"}}``."""

    call: dict[str, Any]


@dataclass(frozen=True, slots=True)
class UsageReported:
    """Usage the provider reported; ``final=False`` for a partial report before the turn ends.

    An adapter yields the usage a stream chunk carries before that chunk's output events, so a reply stopped while
    the output is delivered still settles what the provider billed; each partial report replaces the one before.
    ``sums_attempts`` marks a report a retrying stage forwarded from an attempt reissued after earlier attempts
    reported usage: from that report on, the request's reports add up more than one attempt.
    An adapter that reports cumulative usage for a dispatch with multiple billable requests sets ``request_tokens``
    to the individual request counters it knows. The difference from ``usage.tokens`` has no known boundaries.
    """

    usage: MessageMetrics
    final: bool = True
    sums_attempts: bool = False
    # Live-only evidence; the settled call goes to the sink, not through this field.
    in_flight_call: ProviderCall | None = field(default=None, compare=False, repr=False)
    request_tokens: tuple[TokenCounts, ...] | None = None


@dataclass(frozen=True, slots=True)
class StreamProgress:
    """Provider stream data that carried no other event, such as tool-call arguments or hosted-tool progress.

    It shows that the provider is still sending: idle limits count it as activity, and output consumers skip it.
    ``commits`` marks local or hosted work whose rerun would repeat work or cost, so a later failure is final.
    ``produced_work`` marks buffered model output that can incur spend but does not itself block retries.
    ``hosted_tool`` marks any hosted tool start, even if it does not block retries.
    ``tool_args`` carries only the new argument text, keyed by the provider's call ID or index when available.
    """

    commits: bool = False
    produced_work: bool = False
    hosted_tool: bool = False
    tool_args: str = ""
    tool_call_key: int | str | None = None


@dataclass(frozen=True, slots=True)
class MissingRequestUsage(StreamProgress):
    """Internal marker for a finished upstream request that supplied no usage report."""


@dataclass(frozen=True, slots=True)
class SteerableCommit(StreamProgress):
    """Internal progress for local work that cannot be replayed but can still be interrupted by Steer."""

    commits: bool = True


# Hosted tools whose rerun repeats no work: a tool search only looks up deferred tool definitions, and a compaction
# only summarizes the request's own history. Every route names them with these prefixes, such as Claude's
# ``tool_search_tool_regex`` and ``compaction`` blocks and Responses' ``tool_search_call`` and ``compaction`` items.
_READ_ONLY_HOSTED_TOOL_PREFIXES = ("tool_search", "compaction")


def hosted_tool_started(name: str) -> StreamProgress:
    """Return the progress event of a hosted tool that started, named as its route names the tool or its output.

    One rule decides for every route: a tool that only reads keeps the attempt retryable, and any other, such as web
    search, code execution, file search, image generation, or Gemini's search grounding, commits it.
    """
    return StreamProgress(commits=not name.startswith(_READ_ONLY_HOSTED_TOOL_PREFIXES), hosted_tool=True)


@dataclass(frozen=True, slots=True)
class ModelSelected:
    """A fallback chain started streaming an attempt on ``model_name`` with ``identity`` and ``capabilities``."""

    identity: ModelIdentity
    model_name: str
    capabilities: Capabilities
    # The provider that required sign-in, when this attempt is its fallback.
    login_required_provider: str | None = None
    login_required_connection: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class TurnCompleted:
    """The last stream event: the finished assistant message with its metrics and provider data.

    The adapter that finished the turn records the model that answered it in ``message.meta.model``
    (``ModelProvenance``), which usage attribution and a run's own model messages
    (``is_own_model_message``) read; a stage that wraps another provider passes that record on unchanged.
    """

    message: Message
    stop_reason: StopReason | None = None
    raw_stop_reason: str | None = None
    omitted_optional_tail: bool = False
    live_image_received: bool = False

    @property
    def context_window_exceeded(self) -> bool:
        """Whether the provider signaled context exhaustion as a terminal event."""
        return self.stop_reason == "output_limit" and self.raw_stop_reason == "model_context_window_exceeded"


type StreamEvent = (
    TextDelta
    | ReasoningDelta
    | ReasoningReset
    | ToolCallReady
    | UsageReported
    | StreamProgress
    | ModelSelected
    | TurnCompleted
)


def commits_attempt(event: StreamEvent) -> bool:
    """Return whether abandoning an in-flight attempt could discard output or repeat work."""
    if isinstance(event, TextDelta | ReasoningDelta):
        return bool(event.text)
    if isinstance(event, StreamProgress):
        return event.commits
    return isinstance(event, ToolCallReady)


@dataclass(slots=True)
class ReportedUsage:
    """The usage one request's stream reported so far: its final reports summed, and a partial report none replaced yet.

    A partial report stands in for its attempt until a final one replaces it, so ``received`` is what the provider
    billed for a stream cut off now, and a retrying stage settles a failed attempt's partial report before retrying.
    ``sums_attempts`` turns true with the first marked report and stays so, since from then on ``received`` adds up
    more than one attempt and describes no single request.
    """

    settled: MessageMetrics | None = None
    pending: MessageMetrics | None = None
    sums_attempts: bool = False

    def observe(self, event: StreamEvent) -> None:
        """Track one event of the stream."""
        if not isinstance(event, UsageReported):
            return
        self.sums_attempts = self.sums_attempts or event.sums_attempts
        if event.final:
            self.settled = add_usage(self.settled, event.usage)
            self.pending = None
        else:
            self.pending = event.usage

    @property
    def received(self) -> MessageMetrics | None:
        """The settled reports plus the partial report none replaced, or None when nothing was reported."""
        return add_usage(self.settled, self.pending)

    def settle(self) -> UsageReported | None:
        """Count the pending partial report as settled, returning it as a final report to forward before a retry.

        The retry's own reports would otherwise replace it, and the consumer would lose usage the provider billed.
        """
        if self.pending is None:
            return None
        report = UsageReported(self.pending)
        self.settled = add_usage(self.settled, self.pending)
        self.pending = None
        return report


@dataclass(slots=True)
class StreamTracker:
    """Tracks the active model identity, reference, capabilities, and billed usage across fallback switches."""

    identity: ModelIdentity
    model_name: str | None = None
    capabilities: Capabilities | None = None
    answered: bool = False
    login_fallback: ModelSelected | None = None
    reported: ReportedUsage = field(default_factory=ReportedUsage)
    prior_usage: list[tuple[ModelIdentity, MessageMetrics]] = field(default_factory=list)

    def observe(self, event: StreamEvent) -> None:
        """Update tracker state for one stream event."""
        if isinstance(event, ModelSelected):
            if (received := self.reported.received) is not None and received.reported:
                self.prior_usage.append((self.identity, received))
            self.reported = ReportedUsage()
            self.identity = event.identity
            self.model_name = event.model_name
            self.capabilities = event.capabilities
            self.answered = False
            self.login_fallback = event if event.login_required_provider is not None else None
        elif isinstance(event, UsageReported):
            self.reported.observe(event)
        elif isinstance(event, TextDelta | ReasoningDelta | ToolCallReady | TurnCompleted):
            self.answered = True


@dataclass(frozen=True, slots=True, kw_only=True)
class ModelTurn:
    """One finished model turn, as ``complete`` returns it."""

    message: Message
    stop_reason: StopReason | None
    capabilities: Capabilities | None = None
    prior_usage: tuple[tuple[ModelIdentity, MessageMetrics], ...] = ()
    identity: ModelIdentity | None = None

    @property
    def content(self) -> str:
        """The assistant's text."""
        return self.message.get_content_string()

    @property
    def tool_calls(self) -> list[dict[str, Any]]:
        """The tool calls the model requested, in the stored shape."""
        return list(self.message.tool_calls or [])

    @property
    def usage(self) -> MessageMetrics:
        """The usage this turn reported."""
        return self.message.metrics


class NativeHistoryRoute(Protocol):
    """A route whose provider manages history of its own, by continuing state it stored or by compacting it."""

    def native_compaction_settings(
        self,
        *,
        threshold: int | None,
        history_generation: str,
        allow_authored: bool,
    ) -> NativeCompactionReplay | None:
        """Return the replay settings of a request that wants compaction at ``threshold`` input tokens.

        None runs the request without native compaction. ``history_generation`` binds the replayed checkpoints to the
        history the requests carry, and ``allow_authored`` lets a route without MindRoom-managed compaction keep the
        compaction policy its model config authored.
        """
        ...


class ModelProvider(Protocol):
    """A model behind one provider route."""

    @property
    def identity(self) -> ModelIdentity:
        """Who answers requests."""
        ...

    @property
    def capabilities(self) -> Capabilities:
        """What this route supports."""
        ...

    @property
    def native_history_route(self) -> NativeHistoryRoute | None:
        """The provider's native-history route, or None when its requests carry no native history settings.

        Having one does not imply ``capabilities.native_compaction``: a route whose provider keeps history without
        compacting it still plans its replay through this route.
        """
        ...

    @property
    def token_counter(self) -> TokenCounter:
        """How the route counts the tokens of text its model receives."""
        ...

    @property
    def model_params(self) -> dict[str, Any]:
        """The route's JSON-safe, non-secret settings, which the request log records."""
        ...

    @property
    def cache_route_key(self) -> str:
        """The v2 fingerprint of the configured cache route, without per-dispatch headers."""
        ...

    def request_tokens(self, request: ModelRequest, *, start: int = 0) -> int:
        """Estimate what ``request`` gives the route's model, rendered as the route sends it, never over the network.

        From ``start`` 0 that is the whole model context: system prompt, the tool definitions it bills, what the
        settings add, and every message; from another ``start``, which is an assistant answer, only what
        ``request.messages[start:]`` add to the request that answer answered.
        """
        ...

    def context_key(self, request: ModelRequest) -> str | None:
        """Identify what ``request`` gives the route's model besides its messages, as the route renders it.

        Two requests with one key and the same messages give the model the same context, so a size the provider
        reported for one describes the other. None means the route cannot fingerprint the context.
        """
        ...

    def stream(self, request: ModelRequest) -> AsyncIterator[StreamEvent]:
        """Send one request and yield its events; ``TurnCompleted`` is the last one.

        A stream cut off before the provider finished the turn ends without it.
        """
        ...


async def complete(
    provider: ModelProvider,
    request: ModelRequest,
    *,
    tracker: StreamTracker | None = None,
) -> ModelTurn:
    """Drain one request's stream and return its finished turn.

    The request pipeline already turns a stream that ends without its turn into ``incomplete_stream_error``; a bare
    adapter's stream raises it here. Callers can supply a tracker to read usage even if the stream fails.
    """
    completed: TurnCompleted | None = None
    if tracker is None:
        tracker = StreamTracker(provider.identity)
    try:
        async for event in provider.stream(request):
            tracker.observe(event)
            if isinstance(event, TurnCompleted):
                completed = event
    except ModelSafeguardRefusal as error:
        error.prior_usage = (*tracker.prior_usage, *error.prior_usage)
        if error.model_id is None and tracker.model_name is not None:
            error.model_id = tracker.identity.id
        if not error.usage.reported and (received := tracker.reported.received) is not None:
            error.usage = received
        raise
    if completed is None:
        raise incomplete_stream_error(provider=tracker.identity.provider)
    return ModelTurn(
        message=completed.message,
        stop_reason=completed.stop_reason,
        capabilities=tracker.capabilities,
        prior_usage=tuple(tracker.prior_usage),
        identity=tracker.identity if tracker.model_name is not None else None,
    )


def answering_identity(message: Message, default: ModelIdentity) -> ModelIdentity:
    """Return the model the provider stamped on ``message`` as having answered it, else ``default``."""
    from mindroom.llm.message_meta import ModelProvenance  # noqa: PLC0415 - keep llm.provider slim at import time

    if not isinstance(answered := message.meta.model, ModelProvenance):
        return default
    return replace(default, id=answered.model_id, provider=answered.provider)


def count_turn_usage(metrics: RunMetrics, turn: ModelTurn, default: ModelIdentity) -> ModelIdentity:
    """Record ``turn``'s failed-attempt and answering usage on ``metrics`` and return the answering identity."""
    for prior_identity, prior_metrics in turn.prior_usage:
        metrics.add(prior_metrics, model_id=prior_identity.id, provider=prior_identity.provider)
    answered = answering_identity(turn.message, turn.identity or default)
    metrics.add(turn.usage, model_id=answered.id, provider=answered.provider)
    return answered


__all__ = [
    "STRUCTURED_OUTPUT_TOOL",
    "AttemptDeadlineError",
    "Capabilities",
    "DeferredTools",
    "MediaKind",
    "MissingRequestUsage",
    "ModelIdentity",
    "ModelProvider",
    "ModelRequest",
    "ModelSelected",
    "ModelTurn",
    "NativeCompactionReplay",
    "NativeHistoryRoute",
    "PromptCacheTtl",
    "ProviderCallSink",
    "ReasoningDelta",
    "ReasoningReset",
    "ReportedUsage",
    "RequestOverrides",
    "SteerableCommit",
    "StopReason",
    "StreamEvent",
    "StreamProgress",
    "StreamTracker",
    "StructuredOutput",
    "TextDelta",
    "TokenCounter",
    "ToolCallReady",
    "ToolChoice",
    "ToolSpec",
    "TransientRetries",
    "TurnCompleted",
    "UsageReported",
    "VideoReadBudget",
    "answering_identity",
    "commits_attempt",
    "complete",
    "count_turn_usage",
    "hosted_tool_started",
    "json_output_prompt",
    "structured_output_tools",
]
