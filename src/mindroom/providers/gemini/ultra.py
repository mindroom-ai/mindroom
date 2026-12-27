"""Stateless, text-only Interactions adapter for the disabled Google AI Ultra prototype."""

from __future__ import annotations

import asyncio
import json
from contextlib import aclosing
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar, TypedDict

import httpx

from mindroom.llm.errors import (
    QUOTA_EXHAUSTED,
    AuthenticationFailed,
    InvalidRequest,
    ProviderError,
    ProviderUnavailable,
    RateLimited,
    WarmCacheUnavailableError,
    incomplete_stream_error,
)
from mindroom.llm.message_meta import ModelProvenance
from mindroom.llm.messages import is_own_model_message, media_items, stored_tool_call, system_text, tool_result_view
from mindroom.llm.provider import Capabilities, ReasoningDelta, StreamProgress, TextDelta, ToolCallReady, UsageReported
from mindroom.llm.usage import MessageMetrics, TokenCounts
from mindroom.providers.assistant_turn import TurnTimer, finished_turn
from mindroom.providers.gemini.settings import ULTRA_AUTH_MODE
from mindroom.providers.gemini.ultra_auth import OwnerLogin, request_owner, require_partner
from mindroom.providers.identity import model_identity
from mindroom.token_counting.families import counter_for_model
from mindroom.token_counting.requests import plain_request_parts, route_request_tokens
from mindroom.tool_system.runtime_context import live_runtime_config

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, AsyncIterator, Iterator, Sequence

    from mindroom.config.main import Config
    from mindroom.config.models import ModelConfig
    from mindroom.constants import RuntimePaths
    from mindroom.llm.messages import Message
    from mindroom.llm.provider import ModelIdentity, ModelRequest, StreamEvent, TokenCounter
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity

_ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/interactions:createPerUserQuota"


def _object(value: object) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _text(value: object) -> str:
    return value if isinstance(value, str) else ""


def _text_step(text: str, kind: str) -> dict[str, Any]:
    return {"type": kind, "content": [{"type": "text", "text": text}]}


def _check_approval_generation(messages: Sequence[Message], generation: str | None) -> str:
    answer = next((message for message in reversed(messages) if is_own_model_message(message)), None)
    replay = _object((answer.provider_data or {}).get(ULTRA_AUTH_MODE)) if answer is not None else {}
    if generation is None or replay.get("generation") != generation:
        msg = "The Google AI Ultra login changed or expired; start a new turn."
        raise AuthenticationFailed(msg, provider=ULTRA_AUTH_MODE)
    return generation


def _input(messages: Sequence[Message], identity: ModelIdentity, generation: str) -> list[dict[str, Any]]:
    """Replay portable text and only this login's complete function exchanges and thought signatures."""
    result_ids = {message.tool_call_id for message in messages if message.role == "tool"}
    calls: dict[str, str] = {}
    steps: list[dict[str, Any]] = []
    for message in messages:
        replay = _object((message.provider_data or {}).get(ULTRA_AUTH_MODE))
        if (
            message.role == "assistant"
            and message.meta.model == ModelProvenance(identity.id, identity.provider)
            and replay.get("generation") == generation
            and isinstance(recorded := replay.get("steps"), list)
        ):
            for step in map(_object, recorded):
                kind = step.get("type")
                if kind == "function_call":
                    call_id, name = _text(step.get("id")), _text(step.get("name"))
                    if not call_id or not name or call_id not in result_ids:
                        continue
                    calls[call_id] = name
                if kind in ("model_output", "thought", "function_call"):
                    steps.append(step)
        elif message.role == "tool":
            result = tool_result_view(message)
            if result.call_id is not None and (name := calls.pop(result.call_id, None)) is not None:
                steps.append(
                    {
                        "type": "function_result",
                        "call_id": result.call_id,
                        "name": name,
                        "result": result.content if isinstance(result.content, str) else json.dumps(result.content),
                        "is_error": result.is_error,
                    },
                )
        elif message.role != "system" and (text := message.get_content_string()):
            steps.append(_text_step(text, "model_output" if message.role == "assistant" else "user_input"))
    return steps


async def _frames(response: httpx.Response) -> AsyncIterator[dict[str, Any]]:
    data: list[str] = []
    async for line in response.aiter_lines():
        if line.startswith("data:"):
            data.append(line[5:].removeprefix(" "))
        elif not line and data:
            yield _object(json.loads("\n".join(data)))
            data.clear()


class _RejectionContext(TypedDict):
    provider: str
    status_code: int | None
    explicit_rejection: bool


def _rejection(error: object, status: int | None = None) -> ProviderError:
    # Partner error codes are unverified; these fixtures are deliberately not matched by message or logged verbatim.
    code = _object(error).get("code")
    kwargs = _RejectionContext(provider=ULTRA_AUTH_MODE, status_code=status, explicit_rejection=True)
    if status == 401 or code == "unauthenticated":
        return AuthenticationFailed("Google AI Ultra sign-in was rejected; reconnect locally.", **kwargs)
    if status == 403 or code == "permission_denied":
        return InvalidRequest("This account or device is not eligible for Google AI Ultra inference.", **kwargs)
    if code == "subscription_allowance_exhausted" or (status == 429 and code != "rate_limit_exceeded"):
        allowance = code == "subscription_allowance_exhausted"
        message = "subscription allowance exhausted" if allowance else "quota or rate limit was reached"
        return ProviderError(f"Google AI Ultra {message}.", code=QUOTA_EXHAUSTED if allowance else None, **kwargs)
    if code == "rate_limit_exceeded":
        return RateLimited("Google AI Ultra temporarily throttled the request.", **kwargs)
    if status is None or status >= 500:
        return ProviderUnavailable("Google AI Ultra could not complete the interaction.", **kwargs)
    return InvalidRequest("Google AI Ultra rejected the interaction.", **kwargs)


def _usage(value: object) -> MessageMetrics | None:
    data = _object(value)
    if not data:
        return None

    def count(key: str) -> int:
        value = data.get(f"total_{key}_tokens")
        return value if type(value) is int and value > 0 else 0

    thought = count("thought")
    return MessageMetrics(
        tokens=TokenCounts(
            input_tokens=count("input"),
            output_tokens=count("output") + thought,
            reasoning_tokens=thought,
            cache_read_tokens=count("cached"),
        ).with_totals(),
    )


@dataclass(slots=True)
class _Step:
    """Collect the supported parts of one streamed step; never execute an unfinished call."""

    kind: str
    call_id: str = ""
    name: str = ""
    arguments: dict[str, Any] = field(default_factory=dict)
    fragments: list[str] = field(default_factory=list)
    text: str = ""
    thought: str = ""
    signature: str = ""
    closed: bool = False

    @classmethod
    def start(cls, data: dict[str, Any]) -> _Step:
        kind = _text(data.get("type"))
        if kind not in {"model_output", "thought", "function_call"} or data.get("error"):
            raise _rejection(None)
        step = cls(kind, _text(data.get("id")), _text(data.get("name")), _object(data.get("arguments")))
        if kind == "thought":
            step.signature = _text(data.get("signature"))
        if kind == "model_output" and isinstance(parts := data.get("content"), list):
            for part in map(_object, parts):
                if part.get("type") != "text":
                    raise _rejection(None)
                step.text += _text(part.get("text"))
        return step

    def delta(self, data: dict[str, Any]) -> StreamEvent:
        kind = data.get("type")
        if self.kind == "model_output" and kind == "text":
            text = _text(data.get("text"))
            self.text += text
            return TextDelta(text)
        if self.kind == "thought" and kind == "thought_summary":
            text = _text(_object(data.get("content")).get("text"))
            self.thought += text
            return ReasoningDelta(text)
        if self.kind == "thought" and kind == "thought_signature":
            self.signature = _text(data.get("signature"))
            return StreamProgress(produced_work=True)
        if self.kind == "function_call" and kind == "arguments_delta":
            args = _text(data.get("arguments"))
            self.fragments.append(args)
            return StreamProgress(produced_work=True, tool_args=args, tool_call_key=self.call_id)
        raise _rejection(None)

    def wire(self) -> dict[str, Any] | None:
        """Return the exact replayable subset of this step, without reasoning summaries."""
        if self.kind == "model_output":
            return _text_step(self.text, self.kind) if self.text else None
        if self.kind == "thought":
            return {"type": self.kind, "signature": self.signature} if self.signature else None
        args = json.loads("".join(self.fragments)) if self.fragments else self.arguments
        if not self.call_id or not self.name or not isinstance(args, dict):
            raise _rejection(None)
        return {"type": self.kind, "id": self.call_id, "name": self.name, "arguments": args}


def _step_event(steps: dict[int, _Step], kind: str, frame: dict[str, Any]) -> StreamEvent:
    index = frame.get("index")
    if type(index) is not int or index < 0:
        raise _rejection(None)
    if kind == "step.start" and index not in steps:
        steps[index] = started = _Step.start(_object(frame.get("step")))
        return TextDelta(started.text) if started.text else StreamProgress()
    if (step := steps.get(index)) is None or step.closed or kind == "step.start":
        raise _rejection(None)
    if kind == "step.delta":
        return step.delta(_object(frame.get("delta")))
    step.closed = True
    return StreamProgress()


def _finish(
    steps: dict[int, _Step],
    status: object,
    tools: frozenset[str],
    identity: ModelIdentity,
    generation: str,
    usage: MessageMetrics | None,
    timer: TurnTimer,
) -> Iterator[StreamEvent]:
    if status not in ("completed", "requires_action") or any(not step.closed for step in steps.values()):
        raise incomplete_stream_error(provider=identity.provider)
    ordered = [steps[index] for index in sorted(steps)]
    wire = [item for step in ordered if (item := step.wire()) is not None]
    functions = [item for item in wire if item["type"] == "function_call"]
    if (status == "requires_action" and not functions) or any(item["name"] not in tools for item in functions):
        raise _rejection(None)
    calls = [stored_tool_call(item["id"], item["name"], json.dumps(item["arguments"])) for item in functions]
    if len({call["id"] for call in calls}) != len(calls):
        raise _rejection(None)
    for call in calls:
        yield timer.output(ToolCallReady(call))
    yield from finished_turn(
        identity,
        timer,
        content="".join(step.text for step in ordered) or None,
        reasoning="".join(step.thought for step in ordered) or None,
        tool_calls=calls,
        provider_data={ULTRA_AUTH_MODE: {"generation": generation, "steps": wire}},
        usage=usage,
        stop_reason="tool_use" if calls else "end",
    )


async def _events(
    response: httpx.Response,
    identity: ModelIdentity,
    generation: str,
    *,
    tools: frozenset[str],
) -> AsyncGenerator[StreamEvent]:
    steps: dict[int, _Step] = {}
    timer = TurnTimer(text_decode_only=True)
    usage = None
    async for frame in _frames(response):
        kind = _text(frame.get("event_type"))
        if kind == "error":
            raise _rejection(frame.get("error"))
        ended = _object(frame.get("interaction")) if kind == "interaction.completed" else None
        if partial := _usage((ended if ended is not None else frame).get("usage")):
            usage = partial
            yield UsageReported(usage, final=False)
        if ended is not None:
            for event in _finish(steps, ended.get("status"), tools, identity, generation, usage, timer):
                yield event
            return
        if kind in ("step.start", "step.delta", "step.stop"):
            yield timer.output(_step_event(steps, kind, frame))
        else:
            yield StreamProgress()
    raise incomplete_stream_error(provider=identity.provider)


@dataclass(frozen=True, slots=True, kw_only=True)
class UltraProvider:
    """Request the subscriber endpoint, pinning credential and replay to one sign-in generation."""

    identity: ModelIdentity
    model_name: str
    config: Config = field(repr=False)
    paths: RuntimePaths = field(repr=False)
    execution_identity: ToolExecutionIdentity = field(repr=False)
    login: OwnerLogin = field(repr=False)
    generation: str = field(repr=False)
    capabilities: ClassVar[Capabilities] = Capabilities(prompt_cache=None, structured_output="native")
    native_history_route: ClassVar[None] = None

    @property
    def model_params(self) -> dict[str, Any]:
        """Return only non-secret request settings."""
        return {"auth_mode": ULTRA_AUTH_MODE, "store": False, "stream": True}

    @property
    def token_counter(self) -> TokenCounter:
        """Use the local Gemini estimate without loading an SDK."""
        return counter_for_model(self.identity, family="gemini")

    @property
    def cache_route_key(self) -> str:
        """Identify the isolated, non-caching route."""
        return f"{ULTRA_AUTH_MODE}:{self.identity.id}"

    def context_key(self, request: ModelRequest) -> None:
        """Do not reuse request-size evidence across changing login generations."""
        del request

    def request_tokens(self, request: ModelRequest, *, start: int = 0) -> int:
        """Estimate the portable text and tool context without credential access."""
        return route_request_tokens(self.token_counter, request, start, plain_request_parts, media_messages=())

    def validate_approval_resume(self, messages: Sequence[Message], *, dispatch: bool) -> None:
        """Use the paused answer's saved replay generation to authorize the resume, not just the next request."""
        _authorize(self.model_name, self.config, self.paths, self.execution_identity)
        current = self.login.generation()
        _check_approval_generation(messages, current if current == self.generation else None)
        if dispatch:
            self.login.validate_generation(self.generation)
            _authorize(self.model_name, self.config, self.paths, self.execution_identity)

    async def stream(self, request: ModelRequest) -> AsyncIterator[StreamEvent]:
        """Stream text, thought summaries and completed function calls without server-side state."""
        _authorize(self.model_name, self.config, self.paths, self.execution_identity)
        self._check_input(request)
        tools = request.tools if request.tool_choice != "none" else ()
        body: dict[str, Any] = {
            "model": self.identity.id,
            "store": False,
            "stream": True,
            "input": _input(request.messages, self.identity, self.generation),
        }
        if system := system_text(request.messages):
            body["system_instruction"] = system
        if tools:
            body["tools"] = [
                {
                    "type": "function",
                    "name": tool.name,
                    "description": tool.description or "",
                    "parameters": tool.parameters,
                }
                for tool in tools
            ]
        if request.output_schema is not None and not request.overrides.plain_text:
            body.update(
                response_mime_type="application/json",
                response_format=request.output_schema.model_json_schema(),
            )
        if request.overrides.temperature is not None:
            body["generation_config"] = {"temperature": request.overrides.temperature}
        await request.on_send(body)
        _authorize(self.model_name, self.config, self.paths, self.execution_identity)
        headers = await asyncio.to_thread(self.login.headers, self.generation, _ENDPOINT)
        _authorize(self.model_name, self.config, self.paths, self.execution_identity)
        try:
            async with (
                httpx.AsyncClient(trust_env=False, follow_redirects=False, timeout=30) as client,
                client.stream("POST", _ENDPOINT, json=body, headers=headers) as response,
            ):
                if not response.is_success:
                    await response.aread()
                    try:
                        error = _object(response.json()).get("error")
                    except ValueError:
                        error = None
                    raise _rejection(error, response.status_code)
                if response.headers.get("content-type", "").split(";", 1)[0].strip().lower() != "text/event-stream":
                    raise incomplete_stream_error(provider=ULTRA_AUTH_MODE)
                events = _events(response, self.identity, self.generation, tools=frozenset(t.name for t in tools))
                async with aclosing(events):
                    async for event in events:
                        yield event
        except (httpx.HTTPError, ValueError, TypeError):
            msg = "Google AI Ultra returned an invalid or interrupted stream."
            raise ProviderUnavailable(msg, provider=ULTRA_AUTH_MODE) from None

    def _check_input(self, request: ModelRequest) -> None:
        """Reject media and cache-only requests instead of dispatching with parts silently removed."""
        if any(any(media_items(message)) for message in request.messages) or request.live_vision is not None:
            msg = "Google AI Ultra does not support media."
            raise InvalidRequest(msg, provider=ULTRA_AUTH_MODE)
        if request.overrides.warm_cache_only:
            msg = "Google AI Ultra does not support prompt caching."
            raise WarmCacheUnavailableError(msg)


def _authorize(
    name: str,
    config: Config,
    paths: RuntimePaths,
    execution_identity: ToolExecutionIdentity | None,
) -> None:
    require_partner()
    owner = request_owner(config, paths, execution_identity)
    if (live := live_runtime_config()) is not None and live is not config:
        current = live.models.get(name)
        if (
            current is None
            or current.configured_destination() != config.models[name].configured_destination()
            or request_owner(live, paths, execution_identity) != owner
        ):
            msg = "The Google AI Ultra route or its owner changed; start a new turn."
            raise AuthenticationFailed(msg, provider=ULTRA_AUTH_MODE)


def build_provider(
    model_name: str,
    model: ModelConfig,
    config: Config,
    paths: RuntimePaths,
    *,
    execution_identity: ToolExecutionIdentity | None,
) -> UltraProvider:
    """Build the adapter only after approval, local ownership and a saved login are established."""
    _authorize(model_name, config, paths, execution_identity)
    assert execution_identity is not None
    login = OwnerLogin.open(config, paths)
    if not (generation := login.generation()):
        msg = "Reconnect with `mindroom google-ai-ultra login`."
        raise AuthenticationFailed(msg, provider=ULTRA_AUTH_MODE)
    return UltraProvider(
        identity=model_identity(model, endpoint=_ENDPOINT),
        model_name=model_name,
        config=config,
        paths=paths,
        execution_identity=execution_identity,
        login=login,
        generation=generation,
    )


def validate_live_approval_resume(
    messages: Sequence[Message],
    config: Config,
    paths: RuntimePaths,
    *,
    name: str | None,
    model_id: str | None,
    execution_identity: ToolExecutionIdentity,
) -> None:
    """Recheck an in-place wait against the route and replay generation of its checkpointed Bash batch."""
    model = config.models.get(name) if name is not None else None
    if name is None or model is None or not model.uses_google_ai_ultra or model.id != model_id:
        msg = "The Google AI Ultra route changed; start a new turn."
        raise AuthenticationFailed(msg, provider=ULTRA_AUTH_MODE)
    _authorize(name, config, paths, execution_identity)
    login = OwnerLogin.open(config, paths)
    login.validate_generation(_check_approval_generation(messages, login.generation()))
    _authorize(name, config, paths, execution_identity)


__all__ = ["UltraProvider", "build_provider", "validate_live_approval_resume"]
