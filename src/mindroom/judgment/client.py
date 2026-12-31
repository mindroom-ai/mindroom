"""Bounded direct HTTP client for probability judgments from a fixed provider endpoint."""

from __future__ import annotations

import asyncio
import json
import math
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from time import monotonic, time
from typing import TYPE_CHECKING, Any, Literal, cast
from uuid import uuid4

import httpx

from mindroom.json_utils import DuplicateJSONKeyError, object_with_unique_keys
from mindroom.judgment._provider_calls import current_provider_call_sink
from mindroom.judgment.answers import (
    ChoiceDecision,
    JudgmentError,
    JudgmentResponse,
    JudgmentResult,
    TokenUsage,
)
from mindroom.judgment.execution import SHARED_CAPACITY, JudgmentCapacity, run_judgment
from mindroom.judgment.state import MAX_BATCH_REQUEST_BYTES
from mindroom.llm.errors import is_transient_status
from mindroom.llm.usage import ProviderCall, TokenCounts
from mindroom.outbound_http.pool import runtime_http_pool, stateless_http_client

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from mindroom.judgment.state import JudgmentRequest

__all__ = [
    "InvalidJudgmentResponseError",
    "JudgmentClient",
    "JudgmentModelDriftError",
    "JudgmentWire",
    "WireAnswer",
    "WireChoice",
    "exact_keys",
    "probability",
    "token_usage",
]

_MAX_RESPONSE_BYTES = 64 * 1024
# Evaluators are rebuilt for individual judgments; the runtime loop owns their connections.
_judgment_http_client = partial(stateless_http_client, timeout=None, trust_env=False)


class InvalidJudgmentResponseError(ValueError):
    """The response did not match the requested judgment contract."""


class JudgmentModelDriftError(InvalidJudgmentResponseError):
    """The provider returned a model other than the configured pin."""


class _ResponseTooLargeError(ValueError):
    """The decoded response crossed the configured byte ceiling."""


@dataclass(frozen=True, slots=True)
class WireChoice:
    """A provider's choice with its range-checked confidence and distribution."""

    choice: str
    confidence: float
    probabilities: dict[str, float]


@dataclass(frozen=True, slots=True)
class WireAnswer[T]:
    """One provider answer, or None when the provider declined to answer."""

    model: str
    usage: TokenUsage
    answer: T | None


@dataclass(frozen=True, slots=True)
class JudgmentWire:
    """One provider's endpoint and its request and answer shapes."""

    provider: str
    endpoint: str
    encode: Callable[[dict[str, Any]], dict[str, object]]
    decode_probabilities: Callable[[object, tuple[str, ...]], WireAnswer[tuple[float | None, ...]]]
    decode_choice: Callable[[object, str], WireAnswer[WireChoice]]
    auth_header: Callable[[str], dict[str, str]] = lambda key: {"Authorization": f"Bearer {key}"}


def _reject_constant(_value: str) -> object:
    msg = "response contains a non-finite number"
    raise InvalidJudgmentResponseError(msg)


def _parse_json(body: bytes) -> object:
    if len(body) > _MAX_RESPONSE_BYTES:
        msg = "response exceeds the byte limit"
        raise InvalidJudgmentResponseError(msg)
    try:
        return json.loads(body, object_pairs_hook=object_with_unique_keys, parse_constant=_reject_constant)
    except InvalidJudgmentResponseError:
        raise
    except DuplicateJSONKeyError as exc:
        msg = "response contains a duplicate JSON key"
        raise InvalidJudgmentResponseError(msg) from exc
    except (ValueError, RecursionError) as exc:
        msg = "response is not valid JSON"
        raise InvalidJudgmentResponseError(msg) from exc


def exact_keys(value: object, expected: set[str], label: str) -> dict[str, object]:
    """Return a JSON object with exactly the expected keys."""
    if not isinstance(value, dict) or set(value) != expected:
        msg = f"response {label} has unexpected keys"
        raise InvalidJudgmentResponseError(msg)
    return cast("dict[str, object]", value)


def probability(value: object, label: str) -> float:
    """Return a finite JSON number between zero and one."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        msg = f"response {label} must be a number"
        raise InvalidJudgmentResponseError(msg)
    if not 0 <= value <= 1:
        msg = f"response {label} is outside the allowed range"
        raise InvalidJudgmentResponseError(msg)
    result = float(value)
    if not math.isfinite(result):
        msg = f"response {label} must be a finite number"
        raise InvalidJudgmentResponseError(msg)
    return result


def token_usage(usage: dict[str, object]) -> TokenUsage:
    """Read the provider's nonnegative input and output token counters."""
    counts = [usage.get(key) for key in ("input_tokens", "output_tokens")]
    if any(isinstance(count, bool) or not isinstance(count, int) or count < 0 for count in counts):
        msg = "response token usage must be nonnegative integers"
        raise InvalidJudgmentResponseError(msg)
    return TokenUsage(input_tokens=cast("int", counts[0]), output_tokens=cast("int", counts[1]))


def _accept_probability(wire_answer: WireAnswer[tuple[float | None, ...]], threshold: float) -> JudgmentResponse[bool]:
    """Accept only the requested judgment probability, never a generated decision."""
    value = None if wire_answer.answer is None else wire_answer.answer[0]
    return JudgmentResponse(
        model=wire_answer.model,
        decision=None if value is None else value >= threshold,
        probability=value,
        usage=wire_answer.usage,
    )


def _accept_batch(answer: WireAnswer[tuple[float | None, ...]]) -> JudgmentResponse[tuple[float | None, ...]]:
    return JudgmentResponse(model=answer.model, decision=answer.answer, probability=None, usage=answer.usage)


def _accept_choice(
    wire_answer: WireAnswer[WireChoice],
    options: set[str],
    threshold: float,
) -> JudgmentResponse[ChoiceDecision]:
    """Validate the full distribution before accepting a unique, confident winner."""
    answer = wire_answer.answer
    if answer is None:
        return JudgmentResponse(model=wire_answer.model, decision=None, probability=None, usage=wire_answer.usage)
    probabilities = answer.probabilities
    if answer.choice not in options or set(probabilities) != options:
        msg = "response choice is not a requested option"
        raise InvalidJudgmentResponseError(msg)
    value = probabilities[answer.choice]
    if not math.isclose(sum(probabilities.values()), 1.0, abs_tol=0.01) or value != max(probabilities.values()):
        msg = "response choice distribution is inconsistent"
        raise InvalidJudgmentResponseError(msg)
    unique = sum(other == value for other in probabilities.values()) == 1
    decision = (
        ChoiceDecision(answer.choice, answer.confidence, tuple(probabilities.items()))
        if unique and min(answer.confidence, value) >= threshold
        else None
    )
    return JudgmentResponse(model=wire_answer.model, decision=decision, probability=value, usage=wire_answer.usage)


@contextmanager
def _closed_failures() -> Iterator[None]:
    """Expose transport and contract failures only as closed categories."""
    try:
        yield
    except httpx.TimeoutException as error:
        raise JudgmentError(failure="timeout", retryable=True) from error
    except _ResponseTooLargeError as error:
        raise JudgmentError(failure="response_too_large") from error
    except httpx.HTTPStatusError as error:
        status = error.response.status_code
        if status in {429, 529}:
            raise JudgmentError(failure="rate_limited", retryable=True) from error
        raise JudgmentError(failure="http_error", retryable=is_transient_status(status)) from error
    except httpx.HTTPError as error:
        raise JudgmentError(failure="transport_error", retryable=True) from error
    except JudgmentModelDriftError as error:
        raise JudgmentError(failure="model_drift") from error
    except InvalidJudgmentResponseError as error:
        raise JudgmentError(failure="invalid_response") from error


async def _read_response(response: httpx.Response) -> bytes:
    chunks: list[bytes] = []
    received = 0
    async for chunk in response.aiter_bytes():
        received += len(chunk)
        if received > _MAX_RESPONSE_BYTES:
            raise _ResponseTooLargeError
        chunks.append(chunk)
    return b"".join(chunks)


class JudgmentClient:
    """Call one provider's fixed endpoint under strict local budgets."""

    def __init__(
        self,
        *,
        api_key: str,
        wire: JudgmentWire,
        timeout_seconds: float = 1.5,
        threshold: float = 0.8,
        transport: httpx.AsyncBaseTransport | None = None,
        capacity: JudgmentCapacity = SHARED_CAPACITY,
    ) -> None:
        if not api_key:
            msg = "a judgment API key is required"
            raise ValueError(msg)
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            msg = "the judgment timeout must be finite and positive"
            raise ValueError(msg)
        if not math.isfinite(threshold) or not 0 <= threshold <= 1:
            msg = "the judgment threshold must be between zero and one"
            raise ValueError(msg)
        self._threshold = threshold
        self._api_key = api_key
        self._wire = wire
        self._timeout_seconds = timeout_seconds
        self._transport = transport
        self._capacity = capacity

    async def _post[T](
        self,
        body: bytes,
        decode: Callable[[object], JudgmentResponse[T]],
    ) -> JudgmentResponse[T]:
        async with (
            runtime_http_pool.client(_judgment_http_client, trust_env=False)
            if self._transport is None
            else httpx.AsyncClient(transport=self._transport, trust_env=False)
        ) as client:
            outbound = client.build_request(
                "POST",
                self._wire.endpoint,
                headers={**self._wire.auth_header(self._api_key), "Content-Type": "application/json"},
                content=body,
                timeout=self._timeout_seconds,
            )
            sink = current_provider_call_sink.get()
            outcome: Literal["completed", "failed", "interrupted"] = "failed"
            answer: JudgmentResponse[T] | None = None
            attempt_id = uuid4().hex if sink is not None else None
            started_at = time()
            started_monotonic = monotonic()
            try:
                response = await client.send(outbound, stream=True)
                try:
                    if response.status_code != httpx.codes.OK:
                        response.raise_for_status()
                    response_body = await _read_response(response)
                finally:
                    await response.aclose()
                answer = decode(_parse_json(response_body))
            except asyncio.CancelledError:
                outcome = "interrupted"
                raise
            else:
                outcome = "completed"
                return answer
            finally:
                if sink is not None and attempt_id is not None:
                    usage = answer.usage if answer is not None else None
                    tokens = (
                        TokenCounts(input_tokens=usage.input_tokens, output_tokens=usage.output_tokens).with_totals()
                        if usage is not None
                        else None
                    )
                    sink.record(
                        ProviderCall(
                            provider_attempt_id=attempt_id,
                            provider=self._wire.provider,
                            model_id=answer.model if answer is not None else None,
                            started_at=started_at,
                            duration_ms=(monotonic() - started_monotonic) * 1000,
                            outcome=outcome,
                            tokens=tokens,
                        ),
                    )

    def _wire_body(
        self,
        request: JudgmentRequest,
        *,
        choice: bool,
        batch: bool = False,
    ) -> tuple[list[dict[str, Any]], bytes]:
        assert request.body is not None
        payload = json.loads(request.body)
        # A single judgment never reads one question of a batch, and a batch never reads a single question.
        questions = payload.get("questions") if batch else [payload.get("question")]
        if not questions or any(
            not isinstance(question, dict) or (question.get("type") == "choice") != choice for question in questions
        ):
            raise JudgmentError(failure="invalid_request")
        # The validated request bounds the wire, which only reframes the same rubric and messages.
        body = self._encoded(payload)
        # A batch's wire encoding repeats per-question framing, so its cap applies to the bytes actually posted.
        if batch and len(body) > MAX_BATCH_REQUEST_BYTES:
            raise JudgmentError(failure="incomplete_state")
        return questions, body

    def _encoded(self, payload: dict[str, Any]) -> bytes:
        return json.dumps(self._wire.encode(payload), ensure_ascii=False, separators=(",", ":")).encode()

    def batch_fits(self, request: JudgmentRequest) -> bool:
        """Whether a complete batch request's wire body stays within the batch cap, without posting it."""
        if not request.complete or request.body is None:
            return False
        payload = json.loads(request.body)
        return "questions" in payload and len(self._encoded(payload)) <= MAX_BATCH_REQUEST_BYTES

    async def _probabilities[T](
        self,
        request: JudgmentRequest,
        accept: Callable[[WireAnswer[tuple[float | None, ...]]], JudgmentResponse[T]],
        *,
        batch: bool,
    ) -> JudgmentResponse[T]:
        questions, body = self._wire_body(request, choice=False, batch=batch)
        question_ids = tuple(question["id"] for question in questions)
        with _closed_failures():
            return await self._post(body, lambda root: accept(self._wire.decode_probabilities(root, question_ids)))

    async def _evaluate(self, request: JudgmentRequest) -> JudgmentResponse[bool]:
        return await self._probabilities(
            request,
            lambda answer: _accept_probability(answer, self._threshold),
            batch=False,
        )

    async def _evaluate_many(self, request: JudgmentRequest) -> JudgmentResponse[tuple[float | None, ...]]:
        return await self._probabilities(request, _accept_batch, batch=True)

    async def _evaluate_choice(self, request: JudgmentRequest) -> JudgmentResponse[ChoiceDecision]:
        [question], body = self._wire_body(request, choice=True)
        with _closed_failures():
            return await self._post(
                body,
                lambda root: _accept_choice(
                    self._wire.decode_choice(root, question["id"]),
                    set(question["criteria"]),
                    self._threshold,
                ),
            )

    async def judge(
        self,
        request: JudgmentRequest,
        *,
        owner: str,
        allow_network: bool = False,
    ) -> JudgmentResult[bool]:
        """Evaluate one question with the shared deadline and concurrency limits."""
        return await run_judgment(
            request,
            self._evaluate,
            owner=owner,
            timeout_seconds=self._timeout_seconds,
            allow_network=allow_network,
            capacity=self._capacity,
        )

    async def judge_many(
        self,
        request: JudgmentRequest,
        *,
        owner: str,
        allow_network: bool = False,
    ) -> JudgmentResult[tuple[float | None, ...]]:
        """Return every question's probability in question order, None where the provider refused it."""
        return await run_judgment(
            request,
            self._evaluate_many,
            owner=owner,
            timeout_seconds=self._timeout_seconds,
            allow_network=allow_network,
            capacity=self._capacity,
            max_request_bytes=MAX_BATCH_REQUEST_BYTES,
        )

    async def judge_choice(
        self,
        request: JudgmentRequest,
        *,
        owner: str,
        allow_network: bool = False,
    ) -> JudgmentResult[ChoiceDecision]:
        """Evaluate a choice under the same limits as boolean judgments."""
        return await run_judgment(
            request,
            self._evaluate_choice,
            owner=owner,
            timeout_seconds=self._timeout_seconds,
            allow_network=allow_network,
            capacity=self._capacity,
        )
