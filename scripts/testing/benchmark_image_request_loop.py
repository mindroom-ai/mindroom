"""Measure offline Chat Completions request preparation with grouped or split inline images.

Run with: uv run --offline --no-sync python -m scripts.testing.benchmark_image_request_loop

The same four seeded byte strings are base64-encoded once, outside the timers.
They stand in for image bytes; no image decoder, attachment I/O, or Matrix event path is exercised.
The text-only request is a small baseline, not a byte-matched payload.
The logger phase runs the real opt-in request-record write (including redaction and JSONL I/O), without retention.
The SDK phase includes request construction and encoding up to entry into the in-memory HTTP mock.
No sockets or TLS run; the separate async timer is a wait control, not a measurement of TLS writes or handshake cost.
One heartbeat spans logging through mock dispatch; each phase reports only the lateness it adds.
The peak-lag percentiles summarize the worst heartbeat lateness per trial, rather than pooling individual ticks.
Compare repeated runs on the same host; these results do not estimate production stalls or other SDKs.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import math
import random
import tempfile
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from functools import partial
from importlib.metadata import version
from pathlib import Path
from platform import python_version
from typing import TYPE_CHECKING, Any, Literal

import httpx2
from openai import AsyncAzureOpenAI
from openai import AsyncOpenAI as UpstreamOpenAI

from mindroom.config.models import DebugConfig
from mindroom.model_defaults import AZURE_OPENAI_API_VERSION_DEFAULT
from mindroom.providers.openai.adapter_common import with_large_fields_untyped
from mindroom.providers.openai.sdk_client import AsyncOpenAI
from mindroom.providers.pipeline.request_log import RequestLog, _write_request_record, _write_when_enabled

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence

_IMAGE_COUNT = 4
_MODEL = "synthetic-model"
_HEARTBEAT_S = 0.001
_ASYNC_WAIT_S = 0.020


def synthetic_histories(image_bytes: int) -> dict[str, list[dict[str, Any]]]:
    """Reuse the same ordered inline parts in one user message or in four user messages."""
    rng = random.Random(4271)  # noqa: S311 - reproducible benchmark data, not a secret
    encoded = (base64.b64encode(rng.randbytes(image_bytes)).decode("ascii") for _ in range(_IMAGE_COUNT))
    parts = [{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{data}"}} for data in encoded]
    return {
        "grouped": [{"role": "user", "content": parts}],
        "split": [{"role": "user", "content": [part]} for part in parts],
        "text": [{"role": "user", "content": [{"type": "text", "text": "Describe this synthetic scene."}]}],
    }


@dataclass(frozen=True, slots=True)
class _Sample:
    elapsed_ms: float
    peak_lag_ms: float


@dataclass(frozen=True, slots=True)
class _Heartbeat:
    """Mark a phase boundary or finish with samples for the last phase and the whole trial."""

    split: Callable[[], _Sample]
    finish: Callable[[], tuple[_Sample, _Sample]]


@contextmanager
def _heartbeat() -> Iterator[_Heartbeat]:
    """Sample timer lateness without restarting the deadline at a phase boundary."""
    loop = asyncio.get_running_loop()
    started = phase_started = loop.time()
    deadline = started + _HEARTBEAT_S
    peak = phase_peak = 0.0

    def observe(now: float) -> None:
        nonlocal peak, phase_peak
        peak = max(peak, now - deadline)
        phase_peak = max(phase_peak, now - max(deadline, phase_started))

    def tick() -> None:
        nonlocal deadline, timer
        now = loop.time()
        observe(now)
        # Start a fresh interval rather than counting the same stall at each skipped tick.
        deadline = now + _HEARTBEAT_S
        timer = loop.call_at(deadline, tick)

    def phase_sample(now: float) -> _Sample:
        # The callback may still be pending when synchronous work reaches a boundary.
        observe(now)
        return _Sample((now - phase_started) * 1000, phase_peak * 1000)

    def split() -> _Sample:
        nonlocal phase_started, phase_peak
        now = loop.time()
        sample = phase_sample(now)
        phase_started = now
        phase_peak = 0.0
        return sample

    def finish() -> tuple[_Sample, _Sample]:
        timer.cancel()
        now = loop.time()
        last = phase_sample(now)
        return last, _Sample((now - started) * 1000, peak * 1000)

    timer = loop.call_at(deadline, tick)
    try:
        yield _Heartbeat(split, finish)
    finally:
        timer.cancel()


@dataclass(frozen=True, slots=True)
class _Distribution:
    count: int
    p50: float
    p95: float
    max: float

    @classmethod
    def from_values(cls, values: Sequence[float]) -> _Distribution:
        ordered = sorted(values)
        count = len(ordered)
        return cls(count, ordered[math.ceil(count * 0.50) - 1], ordered[math.ceil(count * 0.95) - 1], ordered[-1])


@dataclass(frozen=True, slots=True)
class _Phase:
    elapsed_ms: _Distribution
    peak_lag_ms: _Distribution

    @classmethod
    def from_samples(cls, samples: Sequence[_Sample]) -> _Phase:
        return cls(
            _Distribution.from_values([sample.elapsed_ms for sample in samples]),
            _Distribution.from_values([sample.peak_lag_ms for sample in samples]),
        )


@dataclass(frozen=True, slots=True)
class _Case:
    provider: str
    history: str
    logging: bool
    wire_bytes: int
    log_write: _Phase | None
    sdk_prepare: _Phase
    to_dispatch: _Phase


async def _run_case(
    root: Path,
    *,
    provider: Literal["openai", "azure"],
    history: str,
    messages: list[dict[str, Any]],
    logging: bool,
    iterations: int,
    warmup: int,
) -> _Case:
    body = {"model": _MODEL, "messages": messages, "stream": True}
    kwargs = with_large_fields_untyped(body, ("messages",))
    debug = DebugConfig(log_llm_requests=logging)
    path = root / f"{provider}-{history}-{'on' if logging else 'off'}.jsonl"
    log = RequestLog(
        model_name=_MODEL,
        configured_provider=provider,
        debug_config=lambda: debug if debug.log_llm_requests else None,
        storage_root=root,
    )
    expected_path = "/v1/chat/completions" if provider == "openai" else f"/openai/deployments/{_MODEL}/chat/completions"
    dispatches: list[tuple[_Sample, _Sample, int]] = []

    def respond(request: httpx2.Request) -> httpx2.Response:
        sdk, total = heartbeat.finish()
        assert request.method == "POST"
        assert request.url.path == expected_path
        dispatches.append((sdk, total, len(request.content)))
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=b"data: [DONE]\n\n")

    http = httpx2.AsyncClient(transport=httpx2.MockTransport(respond), trust_env=False)
    client: UpstreamOpenAI = (
        AsyncOpenAI(api_key="synthetic-key", base_url="https://openai.example.test/v1", http_client=http, max_retries=0)
        if provider == "openai"
        else AsyncAzureOpenAI(
            api_key="synthetic-key",
            azure_endpoint="https://azure.example.test",
            api_version=AZURE_OPENAI_API_VERSION_DEFAULT,
            http_client=http,
            max_retries=0,
        )
    )
    log_samples: list[_Sample] = []
    async with client:
        for index in range(warmup + iterations):
            write = partial(
                _write_request_record,
                path,
                body,
                log,
                provider=provider,
                model_id=_MODEL,
                model_params={},
                deferred_tool_names=[],
                request_log_id=str(index),
                context={},
            )
            with _heartbeat() as heartbeat:
                await _write_when_enabled(log, lambda _debug, write=write: write())
                log_samples.append(heartbeat.split())
                stream = await client.chat.completions.create(**kwargs)
            await stream.close()  # Mock dispatch ended the phase; response decoding is intentionally excluded.
            assert len(dispatches) == index + 1

    return _Case(
        provider=provider,
        history=history,
        logging=logging,
        wire_bytes=dispatches[-1][2],
        log_write=_Phase.from_samples(log_samples[warmup:]) if logging else None,
        sdk_prepare=_Phase.from_samples([sdk for sdk, _, _ in dispatches[warmup:]]),
        to_dispatch=_Phase.from_samples([total for _, total, _ in dispatches[warmup:]]),
    )


@dataclass(frozen=True, slots=True)
class _Report:
    image_bytes_each: int
    image_count: int
    iterations: int
    warmup: int
    heartbeat_ms: float
    async_wait_target_ms: float
    python: str
    openai_sdk: str
    httpx2: str
    cases: list[_Case]
    async_wait_control: _Phase


async def run_benchmark(root: Path, *, image_bytes: int, iterations: int, warmup: int) -> _Report:
    """Compare the fixed workloads and a yielding wait, recording per-trial peak timer lateness."""
    if min(image_bytes, iterations) < 1 or warmup < 1:
        msg = "image bytes, iterations, and warmup must be positive"
        raise ValueError(msg)
    histories = synthetic_histories(image_bytes)
    cases = [
        await _run_case(
            root,
            provider=provider,
            history=history,
            messages=messages,
            logging=logging,
            iterations=iterations,
            warmup=warmup,
        )
        for provider in ("openai", "azure")
        for history, messages in histories.items()
        for logging in (False, True)
    ]
    wait_samples = []
    for _ in range(warmup + iterations):
        with _heartbeat() as heartbeat:
            await asyncio.sleep(_ASYNC_WAIT_S)
            _, total = heartbeat.finish()
            wait_samples.append(total)
    return _Report(
        image_bytes_each=image_bytes,
        image_count=_IMAGE_COUNT,
        iterations=iterations,
        warmup=warmup,
        heartbeat_ms=_HEARTBEAT_S * 1000,
        async_wait_target_ms=_ASYNC_WAIT_S * 1000,
        python=python_version(),
        openai_sdk=version("openai"),
        httpx2=version("httpx2"),
        cases=cases,
        async_wait_control=_Phase.from_samples(wait_samples[warmup:]),
    )


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-bytes", type=int, default=1 << 20, help="Bytes per synthetic image (default: 1 MiB).")
    parser.add_argument("--iterations", type=int, default=7, help="Measured trials per case (default: 7).")
    parser.add_argument("--warmup", type=int, default=2, help="Unreported warmup trials per case (default: 2).")
    args = parser.parse_args()
    if min(args.image_bytes, args.iterations, args.warmup) < 1:
        parser.error("--image-bytes, --iterations, and --warmup must be positive")
    with tempfile.TemporaryDirectory(prefix="mindroom-image-request-loop-") as directory:
        report = asyncio.run(
            run_benchmark(
                Path(directory),
                image_bytes=args.image_bytes,
                iterations=args.iterations,
                warmup=args.warmup,
            ),
        )
    print(json.dumps(asdict(report), indent=2))


if __name__ == "__main__":
    _main()
