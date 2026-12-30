"""Controls for the offline Chat Completions event-loop benchmark."""

from __future__ import annotations

import asyncio
import base64
import json
from typing import TYPE_CHECKING

import pytest
from openai import AsyncAzureOpenAI

from scripts.testing import benchmark_image_request_loop as benchmark

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from httpx2 import Request
    from openai._models import FinalRequestOptions

    from mindroom.config.models import DebugConfig
    from mindroom.providers.pipeline.request_log import RequestLog


def test_grouped_and_split_histories_have_the_same_ordered_image_bytes() -> None:
    """Only the Chat message boundaries change; the text baseline carries no image."""
    histories = benchmark.synthetic_histories(image_bytes=64)
    assert histories == benchmark.synthetic_histories(image_bytes=64)
    assert {name: len(messages) for name, messages in histories.items()} == {"grouped": 1, "split": 4, "text": 1}
    assert [len(message["content"]) for message in histories["split"]] == [1] * 4

    def images(case: str) -> list[bytes]:
        return [
            base64.b64decode(part["image_url"]["url"].removeprefix("data:image/png;base64,"), validate=True)
            for message in histories[case]
            for part in message["content"]
            if part["type"] == "image_url"
        ]

    assert images("grouped") == images("split")
    assert len(set(images("grouped"))) == 4
    assert [len(image) for image in images("grouped")] == [64] * 4
    assert not images("text")


@pytest.mark.asyncio
async def test_offline_matrix_measures_dispatch_and_only_logs_when_enabled(tmp_path: Path) -> None:
    """Small trials exercise real SDK wire construction and the real JSONL writer without timing assertions."""
    report = await benchmark.run_benchmark(tmp_path, image_bytes=64, iterations=2, warmup=1)
    rows = {(row.provider, row.history, row.logging): row for row in report.cases}
    histories = benchmark.synthetic_histories(64)
    assert len(rows) == len(report.cases) == 12
    for provider in ("openai", "azure"):
        for history in ("grouped", "split", "text"):
            off, on = (rows[provider, history, logging] for logging in (False, True))
            assert off.wire_bytes == on.wire_bytes > 0
            assert off.log_write is None
            for phase in (on.log_write, off.sdk_prepare, on.sdk_prepare, off.to_dispatch, on.to_dispatch):
                assert phase is not None
                assert phase.elapsed_ms.count == phase.peak_lag_ms.count == 2
            assert not (tmp_path / f"{provider}-{history}-off.jsonl").exists()
            records = [
                json.loads(line)
                for line in (tmp_path / f"{provider}-{history}-on.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            assert len(records) == 3  # Warmup is logged, but not reported.
            assert all(record["body"]["messages"] == histories[history] for record in records)
    assert report.async_wait_control.elapsed_ms.count == report.async_wait_control.peak_lag_ms.count == 2


@pytest.mark.asyncio
async def test_heartbeat_counts_a_missed_tick_when_work_ends_without_yielding(monkeypatch: pytest.MonkeyPatch) -> None:
    """A synchronous SDK call can finish before asyncio runs the delayed heartbeat callback."""
    loop = asyncio.get_running_loop()
    now = loop.time()
    with monkeypatch.context() as patch:
        patch.setattr(loop, "time", lambda: now)
        with benchmark._heartbeat() as heartbeat:
            now += 0.020
            _, sample = heartbeat.finish()
    assert sample.elapsed_ms == pytest.approx(20)
    assert sample.peak_lag_ms == pytest.approx(19)


@pytest.mark.asyncio
async def test_dispatch_heartbeat_carries_a_late_log_tick_into_azure_preparation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without a tick between phases, a 10 ms log and 20 ms SDK stall miss one deadline by 29 ms."""
    loop = asyncio.get_running_loop()
    now = loop.time()
    build_request = AsyncAzureOpenAI._build_request

    async def delay_log(log: RequestLog, _write: Callable[[DebugConfig], None]) -> None:
        nonlocal now
        assert log.debug_config() is not None
        now += 0.010

    def delay_encoding(client: AsyncAzureOpenAI, options: FinalRequestOptions, *, retries_taken: int = 0) -> Request:
        nonlocal now
        now += 0.020
        return build_request(client, options, retries_taken=retries_taken)

    with monkeypatch.context() as patch:
        patch.setattr(loop, "time", lambda: now)
        patch.setattr(benchmark, "_write_when_enabled", delay_log)
        patch.setattr(AsyncAzureOpenAI, "_build_request", delay_encoding)
        result = await benchmark._run_case(
            tmp_path,
            provider="azure",
            history="grouped",
            messages=benchmark.synthetic_histories(64)["grouped"],
            logging=True,
            iterations=1,
            warmup=0,
        )

    assert result.to_dispatch.peak_lag_ms.max == pytest.approx(29)
    assert result.to_dispatch.elapsed_ms.max == pytest.approx(30)
    assert result.log_write is not None
    assert result.log_write.elapsed_ms.max == pytest.approx(10)
    assert result.log_write.peak_lag_ms.max == pytest.approx(9)
    assert result.sdk_prepare.elapsed_ms.max == pytest.approx(20)
    assert result.sdk_prepare.peak_lag_ms.max == pytest.approx(20)
