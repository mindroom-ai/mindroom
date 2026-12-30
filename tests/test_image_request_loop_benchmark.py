"""Controls for the offline Chat Completions event-loop benchmark."""

from __future__ import annotations

import asyncio
import base64
import json
from typing import TYPE_CHECKING

import pytest

from scripts.testing import benchmark_image_request_loop as benchmark

if TYPE_CHECKING:
    from pathlib import Path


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
        with benchmark._heartbeat() as checkpoint:
            now += 0.020
            sample = checkpoint()
    assert sample.elapsed_ms == pytest.approx(20)
    assert sample.peak_lag_ms == pytest.approx(19)
