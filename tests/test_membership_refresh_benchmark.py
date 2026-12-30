"""Check the fixed offline membership-refresh examples without timing thresholds."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import pytest

from mindroom import agent_reply_membership as membership
from scripts.testing.benchmark_membership_refresh import run_benchmark

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.asyncio
async def test_membership_refresh_examples(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Compare request load and published grants, including failures and observer closure."""
    builder = AsyncMock(wraps=membership._build_authoritative_snapshot)
    monkeypatch.setattr(membership, "_build_authoritative_snapshot", builder)
    results = await run_benchmark(tmp_path, request_ms=0)
    cold_paths = tmp_path / "cold_20" / "config.yaml"
    assert sum(call.args[0].config_path == cold_paths for call in builder.await_args_list) == 2

    for name, requests, ready in (
        ("cold_20", 20, 20),
        ("cold_40", 40, 40),
        ("mostly_ready", 3, 24),
        ("single_room_invalidated", 1, 24),
    ):
        serial, bounded = results[name]["serial"], results[name]["four_way"]
        assert (serial.peak_reads, bounded.peak_reads) == (1, min(4, requests))
        for sample in (serial, bounded):
            assert sample.requests == requests  # Includes two keys for room-000, not two reads.
            assert sample.retries == sample.throttled == 0
            assert sample.ready_rooms == ready
            assert sample.unready_grant_keys == ()
            assert sample.outcome == "published"
            assert sample.publication_ms is not None

    for sample in results["partial_readiness"].values():
        assert sample.outcome == "read_failed"
        assert sample.publication_ms is not None
        assert (sample.requests, sample.retries, sample.throttled) == (7, 1, 0)
        assert sample.ready_rooms == 5
        assert sample.unready_grant_keys == ("room-000", "room-000-mirror")

    serial, bounded = results["throttled"]["serial"], results["throttled"]["four_way"]
    assert serial.outcome == "published"
    assert serial.ready_rooms == 8
    assert serial.unready_grant_keys == ()
    assert bounded.outcome == "read_failed"
    assert serial.requests == bounded.requests == 8
    assert serial.retries == bounded.retries == serial.throttled == 0
    assert bounded.peak_reads == 4
    assert bounded.throttled == 8 - bounded.ready_rooms > 0
    assert bounded.publication_ms is not None

    for sample in results["observer_closed"].values():
        assert sample.outcome == "voided"
        assert sample.publication_ms is None
        assert sample.requests == 3
        assert sample.ready_rooms == 1
        assert sample.unready_grant_keys == (
            "room-000",
            "room-000-mirror",
            "room-001",
            "room-002",
            "room-003",
            "room-004",
        )
