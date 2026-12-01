"""Tests for the prompt-cache review helper script."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from evals.memory_recall.turns import extract_turns
from mindroom.llm.messages import Message

if sys.version_info >= (3, 14):
    from compression import zstd
else:
    from backports import zstd

if TYPE_CHECKING:
    from types import ModuleType
    from typing import TextIO


def _load_script(relative_path: str) -> ModuleType:
    script_path = Path(__file__).resolve().parents[1] / relative_path
    spec = importlib.util.spec_from_file_location(f"{script_path.stem}_script", script_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _load_prompt_cache_review_module() -> ModuleType:
    return _load_script("scripts/testing/prompt_cache_review.py")


def test_load_request_rows_handles_concatenated_json_objects(tmp_path: Path) -> None:
    """Parse concatenated JSON documents from one JSONL line."""
    module = _load_prompt_cache_review_module()
    jsonl_path = tmp_path / "requests.jsonl"
    jsonl_path.write_text(
        '{"timestamp":"2026-04-11T11:00:00-07:00","agent_id":"opus","model_id":"claude-opus-5","body":{"system":"S","messages":[{"role":"user","content":"a"}]}}'
        '{"timestamp":"2026-04-11T11:00:01-07:00","agent_id":"opus","model_id":"claude-opus-5","body":{"system":"S","messages":[{"role":"user","content":"b"}]}}\n',
        encoding="utf-8",
    )

    rows, stats = module.load_request_rows(jsonl_path)

    assert len(rows) == 2
    assert stats.document_count == 2
    assert stats.concatenated_document_count == 1
    assert stats.decode_error_count == 0


def test_request_log_tools_read_live_and_zstd_logs(tmp_path: Path) -> None:
    """Live-test, cache review, and recall extraction all read the same mixed-format request logs."""
    log_dir = tmp_path / "logs" / "llm_requests"
    log_dir.mkdir(parents=True)
    paths = []
    for day, name in [(2, "newest-archive"), (2, "live"), (1, "older-archive")]:
        archive = name != "live"
        path = log_dir / (f"llm-requests-2026-04-0{day}.jsonl" + (".zst" if archive else ""))
        record = {
            "timestamp": f"2026-04-0{day}T11:00:00Z",
            "request_log_id": name,
            "session_id": name,
            "agent_id": "alpha",
            "model_id": "model",
            "body": {"messages": [{"role": "user", "content": "[Automatically extracted memory]\n- A fact"}]},
        }
        payload = json.dumps(record).encode() + b"\n"
        if archive:
            payload += json.dumps({**record, "agent_id": "beta", "session_id": "ignored"}).encode() + b"\n"
        path.write_bytes(zstd.compress(payload) if archive else payload)
        paths.append(path)
    newest_archive, live, older_archive = paths
    expected = ["older-archive", "newest-archive", "live"]

    script = Path(__file__).resolve().parents[1] / ".claude/skills/live-test/scripts/llm_requests.py"
    result = subprocess.run(
        [sys.executable, str(script), "--log-dir", str(log_dir), "--agent", "alpha"],
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert [line.rsplit(" id=", 1)[1] for line in result.stdout.splitlines() if " id=" in line] == expected
    assert [turn.session_id for turn in extract_turns([older_archive, newest_archive, live], {"alpha"})] == expected

    cache_review = _load_prompt_cache_review_module()
    assert cache_review.find_latest_jsonl(tmp_path) == live
    rows, _ = cache_review.load_request_rows(live)
    assert [row.request_log_id for row in rows] == ["live"]
    live.unlink()
    assert cache_review.find_latest_jsonl(tmp_path) == newest_archive
    rows, _ = cache_review.load_request_rows(newest_archive, session_id_filter="newest-archive")
    assert [row.request_log_id for row in rows] == ["newest-archive"]


def test_live_request_reader_follows_rotation_and_skips_pruned_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A newly listed archive is read once even if its plain sibling disappears during the read."""
    live_test = _load_script(".claude/skills/live-test/scripts/llm_requests.py")
    plain_paths = {
        name: tmp_path / f"llm-requests-2026-04-0{day}.jsonl"
        for day, name in enumerate(("pruned", "rotated", "paired", "live"), start=1)
    }
    for day, (name, path) in enumerate(plain_paths.items(), start=1):
        payload = {"request_log_id": name, "timestamp": f"2026-04-0{day}T11:00:00Z", "body": {}}
        path.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    paired = plain_paths["paired"]
    paired.with_suffix(".jsonl.zst").write_bytes(zstd.compress(paired.read_bytes()))
    open_jsonl = live_test._open_jsonl

    def change_before_open(path: Path) -> TextIO:
        if path == plain_paths["rotated"]:
            path.with_suffix(".jsonl.zst").write_bytes(zstd.compress(path.read_bytes()))
            path.unlink()
        elif path in (plain_paths["pruned"], paired):
            path.unlink()
        return open_jsonl(path)

    monkeypatch.setattr(live_test, "_open_jsonl", change_before_open)
    records = live_test.requests(tmp_path)
    assert [record["request_log_id"] for _, record in records] == ["rotated", "paired", "live"]


def test_live_request_reader_skips_unreadable_archives(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Bad magic and a truncated frame warn without hiding a newer request."""
    live_test = _load_script(".claude/skills/live-test/scripts/llm_requests.py")
    frame = zstd.compress(b"{}\n")
    bad_magic = tmp_path / "llm-requests-2026-04-01.jsonl.zst"
    truncated = tmp_path / "llm-requests-2026-04-02.jsonl.zst"
    live = tmp_path / "llm-requests-2026-04-03.jsonl"
    bad_magic.write_bytes(b"\x00" + frame[1:])
    truncated.write_bytes(frame[:-1])
    payload = {"request_log_id": "live", "timestamp": "2026-04-03T11:00:00Z", "body": {}}
    live.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    assert [record for _, record in live_test.requests(tmp_path)] == [payload]
    stderr = capsys.readouterr().err
    assert str(bad_magic) in stderr
    assert str(truncated) in stderr


def test_live_request_reader_only_needs_zstd_for_archives(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The standalone script reads plain logs without its version's Zstandard codec."""
    if sys.version_info >= (3, 14):
        codec, message = "compression.zstd", r"requires compression\.zstd"
    else:
        codec, message = "backports.zstd", r"requires Python 3\.14\+ or backports\.zstd"
    monkeypatch.setitem(sys.modules, codec, None)
    live_test = _load_script(".claude/skills/live-test/scripts/llm_requests.py")
    (tmp_path / "requests.jsonl").write_text('{"timestamp":"2026-04-01T00:00:00Z","body":{}}\n', encoding="utf-8")
    assert len(live_test.requests(tmp_path)) == 1
    (tmp_path / "requests.jsonl.zst").write_bytes(zstd.compress(b"{}\n"))
    with pytest.raises(RuntimeError, match=message):
        live_test.requests(tmp_path)


def _claude_row(second: int, messages: list[dict[str, object]]) -> dict[str, object]:
    return {
        "timestamp": f"2026-04-11T11:00:0{second}-07:00",
        "agent_id": "opus",
        "model_id": "claude-opus-5",
        "body": {"model": "claude-opus-5", "system": [{"type": "text", "text": "S"}], "messages": messages},
    }


_CACHE_MARKER = {"type": "ephemeral", "ttl": "1h"}
_TOOLS = [{"name": "lookup_order"}]
_SENT_BODIES = {
    "claude": {
        "system": [{"type": "text", "text": "S", "cache_control": _CACHE_MARKER}],
        "messages": [{"role": "user", "content": [{"type": "text", "text": "hi", "cache_control": _CACHE_MARKER}]}],
        "tools": _TOOLS,
    },
    "chat": {"messages": [{"role": "system", "content": "S"}, {"role": "user", "content": "hi"}], "tools": _TOOLS},
    "responses": {"input": [{"role": "developer", "content": "S"}, {"role": "user", "content": "hi"}], "tools": _TOOLS},
    "codex": {"instructions": "S", "input": [{"role": "user", "content": "hi"}], "tools": _TOOLS},
    "gemini": {
        "contents": [{"role": "user", "parts": [{"text": "hi"}]}],
        "config": {"system_instruction": "S", "tools": [{"function_declarations": _TOOLS}]},
    },
}


@pytest.mark.parametrize("route", sorted(_SENT_BODIES))
def test_request_rows_read_the_conversation_and_system_text_where_each_route_sends_them(route: str) -> None:
    """The system text joins the prompt family, the rest of the conversation the comparison blobs."""
    module = _load_prompt_cache_review_module()
    payload = {"timestamp": "2026-04-11T11:00:00-07:00", "model_id": "m", "body": _SENT_BODIES[route]}

    row = module.parse_request_row(payload)

    assert (row.system_prompt, row.preview, row.message_count) == ("S", "hi", 1)
    assert "cache_control" not in row.normalized_message_blobs[0]
    assert "lookup_order" in row.tools_blob


def test_request_rows_keep_the_cache_markers_the_body_sent() -> None:
    """The simulated cache reads its message rungs from the markers the logged request carried."""
    module = _load_prompt_cache_review_module()
    payload = {"timestamp": "2026-04-11T11:00:00-07:00", "model_id": "claude-opus-5", "body": _SENT_BODIES["claude"]}

    assert module.message_rung_indexes(module.parse_request_row(payload)) == (0,)


def test_records_without_a_body_are_not_request_rows() -> None:
    """A record without the sent body, such as one an earlier release wrote, yields no row."""
    module = _load_prompt_cache_review_module()
    payload = {
        "timestamp": "2026-04-11T11:00:00-07:00",
        "model_id": "m",
        "messages": [{"role": "user", "content": "a"}],
    }

    assert module.parse_request_row(payload) is None


def test_build_session_reviews_detects_prefix_extension_with_two_appended_messages() -> None:
    """Treat appended request messages as a reusable-prefix extension."""
    module = _load_prompt_cache_review_module()
    rows = [
        module.RequestRow(
            timestamp=datetime.fromisoformat("2026-04-11T11:00:00-07:00"),
            session_id="room:$thread",
            room_id="room",
            agent_name="opus",
            model_id="claude-opus-5",
            system_prompt="S",
            message_count=2,
            message_blobs=("m1", "m2"),
            normalized_message_blobs=("m1", "m2"),
            preview="first",
        ),
        module.RequestRow(
            timestamp=datetime.fromisoformat("2026-04-11T11:00:05-07:00"),
            session_id="room:$thread",
            room_id="room",
            agent_name="opus",
            model_id="claude-opus-5",
            system_prompt="S",
            message_count=4,
            message_blobs=("m1", "m2", "m3", "m4"),
            normalized_message_blobs=("m1", "m2", "m3", "m4"),
            preview="second",
        ),
    ]

    review = module.build_session_reviews(rows)[0]

    assert review.request_count == 2
    assert review.adjacent_pair_count == 1
    assert review.exact_full_match_count == 0
    assert review.exact_minus_last_match_count == 0
    assert review.prefix_extension_count == 1
    assert review.message_delta_counter[2] == 1
    assert review.message_count_trace == (2, 4)


def test_prefix_extension_ignores_moving_cache_control_marker() -> None:
    """Ignore cache-control marker movement when comparing reusable prefixes."""
    module = _load_prompt_cache_review_module()
    rows = [
        module.RequestRow(
            timestamp=datetime.fromisoformat("2026-04-11T11:00:00-07:00"),
            session_id="room:$thread",
            room_id="room",
            agent_name="opus",
            model_id="claude-opus-5",
            system_prompt="S",
            message_count=1,
            message_blobs=('{"content":[{"text":"a","cache_control":{"type":"ephemeral"}}],"role":"user"}',),
            normalized_message_blobs=('{"content":[{"text":"a"}],"role":"user"}',),
            preview="first",
        ),
        module.RequestRow(
            timestamp=datetime.fromisoformat("2026-04-11T11:00:05-07:00"),
            session_id="room:$thread",
            room_id="room",
            agent_name="opus",
            model_id="claude-opus-5",
            system_prompt="S",
            message_count=2,
            message_blobs=(
                '{"content":[{"text":"a"}],"role":"user"}',
                '{"content":[{"text":"b","cache_control":{"type":"ephemeral"}}],"role":"assistant"}',
            ),
            normalized_message_blobs=(
                '{"content":[{"text":"a"}],"role":"user"}',
                '{"content":[{"text":"b"}],"role":"assistant"}',
            ),
            preview="second",
        ),
    ]

    review = module.build_session_reviews(rows)[0]

    assert review.prefix_extension_count == 1


def test_raw_prefix_extension_detects_moving_cache_control_marker() -> None:
    """Show that raw provider blobs still change when cache markers move."""
    module = _load_prompt_cache_review_module()
    previous_row = module.RequestRow(
        timestamp=datetime.fromisoformat("2026-04-11T11:00:00-07:00"),
        session_id="room:$thread",
        room_id="room",
        agent_name="opus",
        model_id="claude-opus-5",
        system_prompt="S",
        message_count=1,
        message_blobs=('{"content":[{"text":"a","cache_control":{"type":"ephemeral"}}],"role":"user"}',),
        normalized_message_blobs=('{"content":[{"text":"a"}],"role":"user"}',),
        preview="first",
    )
    current_row = module.RequestRow(
        timestamp=datetime.fromisoformat("2026-04-11T11:00:05-07:00"),
        session_id="room:$thread",
        room_id="room",
        agent_name="opus",
        model_id="claude-opus-5",
        system_prompt="S",
        message_count=2,
        message_blobs=(
            '{"content":[{"text":"a"}],"role":"user"}',
            '{"content":[{"text":"b","cache_control":{"type":"ephemeral"}}],"role":"assistant"}',
        ),
        normalized_message_blobs=(
            '{"content":[{"text":"a"}],"role":"user"}',
            '{"content":[{"text":"b"}],"role":"assistant"}',
        ),
        preview="second",
    )

    assert module.current_extends_previous(previous_row, current_row) is True
    assert module.current_extends_previous_raw(previous_row, current_row) is False


def test_build_provider_message_blobs_from_messages_can_skip_cache_ladder() -> None:
    """Allow blob building without applying the prompt-cache ladder."""
    module = _load_prompt_cache_review_module()
    messages = [
        Message(role="system", content="System prompt"),
        Message(role="user", content="Current turn"),
    ]

    raw_blobs_plain, normalized_blobs_plain, preview_plain = module.build_provider_message_blobs_from_messages(
        messages,
        "claude-sonnet-5",
        {"cache_system_prompt": True, "extended_cache_time": True},
        apply_cache_ladder=False,
    )
    raw_blobs_hooked, normalized_blobs_hooked, preview_hooked = module.build_provider_message_blobs_from_messages(
        messages,
        "claude-sonnet-5",
        {"cache_system_prompt": True, "extended_cache_time": True},
        apply_cache_ladder=True,
    )

    assert raw_blobs_plain == ('{"content":[{"text":"Current turn","type":"text"}],"role":"user"}',)
    assert raw_blobs_hooked == (
        '{"content":[{"cache_control":{"ttl":"1h","type":"ephemeral"},"text":"Current turn","type":"text"}],"role":"user"}',
    )
    assert normalized_blobs_plain == normalized_blobs_hooked
    assert preview_plain == preview_hooked == "Current turn"


def _simulation_row(
    module: ModuleType,
    *,
    timestamp: str,
    blobs: tuple[str, ...],
    marked: frozenset[int],
    agent_name: str = "agent",
    model_id: str = "claude-opus-5",
    system_prompt: str = "S" * 40,
    tools_blob: str = "T" * 40,
    cache_enabled: bool = True,
) -> object:
    """Build a synthetic request row with cache markers on the given message indexes."""
    raw_blobs = tuple(
        (
            f'{{"content":[{{"cache_control":{{"type":"ephemeral"}},"text":"{text}","type":"text"}}],"role":"user"}}'
            if index in marked
            else f'{{"content":[{{"text":"{text}","type":"text"}}],"role":"user"}}'
        )
        for index, text in enumerate(blobs)
    )
    normalized_blobs = tuple(f'{{"content":[{{"text":"{text}","type":"text"}}],"role":"user"}}' for text in blobs)
    return module.RequestRow(
        timestamp=datetime.fromisoformat(timestamp),
        session_id=None,
        room_id=None,
        agent_name=agent_name,
        model_id=model_id,
        system_prompt=system_prompt,
        message_count=len(blobs),
        message_blobs=raw_blobs,
        normalized_message_blobs=normalized_blobs,
        preview="preview",
        tools_blob=tools_blob,
        cache_enabled=cache_enabled,
    )


def test_simulate_prompt_cache_full_hit_on_prefix_extension() -> None:
    """A request extending the previous rung boundary reads the full prefix."""
    module = _load_prompt_cache_review_module()
    rows = [
        _simulation_row(module, timestamp="2026-04-11T11:00:00-07:00", blobs=("m1",), marked=frozenset({0})),
        _simulation_row(module, timestamp="2026-04-11T11:05:00-07:00", blobs=("m1", "m2"), marked=frozenset({1})),
    ]

    report = module.simulate_prompt_cache(rows)

    assert [outcome.outcome for outcome in report.outcomes] == ["cold", "full_hit"]
    second = report.outcomes[1]
    expected_read = (
        len(second.row.tools_blob) + len(second.row.system_prompt) + len(second.row.normalized_message_blobs[0])
    )
    assert second.read_chars == expected_read
    assert second.divergence is None


def test_simulate_prompt_cache_attributes_tool_and_system_changes() -> None:
    """Tool-array changes miss entirely; system changes still read the tools entry."""
    module = _load_prompt_cache_review_module()
    rows = [
        _simulation_row(module, timestamp="2026-04-11T11:00:00-07:00", blobs=("m1",), marked=frozenset({0})),
        _simulation_row(
            module,
            timestamp="2026-04-11T11:00:30-07:00",
            blobs=("m1", "m2"),
            marked=frozenset({1}),
            system_prompt="different system",
        ),
        _simulation_row(
            module,
            timestamp="2026-04-11T11:05:00-07:00",
            blobs=("m1", "m2"),
            marked=frozenset({1}),
            tools_blob="different tools",
        ),
    ]

    report = module.simulate_prompt_cache(rows)

    by_timestamp = {outcome.row.timestamp.isoformat(): outcome for outcome in report.outcomes}
    system_change = by_timestamp["2026-04-11T11:00:30-07:00"]
    tool_change = by_timestamp["2026-04-11T11:05:00-07:00"]
    assert system_change.outcome == "tools_hit"
    assert system_change.divergence == "system"
    assert system_change.read_chars == len(system_change.row.tools_blob)
    assert tool_change.outcome == "miss"
    assert tool_change.divergence == "tools"


def test_simulate_prompt_cache_ttl_expiry_is_cold() -> None:
    """Entries older than the TTL cannot be read."""
    module = _load_prompt_cache_review_module()
    rows = [
        _simulation_row(module, timestamp="2026-04-11T11:00:00-07:00", blobs=("m1",), marked=frozenset({0})),
        _simulation_row(module, timestamp="2026-04-11T13:00:00-07:00", blobs=("m1", "m2"), marked=frozenset({1})),
    ]

    report = module.simulate_prompt_cache(rows, ttl_seconds=3600)

    assert [outcome.outcome for outcome in report.outcomes] == ["cold", "cold"]


def test_simulate_prompt_cache_lookback_window_downgrades_deep_boundaries() -> None:
    """A matched boundary beyond the lookback window only reads tools+system."""
    module = _load_prompt_cache_review_module()
    tail = tuple(f"m{index}" for index in range(2, 27))
    rows = [
        _simulation_row(module, timestamp="2026-04-11T11:00:00-07:00", blobs=("m1",), marked=frozenset({0})),
        _simulation_row(
            module,
            timestamp="2026-04-11T11:05:00-07:00",
            blobs=("m1", *tail),
            marked=frozenset({len(tail)}),
        ),
    ]

    report = module.simulate_prompt_cache(rows, lookback_blocks=20)

    second = report.outcomes[1]
    assert second.outcome == "system_hit"
    assert second.read_chars == len(second.row.tools_blob) + len(second.row.system_prompt)


def test_bootstrap_probe_environment_resolves_relative_adc_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Resolve relative ADC paths from runtime configuration into env vars."""
    module = _load_prompt_cache_review_module()
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    adc_path = config_dir / "secrets" / "adc.json"
    runtime_paths = module.RuntimePaths(
        config_path=config_dir / "config.yaml",
        config_dir=config_dir,
        env_path=config_dir / ".env",
        storage_root=tmp_path / "mindroom_data",
        process_env={},
        env_file_values={
            "GOOGLE_APPLICATION_CREDENTIALS": "secrets/adc.json",
            "ANTHROPIC_VERTEX_PROJECT_ID": "mindroom-test",
            "CLOUD_ML_REGION": "us-central1",
        },
    )
    monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS", raising=False)
    monkeypatch.delenv("ANTHROPIC_VERTEX_PROJECT_ID", raising=False)
    monkeypatch.delenv("CLOUD_ML_REGION", raising=False)

    module.bootstrap_probe_environment(runtime_paths)

    assert os.environ["GOOGLE_APPLICATION_CREDENTIALS"] == str(adc_path)
    assert os.environ["ANTHROPIC_VERTEX_PROJECT_ID"] == "mindroom-test"
    assert os.environ["CLOUD_ML_REGION"] == "us-central1"


def test_load_request_rows_joins_response_usage_records(tmp_path: Path) -> None:
    """Response records should attach provider usage to their request rows by request_log_id."""
    module = _load_prompt_cache_review_module()
    jsonl_path = tmp_path / "requests.jsonl"
    jsonl_path.write_text(
        '{"timestamp":"2026-04-11T11:00:00-07:00","request_log_id":"req-1","agent_id":"opus",'
        '"model_id":"claude-opus-5","body":{"system":"S","messages":[{"role":"user","content":"a"}]}}\n'
        '{"timestamp":"2026-04-11T11:00:02-07:00","record":"response","request_log_id":"req-1",'
        '"agent_id":"opus","model_id":"claude-opus-5","usage":{"input_tokens":10,"output_tokens":4,'
        '"cache_read_tokens":900,"cache_write_tokens":25}}\n'
        '{"timestamp":"2026-04-11T11:00:03-07:00","request_log_id":"req-2","agent_id":"opus",'
        '"model_id":"claude-opus-5","body":{"system":"S","messages":[{"role":"user","content":"b"}]}}\n',
        encoding="utf-8",
    )

    rows, _stats = module.load_request_rows(jsonl_path)

    assert [row.request_log_id for row in rows] == ["req-1", "req-2"]
    assert rows[0].usage == {"input_tokens": 10, "output_tokens": 4, "cache_read_tokens": 900, "cache_write_tokens": 25}
    assert rows[1].usage is None


def test_request_rows_name_the_agent_only_from_agent_id() -> None:
    """A request without an agent leaves its agent blank instead of taking the model config name."""
    module = _load_prompt_cache_review_module()
    agent_row = {**_claude_row(0, [{"role": "user", "content": "a"}]), "agent_id": "code", "model_name": "sonnet"}
    model_only_row = {key: value for key, value in agent_row.items() if key != "agent_id"}

    assert [module.parse_request_row(row).agent_name for row in (agent_row, model_only_row)] == ["code", ""]


def test_response_records_are_not_parsed_as_request_rows() -> None:
    """A response record must never masquerade as a request row."""
    module = _load_prompt_cache_review_module()
    payload = {
        "timestamp": "2026-04-11T11:00:02-07:00",
        "record": "response",
        "request_log_id": "req-1",
        "agent_id": "opus",
        "model_id": "claude-opus-5",
        "usage": {"cache_read_tokens": 1},
    }
    assert module.parse_request_row(payload) is None


def test_print_cache_actuals_reports_reuse_and_cold_requests(capsys: pytest.CaptureFixture[str]) -> None:
    """The actuals section should aggregate provider-reported cache usage."""
    module = _load_prompt_cache_review_module()
    measured = module.RequestRow(
        timestamp=datetime.fromisoformat("2026-04-11T11:00:00-07:00"),
        session_id=None,
        room_id=None,
        agent_name="opus",
        model_id="claude-opus-5",
        system_prompt="S",
        message_count=1,
        message_blobs=("{}",),
        normalized_message_blobs=("{}",),
        preview="a",
        cache_enabled=True,
        request_log_id="req-1",
        usage={"input_tokens": 100, "output_tokens": 5, "cache_read_tokens": 900, "cache_write_tokens": 0},
    )
    cold = module.RequestRow(
        timestamp=datetime.fromisoformat("2026-04-11T11:00:05-07:00"),
        session_id=None,
        room_id=None,
        agent_name="opus",
        model_id="claude-opus-5",
        system_prompt="S",
        message_count=1,
        message_blobs=("{}",),
        normalized_message_blobs=("{}",),
        preview="b",
        cache_enabled=True,
        request_log_id="req-2",
        usage={"input_tokens": 1000, "output_tokens": 5, "cache_read_tokens": 0, "cache_write_tokens": 0},
    )

    module.print_cache_actuals([measured, cold])

    output = capsys.readouterr().out
    assert "ACTUAL CACHE USAGE (provider-reported, 2 of 2 requests measured)" in output
    assert "cache_read=900" in output
    assert "actual prefix reuse: 45.0% of prompt tokens" in output
    assert "cache-enabled requests that read nothing: 1" in output
    assert "agent=opus model=claude-opus-5 requests=2" in output


def test_print_cache_actuals_without_usage_records(capsys: pytest.CaptureFixture[str]) -> None:
    """Logs predating response logging should produce a clear placeholder line."""
    module = _load_prompt_cache_review_module()
    module.print_cache_actuals([])
    assert "no Claude response usage records found" in capsys.readouterr().out
