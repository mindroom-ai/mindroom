"""Tests for tool event formatting and metadata payloads."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from mindroom import redaction
from mindroom.constants import DEFAULT_MAX_TOOL_RESULT_DISPLAY_CHARS as _MAX_TOOL_RESULT_DISPLAY_CHARS
from mindroom.constants import MAX_TOOL_TRACE_PREVIEW_CHARS, ToolTracePreviewLimits
from mindroom.history.interrupted_replay import build_interrupted_replay_snapshot, stopped_attempt_account
from mindroom.judgment.state import JudgmentMessage, build_judgment_request
from mindroom.llm.events import ReportedCall, ToolCallOrigin, ToolCompleted, ToolStarted
from mindroom.llm.provider import TextDelta
from mindroom.llm.runs import ToolExecution
from mindroom.matrix.message_builder import markdown_to_html
from mindroom.matrix_content_keys import TOOL_TRACE_CONTENT_KEY as _TOOL_TRACE_KEY
from mindroom.mid_turn import MID_TURN_QUESTION
from mindroom.tool_system.events import (
    CollectedStreamPresentation,
    StreamingToolTracker,
    ToolTraceEntry,
    _format_structured_result_preview,
    _format_tool_started,
    append_stream_text,
    body_with_tool_tags,
    build_tool_trace_content,
    complete_pending_tool_block,
    deserialize_tool_trace,
    ensure_visible_tool_marker_spacing,
    format_tool_combined,
    format_tool_completed_event,
    format_tool_started_event,
    message_tool_trace,
    serialize_tool_trace,
    serialize_tool_trace_entry,
    tool_args_chat_preview,
    with_stored_calls,
)

TEST_CURSOR = "cursor_1234567890"


def _room_threads_result(
    *,
    thread_count: int,
    body_len: int,
    has_more: bool = True,
    next_token: str | None = TEST_CURSOR,
) -> tuple[str, list[str]]:
    thread_ids = [f"$thread_{i}_{'X' * 40}:localhost" for i in range(thread_count)]
    payload = {
        "action": "threads",
        "count": thread_count,
        "has_more": has_more,
        "next_token": next_token,
        "status": "ok",
        "tool": "matrix_room",
        "threads": [
            {
                "body_preview": "body " + ("y" * body_len),
                "sender": "@user:localhost",
                "thread_id": thread_id,
            }
            for thread_id in thread_ids
        ],
    }
    return json.dumps(payload, sort_keys=True), thread_ids


def _read_result(*, message_count: int, body_len: int) -> str:
    payload = {
        "action": "read",
        "limit": 20,
        "messages": [
            {
                "body": "message " + ("y" * body_len),
                "event_id": f"$event_{index}:localhost",
                "sender": "@user:localhost",
            }
            for index in range(message_count)
        ],
        "room_id": "!room:localhost",
        "status": "ok",
        "tool": "matrix_message",
    }
    return json.dumps(payload, sort_keys=True)


def _exact_limit_room_threads_result() -> tuple[str, list[str]]:
    base_result, thread_ids = _room_threads_result(
        thread_count=1,
        body_len=0,
        has_more=False,
        next_token=None,
    )
    body_len = _MAX_TOOL_RESULT_DISPLAY_CHARS - len(base_result)
    assert body_len >= 0

    result, thread_ids = _room_threads_result(
        thread_count=1,
        body_len=body_len,
        has_more=False,
        next_token=None,
    )
    assert len(result) == _MAX_TOOL_RESULT_DISPLAY_CHARS
    return result, thread_ids


def test_format_tool_started_uses_plain_marker_and_truncates() -> None:
    """Tool start messages should render as compact plain-text markers."""
    long_contents = "x" * 2000
    text, trace = _format_tool_started(
        "save_file",
        {
            "file_name": "notes.txt",
            "contents": f"@mindroom_code:localhost {long_contents}",
        },
        tool_index=1,
    )

    assert text == "🔧 `save_file` [1] ⏳"
    assert "🔧" in text
    assert "`save_file`" in text
    assert "[1]" in text
    assert "⏳" in text
    assert "file_name=" not in text  # args must not be in inline marker
    assert "@mindroom_code:localhost" not in text  # mention-neutralized
    assert trace.type == "tool_call_started"
    assert trace.tool_name == "save_file"
    assert trace.args_preview is not None
    assert trace.truncated is True


def test_default_tool_trace_preview_caps_one_value_and_the_total() -> None:
    """Default previews show up to 2,000 characters per value and 2,500 in total."""
    call = ReportedCall(tool_call_id="call-1", tool_name="save", tool_args={"a": "x" * 2100, "b": "y" * 1000})
    _, trace = format_tool_started_event(call)
    assert trace.args_preview == f"a={'x' * 1999}…, b={'y' * 493}…"
    assert len(trace.args_preview) == 2500
    assert trace.truncated


def test_custom_argument_value_and_total_tool_trace_preview_caps() -> None:
    """The start, completion, and chat preview apply the value cap first, then the total cap."""
    args = {"a": "abcdefgh", "b": "12345678"}
    call = ReportedCall(tool_call_id="call-1", tool_name="save", tool_args=args)
    limits = ToolTracePreviewLimits(max_arg_value_chars=4, max_args_chars=11, max_result_chars=3)
    _, started = format_tool_started_event(call, preview_limits=limits)
    completed = format_tool_completed_event(replace(call, result="done"), preview_limits=limits)
    assert started.args_preview == completed.args_preview == tool_args_chat_preview(args, preview_limits=limits)
    assert completed.args_preview == "a=abc…, b=…"
    assert completed.result_preview == "do…"
    assert started.truncated
    assert completed.truncated
    assert tool_args_chat_preview(args, preview_limits=ToolTracePreviewLimits(max_args_chars=3)) == "a=…"


@pytest.mark.parametrize("structured", [False, True])
def test_smallest_tool_trace_result_cap(structured: bool) -> None:
    """One character leaves room for an ellipsis even when structured JSON cannot fit."""
    result = _room_threads_result(thread_count=1, body_len=0)[0] if structured else "done"
    _, trace = format_tool_combined("list", {}, result, preview_limits=ToolTracePreviewLimits(max_result_chars=1))
    assert trace.result_preview == "…"
    assert trace.truncated


@pytest.mark.parametrize(("limit", "preview"), [(12, "api_key…"), (1, "…")])
def test_clipped_secret_previews_remain_judgeable_after_serialization(limit: int, preview: str) -> None:
    """The judge accepts bounded previews without relaxing its redaction check."""
    limits = ToolTracePreviewLimits(max_arg_value_chars=4, max_result_chars=limit)
    marker, trace = format_tool_combined(
        "fetch",
        {"api_key": "example", "body": "text"},
        "api_key=example",
        tool_index=1,
        preview_limits=limits,
    )
    stored = serialize_tool_trace([trace], include_internal=True)
    restored = deserialize_tool_trace(stored)

    evidence = body_with_tool_tags(marker, restored)
    request = build_judgment_request(
        MID_TURN_QUESTION,
        (JudgmentMessage("user", "Read the file."), JudgmentMessage("assistant", evidence)),
        instructions="",
    )
    assert request.complete, request.incomplete_reason
    assert (stored[0]["args_preview"], stored[0]["result_preview"]) == ("api_key…, body=text", preview)
    assert stored[0]["truncated"] is True
    assert serialize_tool_trace(restored) == stored


def test_format_tool_combined_with_result() -> None:
    """Combined formatting should produce a completed plain marker and trace metadata."""
    text, trace = format_tool_combined("run_shell_command", {"cmd": "pwd"}, "/app", tool_index=2)

    assert text == "🔧 `run_shell_command` [2]"
    assert "<validation>" not in text
    assert "`run_shell_command`" in text
    assert "[2]" in text
    assert "⏳" not in text
    assert "cmd=pwd" not in text
    assert "/app" not in text
    assert trace.type == "tool_call_completed"
    assert trace.tool_name == "run_shell_command"
    assert trace.result_preview == "/app"
    assert trace.truncated is False


def test_format_tool_combined_redacts_sensitive_args_and_results() -> None:
    """Tool trace previews must not expose credentials in Matrix metadata."""
    _text, trace = format_tool_combined(
        "custom_api",
        {
            "url": "https://api.example.test?token=query-secret",
            "headers": {"Authorization": "Bearer auth-secret"},
            "payload": {"api_keys": ["plain-secret-one"]},
        },
        {"status": "ok", "access_token": "result-secret", "safe": "kept"},
    )

    payload = build_tool_trace_content([trace])

    assert payload is not None
    trace_event = payload[_TOOL_TRACE_KEY]["events"][0]
    assert "auth-secret" not in trace_event["args_preview"]
    assert "plain-secret-one" not in trace_event["args_preview"]
    assert "result-secret" not in trace_event["result_preview"]
    assert "***redacted***" in trace_event["args_preview"]
    assert "***redacted***" in trace_event["result_preview"]


@pytest.mark.parametrize("field", ["args_preview", "result_preview"])
def test_trace_redacts_url_keys_before_clipping(field: str) -> None:
    """Clipping must not separate URL credentials from the @ that lets redaction find them."""
    payload = {"https://alice:example@host.test/file": "ok"}
    limits = ToolTracePreviewLimits(max_arg_value_chars=24, max_result_chars=24)
    _, trace = format_tool_combined("fetch", {"payload": payload}, payload, preview_limits=limits)
    (event,) = serialize_tool_trace([trace])

    preview = event[field]
    assert isinstance(preview, str)
    assert "alice" not in preview
    assert "example" not in preview
    assert preview.removeprefix("payload=") == '{"https://***@host.test…'
    assert event["truncated"] is True


def test_signed_url_preview_keeps_the_host_path_and_signature_mask() -> None:
    """Redact a URL's full signature before cutting either preview to size."""
    url = "https://host.test/path?X-Amz-Signature="
    raw = url + "a" * 3_100
    _, trace = format_tool_combined("fetch", {"url": raw}, raw)
    (event,) = serialize_tool_trace([trace])

    assert event["args_preview"] == f"url={url}***redacted***"
    assert event["result_preview"] == f"{url}***redacted***"
    assert not trace.truncated


def test_format_tool_combined_redacts_key_value_secret_result() -> None:
    """Tool result previews should redact key/value style secret containers."""
    _text, trace = format_tool_combined(
        "call_api",
        {"path": "/v1"},
        {"status": "ok", "credentials": [{"name": "client_secret", "value": "plain-client-secret"}]},
    )

    assert trace.result_preview is not None
    assert "plain-client-secret" not in trace.result_preview
    assert "***redacted***" in trace.result_preview


def test_format_tool_combined_truncates_long_result() -> None:
    """Combined formatting should truncate long results."""
    text, trace = format_tool_combined("run_shell_command", {}, "done " + ("y" * 5000))

    assert text == "🔧 `run_shell_command`"
    assert trace.type == "tool_call_completed"
    assert trace.result_preview == f"done {'y' * 1994}…"
    assert trace.truncated is True


def test_minified_file_write_keeps_the_start_of_the_content_at_default_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    """A large minified argument keeps its preview prefix without a second full redaction."""
    redacted: list[tuple[str, int | None]] = []
    redact = redaction._redact_sensitive_text_fail_closed

    def counting_redact(value: str, *, max_length: int | None) -> str:
        redacted.append((value, max_length))
        return redact(value, max_length=max_length)

    monkeypatch.setattr(redaction, "_redact_sensitive_text_fail_closed", counting_redact)
    contents = "[" + "0," * 850_000 + "0]"
    _, trace = format_tool_combined("write_file", {"path": "data.json", "content": contents}, "ok")
    (event,) = serialize_tool_trace([trace])

    assert event["args_preview"] == f"path=data.json, content={contents[:1999]}…"
    assert event["truncated"] is True
    cap = ToolTracePreviewLimits().max_args_chars
    assert [call for call in redacted if len(call[0]) > cap] == [(contents, None)]


@pytest.mark.parametrize(
    "credential",
    [
        f"https://alice:{'secretdemo' * 20_000}@host.test/path",
        f"bearer {'secretdemo' * 20_000}9",
        f'curl -u "{"secretdemo" * 20_000}":',
        "echo -u '\ncurl -u \"secretdemo' " + "ordinary " * 20_000 + '":',
        f"mrb1.{'secretdemo' * 20_000}.{'a' * 43}",
    ],
    ids=["url-userinfo", "bearer-prose-lookalike", "quoted-curl-user", "curl-after-quoted-line", "broker-token"],
)
def test_large_preview_cut_does_not_reveal_partial_credentials(credential: str) -> None:
    """A delimiter outside the preview scan cannot turn a credential into displayed text."""
    _, trace = format_tool_combined("fetch", {"payload": credential}, credential)
    (event,) = serialize_tool_trace([trace])

    for field in ("args_preview", "result_preview"):
        assert "secretdemo" not in event[field]
        assert "alice" not in event[field]
    assert not trace.truncated  # The fully redacted text fits.


@pytest.mark.parametrize(
    "value_limit",
    [ToolTracePreviewLimits().max_arg_value_chars, len('password ="***redacted***" ordinary…')],
    ids=["default", "credential-crosses-value-cap"],
)
def test_large_preview_redacts_a_secret_assignment_formed_by_newline_collapse(value_limit: int) -> None:
    """The second scan sees the full assignment even if its value crosses the display cap."""
    contents = 'password\n="preview-demonstration-value"\n' + "ordinary line\n" * 120_000
    limits = ToolTracePreviewLimits(max_arg_value_chars=value_limit)
    _, trace = format_tool_combined("write_file", {"content": contents}, "ok", preview_limits=limits)
    (event,) = serialize_tool_trace([trace])

    assert event["args_preview"].startswith('content=password ="***redacted***" ordinary')
    assert len(event["args_preview"]) == len("content=") + value_limit
    assert event["args_preview"].endswith("…")
    assert event["truncated"] is True


def test_large_preview_cut_does_not_split_url_userinfo_in_a_rendered_mapping_key() -> None:
    """The same boundary guard applies after rendering structured values and their keys."""
    payload = {f"https://alice:{'secretdemo' * 20_000}@host.test/path": "ok"}
    (url,) = payload
    args = {"payload": payload, f"{url} token": "unseen-key-secret-value"}
    _, trace = format_tool_combined("fetch", args, payload)
    (event,) = serialize_tool_trace([trace])

    assert "alice" not in event["args_preview"]
    assert "alice" not in event["result_preview"]
    assert "secretdemo" not in str(event)
    assert "unseen-key-secret-value" not in event["args_preview"]
    assert event["truncated"] is True


@pytest.mark.parametrize("limit", [64, MAX_TOOL_TRACE_PREVIEW_CHARS])
def test_oversized_multiline_tool_result_keeps_a_useful_redacted_prefix(limit: int) -> None:
    """Large results keep useful text and hide credentials at small and maximum display budgets."""
    header = 'API_KEY="example-do-not-display"\n'
    contents = (header + "Another ordinary line of text.\n" * 3_000)[: 70 * 1024]
    limits = ToolTracePreviewLimits(max_result_chars=limit)
    _, trace = format_tool_combined("read_file", {}, contents, preview_limits=limits)
    (event,) = serialize_tool_trace([trace])

    redacted = contents.replace("example-do-not-display", "***redacted***")
    assert event["result_preview"] == f"{redacted[: limit - 1]}…"
    assert event["truncated"] is True


@pytest.mark.parametrize("kind", ["string-arg", "dict-arg", "plain-result", "dict-result", "threads-result"])
@pytest.mark.parametrize("separator", [" ", ""], ids=["spaced", "unbroken"])
def test_maximum_tool_trace_limits_keep_useful_previews(kind: str, separator: str) -> None:
    """Formatting and serialization keep a useful prefix of oversized tool data within the configured cap."""
    limit = MAX_TOOL_TRACE_PREVIEW_CHARS
    limits = ToolTracePreviewLimits(limit, limit, limit)
    contents = f"sample{separator}" * 12_000
    args: dict[str, object] = {}
    result: object | None = None
    if kind == "string-arg":
        args = {"payload": contents}
        prefix = "payload=sample"
    elif kind == "dict-arg":
        # The label alone uses more than the gap between the preview cap and the redactor's guard.
        label = "payload" + "x" * 1024
        args = {label: {"kind": "demo", "text": contents}}
        prefix = f'{label}={{"kind": "demo", "text": '
        if separator:
            prefix += '"sample'
    elif kind == "plain-result":
        result = contents
        prefix = "sample"
    elif kind == "dict-result":
        result = {"kind": "demo", "text": contents}
        prefix = '{"kind": "demo", "text": '
    else:
        result = {"threads": [{"thread_id": "$thread", "body_preview": contents}]}
        prefix = '{"threads": '

    _, trace = format_tool_combined("example", args, result, preview_limits=limits)
    event = serialize_tool_trace_entry(trace)
    preview = trace.args_preview if args else trace.result_preview
    assert preview is not None
    assert event["args_preview" if args else "result_preview"] == preview
    assert len(preview) <= limit
    assert redaction.REDACTION_FAILED not in preview
    assert preview.startswith(prefix)
    assert trace.truncated is True
    assert event["truncated"] is True
    if kind == "threads-result":
        (thread,) = json.loads(preview)["threads"]
        assert thread["thread_id"] == "$thread"
        preview = thread["body_preview"]
        assert preview.startswith("sample")
    assert preview.endswith("…")


@pytest.mark.parametrize(
    "metadata",
    [r'"label":"caf\u00e9"', '"label":"threads"', '"threads":[{"thread_id":"$incomplete"}]'],
    ids=["unicode-escape", "threads-value", "invalid-thread-shape"],
)
def test_ordinary_json_keeps_its_plain_text_shape_after_redaction(metadata: str) -> None:
    """An ordinary JSON string is not reshaped as a room-thread preview."""
    result = f'{{{metadata},"api_key":"{"demo-value" * 170_000}"}}'
    _, trace = format_tool_combined("fetch", {}, result)

    assert trace.result_preview == f'{{{metadata},"api_key":"***redacted***"}}'
    assert not trace.truncated


@pytest.mark.parametrize(
    "field",
    ["[" * 5_000 + "0" + "]" * 4_999, "1" * 5_000],
    ids=["malformed-nesting", "integer"],
)
def test_undecodable_room_thread_candidate_gets_a_plain_result_preview(field: str) -> None:
    """Decoder limits on otherwise plausible room-thread results do not abort formatting."""
    result = f'{{"threads":[{{"thread_id":"$thread","body_preview":"ready","extra":{field}}}]}}'
    _, trace = format_tool_combined("fetch", {}, result)

    assert trace.result_preview == f"{result[: _MAX_TOOL_RESULT_DISPLAY_CHARS - 1]}…"
    assert trace.truncated is True


def test_structured_result_formatter_uses_default_or_supplied_limits_for_a_dict() -> None:
    """The structured formatter accepts a redacted dict and an optional preview limit."""
    text, _ = _room_threads_result(thread_count=1, body_len=500)
    result = json.loads(text)
    assert _format_structured_result_preview(result) == (text, False)

    limits = ToolTracePreviewLimits(max_result_chars=500)
    fitted = _format_structured_result_preview(result, preview_limits=limits)
    assert fitted is not None
    preview, truncated = fitted
    assert len(preview) <= limits.max_result_chars
    assert truncated
    assert json.loads(preview)["threads"][0]["body_preview"].endswith("…")


@pytest.mark.parametrize("limit", [500, _MAX_TOOL_RESULT_DISPLAY_CHARS])
@pytest.mark.parametrize("escaped", [False, True])
def test_format_tool_combined_truncates_structured_room_threads_by_entry(limit: int, *, escaped: bool) -> None:
    """Structured room-thread previews should drop whole entries and preserve metadata."""
    result, thread_ids = _room_threads_result(thread_count=4, body_len=1000)
    if escaped:
        result = result.replace('"threads":', r'"\u0074hr\u0065ads":')

    _text, trace = format_tool_combined(
        "matrix_room",
        {"action": "threads"},
        result,
        preview_limits=ToolTracePreviewLimits(max_result_chars=limit),
    )

    assert trace.result_preview is not None
    assert len(trace.result_preview) <= limit
    assert trace.truncated is True

    preview = json.loads(trace.result_preview)
    assert preview["count"] == 4
    assert preview["has_more"] is True
    assert preview["next_token"] == TEST_CURSOR
    assert preview["truncated"] is True
    assert preview["threads"]
    assert len(preview["threads"]) < 4
    assert all(item["thread_id"] in thread_ids for item in preview["threads"])
    assert all(not item["thread_id"].endswith("…") for item in preview["threads"])


@pytest.mark.parametrize("body_len", [_MAX_TOOL_RESULT_DISPLAY_CHARS, 70_000])
def test_format_tool_combined_truncates_body_preview_without_dropping_only_entry(body_len: int) -> None:
    """Single-entry structured previews should shorten even oversized bodies before dropping the entry."""
    result, thread_ids = _room_threads_result(
        thread_count=1,
        body_len=body_len,
        has_more=False,
        next_token=None,
    )

    _text, trace = format_tool_combined("matrix_room", {"action": "threads"}, result)

    assert trace.result_preview is not None
    assert len(trace.result_preview) <= _MAX_TOOL_RESULT_DISPLAY_CHARS
    assert trace.truncated is True

    preview = json.loads(trace.result_preview)
    assert "truncated" not in preview
    assert preview["count"] == 1
    assert preview["has_more"] is False
    assert preview["next_token"] is None
    assert len(preview["threads"]) == 1
    assert preview["threads"][0]["thread_id"] == thread_ids[0]
    assert preview["threads"][0]["body_preview"].endswith("…")


def test_structured_result_fits_a_clipped_redaction_marker_without_breaking_json() -> None:
    """A clipped secret in a thread's body preview stays clipped when the trace is serialized."""
    result = {"threads": [{"thread_id": "$thread", "body_preview": "api_key=example"}]}
    expected = {"threads": [{"thread_id": "$thread", "body_preview": "api_key…"}]}
    # The budget could fit the old "api_key=***…" but not the full redaction marker.
    limits = ToolTracePreviewLimits(max_result_chars=len(json.dumps(expected, ensure_ascii=False)) + 4)
    _, trace = format_tool_combined("matrix_room", {}, result, preview_limits=limits)
    (event,) = serialize_tool_trace([trace])

    assert len(event["result_preview"]) <= limits.max_result_chars
    assert json.loads(event["result_preview"]) == expected
    assert redaction.redact_sensitive_text(event["result_preview"]) == event["result_preview"]
    assert event["truncated"] is True


def test_structured_result_fits_a_thread_with_a_redacted_url_key() -> None:
    """Fit the safe JSON, not the longer original key that would force the thread out."""
    result = {"threads": [{"thread_id": "$thread", "body_preview": "ready", "https://alice:example@host.test": "ok"}]}
    expected = {"threads": [{"thread_id": "$thread", "body_preview": "ready", "https://***@host.test": "ok"}]}
    limits = ToolTracePreviewLimits(max_result_chars=len(json.dumps(expected)))
    _, trace = format_tool_combined("matrix_room", {}, result, preview_limits=limits)
    (event,) = serialize_tool_trace([trace])

    assert len(event["result_preview"]) == limits.max_result_chars
    assert json.loads(event["result_preview"]) == expected


def test_format_tool_combined_falls_back_for_matrix_message_read_payload() -> None:
    """Read payloads keep the original char-based truncation path."""
    result = _read_result(message_count=3, body_len=1000)

    _text, trace = format_tool_combined("matrix_message", {"action": "read"}, result)

    assert trace.result_preview is not None
    assert trace.result_preview == f"{result[: _MAX_TOOL_RESULT_DISPLAY_CHARS - 1]}…"
    assert trace.truncated is True
    assert '"messages": []' not in trace.result_preview
    assert '"truncated": true' not in trace.result_preview


def test_format_tool_combined_falls_back_for_empty_threads_list_over_limit() -> None:
    """Empty thread lists should use plain truncation instead of smart structured truncation."""
    result = json.dumps(
        {
            "action": "threads",
            "count": 0,
            "has_more": True,
            "next_token": "N" * _MAX_TOOL_RESULT_DISPLAY_CHARS,
            "status": "ok",
            "threads": [],
            "tool": "matrix_room",
        },
        sort_keys=True,
    )

    _text, trace = format_tool_combined("matrix_room", {"action": "threads"}, result)

    assert trace.result_preview is not None
    assert trace.result_preview == f"{result[: _MAX_TOOL_RESULT_DISPLAY_CHARS - 1]}…"
    assert trace.truncated is True
    assert '"truncated": true' not in trace.result_preview


def test_format_tool_combined_preserves_exact_limit_structured_result() -> None:
    """Exact-at-limit thread payloads should not be marked truncated."""
    result, thread_ids = _exact_limit_room_threads_result()

    _text, trace = format_tool_combined("matrix_room", {"action": "threads"}, result)

    assert trace.result_preview == result
    assert trace.truncated is False
    preview = json.loads(trace.result_preview)
    assert preview["threads"][0]["thread_id"] == thread_ids[0]
    assert not preview["threads"][0]["body_preview"].endswith("…")


def test_format_tool_combined_with_none_result() -> None:
    """Combined formatting should handle missing results."""
    text, trace = format_tool_combined("save_file", {}, None, tool_index=1)

    assert text == "🔧 `save_file` [1]"
    assert trace.type == "tool_call_completed"
    assert trace.tool_name == "save_file"
    assert trace.result_preview is None
    assert trace.truncated is False


def test_format_tool_combined_with_empty_string_result() -> None:
    """Combined formatting should treat empty results as no-result."""
    text, trace = format_tool_combined("save_file", {"file": "a.py"}, "", tool_index=1)

    assert text == "🔧 `save_file` [1]"
    assert trace.type == "tool_call_completed"
    assert trace.result_preview is None
    assert trace.truncated is False


@pytest.mark.parametrize(
    ("existing", "delta", "expected"),
    [
        ("Before", "After", "Before\n\nAfter"),
        ("Before\n", "After", "Before\n\nAfter"),
        ("Before\n\n\n", "After", "Before\n\n\nAfter"),
        ("Before\r\n", "After", "Before\r\n\nAfter"),
        ("Before\r\n\r\n", "After", "Before\r\n\r\nAfter"),
        ("Before\n\r\n", "After", "Before\n\r\nAfter"),
        ("Before\r", "After", "Before\r\n\nAfter"),
        ("Before", "\nAfter", "Before\n\nAfter"),
        ("Before", "\r\n\r\n\nAfter", "Before\n\nAfter"),
        ("Before", "\r\n", "Before"),
        ("", "\nAfter", "\nAfter"),
    ],
)
def test_separated_stream_text_starts_one_blank_line_below_the_text_before_it(
    existing: str,
    delta: str,
    expected: str,
) -> None:
    """A separated delta adds only the newlines a blank line still lacks, in place of the ones it opens with."""
    assert append_stream_text(existing, delta, separate=True) == expected


@pytest.mark.parametrize(
    ("existing", "expected"),
    [
        ("", "🔧 `read` [1] ⏳"),
        ("Doc", "Doc\n\n🔧 `read` [1] ⏳"),
        ("Doc\n\n", "Doc\n\n🔧 `read` [1] ⏳"),
        ("Doc\r\n", "Doc\r\n\n🔧 `read` [1] ⏳"),
        ("Doc\r\n\r\n", "Doc\r\n\r\n\n🔧 `read` [1] ⏳"),
        ("Doc\n\r\n", "Doc\n\r\n\n🔧 `read` [1] ⏳"),
    ],
)
def test_a_tool_marker_stands_below_an_lf_blank_line(existing: str, expected: str) -> None:
    """A CRLF blank line does not serve a marker: Matrix gets it as a v3 position only below an LF one."""
    assert append_stream_text(existing, "🔧 `read` [1] ⏳", marker=True) == expected


@pytest.mark.parametrize(
    "deltas",
    [
        ["🔧 `read` [1]", " is literal."],
        ["```\n🔧 `x` [1]", "\n```"],
        ["🔧 `x` [1]", "\n", "next"],
        ["🔧 `x` [1] ⏳\r\n", "\r\nnext"],
    ],
)
def test_stream_text_that_looks_like_a_marker_joins_as_any_other_text(deltas: list[str]) -> None:
    """Only a caller that appended a tool call separates the next delta; the look of the text before it never does."""
    text = ""
    for delta in deltas:
        text = append_stream_text(text, delta)

    assert text == "".join(deltas)


def test_complete_pending_tool_block_replaces_pending() -> None:
    """Should find a pending marker by id and mark it completed."""
    text = "hello\n\n🔧 `save_file` [1] ⏳\nworld"
    updated = complete_pending_tool_block(text, "save_file", tool_index=1)

    assert "🔧 `save_file` [1]\n" in updated
    assert "⏳" not in updated
    assert "world" in updated


def test_complete_pending_tool_block_skips_already_completed() -> None:
    """Should leave an already-completed marker unchanged."""
    text = "🔧 `save_file` [1]"
    assert complete_pending_tool_block(text, "save_file", tool_index=1) == text


def test_complete_pending_tool_block_noops_when_no_pending() -> None:
    """Should not synthesize a completed marker when no pending marker is found."""
    text = "some text"
    assert complete_pending_tool_block(text, "save_file", tool_index=3) == text


def test_complete_pending_tool_block_requires_tool_index() -> None:
    """V2 completion markers must be matched by index."""
    text = "some text"
    with pytest.raises(ValueError, match="tool_index"):
        complete_pending_tool_block(text, "save_file", tool_index=0)


def test_streaming_tool_tracker_records_hidden_pending_and_completion() -> None:
    """Hidden tool calls should still preserve pending and completed trace state."""
    tracker = StreamingToolTracker()
    visible_text, trace_entry = tracker.start(
        ToolExecution(tool_call_id="call-1", tool_name="save_file", tool_args={"file": "a.py"}).call,
    )

    assert visible_text
    assert len(tracker.pending_tools) == 1
    pending_tool = tracker.pending_tools[0]
    assert pending_tool.trace_entry == trace_entry

    matched_pending_tool, completed_trace = tracker.complete(
        ToolExecution(tool_call_id="call-1", tool_name="save_file", result="ok").call,
    )

    assert matched_pending_tool == pending_tool
    assert (completed_trace.tool_name, completed_trace.result_preview) == ("save_file", "ok")
    assert tracker.pending_tools == []
    assert len(tracker.completed_tools) == 1
    assert tracker.completed_tools[0].result_preview == "ok"


@pytest.mark.parametrize(
    ("track_hidden_tools", "live", "progress", "trace_count", "body"),
    [
        (False, False, False, 0, "Before. After."),
        (True, False, True, 1, "Before.\n\n After."),
        (False, True, True, 0, "Before.\n\n After."),
    ],
)
def test_stream_reducer_hidden_tool_policies(
    *,
    track_hidden_tools: bool,
    live: bool,
    progress: bool,
    trace_count: int,
    body: str,
) -> None:
    """Live hidden calls count as progress without introducing uncommitted trace entries."""
    presentation = CollectedStreamPresentation(show_tool_calls=False, track_hidden_tools=track_hidden_tools, live=live)
    call = ReportedCall("call-1", "read", {})
    presentation.apply_chunk(ToolStarted(call))
    assert presentation.has_progress() is progress
    presentation.apply_chunk(ToolCompleted(replace(call, result="read")))
    assert len(presentation.tool_trace) == trace_count

    presentation.apply_chunk("Before.")
    presentation.apply_chunk(ToolStarted(replace(call, tool_call_id="call-2")))
    presentation.apply_chunk(TextDelta(" After."))
    assert presentation.response_text == body


def test_streaming_tool_tracker_uses_the_member_for_name_fallback_matching() -> None:
    """A slot restored from a trace that kept no call ids matches by tool name, never across team and member slots."""
    member_trace = ToolTraceEntry(type="tool_call_started", tool_name="search", member_id="code")
    team_trace = ToolTraceEntry(type="tool_call_started", tool_name="search")
    tracker = StreamingToolTracker()
    tracker.restore_pending([team_trace, member_trace])

    matched_pending_tool, completed_trace = tracker.complete(
        ToolExecution(tool_call_id="call-search", tool_name="search", result="team result").call,
    )

    assert matched_pending_tool is not None
    assert matched_pending_tool.trace_entry is team_trace
    assert [pending.trace_entry for pending in tracker.pending_tools] == [member_trace]
    assert completed_trace.member_id is None


def test_streaming_tool_tracker_prefers_call_id_over_newest_same_named_tool() -> None:
    """Call IDs should keep same-named concurrent tools paired with their own completion."""
    tracker = StreamingToolTracker()
    tracker.start(ToolExecution(tool_call_id="first", tool_name="save_file", tool_args={"file": "a.py"}).call)
    first_pending_tool = tracker.pending_tools[0]
    tracker.start(ToolExecution(tool_call_id="second", tool_name="save_file", tool_args={"file": "b.py"}).call)

    matched_pending_tool, _completed_trace = tracker.complete(
        ToolExecution(tool_call_id="first", tool_name="save_file", result="saved a").call,
    )

    assert matched_pending_tool == first_pending_tool
    assert [pending.tool_call_id for pending in tracker.pending_tools] == ["second"]


def test_streaming_tool_tracker_scopes_reused_call_ids_to_team_members() -> None:
    """Independent member runs may reuse one provider call ID without sharing state."""
    tracker = StreamingToolTracker()
    tracker.start(
        ToolExecution(tool_call_id="call-1", tool_name="inspect", tool_args={"item": "first"}).call,
        member_id="first",
        tool_index=1,
    )
    tracker.start(
        ToolExecution(tool_call_id="call-1", tool_name="inspect", tool_args={"item": "second"}).call,
        member_id="second",
        tool_index=2,
    )

    matched_pending_tool, completed_trace = tracker.complete(
        ToolExecution(tool_call_id="call-1", tool_name="inspect", result="first done").call,
        member_id="first",
    )

    assert matched_pending_tool is not None
    assert matched_pending_tool.member_id == "first"
    assert matched_pending_tool.trace_entry.member_id == "first"
    assert completed_trace.member_id == "first"
    assert [(pending.member_id, pending.tool_call_id) for pending in tracker.pending_tools] == [
        ("second", "call-1"),
    ]


def test_streaming_tool_tracker_updates_visible_trace_slot() -> None:
    """Visible tool trace snapshots should be converted from started to completed in-place."""
    tracker = StreamingToolTracker()
    visible_trace: list[ToolTraceEntry] = []
    _tool_msg, trace_entry = tracker.start(
        ToolExecution(tool_call_id="call-save_file", tool_name="save_file", tool_args={"file": "a.py"}).call,
        tool_index=1,
    )
    assert trace_entry is not None
    visible_trace.append(trace_entry)

    pending_tool, completed_trace = tracker.complete(
        ToolExecution(tool_call_id="call-save_file", tool_name="save_file", result="ok").call,
    )

    assert pending_tool is not None
    assert tracker.update_visible_trace_entry(visible_trace, pending_tool, completed_trace) is True
    assert visible_trace == [
        ToolTraceEntry(
            type="tool_call_completed",
            tool_name="save_file",
            args_preview="file=a.py",
            result_preview="ok",
        ),
    ]


def test_streaming_tool_tracker_marks_a_visible_slot_its_failed_call_completes() -> None:
    """A visible slot a failed call completes is marked failed, as that call's completed trace is."""
    tracker = StreamingToolTracker()
    _tool_msg, trace_entry = tracker.start(
        ToolExecution(tool_call_id="call-fetch", tool_name="fetch", tool_args={"url": "https://example.com"}).call,
        tool_index=1,
    )
    assert trace_entry is not None
    visible_trace = [trace_entry]

    pending_tool, completed_trace = tracker.complete(
        ToolExecution(tool_call_id="call-fetch", tool_name="fetch", result="HTTP 500", is_error=True).call,
    )

    assert pending_tool is not None
    assert tracker.update_visible_trace_entry(visible_trace, pending_tool, completed_trace) is True
    assert completed_trace.is_error is True
    assert visible_trace[0].is_error is True


def test_a_tracked_calls_entries_carry_it_whole_and_serialize_only_its_previews() -> None:
    """A hidden CLI call's started slot and completion keep the call whole; the Matrix card and stored trace do not."""
    # Assembled at runtime so no literal secret sits in the repository.
    token = "sk-" + "proj" + "A1b2C3d4" * 5
    started = ReportedCall("call-read", "read_file", {"path": f"{token}/" + "x" * 300})
    finished = replace(started, result=f"key {token} " + "y" * 600)
    origin = ToolCallOrigin("bash-1", "files")
    tracker = StreamingToolTracker()
    _marker, visible = tracker.start(started, tool_index=1, origin=origin)
    assert visible is not None
    assert visible.call == started
    pending, completed = tracker.complete(finished, origin=origin)
    assert pending is not None
    assert tracker.update_visible_trace_entry([visible], pending, completed) is True

    assert (visible.call, completed.call) == (finished, finished)
    traced = [visible, completed]
    bare = [replace(entry, call=None) for entry in traced]
    card = json.dumps(build_tool_trace_content(traced))
    assert card == json.dumps(build_tool_trace_content(bare))
    assert token not in card
    assert json.dumps(serialize_tool_trace(traced, include_internal=True)) == json.dumps(
        serialize_tool_trace(bare, include_internal=True),
    )


def test_a_restored_trace_takes_each_call_its_run_stores_pairing_from_the_newest() -> None:
    """Restored entries carry the calls the paused run stores; an earlier run's entry under a reused id keeps none."""

    def entry(call_id: str | None) -> ToolTraceEntry:
        return ToolTraceEntry(type="tool_call_completed", tool_name="read", tool_call_id=call_id)

    tools = [
        ToolExecution(tool_call_id="call-0", tool_name="read", tool_args={"n": 1}, result="one"),
        ToolExecution(tool_call_id="call-0", tool_name="read", tool_args={"n": 2}, result="two"),
        ToolExecution(tool_call_id="call-1", tool_name="write", tool_args={"n": 3}),
    ]
    trace = [entry("call-0"), entry("call-0"), entry("call-0"), entry("call-1"), entry("call-9"), entry(None)]

    restored = with_stored_calls(trace, tools)

    assert [restored_entry.call for restored_entry in restored] == [
        None,
        tools[0].call,
        tools[1].call,
        tools[2].call,
        None,
        None,
    ]
    assert restored[1:4] == trace[1:4]


def test_build_tool_trace_content_preserves_all_events_for_v2_indexing() -> None:
    """V2 tool trace keeps all events so `[N] -> events[N-1]` remains valid."""
    entries = [ToolTraceEntry(type="tool_call_started", tool_name=f"tool_{i}") for i in range(125)]
    payload = build_tool_trace_content(entries)
    assert payload is not None
    trace = payload[_TOOL_TRACE_KEY]
    assert trace["version"] == 2
    assert len(trace["events"]) == 125
    assert "events_truncated" not in trace


def test_build_tool_trace_content_redacts_raw_trace_entries() -> None:
    """Trace metadata builder should redact entries even when caller supplied raw previews."""
    payload = build_tool_trace_content(
        [
            ToolTraceEntry(
                type="tool_call_completed",
                tool_name="call_api",
                args_preview="api_key=***…, token=plain-arg-secret",
                result_preview="token=plain-result-secret",
            ),
        ],
    )

    assert payload is not None
    event = payload[_TOOL_TRACE_KEY]["events"][0]
    assert event["args_preview"] == "api_key=***redacted***, token=***redacted***"
    assert event["result_preview"] == "token=***redacted***"


def test_format_tool_started_with_empty_args() -> None:
    """Tool start formatting should handle empty argument maps."""
    text, trace = _format_tool_started("save_file", {}, tool_index=1)
    assert text == "🔧 `save_file` [1] ⏳"
    assert trace.type == "tool_call_started"
    assert trace.tool_name == "save_file"
    assert trace.args_preview is None
    assert trace.truncated is False


def test_format_tool_started_preserves_argument_order() -> None:
    """Tool start formatting should preserve input argument ordering."""
    _text, trace = _format_tool_started(
        "save_file",
        {
            "file_name": "a.py",
            "contents": "print('x')",
        },
    )
    assert trace.args_preview == "file_name=a.py, contents=print('x')"


def test_format_tool_started_redacts_nested_secret_args() -> None:
    """Tool args stored in trace metadata should be redacted before Matrix delivery."""
    _text, trace = _format_tool_started(
        "call_api",
        {
            "headers": {"Authorization": "Bearer auth-secret"},
            "payload": [{"name": "OPENAI_API_KEY", "value": "plain-openai-secret"}],
        },
    )

    assert trace.args_preview is not None
    assert "auth-secret" not in trace.args_preview
    assert "plain-openai-secret" not in trace.args_preview
    assert "***redacted***" in trace.args_preview


def test_format_tool_started_redacts_top_level_key_value_secret_args() -> None:
    """Top-level label/value arg pairs should keep sibling context during redaction."""
    _text, trace = _format_tool_started(
        "set_env",
        {"name": "OPENAI_API_KEY", "value": "my-custom-key-format"},
    )

    assert trace.args_preview is not None
    assert "name=OPENAI_API_KEY" in trace.args_preview
    assert "my-custom-key-format" not in trace.args_preview
    assert "value=***redacted***" in trace.args_preview


def test_format_tool_started_survives_structured_redaction_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    """A failed argument redaction must not abort tool event formatting."""

    def raise_redaction_error(_value: str, **_kwargs: object) -> str:
        raise RuntimeError

    monkeypatch.setattr(redaction, "_redact_secret_assignments", raise_redaction_error)
    _text, trace = _format_tool_started(
        "run_shell",
        {"command": "password=hunter2"},
    )

    assert trace.args_preview == "[redaction failed]"


def test_serializing_a_trace_again_redacts_each_preview_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """Live frames serialize the whole trace every tick, so a preview already redacted is not redacted again."""
    redacted: list[str] = []
    redact = redaction._redact_sensitive_text_fail_closed

    def counting_redact(value: str, *, max_length: int | None) -> str:
        redacted.append(value)
        return redact(value, max_length=max_length)

    monkeypatch.setattr(redaction, "_redact_sensitive_text_fail_closed", counting_redact)
    trace = [
        ToolTraceEntry(
            type="tool_call_completed",
            tool_name="run_shell",
            args_preview="command=export API_KEY=hunter2-every-tick",
            result_preview="exported API_KEY for every tick",
        ),
    ]

    first = serialize_tool_trace(trace)
    second = serialize_tool_trace(trace)

    assert first == second
    assert "hunter2-every-tick" not in str(first[0]["args_preview"])
    assert len(redacted) == 2


def test_complete_pending_tool_block_roundtrip_with_marker_id() -> None:
    """Pending marker produced by format_tool_started should be completed in-place by id."""
    pending_text, _ = _format_tool_started(
        "save_file",
        {"file_name": "a.py", "contents": "print('hello')"},
        tool_index=5,
    )

    updated = complete_pending_tool_block(pending_text, "save_file", tool_index=5)

    assert "`save_file`" in updated
    assert "[5]" in updated
    assert "⏳" not in updated
    assert updated.count("🔧") == 1


def test_format_tool_started_collapses_newlines_in_args() -> None:
    """Tool args with newlines should be collapsed to spaces."""
    text, trace = _format_tool_started(
        "save_file",
        {"contents": "line1\nline2\nline3"},
    )

    assert "line1 line2 line3" not in text  # inline markers never include args
    assert trace.args_preview is not None
    assert "line1 line2 line3" in trace.args_preview
    assert "\n" not in trace.args_preview


def test_complete_pending_tool_block_roundtrip_with_multiline_args() -> None:
    """format_tool_started with multiline args -> complete_pending_tool_block should succeed."""
    pending_text, _ = _format_tool_started(
        "save_file",
        {"file": "test.py", "contents": "def foo():\n    return 42\n"},
        tool_index=1,
    )

    # The marker line should remain single-line.
    marker_line = next(line for line in pending_text.splitlines() if line.strip())
    assert "\n" not in marker_line

    # Completing should work and produce exactly one block
    updated = complete_pending_tool_block(pending_text, "save_file", tool_index=1)

    assert "⏳" not in updated
    assert updated.count("🔧") == 1


def test_format_tool_completed_event_formats_its_trace() -> None:
    """A completion's trace carries its tool, arguments, and result preview."""
    tool = ToolExecution(tool_call_id="call-run_shell", tool_name="run_shell", tool_args={"cmd": "pwd"}, result="/app")
    trace = format_tool_completed_event(tool.call)
    assert trace.type == "tool_call_completed"
    assert trace.tool_name == "run_shell"
    assert trace.args_preview == "cmd=pwd"
    assert trace.result_preview == "/app"


def test_durable_tool_trace_round_trip_keeps_internal_identity_private() -> None:
    """Restart state keeps exact call and member identity; Matrix clients see only the call's id."""
    trace = ToolTraceEntry(
        type="tool_call_started",
        tool_name="inspect",
        args_preview="path=report.txt",
        tool_call_id="call-1",
        member_id="general",
    )

    durable = serialize_tool_trace([trace], include_internal=True)
    public = build_tool_trace_content([trace])
    restored = deserialize_tool_trace(durable)

    assert durable == (
        {
            "type": "tool_call_started",
            "tool_name": "inspect",
            "args_preview": "path=report.txt",
            "tool_call_id": "call-1",
            "member_id": "general",
        },
    )
    assert public is not None
    public_event = public[_TOOL_TRACE_KEY]["events"][0]
    assert public_event == {
        "type": "tool_call_started",
        "tool_name": "inspect",
        "args_preview": "path=report.txt",
        "tool_call_id": "call-1",
    }
    assert restored[0].tool_call_id == "call-1"
    assert restored[0].member_id == "general"


def test_public_tool_trace_marks_only_a_completed_call_that_did_not_succeed() -> None:
    """Matrix clients read ``is_error``, which a call that worked or still runs never carries, and read it back."""
    failed = ToolTraceEntry(
        type="tool_call_completed",
        tool_name="schedule",
        result_preview="Missing when",
        is_error=True,
    )
    worked = ToolTraceEntry(type="tool_call_completed", tool_name="read_file", result_preview="notes")
    running = ToolTraceEntry(type="tool_call_started", tool_name="shell", is_error=True)

    payload = build_tool_trace_content([failed, worked, running])

    assert payload is not None
    events = payload[_TOOL_TRACE_KEY]["events"]
    assert events[0]["is_error"] is True
    assert "is_error" not in events[1]
    assert "is_error" not in events[2]
    assert [entry.is_error for entry in message_tool_trace(payload) or []] == [True, False, False]
    assert serialize_tool_trace([worked]) == (
        {"type": "tool_call_completed", "tool_name": "read_file", "result_preview": "notes"},
    )


@pytest.mark.parametrize(("scope_key", "member_id"), [("team", None), ("agent:code-review", "code-review")])
def test_a_trace_entry_stored_with_a_scope_key_reads_as_its_member(scope_key: str, member_id: str | None) -> None:
    """A reply record v2026.10.674 stored names a team slot as ``team`` or ``agent:<id>``; it reads as that member."""
    stored = {"type": "tool_call_started", "tool_name": "inspect", "tool_call_id": "call-1", "scope_key": scope_key}

    [restored] = deserialize_tool_trace([stored])

    assert restored.member_id == member_id
    assert "scope_key" not in serialize_tool_trace([restored], include_internal=True)[0]


def test_a_failed_calls_flag_reaches_restart_state_and_matrix_clients() -> None:
    """Restart state and Matrix clients both see which call failed, and an entry stored without it did not fail."""
    failed = ToolTraceEntry(
        type="tool_call_completed",
        tool_name="fetch",
        result_preview="HTTP 500",
        tool_call_id="call-1",
        is_error=True,
    )

    durable = serialize_tool_trace([failed], include_internal=True)
    public = build_tool_trace_content([failed])

    assert durable[0]["is_error"] is True
    assert public is not None
    assert public[_TOOL_TRACE_KEY]["events"][0]["is_error"] is True
    assert deserialize_tool_trace(durable)[0].is_error is True
    assert deserialize_tool_trace([{"type": "tool_call_completed", "tool_name": "fetch"}])[0].is_error is False


@pytest.mark.parametrize(
    "malformed",
    [
        {"type": "unknown", "tool_name": "inspect"},
        {"type": "tool_call_started", "tool_name": 7},
        {"type": "tool_call_started", "tool_name": "inspect", "tool_call_id": 7},
        {"type": "tool_call_started", "tool_name": "inspect", "member_id": []},
        {"type": "tool_call_started", "tool_name": "inspect", "member_id": ""},
        {"type": "tool_call_started", "tool_name": "inspect", "scope_key": []},
        {"type": "tool_call_started", "tool_name": "inspect", "scope_key": "member:general"},
        {"type": "tool_call_started", "tool_name": "inspect", "scope_key": "agent:"},
        {"type": "tool_call_completed", "tool_name": "inspect", "truncated": "yes"},
        {"type": "tool_call_completed", "tool_name": "inspect", "is_error": "yes"},
    ],
)
def test_durable_tool_trace_rejects_malformed_events(malformed: dict[str, object]) -> None:
    """Corrupt continuation metadata must fail closed instead of dropping an ordered slot."""
    with pytest.raises(RuntimeError, match="malformed event"):
        deserialize_tool_trace([malformed])


# --- markdown_to_html: v2 plain markers + unsupported tag escaping ---


def test_markdown_to_html_escapes_tool_tags() -> None:
    """Legacy <tool> tags should be escaped (no backward compatibility)."""
    html = markdown_to_html("<tool>save_file(file=a.py)\nok</tool>")
    assert "<tool>" not in html
    assert "</tool>" not in html
    assert "&lt;tool&gt;" in html
    assert "&lt;/tool&gt;" in html
    assert "save_file(file=a.py)" in html


def test_markdown_to_html_escapes_unknown_tags_including_tool() -> None:
    """Unknown raw tags are escaped while supported tags stay intact."""
    body = (
        "<tool>save_file(file=a.py)\nok</tool>\n<code>example</code>\n<search>\n<query>Mindroom docs</query>\n</search>"
    )
    html = markdown_to_html(body)
    assert "<tool>" not in html
    assert "&lt;tool&gt;" in html
    assert "&lt;/tool&gt;" in html
    assert "<code>example</code>" in html
    assert "<search>" not in html
    assert "<query>" not in html
    assert "&lt;search&gt;" in html
    assert "&lt;query&gt;" in html
    assert "&lt;/query&gt;" in html
    assert "&lt;/search&gt;" in html
    assert "Mindroom docs" in html


# --- Contract test: v2 marker pipeline (plain text -> markdown HTML) ---


def test_tool_lifecycle_produces_expected_html() -> None:
    """Full pipeline: started -> completed -> markdown_to_html emits plain marker text with code spans."""
    # 1. Two tool calls start (pending)
    text1, _ = _format_tool_started("save_file", {"file": "a.py"}, tool_index=1)
    text2, _ = _format_tool_started("run_shell", {"cmd": "pwd"}, tool_index=2)
    body = text1 + text2

    # 2. Both complete
    body = complete_pending_tool_block(body, "save_file", tool_index=1)
    body = complete_pending_tool_block(body, "run_shell", tool_index=2)

    # 3. Convert to HTML
    html = markdown_to_html(body)

    assert "<code>save_file</code>" in html
    assert "<code>run_shell</code>" in html
    assert "[1]" in html
    assert "[2]" in html
    assert "🔧" in html
    assert "⏳" not in html
    assert "<tool>" not in html


def test_markdown_to_html_plain_tool_marker_renders_code_span() -> None:
    """V2 plain-text markers should render as normal markdown with a code span."""
    html = markdown_to_html("\n\n🔧 `search_web` [1] ⏳\n")
    assert "<code>search_web</code>" in html
    assert "🔧" in html
    assert "⏳" in html


def test_visible_tool_marker_spacing_inserts_blank_line_before_following_content() -> None:
    """Visible tool markers should be isolated from immediately following markdown."""
    body = ensure_visible_tool_marker_spacing("🔧 `tool` [1]\n---\n## Recap\n")

    assert body == "🔧 `tool` [1]\n\n---\n## Recap\n"


def test_visible_tool_marker_spacing_preserves_existing_blank_line() -> None:
    """Already isolated visible tool markers should not gain extra blank lines."""
    body = ensure_visible_tool_marker_spacing("🔧 `tool` [1]\n\n---\n")

    assert body == "🔧 `tool` [1]\n\n---\n"


def test_tool_marker_thematic_break_and_heading_render_in_order() -> None:
    """A tool marker followed by a rule and ATX heading should render in order."""
    body = ensure_visible_tool_marker_spacing("🔧 `tool` [1]\n---\n## Recap\n")
    html = markdown_to_html(body)

    marker_index = html.index("<p>🔧 <code>tool</code> [1]</p>")
    hr_index = html.index("<hr>")
    heading_index = html.index("<h2>Recap</h2>")
    assert marker_index < hr_index < heading_index


def test_shell_handoff_survives_public_and_durable_trace_round_trips_without_an_execution_result() -> None:
    """The wire slot is static, keeps its index, and is never replayed as a success or as interrupted work."""
    fixture = json.loads(Path(__file__).with_name("fixtures").joinpath("nested-tool-handoff.json").read_text())
    job_id = fixture["running"]["job_id"]
    outer = ReportedCall("outer-shell", "shell", {"command": "mindroom-agent demo"})
    inner = ReportedCall("inner-call", "demo", {"message": "hello"})
    origin = ToolCallOrigin("outer-shell", "demo")
    presentation = CollectedStreamPresentation(show_tool_calls=True)
    for chunk in (
        ToolStarted(outer),
        ToolStarted(inner, origin),
        ToolCompleted(replace(inner, background_job_id=job_id), origin),
        ToolCompleted(outer),
    ):
        presentation.apply_chunk(chunk)
    trace = presentation.tool_trace
    assert build_tool_trace_content(trace) == {_TOOL_TRACE_KEY: fixture["trace"]}
    assert presentation.response_text.split()[-1] == "[2]"
    assert "⏳" not in presentation.response_text
    assert not presentation.tool_tracker.pending_tools
    assert [call.tool_call_id for call in presentation.tool_tracker.completed_tools] == [outer.tool_call_id]

    stored = serialize_tool_trace(trace, include_internal=True)
    restored = deserialize_tool_trace(stored)
    resumed = CollectedStreamPresentation(show_tool_calls=True, tool_trace=restored)
    assert serialize_tool_trace(resumed.tool_trace, include_internal=True) == stored
    assert not resumed.tool_tracker.pending_tools
    assert [call.tool_call_id for call in resumed.tool_tracker.completed_tools] == [outer.tool_call_id]

    replay = build_interrupted_replay_snapshot(
        user_message="Run a command",
        partial_text=None,
        completed_tools=restored,
        interrupted_tools=(),
        run_metadata=None,
    )
    assert replay.completed_tools == (restored[0],)
    assert not replay.interrupted_tools
    assert "demo" not in stopped_attempt_account(restored[1:], partial_text="")[1]
