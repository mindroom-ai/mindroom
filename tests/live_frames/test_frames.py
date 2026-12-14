"""Frame building pinned by the fixture MindRoom Chat's applier shares."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from mindroom.live_frames import frames
from mindroom.live_frames.frames import LiveDocs, ToolFitCache, fitted_tools, live_delta, live_frame, new_publisher_id
from mindroom.redaction import REDACTION_FAILED
from mindroom.tool_jobs.runtime import BackgroundJob, format_job_handle
from tests.tool_job_helpers import job_owner

_FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "live-frames-v1.json").read_text(encoding="utf-8"))


def _docs(data: dict[str, object]) -> LiveDocs:
    return LiveDocs(
        md=data["md"],
        reasoning=data["reasoning"],
        tools=tuple(data["tools"]),
        status=data["status"],
        activity=data["activity"],
        pending_mid_turn=tuple(data.get("pending_mid_turn", ())),
    )


@pytest.mark.parametrize("case", _FIXTURE["cases"], ids=[case["name"] for case in _FIXTURE["cases"]])
def test_frames_match_the_shared_fixture(case: dict[str, object]) -> None:
    """The builder produces exactly the frames the client's applier is tested against."""
    expected = case["frame"]
    after = _docs(case["after"])
    if "snapshot" in expected:
        frame = live_frame(
            reply_event_id=expected["reply"],
            publisher_id=expected["sid"],
            seq=expected["seq"],
            snapshot=after,
        )
    else:
        frame = live_frame(
            reply_event_id=expected["reply"],
            publisher_id=expected["sid"],
            seq=expected["seq"],
            delta=live_delta(_docs(case["before"]), after),
        )
    assert frame == expected


def test_splice_counts_utf16_units_and_never_splits_a_surrogate_pair() -> None:
    """Replacing one astral character with another deletes and inserts both of its code units."""
    before = LiveDocs(md="a😀b", reasoning="", tools=(), status="streaming", activity="")
    assert live_delta(before, replace(before, md="a😁b")) == {"md": {"at": 1, "del": 2, "ins": "😁", "len": 4}}
    assert live_delta(before, before) == {}


def test_live_delta_carries_segments_only_when_they_change() -> None:
    """Reasoning segments ride in a delta whole, and only in the delta that changes them."""
    before = LiveDocs(
        md="",
        reasoning="a",
        tools=(),
        status="streaming",
        activity="",
        segments=({"start": 0, "after_tool": 0},),
    )
    assert "segments" not in live_delta(before, replace(before, reasoning="ab"))
    after = replace(before, reasoning="a\n\nb", segments=(*before.segments, {"start": 3, "after_tool": 1}))
    assert live_delta(before, after)["segments"] == [dict(segment) for segment in after.segments]
    assert after.to_json()["segments"] == [{"start": 0, "after_tool": 0}, {"start": 3, "after_tool": 1}]


def test_publisher_ids_order_by_start_time() -> None:
    """A later publisher's id sorts after an earlier one's, which is how clients order publisher generations."""
    first = new_publisher_id()
    second = new_publisher_id()
    assert len(first.split("-")[0]) == 13
    assert first.split("-")[0] <= second.split("-")[0]


def test_live_frames_carry_compactions_in_snapshot_and_delta() -> None:
    """A snapshot carries the compaction entries; a delta carries the whole list, and only when it changed."""
    running = {"id": "c1", "phase": "mid_turn", "after_tool": 2, "status": "running"}
    before = LiveDocs(md="a", reasoning="", tools=(), status="streaming", activity="", compactions=(running,))
    assert before.to_json()["compactions"] == [running]

    assert "compactions" not in live_delta(before, replace(before, md="ab"))
    finished = {**running, "status": "success", "after_tokens": 4_000}
    after = replace(before, compactions=(finished,))
    assert live_delta(before, after) == {"compactions": [finished]}


def test_live_frames_carry_pending_mid_turn_additions_flips_and_clears() -> None:
    """Empty snapshots keep the old shape; deltas replace the list, even when clearing it."""
    empty = LiveDocs(md="", reasoning="", tools=(), status="streaming", activity="")
    queued = {"event_id": "$next", "state": "queued"}
    steering = {**queued, "state": "steering"}
    before = replace(empty, pending_mid_turn=(queued,))
    after = replace(before, pending_mid_turn=(steering,))

    assert "pending_mid_turn" not in empty.to_json()
    assert before.to_json()["pending_mid_turn"] == [queued]
    assert live_delta(empty, before) == {"pending_mid_turn": [queued]}
    assert live_delta(before, after) == {"pending_mid_turn": [steering]}
    assert live_delta(after, empty) == {"pending_mid_turn": []}
    assert live_delta(after, after) == {}


def test_fitted_tools_cut_long_previews_and_leave_the_oldest_bare() -> None:
    """Frames cut each preview to the cap, drop the oldest entries' previews, and mark only the entries they changed."""
    short = {"type": "tool_call_completed", "tool_name": "a", "args_preview": "x", "result_preview": "ok"}
    long = {"type": "tool_call_completed", "tool_name": "b", "args_preview": "y" * 1200, "truncated": True}
    running = {"type": "tool_call_started", "tool_name": "c", "args_preview": "z" * 300, "progress": "step"}
    tools = (short, long, running)

    assert fitted_tools(tools, bare=0) == (
        short,
        {
            "type": "tool_call_completed",
            "tool_name": "b",
            "args_preview": "y" * 199 + "…",
            "truncated": True,
            "clipped": True,
        },
        {
            "type": "tool_call_started",
            "tool_name": "c",
            "args_preview": "z" * 199 + "…",
            "progress": "step",
            "clipped": True,
        },
    )
    assert fitted_tools(tools, bare=2)[:2] == (
        {"type": "tool_call_completed", "tool_name": "a", "clipped": True},
        {"type": "tool_call_completed", "tool_name": "b", "truncated": True, "clipped": True},
    )
    # An entry without previews has nothing to lose.
    bare = {"type": "tool_call_started", "tool_name": "d"}
    assert fitted_tools((bare,), bare=1) == (bare,)


def test_a_job_handle_result_keeps_its_handle_in_frames() -> None:
    """Chat reads a background job's status from the result, so a cut or bare entry keeps the handle."""
    handle = {"job_id": "j" * 64, "tool": "mindroom_dev", "status": "waiting", "summary": "s" * 300}
    entry = {"type": "tool_call_started", "tool_name": "run_subagent", "result_preview": json.dumps(handle)}
    minimal = {"job_id": "j" * 64, "tool": "mindroom_dev", "status": "waiting"}

    cut, bare = fitted_tools((entry, entry), bare=1)

    assert json.loads(cut["result_preview"]) == minimal
    assert json.loads(bare["result_preview"]) == minimal
    assert cut["clipped"] is True
    short = {**entry, "result_preview": json.dumps({**minimal, "summary": None})}
    assert fitted_tools((short,), bare=0) == (short,)
    (short_bare,) = fitted_tools((short,), bare=1)
    assert json.loads(short_bare["result_preview"]) == minimal


@pytest.mark.parametrize("custom_note", [False, True], ids=["generated", "tool-authored"])
def test_running_job_handle_keeps_progress_when_only_wait_guidance_needs_cutting(custom_note: bool) -> None:
    """A cut entry drops only generated guidance; a bare entry drops progress too."""
    job = BackgroundJob(
        "0123456789abcdef",
        job_owner(),
        "run_shell_command",
        depth=0,
        progress="Downloading package 2 of 3",
    )
    handle = json.loads(format_job_handle(job, wait_guidance=True))
    if custom_note:
        handle["note"] += " The package manager verifies checksums next."
    raw = json.dumps(handle)
    assert len(raw) > 200
    tools = ({"type": "tool_call_completed", "tool_name": job.tool_name, "result_preview": raw},)
    minimal = {"job_id": job.job_id, "tool": job.tool_name, "status": "running"}

    cache = ToolFitCache()
    (cut,) = fitted_tools(tools, bare=0, cache=cache)
    (bare,) = fitted_tools(tools, bare=1, cache=cache)

    preview = cut["result_preview"]
    assert isinstance(preview, str)
    assert len(preview) <= 200
    assert json.loads(preview) == (minimal if custom_note else json.loads(format_job_handle(job)))
    assert cut["clipped"] is True
    assert json.loads(bare["result_preview"]) == minimal


@pytest.mark.parametrize("service", [True, False, "true"])
def test_compact_job_handles_keep_only_true_service_flags(service: object) -> None:
    """Both frame fitting and recovery from a truncated result preserve the optional service marker."""
    minimal = {"job_id": "j1", "tool": "run_shell_command", "status": "running"}
    raw = json.dumps({**minimal, "service": service, "note": "n" * 300})
    entry = {"type": "tool_call_completed", "tool_name": "run_shell_command", "result_preview": raw}
    expected = {**minimal, "service": True} if service is True else minimal

    bare, cut = fitted_tools((entry, entry), bare=1)

    assert json.loads(bare["result_preview"]) == expected
    assert json.loads(cut["result_preview"]) == expected
    assert frames.recover_job_handle(raw[:199] + "…", raw) == json.dumps(expected)


def test_recover_job_handle_does_not_cache_results(monkeypatch: pytest.MonkeyPatch) -> None:
    """Recovery never retains unredacted tool results in the frame cache."""
    frames._parse_job_handle.cache_clear()
    try:
        currsize = frames._parse_job_handle.cache_info().currsize
        saved = '{"summary"…'
        assert frames.recover_job_handle(saved, '{"summary": "ordinary output"}') is None
        minimal = {"job_id": "j1", "tool": "réindex", "status": "running"}
        raw = json.dumps({"summary": "job details", **minimal}).replace('"job_id"', r'"job_\u0069d"')
        assert frames.recover_job_handle(saved, raw) == json.dumps(minimal, ensure_ascii=False)
        failed = {**minimal, "status": REDACTION_FAILED}
        monkeypatch.setattr(frames, "redact_sensitive_data", lambda _: failed)
        assert frames.recover_job_handle(saved, raw) is None
        assert frames._parse_job_handle.cache_info().currsize == currsize
    finally:
        frames._parse_job_handle.cache_clear()


def test_a_bare_entry_is_never_bigger_than_its_cut_form() -> None:
    """A minimal job handle in another key order stays as it is when its entry goes bare, so frames only shrink."""
    result = json.dumps({"job_id": "j1", "status": "waiting", "tool": "mindroom_dev"})
    entry = {"type": "tool_call_completed", "tool_name": "run_subagent", "result_preview": result}
    sizes = [
        len(json.dumps(fitted_tools((entry, entry, entry), bare=bare), separators=(",", ":"))) for bare in range(4)
    ]
    assert sizes == sorted(sizes, reverse=True)
    assert fitted_tools((entry,), bare=1) == (entry,)


def test_a_bare_entry_compares_by_compact_size() -> None:
    """Frames go out as compact JSON, so a bare form that saves bytes there is taken even when spaced JSON ties."""
    result = json.dumps({"job_id": "j1", "tool": "sync", "status": "running", "label": None})
    entry = {"type": "tool_call_completed", "tool_name": "read_status", "result_preview": result}
    (bare,) = fitted_tools((entry,), bare=1)
    assert json.loads(bare["result_preview"]) == {"job_id": "j1", "tool": "sync", "status": "running"}


def test_fitted_tools_preserve_started_at_when_clipped_and_bare() -> None:
    """Frame fitting keeps `started_at` on running entries in both clipped and bare forms."""
    running = {
        "type": "tool_call_started",
        "tool_name": "bash",
        "args_preview": "command=" + "x" * 300,
        "started_at": 1762790001.25,
    }
    (clipped,) = fitted_tools((running,), bare=0)
    (bare,) = fitted_tools((running,), bare=1)
    assert clipped == {
        "type": "tool_call_started",
        "tool_name": "bash",
        "args_preview": ("command=" + "x" * 300)[:199] + "…",
        "started_at": 1762790001.25,
        "clipped": True,
    }
    assert bare == {
        "type": "tool_call_started",
        "tool_name": "bash",
        "started_at": 1762790001.25,
        "clipped": True,
    }
