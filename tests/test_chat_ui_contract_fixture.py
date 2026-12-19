"""Regression coverage for the generated MindRoom Chat UI wire contract."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import get_args, get_type_hints

import pytest

from mindroom.custom_tools.chat_ui import ChatUITools
from tests.chat_ui_contract_fixture import build_chat_ui_contract, serialize_chat_ui_contract


def _assert_page_preview(case: dict[str, object]) -> None:
    """A page preview reaches the client as first shown: inline, raw, at its own width."""
    metadata = case["event"]["content"]["io.mindroom.ui_action"]
    assert metadata["inline"] is True
    assert metadata["canvas"]["raw"] is True
    assert metadata["canvas"]["width"] == 1440
    assert metadata["canvas"]["libraries"] == ["chartjs", "katex"]
    assert "replacement" not in case


def _assert_anchored_canvas(case: dict[str, object]) -> None:
    """The original notice and reply agree, and the model's link is one HTML paragraph."""
    metadata = case["event"]["content"]["io.mindroom.ui_action"]
    reply = case["reply"]
    assert reply["sender"] == case["event"]["sender"]
    assert reply["content"]["io.mindroom.reply_id"] == metadata["reply_id"] == "0123456789abcdef0123456789abcdef"
    assert "reply_id" not in metadata["canvas"]
    href = "https://matrix.to/#/%21room%3Alocalhost/%24chat-ui-contract-thread-show_canvas-anchored"
    assert case["place"] == f"[Canvas: Choose a plan]({href})"
    assert reply["content"]["formatted_body"].splitlines() == [
        "<p>Choose a plan.</p>",
        f'<p><a href="{href}">Canvas: Choose a plan</a></p>',
        "<p>Then review your selection.</p>",
    ]


@pytest.mark.asyncio
async def test_contract_exports_every_action_for_room_and_thread_scope(tmp_path: Path) -> None:
    """Dropping an action, Settings destination, or scope must break the exported contract."""
    contract = await build_chat_ui_contract(tmp_path)
    cases = contract["cases"]
    expected_case_ids = {
        f"{scope}/{case}"
        for scope in ("thread", "room")
        for case in (
            *(f"open_settings/{section}" for section in get_args(get_type_hints(ChatUITools.open_settings)["section"])),
            *(f"open_panel/{panel}" for panel in get_args(get_type_hints(ChatUITools.open_panel)["panel"])),
            "show_canvas",
            "show_canvas/update",
            "show_canvas/document",
            "show_canvas/shared",
            "show_canvas/inline",
            "show_canvas/page",
        )
    }

    expected_case_ids.add("thread/show_canvas/anchored")

    assert contract["version"] == 1
    assert contract["viewer_id"] == "@alice:localhost"
    assert contract["room_id"] == "!room:localhost"
    assert {case["id"] for case in cases} == expected_case_ids
    assert len(cases) == len(expected_case_ids)
    _assert_anchored_canvas(next(case for case in cases if case["id"] == "thread/show_canvas/anchored"))
    assert all(case["event"]["sender"] == "@mindroom_researcher:localhost" for case in cases)

    for case in cases:
        content = case["event"]["content"]
        metadata = content["io.mindroom.ui_action"]
        if case["id"].startswith("thread/"):
            assert metadata["thread_id"] == "$thread"
            assert content["m.relates_to"]["rel_type"] == "m.thread"
            assert content["m.relates_to"]["event_id"] == "$thread"
        else:
            assert metadata["thread_id"] is None
            assert "m.relates_to" not in content
        if case["id"].endswith("/show_canvas"):
            assert metadata["canvas"]["title"] == "Choose a plan"
            assert "<form" in metadata["canvas"]["html"]
        if case["id"].endswith("/show_canvas/document"):
            assert metadata["canvas"]["document"]["url"] == "mxc://localhost/canvas-document"
            assert metadata["canvas"]["document"]["mimetype"] == "text/html"
            assert "html" not in metadata["canvas"]
        if case["id"].endswith("/show_canvas/shared"):
            assert metadata["share_state"] is True
            assert case["replacement"]["content"]["m.new_content"]["io.mindroom.ui_action"]["share_state"] is True
        else:
            assert "share_state" not in metadata
        if case["id"].endswith(("/show_canvas/inline", "/show_canvas/anchored")):
            assert metadata["inline"] is True
            assert case["replacement"]["content"]["m.new_content"]["io.mindroom.ui_action"]["inline"] is True
        elif not case["id"].endswith("/show_canvas/page"):
            assert "inline" not in metadata
        if case["id"].endswith("/show_canvas/page"):
            _assert_page_preview(case)
        else:
            assert "raw" not in metadata.get("canvas", {})
            assert "width" not in metadata.get("canvas", {})
            assert "libraries" not in metadata.get("canvas", {})
        if case["id"].endswith(("/show_canvas/update", "/show_canvas/anchored")):
            replacement = case["replacement"]["content"]
            assert replacement["m.relates_to"] == {"rel_type": "m.replace", "event_id": case["event"]["event_id"]}
            new_metadata = replacement["m.new_content"]["io.mindroom.ui_action"]
            # Chat accepts an edit only when every authority field equals the original request's.
            assert {key: value for key, value in new_metadata.items() if key != "canvas"} == {
                key: value for key, value in metadata.items() if key != "canvas"
            }
            assert "Seats chosen" in new_metadata["canvas"]["html"]


@pytest.mark.asyncio
async def test_contract_rejects_unmapped_registered_action(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Adding a public tool must require a corresponding client contract case."""
    original_init = ChatUITools.__init__

    def init_with_new_action(self: ChatUITools, **kwargs: object) -> None:
        original_init(self, **kwargs)  # type: ignore[arg-type]
        self.functions["new_action"] = self.open_panel

    monkeypatch.setattr(ChatUITools, "__init__", init_with_new_action)

    with pytest.raises(RuntimeError, match="new_action"):
        await build_chat_ui_contract(tmp_path)


@pytest.mark.asyncio
async def test_contract_serialization_is_deterministic_and_formatter_compatible(tmp_path: Path) -> None:
    """Independent exports must produce the same canonical pretty-printed JSON bytes."""
    first = serialize_chat_ui_contract(await build_chat_ui_contract(tmp_path / "first"))
    second = serialize_chat_ui_contract(await build_chat_ui_contract(tmp_path / "second"))

    assert first == second
    assert first.endswith("\n")
    assert json.dumps(json.loads(first), indent=2, sort_keys=True) + "\n" == first


def test_contract_cli_exports_without_test_dependencies() -> None:
    """The Chat workflow uses a no-dev environment to run this module as a CLI."""
    result = subprocess.run(
        [sys.executable, "-X", "importtime", "-m", "tests.chat_ui_contract_fixture", "--output", "-"],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )

    assert result.returncode == 0, result.stderr[-3000:]
    imports = {
        line.rsplit("|", 1)[-1].strip() for line in result.stderr.splitlines() if line.startswith("import time:")
    }
    assert not imports & {"aioresponses", "pytest", "pytest_asyncio", "tests.conftest"}
    contract = json.loads(result.stdout)
    assert contract["cases"]
    assert result.stdout == serialize_chat_ui_contract(contract)
