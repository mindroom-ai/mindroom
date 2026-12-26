"""Regression coverage for the generated MindRoom Chat UI wire contract."""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from mindroom.custom_tools import chat_ui
from mindroom.custom_tools.chat_ui import ChatUITools
from mindroom.custom_tools.ui_destinations import validate_ui_destination
from tests.chat_ui_contract_fixture import build_chat_ui_contract, serialize_chat_ui_contract

if TYPE_CHECKING:
    from mindroom.custom_tools.ui_destinations import ValidatedDestination


def _assert_canvas_presentation(case: dict[str, object]) -> None:
    """Only the inline and page preview cases set non-default presentation metadata."""
    case_id = case["id"]
    metadata = case["event"]["content"]["io.mindroom.ui_action"]
    if case_id.endswith("/show_canvas/page"):
        assert metadata["inline"] is True
        assert metadata["canvas"]["raw"] is True
        assert metadata["canvas"]["width"] == 1440
        assert metadata["canvas"]["libraries"] == ["chartjs", "katex"]
        assert "replacement" not in case
        return
    if case_id.endswith("/show_canvas/inline"):
        assert metadata["inline"] is True
        assert case["replacement"]["content"]["m.new_content"]["io.mindroom.ui_action"]["inline"] is True
    else:
        assert "inline" not in metadata
    assert "raw" not in metadata.get("canvas", {})
    assert "width" not in metadata.get("canvas", {})
    assert "libraries" not in metadata.get("canvas", {})


def _assert_destination_notice(case: dict[str, object]) -> None:
    if "/open_ui/" not in case["id"]:
        return
    content = case["event"]["content"]
    metadata = content["io.mindroom.ui_action"]
    assert content["msgtype"] == "m.notice"
    assert content["body"]
    assert metadata["action"] == "open_destination"
    assert metadata["destination"] == case["id"].split("/", 2)[2]


@pytest.mark.asyncio
async def test_contract_exports_every_action_for_room_and_thread_scope(tmp_path: Path) -> None:
    """Dropping an action, Settings destination, or scope must break the exported contract."""
    contract = await build_chat_ui_contract(tmp_path, include_destinations=True)
    cases = contract["cases"]
    expected_case_ids = {
        f"{scope}/{case}"
        for scope in ("thread", "room")
        for case in (
            "open_settings/general",
            "open_settings/account",
            "open_settings/notifications",
            "open_settings/devices",
            "open_settings/emojis-stickers",
            "open_settings/developer",
            "open_settings/about",
            "open_settings/privacy",
            "open_panel/members",
            "open_panel/computer",
            "open_ui/settings/notifications",
            "open_ui/settings/appearance",
            "open_ui/connections/models",
            "open_ui/connections/agents",
            "open_ui/page/usage",
            "open_ui/room/settings/mindroom",
            "open_ui/room/dialog/triggers",
            "open_ui/room/panel/plugin/example-plugin/inspector",
            "open_ui/page/plugin/example-plugin/reports",
            "show_canvas",
            "show_canvas/update",
            "show_canvas/document",
            "show_canvas/shared",
            "show_canvas/inline",
            "show_canvas/page",
        )
    }

    assert contract["version"] == 1
    assert contract["viewer_id"] == "@alice:localhost"
    assert contract["room_id"] == "!room:localhost"
    assert {case["id"] for case in cases} == expected_case_ids
    assert len(cases) == len(expected_case_ids)
    assert all(case["event"]["sender"] == "@mindroom_researcher:localhost" for case in cases)

    for case in cases:
        _assert_destination_notice(case)
        if case["id"].endswith("/open_panel/members"):
            assert case["event"]["content"]["body"] == "Open the Members panel in MindRoom Chat."
        if case["id"].endswith("/open_settings/privacy"):
            assert case["event"]["content"]["io.mindroom.ui_action"]["section"] == "devices"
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
        _assert_canvas_presentation(case)
        if case["id"].endswith("/show_canvas/update"):
            replacement = case["replacement"]["content"]
            assert replacement["m.relates_to"] == {"rel_type": "m.replace", "event_id": case["event"]["event_id"]}
            new_metadata = replacement["m.new_content"]["io.mindroom.ui_action"]
            # Chat accepts an edit only when every authority field equals the original request's.
            assert {key: value for key, value in new_metadata.items() if key != "canvas"} == {
                key: value for key, value in metadata.items() if key != "canvas"
            }
            assert "Seats chosen" in new_metadata["canvas"]["html"]


@pytest.mark.asyncio
async def test_legacy_members_notice_does_not_use_the_catalog_label(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A new discovery label must not change the fixture used by older Chat checkouts."""

    def with_relabelled_members(destination: str, params: dict[str, str] | None = None) -> ValidatedDestination:
        result = validate_ui_destination(destination, params)
        return replace(result, title="Room members") if destination == "room/panel/members" else result

    monkeypatch.setattr(chat_ui, "validate_ui_destination", with_relabelled_members)
    contract = await build_chat_ui_contract(tmp_path)
    case = next(item for item in contract["cases"] if item["id"] == "room/open_panel/members")
    assert case["event"]["content"]["body"] == "Open the Members panel in MindRoom Chat."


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
@pytest.mark.parametrize("include_destinations", [False, True])
async def test_contract_serialization_is_deterministic_and_formatter_compatible(
    tmp_path: Path,
    *,
    include_destinations: bool,
) -> None:
    """Independent exports must produce the same canonical pretty-printed JSON bytes."""
    first = serialize_chat_ui_contract(
        await build_chat_ui_contract(tmp_path / "first", include_destinations=include_destinations),
    )
    second = serialize_chat_ui_contract(
        await build_chat_ui_contract(tmp_path / "second", include_destinations=include_destinations),
    )

    assert first == second
    assert first.endswith("\n")
    assert json.dumps(json.loads(first), indent=2, sort_keys=True) + "\n" == first


@pytest.mark.parametrize(("flags", "case_count"), [((), 30), (("--include-destinations",), 50)])
def test_contract_cli_exports_without_test_dependencies(flags: tuple[str, ...], case_count: int) -> None:
    """The Chat workflow uses a no-dev environment to run this module as a CLI."""
    result = subprocess.run(
        [sys.executable, "-X", "importtime", "-m", "tests.chat_ui_contract_fixture", *flags, "--output", "-"],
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
    assert len(contract["cases"]) == case_count
    assert any("/open_ui/" in case["id"] for case in contract["cases"]) is bool(flags)
    assert result.stdout == serialize_chat_ui_contract(contract)
