"""The raw Matrix live-test helpers recognize both formats of approval cards."""

from __future__ import annotations

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from typing import Any
from unittest.mock import Mock

from mindroom.matrix.message_builder import build_matrix_edit_content
from mindroom.matrix_content_keys import TOOL_APPROVAL_CONTENT_KEY
from tests.polls.conftest import wire_event
from tests.workflow_live import approval_restart


def test_live_helpers_list_card_originals_with_latest_status() -> None:
    """Both helpers find old and new cards, fold the new edit, and ignore ordinary notices."""
    card = {"arguments": {"path": "sample.txt"}, "status": "pending"}
    notice = {"msgtype": "m.notice", "body": "Approval required", **card}
    marked = {**notice, TOOL_APPROVAL_CONTENT_KEY: True}
    edit = wire_event(
        "$edit",
        build_matrix_edit_content("$new", {**marked, "body": "Approved", "status": "approved"}),
        event_type="m.room.message",
    )
    events = [
        edit,
        wire_event("$ordinary", notice, event_type="m.room.message"),
        wire_event("$new", marked, event_type="m.room.message"),
        wire_event("$pending", marked, event_type="m.room.message"),
        wire_event("$legacy", card, event_type=TOOL_APPROVAL_CONTENT_KEY),
    ]

    def matrix(path: str) -> dict[str, Any]:
        if "/relations/" in path:
            return {"chunk": [edit] if "/%24new/" in path else []}
        return {"chunk": events}

    deployment = Mock(live={"lobby": {"roomId": "!test:example.org"}}, matrix=matrix)
    expected = {"$legacy": "pending", "$new": "approved", "$pending": "pending"}
    assert approval_restart._cards(deployment, "sample.txt") == expected

    script_path = Path(__file__).resolve().parents[1] / ".claude/skills/live-test/scripts/approval_cards.py"
    spec = spec_from_file_location("approval_cards_script", script_path)
    assert spec is not None
    assert spec.loader is not None
    script = module_from_spec(spec)
    spec.loader.exec_module(script)
    script._matrix = lambda _method, path: matrix(path)
    assert {row["event_id"]: row["status"] for row in script.cards("!test:example.org", 10)} == expected
