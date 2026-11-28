"""Private subagent updates and explicitly handed-off artifacts."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import TYPE_CHECKING

import pytest

from mindroom.custom_tools.attachments import AttachmentTools
from mindroom.custom_tools.subagent_parent import SubagentParentTools
from mindroom.delegation.direct import run_direct_child_turn
from mindroom.delegation.lifecycle import child_tool_runtime_context
from mindroom.tool_system.runtime_context import tool_runtime_context
from tests.delegation_helpers import _runtime_paths, turn_tool_context
from tests.test_background_delegation import _prepared_child

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.delegation.state import DelegationChild

from mindroom.delegation.parent_updates import (
    MAX_RETAINED_UPDATES,
    ParentChannelState,
    parse_parent_channel,
    record_parent_update,
    serialize_parent_channel,
    undelivered_updates,
)


def test_updates_do_not_hide_an_unread_blocker() -> None:
    """Routine updates are pruned before a blocker, without dropping artifact grants."""
    state, blocker = record_parent_update(
        ParentChannelState(),
        message="Authorization: Bearer secret-token-123",
        attachment_ids=["att_example", "att_example"],
        kind="blocker",
        created_at="2026-11-28T00:00:00+00:00",
    )
    assert "secret-token-123" not in blocker.message
    for i in range(MAX_RETAINED_UPDATES + 2):
        state, _ = record_parent_update(
            state,
            message=f"Progress {i}",
            attachment_ids=[],
            kind="update",
            created_at=blocker.created_at,
        )
    assert len(state.updates) == MAX_RETAINED_UPDATES
    assert undelivered_updates(state)[0] == blocker
    assert state.attachment_ids == blocker.attachment_ids == ("att_example",)
    assert parse_parent_channel(json.loads(json.dumps(serialize_parent_channel(state)))) == state
    assert state.next_seq == MAX_RETAINED_UPDATES + 4


@pytest.mark.asyncio
async def test_inline_handoff_is_explicit(tmp_path: Path) -> None:
    """Only a notified artifact, not every registration, comes back to the caller."""
    paths = _runtime_paths(tmp_path)
    config, owner, child = _prepared_child(paths)
    parent = replace(turn_tool_context(config, paths, owner), storage_path=tmp_path)
    attachment = AttachmentTools(tool_output_workspace_root=tmp_path)
    ids = []
    for name in ("private.txt", "report.txt"):
        (tmp_path / name).write_text(name)

    async def child_body(turn: DelegationChild, **_kwargs: object) -> str:
        context = child_tool_runtime_context(parent, turn, config=config)
        with tool_runtime_context(context):
            toolkit = SubagentParentTools.build(enabled=True)
            assert toolkit is not None
            assert not toolkit.matches_caller(owner)
            assert "Provide a message" in await toolkit.notify_parent()
            context.runtime_attachment_ids.append("att_missing")
            assert "must be available" in await toolkit.notify_parent(attachment_ids=["att_missing"])
            for name in ("private.txt", "report.txt"):
                registered = await attachment.attachment(action="register", path=name)
                assert isinstance(registered, str)
                payload = json.loads(registered)
                assert payload["status"] == "ok", payload
                ids.append(payload["attachment_id"])
            receipt = json.loads(await toolkit.notify_parent("See report", attachment_ids=[ids[1]]))
            assert receipt["delivery"] == "on_return"
            assert parent.runtime_attachment_ids == []
        return "Final answer"

    with tool_runtime_context(parent):
        assert SubagentParentTools.build(enabled=True) is None
        result = await run_direct_child_turn(
            child,
            owner=owner,
            parent_run_id=None,
            config=config,
            runtime_paths=paths,
            refresh_scheduler=None,
            run_child=child_body,
        )
    assert parent.runtime_attachment_ids == ids[1:]
    assert "See report" in result.text
    assert ids[1] in result.text
    assert ids[0] not in result.text
