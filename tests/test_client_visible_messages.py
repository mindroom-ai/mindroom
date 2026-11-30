"""Tests for wire edits shared by root classification and preview reads."""

from unittest.mock import Mock

import nio

from mindroom.matrix.client_visible_messages import decrypt_bundled_replacement


def test_decrypt_bundled_replacement_ignores_redacted_and_wrong_room_edits() -> None:
    """Neither a redacted candidate nor a same-sender edit from another room can replace the root."""
    client = Mock(spec=nio.AsyncClient)
    sender, room_id, root = "@alice:example.org", "!room:example.org", "$root"
    edit = {
        "type": "m.room.message",
        "sender": sender,
        "room_id": room_id,
        "content": {
            "m.relates_to": {"rel_type": "m.replace", "event_id": root},
            "m.new_content": {"msgtype": "m.text", "body": "Visible edit"},
        },
    }
    bundle = {
        **edit,
        "latest_event": {**edit, "unsigned": {"redacted_because": {}}},
        "event": {**edit, "room_id": "!different:example.org"},
    }
    source = {"unsigned": {"m.relations": {"m.replace": bundle}}}
    assert decrypt_bundled_replacement(client, source, sender=sender, event_id=root, room_id=room_id) == (bundle, False)
