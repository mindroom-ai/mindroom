"""Tests for typed ingress payload metadata."""

from __future__ import annotations

from typing import TYPE_CHECKING

import nio
import pytest

from mindroom.config.main import Config
from mindroom.constants import ORIGINAL_SENDER_KEY, SKIP_MENTIONS_KEY
from mindroom.dispatch_handoff import payload_metadata_from_source
from mindroom.thread_utils import RoomMentionAnalysis, analyze_message_mentions
from tests.runtime_fixture_helpers import bind_runtime_paths, test_runtime_paths

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize("user_ids", ["@agent:localhost", None, 7, [None, 7, {}]])
def test_payload_metadata_ignores_malformed_mention_user_ids(tmp_path: Path, user_ids: object) -> None:
    """Malformed Matrix mention containers must not become user IDs or crash dispatch."""
    metadata = payload_metadata_from_source(
        {"content": {"m.mentions": {"user_ids": user_ids}}},
        trust_internal_metadata=False,
    )
    paths = test_runtime_paths(tmp_path)
    config = bind_runtime_paths(Config(), paths)
    room = nio.MatrixRoom("!room:localhost", "@agent:localhost")
    assert metadata.mention_sources is not None
    [content] = metadata.mention_sources
    assert analyze_message_mentions({"content": content}, None, config, paths, room=room) == RoomMentionAnalysis.empty()


@pytest.mark.parametrize("trusted", [False, True])
def test_only_trusted_payloads_skip_mentions_in_an_edit(trusted: bool) -> None:
    """A trusted replacement can suppress parsing, but untrusted content cannot inject metadata or skip its text."""
    metadata = payload_metadata_from_source(
        {
            "content": {
                ORIGINAL_SENDER_KEY: "@alice:localhost",
                "m.new_content": {"body": "@agent", SKIP_MENTIONS_KEY: True},
            },
        },
        trust_internal_metadata=trusted,
    )
    assert metadata.mention_sources == (() if trusted else ({"body": "@agent"},))
    assert metadata.original_sender == ("@alice:localhost" if trusted else None)
