"""Tests for typed ingress payload metadata."""

from __future__ import annotations

from typing import TYPE_CHECKING

import nio
import pytest

from mindroom.config.main import Config
from mindroom.dispatch_handoff import payload_metadata_from_source
from mindroom.thread_utils import RoomMentionAnalysis, analyze_message_mentions
from tests.conftest import bind_runtime_paths, test_runtime_paths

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
