"""Room-lock tests for Linkup's retrieval and answer modes."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import Mock

from mindroom.room_model_policy import RoomModelPolicy, room_model_policy_scope
from mindroom.tools.linkup import linkup_tools

if TYPE_CHECKING:
    import pytest


def test_linkup_room_lock_permits_only_raw_non_agentic_search(monkeypatch: pytest.MonkeyPatch) -> None:
    """Both configured defaults and call overrides can select external inference."""
    client = Mock()
    monkeypatch.setattr("linkup.LinkupClient", Mock(return_value=client))
    client.search.return_value = {"results": []}
    tool = linkup_tools()(api_key="fake-key", output_type="sourcedAnswer")

    with room_model_policy_scope(RoomModelPolicy("!private:test", ("local",))):
        assert "room model lock" in tool.linkup_search("Private question", depth="fast")
        assert "room model lock" in tool.linkup_search("Private question", output_type="searchResults")
        assert "room model lock" in tool.linkup_search("Private question", depth="flash", output_type="structured")
        assert client.mock_calls == []

        assert tool.linkup_search("Picnic recipes", depth="fast", output_type="searchResults") == '{"results": []}'
        client.search.assert_called_once_with(query="Picnic recipes", depth="fast", output_type="searchResults")
