"""Room-lock tests for ScrapeGraph's prompt-driven and plain retrieval routes."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import Mock

from mindroom.room_model_policy import RoomModelPolicy, room_model_policy_scope
from mindroom.tools.scrapegraph import scrapegraph_tools

if TYPE_CHECKING:
    import pytest


def test_room_lock_blocks_scrapegraph_extraction_but_allows_plain_search(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only the operations that send instructions for AI extraction are refused."""
    client = Mock()
    monkeypatch.setattr("scrapegraph_py.ScrapeGraphAI", Mock(return_value=client))
    client.search.return_value.status = "success"
    client.search.return_value.data.model_dump_json.return_value = "{}"
    tool = scrapegraph_tools()(api_key="fake-key", all=True)
    url = "https://example.org"

    with room_model_policy_scope(RoomModelPolicy("!private:test", ("local",))):
        assert "room model lock" in tool.scrapegraph_smartscraper(url, "Private instructions")
        assert "room model lock" in tool.scrapegraph_crawl(url, "Private instructions", {"type": "object"})
        assert client.mock_calls == []

        assert tool.scrapegraph_searchscraper("Picnic recipes") == "{}"
        client.search.assert_called_once_with("Picnic recipes", fetch_config=None)
