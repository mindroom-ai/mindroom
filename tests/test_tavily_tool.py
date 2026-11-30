"""Room-lock tests for Tavily search."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import Mock

import pytest

from mindroom.room_model_policy import RoomModelPolicy, room_model_policy_scope
from mindroom.tools.tavily import tavily_tools

if TYPE_CHECKING:
    from collections.abc import Mapping


@pytest.mark.parametrize(
    ("settings", "allowed"),
    [
        ({}, False),
        ({"include_answer": False}, True),
        ({"search_params": {"include_answer": False}}, True),
        ({"include_answer": False, "search_params": {"include_answer": "advanced"}}, False),
    ],
    ids=["default", "retrieval", "disable-answer-override", "enable-answer-override"],
)
def test_tavily_room_lock_checks_effective_answer_mode(
    monkeypatch: pytest.MonkeyPatch,
    settings: Mapping[str, object],
    *,
    allowed: bool,
) -> None:
    """No queries reach Tavily's search SDK when the final parameters request a generated answer."""
    client = Mock()
    monkeypatch.setattr("tavily.TavilyClient", Mock(return_value=client))
    client.search.return_value = {"results": []}
    tool = tavily_tools()(api_key="fake-key", **settings)

    with room_model_policy_scope(RoomModelPolicy("!private:test", ("local",))):
        result = tool.tavily_search("query")

    if allowed:
        assert result == "# query\n\n"
        client.search.assert_called_once_with(
            query="query",
            search_depth="advanced",
            include_answer=False,
            max_results=5,
        )
    else:
        assert "room model lock" in result
        assert client.mock_calls == []
