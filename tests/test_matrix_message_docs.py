"""Verify the model receives a complete, compact Matrix message schema."""

from __future__ import annotations

import inspect
from typing import TYPE_CHECKING

import pytest

from mindroom.custom_tools.matrix_message import MatrixMessageTools
from mindroom.tool_system.tool_access import validate_tool_arguments
from tests.agent_tool_helpers import toolkit_offers

if TYPE_CHECKING:
    from mindroom.tool_system.tool_function import ToolFunction


def _matrix_message_function() -> ToolFunction:
    return toolkit_offers(MatrixMessageTools(), "matrix_message")


def test_matrix_message_schema_exposes_four_actions_and_eleven_arguments() -> None:
    """Agents should only see supported actions and the consolidated targeting contract."""
    function = _matrix_message_function()
    properties = function.parameters["properties"]
    assert set(properties) == {
        "action",
        "message",
        "recipient",
        "room_id",
        "thread_id",
        "new_thread",
        "title",
        "event_id",
        "attachments",
        "limit",
        "idempotency_key",
    }
    assert properties["action"]["enum"] == ["send", "read", "edit", "react"]
    assert "default" not in properties["action"]
    assert function.parameters["required"] == ["action"]
    assert all(field["description"] for field in properties.values())
    validate_tool_arguments(function, {"action": "send", "message": "hello"})
    with pytest.raises(ValueError, match="Invalid tool arguments"):
        validate_tool_arguments(function, {"message": "hello"})


def test_matrix_message_description_stays_compact() -> None:
    """The tool should leave room in the context for the task itself."""
    description = _matrix_message_function().description
    docstring = inspect.getdoc(MatrixMessageTools.matrix_message)
    assert description is not None
    assert (
        "When a normal Matrix reply is available, use it for text here without a recipient or attachments."
        in description
    )
    # Azure OpenAI caps tool descriptions at 1,024 characters.
    assert len(description) <= 1_024
    assert docstring is not None
    assert len(docstring) <= 2_500
