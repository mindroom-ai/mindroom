"""Tool contracts for factories that load dependencies which start child processes."""

import pytest

from tests.test_tool_config_sync import SUBPROCESS_TOOL_CONTRACTS, verify_registered_tool_contract


@pytest.mark.parametrize("tool_name", SUBPROCESS_TOOL_CONTRACTS)
def test_registered_tool_contract(tool_name: str) -> None:
    """Validate subprocess-using tools against the same contract as in-process tools."""
    verify_registered_tool_contract(tool_name)
