"""Fixtures for tests that modify the built-in tool registry."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from collections.abc import Iterator


@pytest.fixture
def restored_builtin_tools() -> Iterator[None]:
    """Restore the built-in tools the test registers or replaces when it ends."""
    from tests.support import plugins as plugin_support  # noqa: PLC0415

    with plugin_support.preserved_builtin_tools():
        yield
