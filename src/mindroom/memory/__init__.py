"""Documented memory helpers for plugins; internal callers use the defining modules."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mindroom.memory.file_backend import refresh_agent_memory_search, write_scope_markdown_file

__all__ = ["refresh_agent_memory_search", "write_scope_markdown_file"]


def __getattr__(name: str) -> object:
    """Load file storage only when a plugin requests a documented helper."""
    if name == "refresh_agent_memory_search":
        from mindroom.memory.file_backend import refresh_agent_memory_search  # noqa: PLC0415

        return refresh_agent_memory_search
    if name == "write_scope_markdown_file":
        from mindroom.memory.file_backend import write_scope_markdown_file  # noqa: PLC0415

        return write_scope_markdown_file
    raise AttributeError(name)
