"""Memory management for MindRoom agents and teams."""

from mindroom.memory._entrypoint_snapshots import (
    ConversationRef,
    entrypoint_snapshot_path,
    stamp_entrypoint_snapshot,
    touch_entrypoint_snapshot,
)
from mindroom.memory._file_backend import (
    read_scope_memory_files,
    refresh_agent_memory_search,
    write_scope_markdown_file,
)
from mindroom.memory._prompting import redact_memory_text, strip_user_turn_time_prefix
from mindroom.memory._shared import MemoryNotFoundError, MemoryResult
from mindroom.memory.auto_flush import MemoryAutoFlushService
from mindroom.memory.functions import (
    MemoryPromptParts,
    MemorySearchOutcome,
    add_agent_memory,
    append_agent_daily_memory,
    build_memory_prompt_parts,
    conversation_entrypoint_preamble,
    delete_agent_memory,
    get_agent_memory,
    list_all_agent_memories,
    search_agent_memories,
    store_conversation_memory,
    update_agent_memory,
)

__all__ = [
    "ConversationRef",
    "MemoryAutoFlushService",
    "MemoryNotFoundError",
    "MemoryPromptParts",
    "MemoryResult",
    "MemorySearchOutcome",
    "add_agent_memory",
    "append_agent_daily_memory",
    "build_memory_prompt_parts",
    "conversation_entrypoint_preamble",
    "delete_agent_memory",
    "entrypoint_snapshot_path",
    "get_agent_memory",
    "list_all_agent_memories",
    "read_scope_memory_files",
    "redact_memory_text",
    "refresh_agent_memory_search",
    "search_agent_memories",
    "stamp_entrypoint_snapshot",
    "store_conversation_memory",
    "strip_user_turn_time_prefix",
    "touch_entrypoint_snapshot",
    "update_agent_memory",
    "write_scope_markdown_file",
]
