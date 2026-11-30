"""Public, endpoint-free descriptions of a room model lock's remaining capabilities."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mindroom.config.judgment import DEFAULT_JUDGMENT
from mindroom.config.resolution import file_access
from mindroom.credentials.service_names import SERVICE_NAME_PATTERN
from mindroom.entity_resolution import entity_identity_registry
from mindroom.room_model_policy import (
    policy_allows_embedder,
    policy_allows_judgment,
    policy_allows_reranker,
    policy_allows_stt,
)
from mindroom.tool_system.agent_tools import resolve_agent_tools
from mindroom.tool_system.declarations import SetupType, ToolCategory, unconfined_by_file_access
from mindroom.tool_system.plugins import config_plugins

if TYPE_CHECKING:
    from collections.abc import Iterable

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.room_model_policy import RoomModelPolicy
    from mindroom.tool_system.declarations import ToolMetadata


_EXTERNAL_CATEGORIES = frozenset(
    {
        ToolCategory.EMAIL,
        ToolCategory.ENTERTAINMENT,
        ToolCategory.RESEARCH,
        ToolCategory.SMART_HOME,
        ToolCategory.SOCIAL,
    },
)
# These network tools do not require credential setup. Conversely, the excluded
# tools have setup or execution flags but are internal or already blocked by the lock.
_EXTERNAL_WITHOUT_SETUP = frozenset({"airflow", "aws_lambda", "custom_api", "openbb", "yfinance"})
_NOT_EXTERNAL = frozenset({"skill_manage", "workflow"})


def _uses_external_system(tool: ToolMetadata, agent_file_access: str) -> bool:
    if tool.ai_service_tool or tool.name in _NOT_EXTERNAL or tool.name.startswith("matrix_"):
        return False
    return (
        tool.executes_code
        or unconfined_by_file_access(tool, agent_file_access)
        or tool.mcp_server_id is not None
        or tool.category in _EXTERNAL_CATEGORIES
        or tool.setup_type is not SetupType.NONE
        or tool.name in _EXTERNAL_WITHOUT_SETUP
        or tool.name.startswith(("email_", "google_", "mcp_"))
    )


def external_tool_agents(config: Config, paths: RuntimePaths, joined_user_ids: Iterable[str]) -> list[str]:
    """List joined agents carrying non-AI network or host tools, including deferred tools and expanded presets."""
    identities = entity_identity_registry(config, paths)
    names = {
        name
        for user_id in joined_user_ids
        if (name := identities.current_entity_name_for_user_id(user_id, include_router=False)) is not None
        and name in config.agents
    }
    tools = config_plugins(config, paths).tools
    agents = []
    for name in sorted(names):
        access = file_access(config, name)
        if config.agents[name].tailnet_ssh or any(
            (tool := tools.get(key)) is not None and _uses_external_system(tool, access)
            for key in resolve_agent_tools(config, name, tools).tool_names
        ):
            agents.append(name)
    return agents


def room_lock_service_statuses(config: Config, policy: RoomModelPolicy | None) -> dict[str, str]:
    """Describe lock permission, not the health or connection details of a service."""
    judge = config.judgments.get(DEFAULT_JUDGMENT)
    return {
        "embedder": "allowed" if policy_allows_embedder(config, policy) else "skipped",
        "reranker": "allowed" if config.reranker is not None and policy_allows_reranker(config, policy) else "skipped",
        "stt": "allowed" if policy_allows_stt(config, policy) else "skipped",
        "judgments_default": "allowed" if judge is not None and policy_allows_judgment(judge, policy) else "abstained",
    }


def public_matrix_lock_aliases(aliases: tuple[str, ...] | None) -> list[str]:
    """Expose valid alias spellings, not arbitrary strings from an untrusted Matrix event."""
    return [alias for alias in aliases or () if SERVICE_NAME_PATTERN.fullmatch(alias)]
