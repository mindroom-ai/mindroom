"""Shared tool-name filters and provider spellings."""

import string
from collections.abc import Collection

__all__ = ["COMPOSIO_NAME_LIMIT", "apify_actor_ids", "apify_actor_name", "composio_action_name", "tool_name_allowed"]

COMPOSIO_NAME_LIMIT = 64


def apify_actor_ids(actors: object) -> list[str]:
    """Normalize the configured Apify actor list."""
    if isinstance(actors, str):
        return [part.strip() for part in actors.split(",") if part.strip()]
    return [actor for actor in actors if isinstance(actor, str)] if isinstance(actors, list) else []


def apify_actor_name(actor_id: str) -> str:
    """Turn an Apify Actor ID into its published tool function name."""
    valid_chars = string.ascii_letters + string.digits + "_-"
    return "apify_actor_" + "".join(char if char in valid_chars else "_" for char in actor_id)


def composio_action_name(action_name: str) -> str:
    """Turn a Composio action ID into its published tool function name."""
    return action_name.lower()[:COMPOSIO_NAME_LIMIT]


def tool_name_allowed(
    name: str,
    *,
    include: Collection[str] | None,
    exclude: Collection[str] | None,
) -> bool:
    """Apply normalized tool-name filters; None means unrestricted inclusion."""
    return (include is None or name in include) and (exclude is None or name not in exclude)
