"""Matrix-specific configuration models."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from mindroom.config.schema_hints import dashboard_hint
from mindroom.config.validation import validate_matrix_localpart
from mindroom.runtime_env_policy import is_runtime_database_url_env_name

if TYPE_CHECKING:
    from mindroom.constants import RuntimePaths

__all__ = [
    "EventJournalConfig",
    "MatrixSpaceConfig",
    "MatrixSyncConfig",
    "MatrixSyncMode",
    "MatrixUserConfig",
    "MindRoomUserConfig",
    "RoomDirectoryVisibility",
    "RoomJoinRule",
    "ServerEmojiConfig",
]

MatrixSyncMode = Literal["sliding", "classic"]
RoomJoinRule = Literal["invite", "public", "knock"]
RoomDirectoryVisibility = Literal["public", "private"]


class MatrixUserConfig(BaseModel):
    """Deployment settings for Matrix access as a personal agent's owner."""

    model_config = ConfigDict(extra="forbid")
    encrypted_rooms: bool = Field(default=False, description="Allow owners to enable encrypted rooms for matrix_user")


class MatrixSyncConfig(BaseModel):
    """Configuration for Matrix event sync transport."""

    model_config = ConfigDict(extra="forbid")

    mode: MatrixSyncMode = Field(
        default="classic",
        description=(
            "Matrix sync transport. 'classic' uses /v3/sync and 'sliding' opts into MSC4186 Simplified Sliding"
            " Sync, which requires a homeserver advertising org.matrix.simplified_msc3575."
        ),
    )
    sliding_timeline_limit: int = Field(
        default=100,
        ge=1,
        description=(
            "Timeline event limit for each room requested through Simplified Sliding Sync. Sliding positions are"
            " connection-scoped, so this also bounds how many per-room events a restarted connection can replay."
        ),
    )
    max_response_bytes: int = Field(
        default=16 * 1024 * 1024,
        ge=1,
        description="Maximum HTTP response size in bytes for each durable Matrix sync session.",
    )
    max_pending_bytes: int = Field(
        default=64 * 1024 * 1024,
        ge=1,
        description="Maximum encoded pending output size in bytes for each durable Matrix sync session.",
    )


class MindRoomUserConfig(BaseModel):
    """Configuration for the internal MindRoom user account."""

    model_config = ConfigDict(extra="forbid")

    username: str = Field(
        default="mindroom_user",
        description="Matrix username localpart for the internal user account (without @ or domain); set before first startup",
    )
    display_name: str = Field(
        default="MindRoomUser",
        description="Display name for the internal user account",
    )

    @field_validator("username")
    @classmethod
    def validate_username(cls, username: str) -> str:
        """Validate and normalize Matrix localpart for the internal user."""
        normalized = username.strip().removeprefix("@")

        if not normalized:
            msg = "mindroom_user.username cannot be empty"
            raise ValueError(msg)

        if "@" in normalized:
            msg = "mindroom_user.username must contain at most one leading @"
            raise ValueError(msg)

        if ":" in normalized:
            msg = "mindroom_user.username must be a Matrix localpart (without domain)"
            raise ValueError(msg)

        return validate_matrix_localpart(normalized, field_name="mindroom_user.username")


class MatrixSpaceConfig(BaseModel):
    """Configuration for the optional root Matrix Space."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(
        default=True,
        description="Whether to create and maintain a root Matrix Space for managed MindRoom rooms",
    )
    name: str = Field(
        default="MindRoom",
        description="Display name for the root Matrix Space when enabled",
    )
    include_personal_rooms: bool = Field(
        default=False,
        description=(
            "Show eligible personal rooms in the root Space. Space members can see room IDs but gain no access to messages."
        ),
    )

    @field_validator("name")
    @classmethod
    def validate_name(cls, name: str) -> str:
        """Validate and normalize the root Space display name."""
        normalized = name.strip()
        if not normalized:
            msg = "matrix_space.name cannot be empty"
            raise ValueError(msg)
        return normalized


class ServerEmojiConfig(BaseModel):
    """Configuration for the optional room whose emoji packs every MindRoom Chat user on the homeserver can use."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(
        default=False,
        description="Whether to create and maintain the server custom emoji room for MindRoom Chat",
    )
    name: str = Field(
        default="Emoji",
        description="Display name for the emoji room and its first emoji pack when MindRoom creates them",
    )
    moderators_only: bool = Field(
        default=False,
        description="Whether only moderators (power level 50) may add, rename, or remove server emoji",
    )

    @field_validator("name")
    @classmethod
    def validate_name(cls, name: str) -> str:
        """Validate and normalize the emoji room and pack display name."""
        normalized = name.strip()
        if not normalized:
            msg = "server_emoji.name cannot be empty"
            raise ValueError(msg)
        return normalized


class EventJournalConfig(BaseModel):
    """Where this runtime's durable event journal lives."""

    model_config = ConfigDict(extra="forbid")

    backend: Literal["sqlite", "postgres"] = Field(
        default="sqlite",
        description="Storage backend for the durable Matrix event journal.",
    )
    database_url: str | None = Field(
        default=None,
        description=(
            "PostgreSQL connection URL for the durable Matrix event journal. Prefer database_url_env for secrets."
        ),
        json_schema_extra=dashboard_hint(secret=True),
    )
    database_url_env: str = Field(
        default="MINDROOM_EVENT_CACHE_DATABASE_URL",
        description=(
            "Runtime env var that contains the PostgreSQL event-journal connection URL. "
            "Must be DATABASE_URL or end with _DATABASE_URL so runtime secret filters withhold it."
        ),
    )

    @field_validator("database_url_env")
    @classmethod
    def validate_database_url_env(cls, env_name: str) -> str:
        """Require custom DSN env names to match runtime secret-filter conventions."""
        normalized = env_name.strip()
        if normalized and not is_runtime_database_url_env_name(normalized):
            msg = "event_journal.database_url_env must be DATABASE_URL or end with _DATABASE_URL"
            raise ValueError(msg)
        return normalized

    def resolve_postgres_database_url(self, runtime_paths: RuntimePaths) -> str:
        """Resolve the configured PostgreSQL connection URL for the active runtime."""
        configured_url = (self.database_url or "").strip()
        if configured_url:
            return configured_url
        env_name = self.database_url_env.strip()
        if env_name:
            env_url = (runtime_paths.env_value(env_name) or "").strip()
            if env_url:
                return env_url
        msg = (
            "PostgreSQL event journal requires event_journal.database_url or "
            f"{self.database_url_env} in the runtime environment"
        )
        raise ValueError(msg)
