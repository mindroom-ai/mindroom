"""Shared defaults and per-store settings for optional PostgreSQL storage."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Annotated, Literal
from uuid import UUID  # noqa: TC003 - Pydantic needs the runtime type

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, PlainSerializer, model_validator

from mindroom.postgres_utils import PostgresPoolSettings, validate_postgres_schema_name
from mindroom.runtime_env_policy import is_runtime_database_url_env_name

if TYPE_CHECKING:
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths

__all__ = [
    "DatabaseDefaultsConfig",
    "PostgresPoolConfig",
    "ResolvedStoreDatabase",
    "StoreDatabaseConfig",
    "resolve_database_target",
    "resolve_store_database",
]

_POOL_DEFAULTS = PostgresPoolSettings()


class PostgresPoolConfig(BaseModel):
    """Connection pool sizing and timeouts for PostgreSQL stores."""

    model_config = ConfigDict(extra="forbid")

    min_size: int = Field(_POOL_DEFAULTS.min_size, ge=0, description="Minimum number of connections to keep open.")
    max_size: int = Field(
        _POOL_DEFAULTS.max_size,
        ge=1,
        description="Maximum number of connections in the shared pool.",
    )
    connect_timeout_seconds: float = Field(
        _POOL_DEFAULTS.connect_timeout_seconds,
        gt=0,
        allow_inf_nan=False,
        description="Time limit for establishing a connection, rounded up to whole seconds.",
    )
    acquire_timeout_seconds: float = Field(
        _POOL_DEFAULTS.acquire_timeout_seconds,
        gt=0,
        allow_inf_nan=False,
        description="Time limit for borrowing a connection from the pool.",
    )
    max_idle_seconds: float = Field(
        _POOL_DEFAULTS.max_idle_seconds,
        gt=0,
        allow_inf_nan=False,
        description="How long surplus connections may remain idle.",
    )
    max_lifetime_seconds: float = Field(
        _POOL_DEFAULTS.max_lifetime_seconds,
        gt=0,
        allow_inf_nan=False,
        description="How long a pooled connection may live before being replaced.",
    )
    statement_timeout_ms: int = Field(
        _POOL_DEFAULTS.statement_timeout_ms,
        ge=0,
        description=(
            "Session statement time limit in milliseconds; zero leaves the server default in effect. "
            "For PgBouncer in transaction mode, set this to zero and configure the timeout on the PostgreSQL role."
        ),
    )
    prepared_statements: bool = Field(
        _POOL_DEFAULTS.prepared_statements,
        description="Use automatic prepared statements; disable for poolers that do not support them.",
    )

    @model_validator(mode="after")
    def validate_pool_size(self) -> PostgresPoolConfig:
        """Reject a minimum larger than the maximum."""
        if self.min_size > self.max_size:
            msg = "min_size must not exceed max_size"
            raise ValueError(msg)
        return self

    def to_settings(self) -> PostgresPoolSettings:
        """Freeze the settings for startup pinning and pool sharing."""
        return PostgresPoolSettings(**self.model_dump())


def _validate_database_url_env_name(name: str) -> str:
    if not re.fullmatch(r"[A-Z_][A-Z0-9_]*", name) or not is_runtime_database_url_env_name(name):
        msg = "database_url_env must be an uppercase env-var identifier named DATABASE_URL or ending in _DATABASE_URL"
        raise ValueError(msg)
    return name


_DatabaseUrlEnv = Annotated[str, AfterValidator(_validate_database_url_env_name)]
_PostgresSchema = Annotated[str, AfterValidator(validate_postgres_schema_name)]


class DatabaseDefaultsConfig(BaseModel):
    """PostgreSQL defaults for session storage and workflow runs, not the event journal."""

    model_config = ConfigDict(extra="forbid")

    database_url_env: _DatabaseUrlEnv = Field(
        default="MINDROOM_DATABASE_URL",
        description="Name of the runtime variable containing the shared PostgreSQL connection URL.",
    )
    postgres_schema: _PostgresSchema | None = Field(
        default=None,
        description="Default explicit PostgreSQL schema; omit to use the connection's default schema.",
    )
    pool: PostgresPoolConfig = Field(default_factory=PostgresPoolConfig, description="Shared connection pool defaults.")


class StoreDatabaseConfig(BaseModel):
    """Backend selection and optional overrides for one store."""

    model_config = ConfigDict(extra="forbid")

    backend: Literal["sqlite", "postgres"] = Field(default="sqlite", description="Storage backend for this store.")
    database_url_env: _DatabaseUrlEnv | None = Field(
        default=None,
        description="Override the shared runtime variable name for the PostgreSQL connection URL.",
    )
    postgres_schema: _PostgresSchema | None = Field(
        default=None,
        description="Override the shared PostgreSQL schema for this store.",
    )
    pool: PostgresPoolConfig | None = Field(
        default=None,
        description="Replace the shared connection pool settings for this store.",
    )
    # The authored YAML is dumped in Python mode, where UUIDs need an explicit string serializer.
    expected_generation: Annotated[UUID, PlainSerializer(str, return_type=str)] | None = Field(
        default=None,
        description="Expected generation UUID for this PostgreSQL store.",
    )


@dataclass(frozen=True, slots=True)
class ResolvedStoreDatabase:
    """Effective startup settings, with all PostgreSQL-only fields unset under SQLite."""

    backend: Literal["sqlite", "postgres"]
    database_url_env: str | None = None
    database_url: str | None = field(default=None, repr=False)
    postgres_schema: str | None = None
    pool: PostgresPoolSettings | None = None
    expected_generation: UUID | None = None


def resolve_store_database(
    config: Config,
    runtime_paths: RuntimePaths,
    store_name: Literal["session_storage", "workflow_runs"],
) -> ResolvedStoreDatabase:
    """Resolve one store without opening a database or probing its schema."""
    store = config.session_storage if store_name == "session_storage" else config.workflow_runs
    return resolve_database_target(config.database, store, runtime_paths, store_name)


def resolve_database_target(
    defaults: DatabaseDefaultsConfig,
    store: StoreDatabaseConfig,
    runtime_paths: RuntimePaths,
    store_name: str,
) -> ResolvedStoreDatabase:
    """Resolve database sections without needing to instantiate the entire application config."""
    if store.backend == "sqlite":
        return ResolvedStoreDatabase(backend="sqlite")
    env_name = store.database_url_env or defaults.database_url_env
    database_url = (runtime_paths.env_value(env_name) or "").strip()
    if not database_url:
        msg = f"PostgreSQL {store_name} requires {env_name} in the runtime environment"
        raise ValueError(msg)
    return ResolvedStoreDatabase(
        backend="postgres",
        database_url_env=env_name,
        database_url=database_url,
        postgres_schema=store.postgres_schema or defaults.postgres_schema,
        pool=(store.pool or defaults.pool).to_settings(),
        expected_generation=store.expected_generation,
    )
