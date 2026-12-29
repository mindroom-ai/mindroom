"""Tests for the membership-based access configuration and policy resolvers."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from pydantic import ValidationError
from structlog.testing import capture_logs

from mindroom.access_policy import resolve_responder_access, resolve_room_policy
from mindroom.config.main import Config
from mindroom.constants import ROUTER_AGENT_NAME
from mindroom.matrix.invited_rooms_store import is_inviter_allowed, should_accept_invites
from mindroom.orchestration.config_warnings import warn_about_config_risks
from tests.runtime_fixture_helpers import bind_runtime_paths, runtime_paths_for, test_runtime_paths

if TYPE_CHECKING:
    from pathlib import Path


def test_room_list_override_replaces_default() -> None:
    """A room list override must not retain default invitation candidates."""
    config = Config.model_validate(
        {
            "room_defaults": {
                "join_policy": "knock",
                "listed": True,
                "invite_users": ["@default:example.com"],
                "admins": ["@default-admin:example.com"],
            },
            "rooms": {
                "project": {
                    "invite_users": ["@owner:example.com"],
                    "admins": [],
                },
            },
        },
    )

    policy = resolve_room_policy(config, "project")

    assert policy.join_policy == "knock"
    assert policy.listed is True
    assert policy.invite_users == ("@owner:example.com",)
    assert policy.admins == ()


def test_room_without_metadata_inherits_all_defaults() -> None:
    """Implicit managed rooms must receive the complete default room policy."""
    config = Config.model_validate(
        {
            "room_defaults": {
                "join_policy": "public",
                "listed": True,
                "encrypted": True,
                "invite_users": ["@member:example.com"],
                "admins": ["@admin:example.com"],
            },
            "agents": {
                "research": {
                    "display_name": "Research",
                    "rooms": ["research"],
                },
            },
        },
    )

    policy = resolve_room_policy(config, "research")

    assert policy.join_policy == "public"
    assert policy.listed is True
    assert policy.encrypted is True
    assert policy.invite_users == ("@member:example.com",)
    assert policy.admins == ("@admin:example.com",)


@pytest.mark.parametrize(("display_name", "expected"), [(" Project ", "Project"), ("   ", None), (None, None)])
def test_room_display_name_is_trimmed_and_blank_means_unset(display_name: str | None, expected: str | None) -> None:
    """A blank room display name, such as a cleared dashboard field, leaves the name unset."""
    config = Config.model_validate({"rooms": {"project": {"display_name": display_name}}})

    assert config.rooms["project"].display_name == expected


def test_omitted_agent_access_uses_configured_rooms() -> None:
    """An agent without an access block must inherit its assigned rooms as grants."""
    config = Config.model_validate(
        {
            "agents": {
                "research": {
                    "display_name": "Research",
                    "rooms": ["research"],
                },
            },
        },
    )

    access = resolve_responder_access(config, "research")

    assert access.members_of_rooms == ("research",)
    assert access.current_room_members is False
    assert access.users == ()


def test_explicit_empty_agent_room_grants_disable_inference() -> None:
    """An authored empty room-grant list must disable assigned-room inference."""
    config = Config.model_validate(
        {
            "agents": {
                "research": {
                    "display_name": "Research",
                    "rooms": ["research"],
                    "access": {"members_of_rooms": []},
                },
            },
        },
    )

    access = resolve_responder_access(config, "research")

    assert access.members_of_rooms == ()


def test_team_and_router_use_their_distinct_access_defaults() -> None:
    """Teams infer assigned rooms while the router grants current-room members."""
    config = Config.model_validate(
        {
            "agents": {"research": {"display_name": "Research"}},
            "teams": {
                "reviewers": {
                    "display_name": "Reviewers",
                    "role": "Review",
                    "agents": ["research"],
                    "rooms": ["reviews"],
                },
            },
        },
    )

    assert resolve_responder_access(config, "reviewers").members_of_rooms == ("reviews",)
    assert resolve_responder_access(config, ROUTER_AGENT_NAME).current_room_members is True


def test_router_access_users_preserve_omitted_current_room_default() -> None:
    """Adding a static router user must not revoke the router's default room-member access."""
    config = Config.model_validate(
        {
            "router": {
                "access": {
                    "users": ["@operator:example.com"],
                },
            },
        },
    )

    access = resolve_responder_access(config, ROUTER_AGENT_NAME)

    assert access.current_room_members is True
    assert access.users == ("@operator:example.com",)


@pytest.mark.parametrize(
    "policy",
    [
        [],
        ["@owner:example.com"],
        ["@*:trusted.example.com"],
    ],
)
def test_agent_accept_invites_supports_user_patterns(policy: list[str]) -> None:
    """Invitation policy must support exact IDs, wildcards, and an empty deny list."""
    config = Config.model_validate(
        {
            "agents": {
                "research": {
                    "display_name": "Research",
                    "accept_invites": policy,
                },
            },
        },
    )

    assert config.agents["research"].accept_invites == policy


@pytest.mark.parametrize("value", [True, False, ["@owner:example.com"]])
def test_accept_invites_loads_with_deprecation_warning(tmp_path: Path, value: object) -> None:
    """An old `router.accept_invites` loads, warns once per load, and lets the owner account accept nothing."""
    config = bind_runtime_paths(
        Config.model_validate({"router": {"accept_invites": value}}),
        test_runtime_paths(tmp_path),
    )
    unset = bind_runtime_paths(Config(), test_runtime_paths(tmp_path))

    def warnings(loaded: Config) -> list[str]:
        with capture_logs() as logs:
            warn_about_config_risks(loaded, runtime_paths_for(loaded))
        return [entry["event"] for entry in logs if "accept_invites" in entry["event"]]

    assert len(warnings(config)) == 1
    assert warnings(unset) == []
    assert not should_accept_invites(config, ROUTER_AGENT_NAME)
    assert not is_inviter_allowed(config, runtime_paths_for(config), ROUTER_AGENT_NAME, "@owner:example.com")


def test_router_access_and_judgment_load_together() -> None:
    """Router access remains independent of the selected judgment and threshold."""
    config = Config.model_validate(
        {
            "models": {"default": {"provider": "openai", "id": "test-model"}},
            "judgments": {"routing": {"provider": "typesafe"}},
            "router": {
                "model": "default",
                "judgment": "routing",
                "threshold": 0.8,
                "access": {"users": ["@owner:example.com"], "current_room_members": False},
                "accept_invites": True,
            },
        },
    )

    assert config.router.model == "default"
    assert (config.router.judgment, config.router.threshold) == ("routing", 0.8)
    assert config.router.access is not None
    assert (config.router.access.users, config.router.access.current_room_members) == (["@owner:example.com"], False)


@pytest.mark.parametrize(
    ("payload", "duplicate"),
    [
        ({"administrators": ["@admin:example.com", "@admin:example.com"]}, "administrators"),
        ({"room_defaults": {"invite_users": ["@user:example.com", "@user:example.com"]}}, "invite_users"),
        ({"rooms": {"one": {"admins": ["@admin:example.com", "@admin:example.com"]}}}, "admins"),
        (
            {
                "agents": {
                    "one": {
                        "display_name": "One",
                        "access": {"members_of_rooms": ["one", "one"]},
                    },
                },
            },
            "members_of_rooms",
        ),
        ({"router": {"access": {"users": ["@user:example.com", "@user:example.com"]}}}, "users"),
        (
            {
                "agents": {
                    "one": {
                        "display_name": "One",
                        "credential_managers": ["@manager:example.com", "@manager:example.com"],
                    },
                },
            },
            "credential_managers",
        ),
        (
            {"router": {"accept_invites": ["@owner:example.com", "@owner:example.com"]}},
            "accept_invites",
        ),
        (
            {
                "agents": {
                    "one": {
                        "display_name": "One",
                        "accept_invites": ["@owner:example.com", "@owner:example.com"],
                    },
                },
            },
            "accept_invites",
        ),
    ],
)
def test_membership_schema_rejects_duplicate_entries(payload: dict[str, object], duplicate: str) -> None:
    """Duplicate access entries must fail validation instead of changing policy silently."""
    with pytest.raises(ValidationError, match=f"Duplicate {duplicate} are not allowed"):
        Config.model_validate(payload)


@pytest.mark.parametrize(
    ("payload", "field_name"),
    [
        ({"administrators": ["*"]}, "administrators"),
        (
            {
                "agents": {
                    "one": {
                        "display_name": "One",
                        "credential_managers": ["@manager:*"],
                    },
                },
            },
            "credential_managers",
        ),
        ({"room_defaults": {"invite_users": ["*"]}}, "invite_users"),
        ({"room_defaults": {"admins": ["@admin:*"]}}, "admins"),
        ({"rooms": {"one": {"invite_users": ["not-a-matrix-id"]}}}, "invite_users"),
        ({"rooms": {"one": {"admins": ["@admin"]}}}, "admins"),
    ],
)
def test_matrix_identity_fields_require_concrete_user_ids(payload: dict[str, object], field_name: str) -> None:
    """Authority and invitation fields must contain concrete Matrix user IDs."""
    with pytest.raises(ValidationError, match=f"{field_name} must contain concrete Matrix user IDs"):
        Config.model_validate(payload)


def test_responder_access_rejects_unknown_managed_room() -> None:
    """A misspelled grant room must fail closed during configuration parsing."""
    with pytest.raises(ValidationError, match="missing"):
        Config.model_validate(
            {
                "agents": {
                    "research": {
                        "display_name": "Research",
                        "rooms": ["research"],
                        "access": {"members_of_rooms": ["missing"]},
                    },
                },
            },
        )


@pytest.mark.parametrize(
    ("entity_kind", "room_reference"),
    [
        ("agent", "!external:example.com"),
        ("agent", "#external:example.com"),
        ("team", "!external:example.com"),
        ("team", "#external:example.com"),
    ],
)
def test_inferred_responder_access_ignores_unmanaged_room_identifiers(
    entity_kind: str,
    room_reference: str,
) -> None:
    """Omitted access must not turn raw IDs or aliases into membership grant rooms."""
    payload: dict[str, object] = {
        "agents": {"research": {"display_name": "Research"}},
    }
    if entity_kind == "agent":
        payload["agents"] = {
            "research": {
                "display_name": "Research",
                "rooms": [room_reference],
            },
        }
    else:
        payload["teams"] = {
            "reviewers": {
                "display_name": "Reviewers",
                "role": "Review",
                "agents": ["research"],
                "rooms": [room_reference],
            },
        }

    config = Config.model_validate(payload)

    entity_name = "research" if entity_kind == "agent" else "reviewers"
    assert resolve_responder_access(config, entity_name).members_of_rooms == ()


@pytest.mark.parametrize("room_reference", ["!external:example.com", "#external:example.com"])
def test_explicit_responder_access_rejects_unmanaged_room_identifiers(room_reference: str) -> None:
    """Explicit membership grants must name stable managed room keys, even for configured room identifiers."""
    with pytest.raises(ValidationError, match=room_reference):
        Config.model_validate(
            {
                "agents": {
                    "research": {
                        "display_name": "Research",
                        "rooms": [room_reference],
                        "access": {"members_of_rooms": [room_reference]},
                    },
                },
            },
        )


def test_policy_resolvers_reject_unknown_targets() -> None:
    """Runtime callers must not receive permissive policies for unknown targets."""
    config = Config.model_validate(
        {"agents": {"research": {"display_name": "Research", "rooms": ["!external:example.com"]}}},
    )

    with pytest.raises(ValueError, match="Unknown managed room"):
        resolve_room_policy(config, "missing")
    with pytest.raises(ValueError, match="Unknown managed room"):
        resolve_room_policy(config, "!external:example.com")
    with pytest.raises(ValueError, match="Unknown responder"):
        resolve_responder_access(config, "missing")
