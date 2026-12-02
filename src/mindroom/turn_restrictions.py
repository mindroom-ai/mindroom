"""Monotonic limits on what a turn may do, independent of identity and provenance labels."""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import asdict, dataclass, replace
from typing import TYPE_CHECKING

from mindroom.constants import HOOK_SOURCE_KEY, TURN_RESTRICTIONS_KEY

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

AUTOMATION_WRITE_CAPABILITY = "automation:write"
SLACK_WRITE_CAPABILITY = "slack:write"


@dataclass(frozen=True, slots=True)
class GitHubPRScope:
    """The source, subscriber and exact conversation admitted for same-thread watch_pr."""

    source_id: str
    requester_id: str
    agent_name: str
    room_id: str
    thread_id: str | None
    allowed_repos_digest: str


@dataclass(frozen=True, slots=True)
class TurnRestrictions:
    """Capabilities denied by the turn's inputs, with at most one bound PR exception."""

    denied: frozenset[str] = frozenset()
    github_pr_scope: GitHubPRScope | None = None

    @property
    def is_restricted(self) -> bool:
        """Whether any capabilities are denied."""
        return bool(self.denied)

    def denies(self, capability: str) -> bool:
        """Whether this capability requires an exception to run."""
        return capability in self.denied

    def derived(self) -> TurnRestrictions:
        """Keep the denials but drop the exception when crossing a turn boundary."""
        return replace(self, github_pr_scope=None) if self.github_pr_scope is not None else self

    def bind_thread_if_unbound(self, thread_id: str | None) -> TurnRestrictions:
        """Bind a freshly dispatched per-fire root once, at trusted ingress only."""
        scope = self.github_pr_scope
        if scope is not None and scope.thread_id is None and thread_id:
            return replace(self, github_pr_scope=replace(scope, thread_id=thread_id))
        return self

    @staticmethod
    def combine(policies: Iterable[TurnRestrictions | None]) -> TurnRestrictions:
        """Union denials and keep an exception only if all automation denials agree."""
        denied: set[str] = set()
        scopes: set[GitHubPRScope | None] = set()
        for policy in policies:
            if policy is not None:
                denied.update(policy.denied)
                if policy.denies(AUTOMATION_WRITE_CAPABILITY):
                    scopes.add(policy.github_pr_scope)
        return TurnRestrictions(frozenset(denied), scopes.pop() if len(scopes) == 1 else None)

    def to_dict(self) -> dict[str, object] | None:
        """Serialize only restricted turns, with canonical ordering of their denials."""
        if not self.is_restricted:
            return None
        result: dict[str, object] = {"denied": sorted(self.denied)}
        if self.github_pr_scope is not None:
            result["github_pr_scope"] = asdict(self.github_pr_scope)
        return result


def github_allowed_repos_digest(allowed_repos: Iterable[str]) -> str:
    """Fingerprint the canonical repository allowlist, insensitive to order and case."""
    return hashlib.sha256(json.dumps(sorted(repo.lower() for repo in allowed_repos)).encode()).hexdigest()


def default_capability_denial_message(capability: str) -> str:
    """Explain a capability refusal that has no tool-specific verifier."""
    return f"This turn is restricted from using {capability}."


def _parse_scope(raw: object) -> GitHubPRScope:
    if not isinstance(raw, dict) or raw.keys() != GitHubPRScope.__dataclass_fields__.keys():
        raise ValueError
    for key, value in raw.items():
        if key == "thread_id" and value is None:
            continue
        if not isinstance(value, str) or not value:
            raise ValueError
    digest = raw["allowed_repos_digest"]
    if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
        raise ValueError
    return GitHubPRScope(**raw)


def _parse_restricted(raw: object) -> TurnRestrictions:
    if not isinstance(raw, dict) or raw.keys() - {"denied", "github_pr_scope"}:
        raise ValueError
    denied = raw.get("denied")
    if not isinstance(denied, list) or not denied or not all(isinstance(cap, str) and cap for cap in denied):
        raise ValueError
    scope = _parse_scope(raw["github_pr_scope"]) if "github_pr_scope" in raw else None
    if scope is not None and AUTOMATION_WRITE_CAPABILITY not in denied:
        raise ValueError
    return TurnRestrictions(frozenset(denied), scope)


def parse_turn_restrictions(raw: object) -> TurnRestrictions:
    """Read a trusted wire/store value; malformed nonnull data never grants authority."""
    if raw is None:
        return TurnRestrictions()
    try:
        return _parse_restricted(raw)
    except ValueError:
        logging.getLogger(__name__).warning("Malformed turn restrictions; denying automation and Slack writes")
        return TurnRestrictions(frozenset({AUTOMATION_WRITE_CAPABILITY, SLACK_WRITE_CAPABILITY}))


def from_legacy_hook_source(hook_source: object) -> TurnRestrictions:
    """LEGACY_COMPAT: Decode pre-upgrade watch provenance without granting a PR exception."""
    if not isinstance(hook_source, str):
        return TurnRestrictions()
    if hook_source == "event_source:slack" or hook_source.startswith("slack-watch/"):
        return TurnRestrictions(frozenset({AUTOMATION_WRITE_CAPABILITY, SLACK_WRITE_CAPABILITY}))
    if hook_source.startswith(("event_source:", "github_pr:")):
        return TurnRestrictions(frozenset({AUTOMATION_WRITE_CAPABILITY}))
    return TurnRestrictions()


def turn_restrictions_extra_content(restrictions: TurnRestrictions, *, derived: bool = False) -> dict[str, object]:
    """Return the reserved Matrix metadata for a restricted turn."""
    policy = restrictions.derived() if derived else restrictions
    return {TURN_RESTRICTIONS_KEY: value} if (value := policy.to_dict()) is not None else {}


def turn_restrictions_from_trusted_content(trusted_content: Mapping[str, object]) -> TurnRestrictions:
    """Read policy metadata only after the caller has authenticated its sender."""
    if TURN_RESTRICTIONS_KEY in trusted_content:
        return parse_turn_restrictions(trusted_content[TURN_RESTRICTIONS_KEY])
    return from_legacy_hook_source(trusted_content.get(HOOK_SOURCE_KEY))
