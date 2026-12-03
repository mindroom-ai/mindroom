"""Monotonic limits on what a turn may do, independent of identity and provenance labels."""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from typing import TYPE_CHECKING

from mindroom.constants import HOOK_SOURCE_KEY, TURN_RESTRICTIONS_KEY

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable
    from sqlite3 import Row

__all__ = [
    "ALL_CAPABILITIES",
    "AUTOMATION_WRITE_CAPABILITY",
    "MALFORMED_TURN_RESTRICTIONS",
    "SCRIPT_CHECK_WRITE_CAPABILITY",
    "SLACK_WRITE_CAPABILITY",
    "UNATTENDED_TURN_RESTRICTIONS",
    "UNRESTRICTED",
    "GitHubPRScope",
    "TurnRestrictions",
    "authenticated_content_denials",
    "decode_stored_turn_restrictions",
    "default_capability_denial_message",
    "encode_stored_turn_restrictions",
    "extract_derived_turn_restrictions",
    "from_legacy_hook_source",
    "github_allowed_repos_digest",
    "has_derived_turn_restrictions_stamp",
    "parse_turn_restrictions",
    "restamp_derived_turn_restrictions",
    "turn_restrictions_from_trusted_content",
]

ALL_CAPABILITIES = "*"
AUTOMATION_WRITE_CAPABILITY = "automation:write"
SCRIPT_CHECK_WRITE_CAPABILITY = "script_check:write"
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

    def __post_init__(self) -> None:
        """Reject a PR exception unless it can apply to a specific automation denial."""
        if self.github_pr_scope is not None and (self.denies_all or AUTOMATION_WRITE_CAPABILITY not in self.denied):
            msg = "A GitHub PR exception requires an automation write denial and no wildcard."
            raise ValueError(msg)

    @property
    def is_restricted(self) -> bool:
        """Whether any capabilities are denied."""
        return bool(self.denied)

    @property
    def denies_all(self) -> bool:
        """Whether the policy denies every capability, including unrecognized ones."""
        return ALL_CAPABILITIES in self.denied

    def denies(self, capability: str) -> bool:
        """Whether this capability requires an exception to run."""
        return self.denies_all or capability in self.denied

    def is_subsumed_by(self, other: TurnRestrictions) -> bool:
        """Whether the other policy covers every denial in this policy."""
        return other.denies_all or (not self.denies_all and self.denied <= other.denied)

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
        return TurnRestrictions(
            frozenset(denied),
            scopes.pop() if ALL_CAPABILITIES not in denied and len(scopes) == 1 else None,
        )

    def to_dict(self) -> dict[str, object] | None:
        """Serialize only restricted turns, with canonical ordering of their denials."""
        if not self.is_restricted:
            return None
        result: dict[str, object] = {"denied": sorted(self.denied)}
        if self.github_pr_scope is not None:
            result["github_pr_scope"] = asdict(self.github_pr_scope)
        return result


UNRESTRICTED = TurnRestrictions()
UNATTENDED_TURN_RESTRICTIONS = TurnRestrictions(frozenset({SCRIPT_CHECK_WRITE_CAPABILITY}))
MALFORMED_TURN_RESTRICTIONS = TurnRestrictions(
    frozenset({ALL_CAPABILITIES, AUTOMATION_WRITE_CAPABILITY, SLACK_WRITE_CAPABILITY}),
)


def github_allowed_repos_digest(allowed_repos: Iterable[str]) -> str:
    """Fingerprint the canonical repository allowlist, insensitive to order and case."""
    return hashlib.sha256(json.dumps(sorted(repo.lower() for repo in allowed_repos)).encode()).hexdigest()


def default_capability_denial_message(capability: str) -> str:
    """Explain a capability refusal that has no tool-specific verifier."""
    if capability == AUTOMATION_WRITE_CAPABILITY:
        return "This turn cannot change or run automation. Ask the user to request it in a new message."
    if capability == SCRIPT_CHECK_WRITE_CAPABILITY:
        return "script_check authoring is not allowed from unattended automation turns."
    if capability == SLACK_WRITE_CAPABILITY:
        return "This turn cannot write to Slack. Ask the user to request it in a new message."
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
    return TurnRestrictions(frozenset(denied), scope)


def parse_turn_restrictions(raw: object, *, allow_none: bool = False) -> TurnRestrictions:
    """Decode a trusted value, allowing null only in slots that write it for unrestricted turns."""
    if raw is None and allow_none:
        return UNRESTRICTED
    try:
        return _parse_restricted(raw)
    except ValueError:
        logging.getLogger(__name__).warning("Malformed turn restrictions; denying all capabilities")
        return MALFORMED_TURN_RESTRICTIONS


def from_legacy_hook_source(hook_source: object) -> TurnRestrictions:
    """LEGACY_COMPAT: Decode pre-upgrade watch provenance without granting a PR exception."""
    if not isinstance(hook_source, str):
        return TurnRestrictions()
    if hook_source == "event_source:slack" or hook_source.startswith("slack-watch/"):
        return TurnRestrictions(frozenset({AUTOMATION_WRITE_CAPABILITY, SLACK_WRITE_CAPABILITY}))
    if hook_source.startswith(("event_source:", "github_pr:")):
        return TurnRestrictions(frozenset({AUTOMATION_WRITE_CAPABILITY}))
    return TurnRestrictions()


def encode_stored_turn_restrictions(restrictions: TurnRestrictions) -> str | None:
    """Encode only denials for a durable run; no denials are stored as SQL NULL."""
    payload = restrictions.derived().to_dict()
    return json.dumps(payload, separators=(",", ":")) if payload is not None else None


def decode_stored_turn_restrictions(row: Row) -> TurnRestrictions:
    """Read a run's policy; only SQL NULL can fall back to legacy provenance."""
    raw = row["turn_restrictions_json"]
    if raw is None:
        return from_legacy_hook_source(row["hook_source"] if "hook_source" in row.keys() else None)  # noqa: SIM118
    try:
        payload = json.loads(str(raw))
    except (ValueError, RecursionError):
        payload = raw
    # JSON null in a populated column is malformed, not an unrestricted run.
    return parse_turn_restrictions(payload).derived()


def turn_restrictions_from_trusted_content(trusted_content: Mapping[str, object]) -> TurnRestrictions:
    """Read policy metadata only after the caller has authenticated its sender."""
    if TURN_RESTRICTIONS_KEY in trusted_content:
        return parse_turn_restrictions(trusted_content[TURN_RESTRICTIONS_KEY])
    return from_legacy_hook_source(trusted_content.get(HOOK_SOURCE_KEY))


def authenticated_content_denials(
    sender: object,
    content: object,
    is_managed_sender: Callable[[str], bool],
) -> TurnRestrictions:
    """Read only denials from content vouched for by a managed sender."""
    if isinstance(sender, str) and isinstance(content, Mapping) and is_managed_sender(sender):
        return turn_restrictions_from_trusted_content(content).derived()
    return UNRESTRICTED


def has_derived_turn_restrictions_stamp(content: object, restrictions: TurnRestrictions) -> bool:
    """Check that readback preserves exactly the derived denials, including absence."""
    if not isinstance(content, Mapping):
        return False
    stamp = restrictions.derived().to_dict()
    return content.get(TURN_RESTRICTIONS_KEY) == stamp if stamp is not None else TURN_RESTRICTIONS_KEY not in content


def extract_derived_turn_restrictions(*contents: Mapping[str, object]) -> TurnRestrictions:
    """Combine explicit content stamps, failing closed on malformed values without granting exceptions."""
    return TurnRestrictions.combine(
        parse_turn_restrictions(part[TURN_RESTRICTIONS_KEY]) for part in contents if TURN_RESTRICTIONS_KEY in part
    ).derived()


def restamp_derived_turn_restrictions(
    restrictions: TurnRestrictions,
    *contents: Mapping[str, object],
) -> list[dict[str, object]]:
    """Copy related payloads, stamping their combined derived denials on every copy."""
    combined = TurnRestrictions.combine((restrictions, extract_derived_turn_restrictions(*contents)))
    stamp = {TURN_RESTRICTIONS_KEY: policy} if (policy := combined.derived().to_dict()) is not None else {}
    return [{key: value for key, value in part.items() if key != TURN_RESTRICTIONS_KEY} | stamp for part in contents]
