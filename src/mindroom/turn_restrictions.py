"""Monotonic limits on what a turn may do, independent of identity and provenance labels."""

from __future__ import annotations

import hashlib
import json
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
    "DENY_ALL",
    "NO_TOOLS_DENIAL_MESSAGE",
    "SCRIPT_CHECK_WRITE_CAPABILITY",
    "SLACK_WRITE_CAPABILITY",
    "UNATTENDED_TURN_RESTRICTIONS",
    "UNRESTRICTED",
    "GitHubPRScope",
    "TurnRestrictions",
    "authenticated_content_denials",
    "decode_stored_turn_restrictions",
    "default_capability_denial_message",
    "draft_reopen_tombstone",
    "encode_stored_turn_restrictions",
    "extract_derived_turn_restrictions",
    "from_legacy_hook_source",
    "github_allowed_repos_digest",
    "is_draft_reopen_tombstone",
    "parse_turn_restrictions",
    "restamp_derived_turn_restrictions",
    "turn_restrictions_from_trusted_content",
]

ALL_CAPABILITIES = "*"
AUTOMATION_WRITE_CAPABILITY = "automation:write"
SCRIPT_CHECK_WRITE_CAPABILITY = "script_check:write"
SLACK_WRITE_CAPABILITY = "slack:write"
NO_TOOLS_DENIAL_MESSAGE = "Tools are disabled for this turn. Ask the user to request action in a new message."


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
    """Monotonic limits from the turn's inputs: capability denials or tool-free operation.

    A capability denial can carry one bound PR exception; ``no_tools`` disables all tools and allows no exception.
    """

    denied: frozenset[str] = frozenset()
    github_pr_scope: GitHubPRScope | None = None
    no_tools: bool = False

    def __post_init__(self) -> None:
        """Reject a PR exception unless it can apply to a specific automation denial."""
        if self.github_pr_scope is not None and self.no_tools:
            msg = "A GitHub PR exception cannot apply when tools are disabled."
            raise ValueError(msg)
        if self.github_pr_scope is not None and (self.denies_all or AUTOMATION_WRITE_CAPABILITY not in self.denied):
            msg = "A GitHub PR exception requires an automation write denial and no wildcard."
            raise ValueError(msg)

    @property
    def is_restricted(self) -> bool:
        """Whether any capabilities or all tool use are denied."""
        return bool(self.denied) or self.no_tools

    @property
    def denies_all(self) -> bool:
        """Whether the policy denies every capability, including unrecognized ones."""
        return ALL_CAPABILITIES in self.denied

    def denies(self, capability: str) -> bool:
        """Whether this capability requires an exception to run."""
        return self.denies_all or capability in self.denied

    def is_subsumed_by(self, other: TurnRestrictions) -> bool:
        """Whether the other policy covers every denial in this policy."""
        return (not self.no_tools or other.no_tools) and (
            other.denies_all or (not self.denies_all and self.denied <= other.denied)
        )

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
        no_tools = False
        scopes: set[GitHubPRScope | None] = set()
        for policy in policies:
            if policy is not None:
                denied.update(policy.denied)
                no_tools |= policy.no_tools
                if policy.denies(AUTOMATION_WRITE_CAPABILITY):
                    scopes.add(policy.github_pr_scope)
        return TurnRestrictions(
            frozenset(denied),
            scopes.pop() if not no_tools and ALL_CAPABILITIES not in denied and len(scopes) == 1 else None,
            no_tools=no_tools,
        )

    def to_dict(self) -> dict[str, object] | None:
        """Serialize only restricted turns, with canonical ordering of their denials."""
        if not self.is_restricted:
            return None
        result: dict[str, object] = {"denied": sorted(self.denied)}
        if self.no_tools:
            result["no_tools"] = True
        if self.github_pr_scope is not None:
            result["github_pr_scope"] = asdict(self.github_pr_scope)
        return result


UNRESTRICTED = TurnRestrictions()
DENY_ALL = TurnRestrictions(frozenset({ALL_CAPABILITIES}))
UNATTENDED_TURN_RESTRICTIONS = TurnRestrictions(frozenset({SCRIPT_CHECK_WRITE_CAPABILITY}))
_MALFORMED_TURN_RESTRICTIONS = TurnRestrictions(
    frozenset({ALL_CAPABILITIES, AUTOMATION_WRITE_CAPABILITY, SLACK_WRITE_CAPABILITY}),
    no_tools=True,
)

_DRAFT_REOPEN_TOMBSTONE: dict[str, object] = {TURN_RESTRICTIONS_KEY: TurnRestrictions(no_tools=True).to_dict()}


def draft_reopen_tombstone() -> dict[str, object]:
    """Build the provenance-only state that clears a resolved thread on a draft wake."""
    return _DRAFT_REOPEN_TOMBSTONE.copy()


def is_draft_reopen_tombstone(content: Mapping[str, object]) -> bool:
    """Match a draft reopen, without treating numeric truth values as a provenance stamp."""
    return (
        content == _DRAFT_REOPEN_TOMBSTONE
        and isinstance(policy := content.get(TURN_RESTRICTIONS_KEY), Mapping)
        and policy.get("no_tools") is True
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
    if not isinstance(raw, dict) or raw.keys() - {"denied", "github_pr_scope", "no_tools"}:
        raise ValueError
    denied = raw.get("denied")
    no_tools = raw.get("no_tools", False)
    if (
        not isinstance(no_tools, bool)
        or not isinstance(denied, list)
        or not (denied or no_tools)
        or not all(isinstance(cap, str) and cap for cap in denied)
    ):
        raise ValueError
    scope = _parse_scope(raw["github_pr_scope"]) if "github_pr_scope" in raw else None
    return TurnRestrictions(frozenset(denied), scope, no_tools=no_tools)


def parse_turn_restrictions(raw: object, *, allow_none: bool = False) -> TurnRestrictions:
    """Decode a trusted value, allowing null only in slots that write it for unrestricted turns."""
    if raw is None and allow_none:
        return UNRESTRICTED
    try:
        return _parse_restricted(raw)
    except ValueError:
        # Keep the tool function and authoring imports independent of the logging stack.
        from mindroom.logging_config import get_logger  # noqa: PLC0415

        get_logger(__name__).warning("Malformed turn restrictions; denying all tool use")
        return _MALFORMED_TURN_RESTRICTIONS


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
    """Encode derived restrictions for a durable run; unrestricted runs are stored as SQL NULL."""
    payload = restrictions.derived().to_dict()
    return json.dumps(payload, separators=(",", ":")) if payload is not None else None


def decode_stored_turn_restrictions(row: Row | Mapping[str, object]) -> TurnRestrictions:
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
    sender_id: str,
    content: Mapping[str, object],
    is_managed: Callable[[str], bool],
) -> TurnRestrictions:
    """Read only denials vouched for by the physical sender."""
    return turn_restrictions_from_trusted_content(content).derived() if is_managed(sender_id) else UNRESTRICTED


def extract_derived_turn_restrictions(content: Mapping[str, object]) -> TurnRestrictions:
    """Read an explicit denials stamp passed between the hook context and sender."""
    return (
        parse_turn_restrictions(content[TURN_RESTRICTIONS_KEY]).derived()
        if TURN_RESTRICTIONS_KEY in content
        else UNRESTRICTED
    )


def restamp_derived_turn_restrictions(content: dict[str, object], restrictions: TurnRestrictions) -> None:
    """Add denials to the hook context's private copy of the outgoing content."""
    combined = TurnRestrictions.combine((restrictions.derived(), extract_derived_turn_restrictions(content)))
    if (payload := combined.to_dict()) is not None:
        content[TURN_RESTRICTIONS_KEY] = payload
