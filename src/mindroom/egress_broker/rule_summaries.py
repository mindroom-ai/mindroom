"""Project ordered egress rules without usernames, template text or keys."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel

if TYPE_CHECKING:
    from mindroom.config.egress_broker import EgressAuth, EgressService

__all__ = ["EgressRuleLocation", "EgressRuleSummary", "rule_summaries"]


class EgressRuleLocation(BaseModel):
    """Where one rule applies: its host, port, and path prefix."""

    host: str
    port: int | None
    path_prefix: str


type _EgressAuthKind = Literal["bearer", "basic", "header", "query", "template"]


class EgressRuleSummary(EgressRuleLocation):
    """Where one rule applies and how it sends the key, for a client that shows what a service covers.

    `auth_type` is `bearer`, `basic`, `header`, `query`, or `template` (a header whose value is a template other than
    the bare key), and `auth_name` the header or query parameter name (null for `bearer` and `basic`). Both are null
    for a `restrict_only` service, which sends nothing. Never the key, a template's text, or a basic username.
    """

    auth_type: _EgressAuthKind | None
    auth_name: str | None


def _auth_summary(service: EgressService, auth: EgressAuth | None) -> tuple[_EgressAuthKind | None, str | None]:
    if service.restrict_only or auth is None:
        return None, None
    if auth.type in {"bearer", "basic"}:
        return auth.type, None
    if auth.type == "header" and auth.template != "{secret}":
        return "template", auth.name
    return auth.type, auth.name


def rule_summaries(service: EgressService) -> list[EgressRuleSummary]:
    """Describe where a service's rules apply and how each sends the key, in rule order."""
    summaries = []
    for rule in service.rules:
        auth_type, auth_name = _auth_summary(service, rule.auth)
        summaries.append(
            EgressRuleSummary(
                host=rule.host,
                port=rule.port,
                path_prefix=rule.path_prefix,
                auth_type=auth_type,
                auth_name=auth_name,
            ),
        )
    return summaries
