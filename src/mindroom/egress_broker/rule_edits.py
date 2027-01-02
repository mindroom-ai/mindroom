"""One targeted rule change that can be shown literally on an Agent Keys approval card."""

from __future__ import annotations

import json
import re
from itertools import chain
from typing import TYPE_CHECKING

from mindroom.config.egress_broker import EgressService
from mindroom.egress_broker.rules import rule_covers_host_port, rule_host_ports_overlap, rule_selectors_overlap

if TYPE_CHECKING:
    from mindroom.config.egress_broker import EgressAuth, EgressBrokerConfig, EgressRule

__all__ = ["review_rule_edit"]

_HOST_LABEL = r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?"
_REVIEWABLE_HOST = re.compile(rf"(?:\*\.)?{_HOST_LABEL}(?:\.{_HOST_LABEL})*")
_FIELDS = {"host", "port", "path_prefix", "auth"}
_AUTH_FIELDS = {
    "bearer": {"type"},
    "basic": {"type", "username"},
    "header": {"type", "name", "template"},
    "query": {"type", "name", "template"},
}


def _parse_fields(fields: dict[str, object]) -> None:
    if "port" in fields and fields["port"] is not None and type(fields["port"]) is not int:
        msg = "Rule port must be an integer or null for any port."
        raise ValueError(msg)
    if "auth" in fields:
        auth = fields["auth"]
        kind = auth.get("type") if isinstance(auth, dict) else None
        if not isinstance(auth, dict) or not isinstance(kind, str) or auth.keys() - _AUTH_FIELDS.get(kind, set()):
            msg = "Give a complete rule auth object with only the fields for its auth type."
            raise ValueError(msg)


def _literal(value: str) -> str:
    # Delimit the values independently, and refuse invisible or visually ambiguous characters in routing operands.
    if not value.isascii() or not value.isprintable():
        msg = "The approval card cannot safely show this rule for review."
        raise ValueError(msg)
    return json.dumps(value)


def _auth_details(auth: EgressAuth | None) -> str:
    assert auth is not None  # An editable service always sends credentials.
    if auth.type == "basic" or (auth.type in {"header", "query"} and auth.template != "{secret}"):
        msg = "The approval card cannot safely show this rule's authentication details for review."
        raise ValueError(msg)
    if auth.type == "bearer":
        return 'bearer in header "Authorization"'
    assert auth.name is not None
    return f"{auth.type} {_literal(auth.name)} (key as-is)"


def _rule_details(rule: EgressRule) -> str:
    if not _REVIEWABLE_HOST.fullmatch(rule.host) or len(rule.host) > 253:
        msg = "The approval card cannot safely show this host for review."
        raise ValueError(msg)
    if any(char in rule.path_prefix for char in " ?#\\"):
        msg = "The approval card cannot safely show this path prefix for review."
        raise ValueError(msg)
    port = "any port" if rule.port is None else f"port {rule.port}"
    return f"{_literal(rule.host)}, {port}, path prefix {_literal(rule.path_prefix)}; {_auth_details(rule.auth)}"


def _routing_fields(rule: EgressRule) -> tuple[object, ...]:
    auth = rule.auth
    assert auth is not None
    # Compare what the broker uses, not which defaults the tool reproduced or the casing of a header name.
    fields = (rule.host, rule.port, rule.path_prefix, auth.type)
    if auth.type == "basic":
        return (*fields, auth.username)
    if auth.type in {"header", "query"}:
        assert auth.name is not None
        return (*fields, auth.name.lower() if auth.type == "header" else auth.name, auth.template)
    return fields


def _changed_rules(
    old: EgressService,
    operation: object,
) -> tuple[EgressService, str, int]:
    if not isinstance(operation, dict):
        msg = "Give `rule` as an object with one action: add, update, or remove."
        raise ValueError(msg)  # noqa: TRY004 - tool argument refusal
    fields = dict(operation)
    action = fields.pop("action", None)
    number = fields.pop("number", None) if action in ("update", "remove") else None
    if action == "add" and not fields.keys() - _FIELDS:
        position = len(old.rules)
    elif action in ("update", "remove") and not fields.keys() - (_FIELDS if action == "update" else set()):
        if type(number) is not int or not 1 <= number <= len(old.rules):
            msg = "Rule number must be an integer from the ordered rule list, starting at 1."
            raise ValueError(msg)
        position = number - 1
    else:
        msg = "Give one rule action and only its fields: add, update by number, or remove by number."
        raise ValueError(msg)
    _parse_fields(fields)
    rules = [rule.model_dump(mode="json", exclude_unset=True) for rule in old.rules]
    if action == "add":
        rules.append(fields)
    elif action == "update":
        rules[position] = {**rules[position], **fields}
    else:
        if len(rules) == 1:
            msg = "You cannot remove the last rule of a service."
            raise ValueError(msg)
        del rules[position]
    candidate = EgressService.model_validate({**old.authored_model_dump(), "rules": rules})
    if action == "update" and _routing_fields(candidate.rules[position]) == _routing_fields(old.rules[position]):
        msg = "There are no changes to approve."
        raise ValueError(msg)
    assert isinstance(action, str)
    return candidate, action, position


def review_rule_edit(
    old: EgressService,
    operation: object,
    *,
    key_present: bool,
    service_name: str,
    operator: EgressBrokerConfig,
    effective: EgressBrokerConfig,
) -> tuple[EgressService, str, str]:
    """Return the candidate, exact changed rule and effects; do not describe unrelated auth settings."""
    candidate, action, position = _changed_rules(old, operation)
    before = None if action == "add" else old.rules[position]
    after = None if action == "remove" else candidate.rules[position]
    # A competing selector can shadow the changed rule, or take over when it moves or goes away.
    # The card describes only this rule; leave overlapping routing decisions to the editor.
    others = {name: service for name, service in effective.services.items() if name != service_name}
    other_rules = (rule for service in others.values() for rule in service.rules)
    remaining = chain(old.rules[:position], old.rules[position + 1 :], other_rules)
    if any(
        (before is not None and rule_selectors_overlap(before, other))
        or (after is not None and rule_selectors_overlap(after, other))
        for other in remaining
    ):
        msg = "The edited rule overlaps another active rule; the card cannot show the routing change exactly."
        raise ValueError(msg)
    if old.restrict_to_rules:
        # The store's host/port restriction can gate an operator credential even on a disjoint path.
        siblings = tuple(
            rule
            for name, service in others.items()
            if name not in operator.services and (service.restrict_to_rules or service.restrict_only)
            for rule in service.rules
        )
        if any(
            changed is not None
            and not any(rule_covers_host_port(rule, changed) for rule in chain(opposite.rules, siblings))
            and any(
                rule_host_ports_overlap(changed, rule)
                for service in operator.services.values()
                if not service.restrict_only
                for rule in service.rules
            )
            for changed, opposite in ((before, candidate), (after, old))
        ):
            msg = "The edit changes host or port restriction coverage the card cannot show exactly."
            raise ValueError(msg)
    if before is None:
        assert after is not None
        detail = f"{action.title()} rule {position + 1}: {_rule_details(after)}"
        key_effect = "This rule permits sending it on matching requests only if administrator policy allows."
    elif after is None:
        detail = f"{action.title()} rule {position + 1}: {_rule_details(before)}"
        key_effect = "This rule will no longer permit sending it; other rules still apply."
    else:
        detail = f"{action.title()} rule {position + 1}: {_rule_details(before)} → {_rule_details(after)}"
        key_effect = "The updated rule permits sending it on matching requests only if administrator policy allows."
    effects = [
        f"The saved key is unchanged. {key_effect}" if key_present else "No key is saved; this edit adds none.",
        "Changing rules can also change which paths this store allows on matching hosts and ports.",
    ]
    if any(rule is not None and rule.host.startswith("*.") for rule in (before, after)):
        effects.append("A wildcard matches any single subdomain label.")
    if any(rule is not None and rule.auth is not None and rule.auth.type == "query" for rule in (before, after)):
        effects.append("URL query authentication can expose the key in URLs and logs.")
    if old.preset is not None and "rules" not in old.model_fields_set:
        effects.append(f"This replaces the inherited {old.preset} rules; future preset rule changes will not apply.")
    return candidate, detail, " ".join(effects)
