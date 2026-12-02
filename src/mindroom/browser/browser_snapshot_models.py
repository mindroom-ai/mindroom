"""Data models, privacy redaction, AX node extraction, and formatters for browser snapshots."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    import weakref
    from collections.abc import Callable, Iterator, Mapping, Sequence

    from playwright.async_api import Frame

    from mindroom.browser.browser_dom_snapshot import DomNodeInfo

REDACTED_VALUE = "[REDACTED]"
MAX_SNAPSHOT_NAME_CHARS = 140
MAX_SNAPSHOT_VALUE_CHARS = 200

INTERACTIVE_AX_ROLES = frozenset(
    {
        "button",
        "checkbox",
        "columnheader",
        "combobox",
        "disclosuretriangle",
        "gridcell",
        "input",
        "link",
        "listbox",
        "menu",
        "menubar",
        "menuitem",
        "menuitemcheckbox",
        "menuitemradio",
        "option",
        "radio",
        "radiogroup",
        "rowheader",
        "scrollbar",
        "searchbox",
        "select",
        "slider",
        "spinbutton",
        "switch",
        "tab",
        "tablist",
        "textarea",
        "textbox",
        "treeitem",
    },
)
SKIPPED_CONTENT_ROLES = frozenset(
    {
        "generic",
        "iframe",
        "iframepresentational",
        "inlinetextbox",
        "none",
        "presentation",
        "rootwebarea",
        "webarea",
    },
)
IGNORED_DEPTH_ROLES = frozenset({"generic", "none", "presentation", "rootwebarea", "webarea"})

_SENSITIVE_AUTOCOMPLETE_TOKENS = frozenset(
    {"current-password", "new-password", "one-time-code", "cc-number", "cc-csc"},
)

_BEARER_RE = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{8,}")
_AWS_KEY_RE = re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")
_SK_KEY_RE = re.compile(r"\bsk[-_][A-Za-z0-9_-]{12,}\b")
_CARD_CANDIDATE_RE = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")


@dataclass(frozen=True, slots=True)
class SnapshotElement:
    """Compact accessibility + layout element captured from a browser page."""

    ref: str
    role: str
    name: str
    value: str | None = None
    focused: bool = False
    selected: bool = False
    checked: bool | str | None = None
    disabled: bool = False
    expanded: bool | None = None
    frame_id: str | None = None
    backend_dom_node_id: int | None = None
    bounds: tuple[float, float, float, float] | None = None
    selector: str | None = None
    tag: str = ""
    input_type: str = ""
    in_shadow_dom: bool = False
    is_main_frame: bool = True
    is_oopif: bool = False
    frame_url: str | None = None

    def to_aria_dict(self) -> dict[str, Any]:
        """Serialize into the backward-compatible ``aria`` snapshot element shape."""
        payload: dict[str, Any] = {
            "name": self.name,
            "ref": self.ref,
            "role": self.role,
            "selector": self.selector or "",
            "tag": self.tag,
            "type": self.input_type,
        }
        optional_values = (
            ("value", self.value),
            ("checked", self.checked),
            ("expanded", self.expanded),
            ("frameId", self.frame_id),
            ("backendDOMNodeId", self.backend_dom_node_id),
        )
        payload.update({key: val for key, val in optional_values if val is not None})
        payload.update(
            {
                key: True
                for key, flag in (
                    ("focused", self.focused),
                    ("selected", self.selected),
                    ("disabled", self.disabled),
                    ("shadowDom", self.in_shadow_dom),
                )
                if flag
            },
        )
        if self.bounds is not None:
            x, y, width, height = self.bounds
            payload["bounds"] = {
                "x": round(x, 1),
                "y": round(y, 1),
                "width": round(width, 1),
                "height": round(height, 1),
            }
        return payload


@dataclass(frozen=True, slots=True)
class CapturedAXSnapshot:
    """Raw snapshot output returned by the CDP AX + DOMSnapshot collector."""

    url: str
    title: str
    elements: tuple[SnapshotElement, ...]
    frame_refs: dict[str, weakref.ref[Frame]]


@dataclass(frozen=True, slots=True)
class FrameAXContext:
    """Per-frame DOMSnapshot lookup context used while extracting AX tree elements."""

    frame_id: str
    frame_url: str
    is_main_frame: bool
    is_oopif: bool
    dom_nodes: Mapping[int, DomNodeInfo] | None
    allowed_bids: set[int] | None


def is_luhn_valid(digits: str) -> bool:
    """Return whether a 13-19 digit string passes the Luhn checksum and is not all zeroes."""
    if not digits.isdigit() or not 13 <= len(digits) <= 19 or set(digits) == {"0"}:
        return False
    total = 0
    for idx, ch in enumerate(reversed(digits)):
        num = ord(ch) - ord("0")
        if idx % 2 == 1:
            num *= 2
            if num > 9:
                num -= 9
        total += num
    return total % 10 == 0


def _redact_card_match(match: re.Match[str]) -> str:
    candidate = match.group(0)
    digits = "".join(ch for ch in candidate if ch.isdigit())
    return REDACTED_VALUE if is_luhn_valid(digits) else candidate


def redact_secrets(text: str) -> str:
    """Redact bearer tokens, AWS keys, ``sk-`` API keys, and Luhn-valid card numbers."""
    if not text:
        return text
    cleaned = _BEARER_RE.sub(f"Bearer {REDACTED_VALUE}", text)
    cleaned = _AWS_KEY_RE.sub(REDACTED_VALUE, cleaned)
    cleaned = _SK_KEY_RE.sub(REDACTED_VALUE, cleaned)
    return _CARD_CANDIDATE_RE.sub(_redact_card_match, cleaned)


def is_sensitive_field(
    *,
    input_type: str = "",
    autocomplete: str = "",
    ax_properties: Mapping[str, Any] | None = None,
    role: str = "",
) -> bool:
    """Return whether an input should always mask its value as ``[REDACTED]``."""
    if input_type.strip().lower() == "password" or role.strip().lower() == "password":
        return True
    if autocomplete:
        lowered = autocomplete.lower()
        tokens = set(lowered.split())
        if tokens & _SENSITIVE_AUTOCOMPLETE_TOKENS or any(tok in lowered for tok in _SENSITIVE_AUTOCOMPLETE_TOKENS):
            return True
    if ax_properties:
        return ax_properties.get("password") is True or ax_properties.get("protected") is True
    return False


def _element_state_flags(element: SnapshotElement) -> list[str]:
    return [
        label
        for label, enabled in (
            ("focused", element.focused),
            ("selected", element.selected),
            ("checked", element.checked is True),
            ("checked=mixed", element.checked == "mixed"),
            ("disabled", element.disabled),
            ("expanded", element.expanded is True),
            ("collapsed", element.expanded is False),
            ("iframe", not element.is_main_frame),
            ("shadow", element.in_shadow_dom),
        )
        if enabled
    ]


type DialogActionKind = Literal["prompt_input", "accept", "dismiss"]


def format_snapshot_element_line(element: SnapshotElement) -> str:
    """Render one ``SnapshotElement`` as a compact AI-snapshot text line."""
    role_or_tag = element.role or element.tag or "element"
    base = f"[{element.ref}] {role_or_tag}"
    if element.name:
        base = f"{base}: {element.name}"
    if element.value:
        base = f'{base} = "{element.value}"'
    flags = _element_state_flags(element)
    return f"{base} [{', '.join(flags)}]" if flags else base


def build_dialog_snapshot_elements(
    dialog_type: str,
    *,
    prompt_value: str | None = None,
) -> tuple[tuple[SnapshotElement, DialogActionKind], ...]:
    """Build synthetic snapshot elements and dialog actions for an active JavaScript dialog."""
    normalized = dialog_type.strip().lower() or "alert"
    if normalized == "alert":
        return ((SnapshotElement(ref="e1", role="button", name="OK (accept alert)"), "accept"),)
    if normalized == "prompt":
        display_val = "" if prompt_value is None else prompt_value
        return (
            (SnapshotElement(ref="e1", role="textbox", name="Prompt input", value=display_val), "prompt_input"),
            (SnapshotElement(ref="e2", role="button", name="OK (accept prompt)"), "accept"),
            (SnapshotElement(ref="e3", role="button", name="Cancel (dismiss prompt)"), "dismiss"),
        )
    return (
        (SnapshotElement(ref="e1", role="button", name=f"OK (accept {normalized})"), "accept"),
        (SnapshotElement(ref="e2", role="button", name=f"Cancel (dismiss {normalized})"), "dismiss"),
    )


def format_dialog_snapshot_text(
    *,
    url: str,
    title: str,
    dialog_type: str,
    message: str,
    elements: Sequence[SnapshotElement],
    compact: bool = False,
) -> str:
    """Render an active JavaScript dialog snapshot in compact AI text format."""
    header = [f"URL: {url}", f"Title: {title}", f'Active JavaScript dialog ({dialog_type}): "{message}"']
    if not compact:
        header.append("Elements:")
    lines = [
        f'[{el.ref}] {el.role}: {el.name} = ""' if el.value == "" else format_snapshot_element_line(el)
        for el in elements
    ]
    return "\n".join([*header, *lines])


def _ax_str(field_obj: object) -> str:
    if not isinstance(field_obj, dict):
        return ""
    val = field_obj.get("value")
    return "" if val is None or isinstance(val, bool) else str(val)


def _ax_props(node: Mapping[str, Any]) -> dict[str, Any]:
    raw_props = node.get("properties")
    if not isinstance(raw_props, list):
        return {}
    return {
        entry["name"]: entry["value"].get("value")
        for entry in raw_props
        if isinstance(entry, dict) and isinstance(entry.get("name"), str) and isinstance(entry.get("value"), dict)
    }


def _dedupe_child_ids(nid: str, raw_children: object, by_id: Mapping[str, dict[str, Any]]) -> list[str]:
    if not isinstance(raw_children, list):
        return []
    seen_local: set[str] = set()
    child_list: list[str] = []
    for raw_cid in raw_children:
        cid = str(raw_cid)
        if cid != nid and cid in by_id and cid not in seen_local:
            seen_local.add(cid)
            child_list.append(cid)
    return child_list


def _build_ax_tree_index(
    ax_nodes: list[dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], dict[str, list[str]], list[str]]:
    by_id = {str(node["nodeId"]): node for node in ax_nodes if isinstance(node, dict) and "nodeId" in node}
    children_by_id: dict[str, list[str]] = {}
    referenced_children: set[str] = set()
    for nid, node in by_id.items():
        if child_list := _dedupe_child_ids(nid, node.get("childIds"), by_id):
            children_by_id[nid] = child_list
            referenced_children.update(child_list)

    for nid, node in by_id.items():
        if nid in referenced_children or (raw_pid := node.get("parentId")) is None:
            continue
        pid = str(raw_pid)
        if pid != nid and pid in by_id:
            children_by_id.setdefault(pid, []).append(nid)
            referenced_children.add(nid)

    root_ids = [nid for nid in by_id if nid not in referenced_children]
    return by_id, children_by_id, root_ids


def _ax_depth_step(node: Mapping[str, Any]) -> int:
    return 0 if node.get("ignored") or _ax_str(node.get("role")).lower() in IGNORED_DEPTH_ROLES else 1


def _walk_ax_preorder_from(
    start_ids: list[str],
    *,
    by_id: Mapping[str, dict[str, Any]],
    children_by_id: Mapping[str, list[str]],
    visited: set[str],
) -> Iterator[tuple[dict[str, Any], int]]:
    stack: list[tuple[str, int]] = [(nid, 0) for nid in reversed(start_ids)]
    while stack:
        nid, depth = stack.pop()
        if nid in visited:
            continue
        visited.add(nid)
        yield by_id[nid], depth
        if children := children_by_id.get(nid):
            stack.extend((cid, depth + _ax_depth_step(by_id[cid])) for cid in reversed(children) if cid not in visited)


def _iter_ax_nodes_preorder(
    ax_nodes: list[dict[str, Any]],
    by_id: Mapping[str, dict[str, Any]],
    children_by_id: Mapping[str, list[str]],
    root_ids: list[str],
) -> Iterator[tuple[dict[str, Any], int]]:
    visited: set[str] = set()
    yield from _walk_ax_preorder_from(root_ids, by_id=by_id, children_by_id=children_by_id, visited=visited)

    for node in ax_nodes:
        if not isinstance(node, dict):
            continue
        if "nodeId" not in node:
            yield node, 0
            continue
        nid = str(node["nodeId"])
        if nid not in visited:
            yield from _walk_ax_preorder_from([nid], by_id=by_id, children_by_id=children_by_id, visited=visited)


def _direct_child_text(
    node_id: str,
    by_id: Mapping[str, Mapping[str, Any]],
    children_by_id: Mapping[str, list[str]],
) -> str:
    parts: list[str] = []
    for cid in children_by_id.get(node_id, ()):
        child = by_id.get(cid)
        if child is None or child.get("ignored"):
            continue
        if _ax_str(child.get("role")).lower() == "statictext":
            label = _ax_str(child.get("name")).strip()
            if label:
                parts.append(label)
    return " ".join(parts)


def _parse_checked(raw_checked: object) -> bool | str | None:
    if raw_checked in {True, "true"}:
        return True
    if raw_checked == "mixed":
        return "mixed"
    return False if raw_checked in {False, "false"} else None


def _build_snapshot_element(
    node: Mapping[str, Any],
    ctx: FrameAXContext,
    by_id: Mapping[str, Mapping[str, Any]],
    children_by_id: Mapping[str, list[str]],
    *,
    interactive_only: bool,
) -> SnapshotElement | None:
    role = _ax_str(node.get("role")).strip()
    role_lower = role.lower()
    if not role:
        return None
    raw_bid = node.get("backendDOMNodeId")
    bid = raw_bid if isinstance(raw_bid, int) else None
    dom = ctx.dom_nodes.get(bid) if (ctx.dom_nodes is not None and bid is not None) else None
    props = _ax_props(node)

    is_text_leaf = role_lower in {"statictext", "inlinetextbox"}
    is_editable_host = (not is_text_leaf and bool(props.get("editable"))) or (
        dom is not None and dom.is_contenteditable
    )
    is_clickable_generic = role_lower == "generic" and dom is not None and dom.has_onclick
    if role_lower == "generic" and (is_editable_host or is_clickable_generic):
        role = "textbox" if is_editable_host else "button"
        role_lower = role
    elif role_lower in SKIPPED_CONTENT_ROLES:
        return None

    is_interactive = role_lower in INTERACTIVE_AX_ROLES or is_editable_host or is_clickable_generic
    if (interactive_only and not is_interactive) or (is_interactive and bid is None):
        return None
    if (ctx.allowed_bids is not None and (bid is None or bid not in ctx.allowed_bids)) or (
        ctx.dom_nodes is not None and bid is not None and (dom is None or not dom.visible)
    ):
        return None

    raw_name = _ax_str(node.get("name")) or (
        _direct_child_text(str(node.get("nodeId", "")), by_id, children_by_id) if is_clickable_generic else ""
    )
    name = redact_secrets(" ".join(raw_name.split())[:MAX_SNAPSHOT_NAME_CHARS])
    ax_val = _ax_str(node.get("value"))
    raw_val = ax_val if ax_val != "" else (dom.raw_value if dom is not None else None)
    if not interactive_only and not name and not raw_val and not is_interactive:
        return None

    sensitive = is_sensitive_field(
        input_type=dom.input_type if dom is not None else "",
        autocomplete=dom.autocomplete if dom is not None else "",
        ax_properties=props,
        role=role,
    )
    value = (
        REDACTED_VALUE
        if raw_val and sensitive
        else (redact_secrets(" ".join(raw_val.split()))[:MAX_SNAPSHOT_VALUE_CHARS] if raw_val else None)
    )
    return SnapshotElement(
        ref="",
        role=role,
        name=name,
        value=value,
        focused=bool(props.get("focused")),
        selected=bool(props.get("selected")),
        checked=_parse_checked(props.get("checked")),
        disabled=bool(props.get("disabled")),
        expanded=props.get("expanded") if isinstance(props.get("expanded"), bool) else None,
        frame_id=ctx.frame_id,
        backend_dom_node_id=bid,
        bounds=dom.bounds if dom is not None else None,
        selector=dom.selector if dom is not None else None,
        tag=dom.tag if dom is not None else "",
        input_type=dom.input_type if dom is not None else "",
        in_shadow_dom=dom.in_shadow_dom if dom is not None else False,
        is_main_frame=ctx.is_main_frame,
        is_oopif=ctx.is_oopif,
        frame_url=ctx.frame_url,
    )


def _should_pierce_frame_owner(ctx: FrameAXContext, bid: int) -> bool:
    if ctx.allowed_bids is not None and bid not in ctx.allowed_bids:
        return False
    if ctx.dom_nodes is None:
        return True
    dom = ctx.dom_nodes.get(bid)
    return dom is not None and dom.visible


def extract_ax_elements(
    ax_nodes: list[dict[str, Any]],
    ctx: FrameAXContext,
    *,
    interactive_only: bool,
    max_depth: int,
    remaining_limit: int,
    child_frame_resolvers: Mapping[int, Callable[[int], Sequence[SnapshotElement]]] | None = None,
    consumed_owners: set[int] | None = None,
) -> list[SnapshotElement]:
    """Extract filtered, redacted ``SnapshotElement`` records from one frame's AX tree."""
    if remaining_limit <= 0 or not ax_nodes:
        return []
    by_id, children_by_id, root_ids = _build_ax_tree_index(ax_nodes)
    results: list[SnapshotElement] = []
    for node, depth in _iter_ax_nodes_preorder(ax_nodes, by_id, children_by_id, root_ids):
        if len(results) >= remaining_limit:
            break
        raw_bid = node.get("backendDOMNodeId")
        bid = raw_bid if isinstance(raw_bid, int) else None
        resolver = child_frame_resolvers.get(bid) if (bid is not None and child_frame_resolvers is not None) else None
        if node.get("ignored") or depth > max_depth:
            if resolver is not None and consumed_owners is not None and bid is not None:
                consumed_owners.add(bid)
            continue
        if resolver is not None and bid is not None:
            if consumed_owners is not None:
                consumed_owners.add(bid)
            if _should_pierce_frame_owner(ctx, bid):
                results.extend(resolver(remaining_limit - len(results)))
            continue
        element = _build_snapshot_element(node, ctx, by_id, children_by_id, interactive_only=interactive_only)
        if element is not None:
            results.append(element)
    return results


__all__ = [
    "IGNORED_DEPTH_ROLES",
    "INTERACTIVE_AX_ROLES",
    "MAX_SNAPSHOT_NAME_CHARS",
    "MAX_SNAPSHOT_VALUE_CHARS",
    "REDACTED_VALUE",
    "SKIPPED_CONTENT_ROLES",
    "CapturedAXSnapshot",
    "DialogActionKind",
    "FrameAXContext",
    "SnapshotElement",
    "build_dialog_snapshot_elements",
    "extract_ax_elements",
    "format_dialog_snapshot_text",
    "format_snapshot_element_line",
    "is_luhn_valid",
    "is_sensitive_field",
    "redact_secrets",
]
