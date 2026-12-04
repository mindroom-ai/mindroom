"""Pure indexing of CDP ``DOMSnapshot.captureSnapshot`` documents."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable

_CSS_IDENT_SAFE_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_-]*$")
_OPACITY_ZERO_TOGGLE_INPUT_TYPES = frozenset({"checkbox", "radio"})
_OPACITY_ZERO_ARIA_ROLES = frozenset({"checkbox", "radio", "switch"})


@dataclass(frozen=True, slots=True)
class _DomSelectorTable:
    """Compact O(N) per-document arrays for lazy CSS selector construction."""

    parent_indices: list[int]
    elem_tags: list[str]
    nth_of_type: list[int]
    sibling_tag_counts: dict[tuple[int, str], int]
    ids_by_node: dict[int, str]
    id_counts: dict[str, int]


@dataclass(frozen=True, slots=True)
class _ParsedNodeAttrs:
    """Subset of DOM attributes needed for snapshot visibility, redaction, and selectors."""

    elem_id: str
    input_type: str
    autocomplete: str
    attr_value: str | None
    is_contenteditable: bool
    has_onclick: bool
    role: str = ""
    aria_hidden: bool = False
    is_inert: bool = False


_EMPTY_NODE_ATTRS = _ParsedNodeAttrs(
    elem_id="",
    input_type="",
    autocomplete="",
    attr_value=None,
    is_contenteditable=False,
    has_onclick=False,
)


@dataclass(frozen=True, slots=True)
class DomNodeInfo:
    """Layout, visibility, attribute, and Shadow DOM metadata for one DOMSnapshot node."""

    backend_node_id: int
    tag: str
    input_type: str
    autocomplete: str
    raw_value: str | None
    visible: bool
    bounds: tuple[float, float, float, float] | None
    in_shadow_dom: bool
    is_contenteditable: bool = False
    has_onclick: bool = False
    _selector_table: _DomSelectorTable | None = field(default=None, repr=False, compare=False)
    _selector_node_idx: int = field(default=-1, repr=False, compare=False)

    @property
    def selector(self) -> str | None:
        """Lazily build a CSS selector for this node on demand."""
        if self._selector_table is None or self._selector_node_idx < 0:
            return None
        return _build_dom_selector(self._selector_table, self._selector_node_idx)


def _safe_str(strings: list[str], index: object) -> str:
    if isinstance(index, int) and 0 <= index < len(strings):
        return strings[index]
    return ""


def _css_escape_id(raw_id: str) -> str:
    if _CSS_IDENT_SAFE_RE.match(raw_id):
        return f"#{raw_id}"
    escaped = re.sub(r"([^A-Za-z0-9_-])", r"\\\1", raw_id)
    if escaped and escaped[0].isdigit():
        escaped = f"\\3{escaped[0]} {escaped[1:]}"
    return f"#{escaped}"


def _parse_opacity(raw: str) -> float:
    try:
        return float(raw)
    except ValueError:
        return 1.0


def _compute_doc_offsets(
    documents: list[Any],
    *,
    base_offset: tuple[float, float],
) -> dict[int, tuple[float, float]]:
    doc_offsets: dict[int, tuple[float, float]] = {0: base_offset}
    for doc_idx, doc in enumerate(documents):
        if not isinstance(doc, dict):
            continue
        nodes = doc.get("nodes") or {}
        layout = doc.get("layout") or {}
        layout_by_node = {ni: i for i, ni in enumerate(layout.get("nodeIndex") or []) if isinstance(ni, int)}
        bounds_list = layout.get("bounds") or []
        content_docs = nodes.get("contentDocumentIndex") or {}
        ox, oy = doc_offsets.get(doc_idx, base_offset)
        for node_i, child_doc_i in zip(
            content_docs.get("index") or [],
            content_docs.get("value") or [],
            strict=False,
        ):
            if not isinstance(child_doc_i, int):
                continue
            li = layout_by_node.get(node_i)
            if li is not None and li < len(bounds_list) and len(bounds_list[li]) >= 2:
                doc_offsets[child_doc_i] = (ox + float(bounds_list[li][0]), oy + float(bounds_list[li][1]))
            else:
                doc_offsets[child_doc_i] = (ox, oy)
    return doc_offsets


def _build_dom_selector(table: _DomSelectorTable, node_idx: int) -> str | None:
    node_id = table.ids_by_node.get(node_idx)
    if node_id and table.id_counts.get(node_id) == 1:
        return _css_escape_id(node_id)
    parts: list[str] = []
    curr = node_idx
    node_count = len(table.elem_tags)
    for _ in range(12):
        if curr < 0 or curr >= node_count:
            break
        tag = table.elem_tags[curr]
        if not tag:
            break
        curr_id = table.ids_by_node.get(curr)
        if curr_id and table.id_counts.get(curr_id) == 1:
            parts.append(_css_escape_id(curr_id))
            break
        parent = table.parent_indices[curr]
        part = tag
        if parent >= 0 and table.sibling_tag_counts.get((parent, tag), 0) > 1:
            part = f"{tag}:nth-of-type({table.nth_of_type[curr]})"
        parts.append(part)
        curr = parent
    if not parts:
        return None
    parts.reverse()
    return " > ".join(parts)


_TRACKED_DOM_ATTRS = frozenset(
    {"id", "type", "autocomplete", "value", "contenteditable", "onclick", "role", "aria-hidden", "inert"},
)


def _parse_node_attrs(raw_attrs: list[int], strings: list[str]) -> _ParsedNodeAttrs:
    if not raw_attrs:
        return _EMPTY_NODE_ATTRS
    vals: dict[str, str] = {}
    for pos in range(0, len(raw_attrs) - 1, 2):
        key = _safe_str(strings, raw_attrs[pos]).lower()
        if key in _TRACKED_DOM_ATTRS:
            vals[key] = _safe_str(strings, raw_attrs[pos + 1])
    if not vals:
        return _EMPTY_NODE_ATTRS
    ce_val = vals.get("contenteditable")
    return _ParsedNodeAttrs(
        elem_id=vals.get("id", ""),
        input_type=vals.get("type", "").strip(),
        autocomplete=vals.get("autocomplete", "").strip(),
        attr_value=vals.get("value"),
        is_contenteditable=ce_val is not None and ce_val.strip().lower() != "false",
        has_onclick="onclick" in vals,
        role=vals.get("role", "").strip().lower(),
        aria_hidden=vals.get("aria-hidden", "").strip().lower() == "true",
        is_inert="inert" in vals,
    )


def _zero_opacity_flags(tag: str, attrs: _ParsedNodeAttrs) -> tuple[bool, bool]:
    """Return ``(allow_own_zero_opacity, allow_zero_size)`` for accessible custom form controls."""
    role = attrs.role.split(None, 1)[0] if attrs.role else ""
    if attrs.aria_hidden or attrs.is_inert or role in {"none", "presentation"}:
        return False, False
    input_type = attrs.input_type.lower() if tag == "input" else ""
    is_native_toggle = input_type in _OPACITY_ZERO_TOGGLE_INPUT_TYPES
    return is_native_toggle or input_type == "file" or role in _OPACITY_ZERO_ARIA_ROLES, is_native_toggle


def _build_input_value_map(nodes: dict[str, Any], strings: list[str]) -> dict[int, str]:
    input_val_map: dict[int, str] = {}
    input_values = nodes.get("inputValue") or {}
    for ni, vi in zip(input_values.get("index") or [], input_values.get("value") or [], strict=False):
        if isinstance(ni, int):
            input_val_map[ni] = _safe_str(strings, vi)
    return input_val_map


def _record_selector_node(
    table: _DomSelectorTable,
    *,
    idx: int,
    parent: int,
    elem_tag: str,
    elem_id: str,
    in_shadow: bool,
) -> None:
    table.parent_indices.append(parent)
    table.elem_tags.append(elem_tag)
    if elem_tag and parent >= 0:
        key = (parent, elem_tag)
        nth = table.sibling_tag_counts.get(key, 0) + 1
        table.sibling_tag_counts[key] = nth
        table.nth_of_type.append(nth)
    else:
        table.nth_of_type.append(0)
    if not in_shadow and elem_id:
        table.ids_by_node[idx] = elem_id
        table.id_counts[elem_id] = table.id_counts.get(elem_id, 0) + 1


def _make_subtree_hidden_checker(
    node_count: int,
    parent_indices: list[int],
    layout_by_node: dict[int, int],
    styles_list: list[Any],
    strings: list[str],
) -> Callable[[int], bool]:
    cache: dict[int, bool] = {}

    def _hidden(idx: int) -> bool:
        if (cached := cache.get(idx)) is not None:
            return cached
        path: list[int] = []
        seen: set[int] = set()
        curr = idx
        result = False
        while 0 <= curr < node_count and curr not in seen:
            if (cached := cache.get(curr)) is not None:
                result = cached
                break
            seen.add(curr)
            path.append(curr)
            li = layout_by_node.get(curr)
            if li is not None and li < len(styles_list):
                st = styles_list[li]
                opacity = _parse_opacity(_safe_str(strings, st[0])) if len(st) > 0 else 1.0
                display = _safe_str(strings, st[2]).lower() if len(st) > 2 else ""
                if opacity <= 0.0 or display == "none":
                    result = True
                    break
            curr = parent_indices[curr] if curr < len(parent_indices) else -1
        for node_i in path:
            cache[node_i] = result
        return result

    return _hidden


def _compute_node_layout(
    idx: int,
    *,
    parent: int,
    layout_by_node: dict[int, int],
    bounds_list: list[Any],
    styles_list: list[Any],
    strings: list[str],
    offset: tuple[float, float],
    hidden_fn: Callable[[int], bool],
    allow_own_zero_opacity: bool = False,
    allow_zero_size: bool = False,
) -> tuple[tuple[float, float, float, float] | None, bool]:
    li = layout_by_node.get(idx)
    if li is None or li >= len(bounds_list) or len(bounds_list[li]) < 4:
        return None, False
    ox, oy = offset
    bx, by, bw, bh = (float(v) for v in bounds_list[li][:4])
    st = styles_list[li] if li < len(styles_list) else ()
    opacity = _parse_opacity(_safe_str(strings, st[0])) if len(st) > 0 else 1.0
    vis_str = _safe_str(strings, st[1]).lower() if len(st) > 1 else ""
    display = _safe_str(strings, st[2]).lower() if len(st) > 2 else ""
    ancestor_hidden = parent >= 0 and hidden_fn(parent)
    own_hidden = display == "none" or (opacity <= 0.0 and not allow_own_zero_opacity)
    has_box = (bw >= 0 and bh >= 0) if allow_zero_size else (bw > 0 and bh > 0)
    visible = has_box and vis_str not in {"hidden", "collapse"} and not ancestor_hidden and not own_hidden
    return (ox + bx, oy + by, bw, bh), visible


def _index_single_document(
    doc: dict[str, Any],
    *,
    strings: list[str],
    offset: tuple[float, float],
    is_main_doc: bool,
) -> tuple[str, dict[int, DomNodeInfo], dict[int, int]] | None:
    frame_id = _safe_str(strings, doc.get("frameId"))
    if not frame_id:
        return None
    nodes = doc.get("nodes") or {}
    layout = doc.get("layout") or {}
    parent_indices: list[int] = nodes.get("parentIndex") or []
    node_types: list[int] = nodes.get("nodeType") or []
    node_names: list[int] = nodes.get("nodeName") or []
    backend_ids: list[int] = nodes.get("backendNodeId") or []
    attrs_list: list[list[int]] = nodes.get("attributes") or []
    shadow_indices = set((nodes.get("shadowRootType") or {}).get("index") or [])
    input_val_map = _build_input_value_map(nodes, strings)
    layout_by_node = {ni: i for i, ni in enumerate(layout.get("nodeIndex") or []) if isinstance(ni, int)}
    styles_list, bounds_list = layout.get("styles") or [], layout.get("bounds") or []
    _hidden = _make_subtree_hidden_checker(len(backend_ids), parent_indices, layout_by_node, styles_list, strings)
    selector_table = (
        _DomSelectorTable(
            parent_indices=[],
            elem_tags=[],
            nth_of_type=[],
            sibling_tag_counts={},
            ids_by_node={},
            id_counts={},
        )
        if is_main_doc
        else None
    )

    frame_nodes: dict[int, DomNodeInfo] = {}
    node_parent_bids: dict[int, int] = {}
    for idx, bid in enumerate(backend_ids):
        parent = parent_indices[idx] if idx < len(parent_indices) else -1
        is_elem = idx < len(node_types) and node_types[idx] == 1
        tag = _safe_str(strings, node_names[idx]).lower() if idx < len(node_names) else ""
        in_shadow = idx in shadow_indices
        attrs = _parse_node_attrs(attrs_list[idx] if idx < len(attrs_list) else [], strings)
        if selector_table is not None:
            _record_selector_node(
                selector_table,
                idx=idx,
                parent=parent,
                elem_tag=tag if is_elem else "",
                elem_id=attrs.elem_id,
                in_shadow=in_shadow,
            )
        if not isinstance(bid, int):
            continue
        if 0 <= parent < len(backend_ids) and isinstance(backend_ids[parent], int):
            node_parent_bids[bid] = backend_ids[parent]
        allow_zero_op, allow_zero_sz = _zero_opacity_flags(tag, attrs) if is_elem else (False, False)
        bounds, visible = _compute_node_layout(
            idx,
            parent=parent,
            layout_by_node=layout_by_node,
            bounds_list=bounds_list,
            styles_list=styles_list,
            strings=strings,
            offset=offset,
            hidden_fn=_hidden,
            allow_own_zero_opacity=allow_zero_op,
            allow_zero_size=allow_zero_sz,
        )
        raw_val = input_val_map.get(idx, attrs.attr_value)
        can_select = selector_table is not None and not in_shadow and is_elem
        frame_nodes[bid] = DomNodeInfo(
            backend_node_id=bid,
            tag=tag,
            input_type=attrs.input_type,
            autocomplete=attrs.autocomplete,
            raw_value=raw_val,
            visible=visible,
            bounds=bounds,
            in_shadow_dom=in_shadow,
            is_contenteditable=attrs.is_contenteditable,
            has_onclick=attrs.has_onclick,
            _selector_table=selector_table if can_select else None,
            _selector_node_idx=idx if can_select else -1,
        )
    return frame_id, frame_nodes, node_parent_bids


def index_dom_snapshot_documents(
    snapshot_payload: dict[str, Any],
    *,
    base_offset: tuple[float, float] = (0.0, 0.0),
    is_oopif: bool = False,
) -> tuple[dict[str, dict[int, DomNodeInfo]], dict[str, dict[int, int]]]:
    """Index ``DOMSnapshot.captureSnapshot`` documents by ``frame_id -> {backend_node_id: DomNodeInfo}``."""
    strings = snapshot_payload.get("strings")
    documents = snapshot_payload.get("documents")
    if not isinstance(strings, list) or not isinstance(documents, list):
        return {}, {}

    doc_offsets = _compute_doc_offsets(documents, base_offset=base_offset)
    by_frame: dict[str, dict[int, DomNodeInfo]] = {}
    parents_by_frame: dict[str, dict[int, int]] = {}
    for doc_idx, doc in enumerate(documents):
        if not isinstance(doc, dict):
            continue
        indexed = _index_single_document(
            doc,
            strings=strings,
            offset=doc_offsets.get(doc_idx, base_offset),
            is_main_doc=doc_idx == 0 and not is_oopif,
        )
        if indexed is None:
            continue
        frame_id, frame_nodes, node_parent_bids = indexed
        by_frame[frame_id] = frame_nodes
        parents_by_frame[frame_id] = node_parent_bids
    return by_frame, parents_by_frame


def extract_dom_frame_owners(snapshot_payload: dict[str, Any]) -> dict[str, tuple[str, int]]:
    """Map each same-process child ``frame_id`` to ``(parent_frame_id, owner_backend_node_id)``."""
    strings = snapshot_payload.get("strings")
    documents = snapshot_payload.get("documents")
    if not isinstance(strings, list) or not isinstance(documents, list):
        return {}
    doc_frame_ids = [_safe_str(strings, doc.get("frameId")) if isinstance(doc, dict) else "" for doc in documents]
    owners: dict[str, tuple[str, int]] = {}
    for doc_idx, doc in enumerate(documents):
        parent_fid = doc_frame_ids[doc_idx]
        if not parent_fid or not isinstance(doc, dict):
            continue
        nodes = doc.get("nodes") or {}
        backend_ids = nodes.get("backendNodeId") or []
        content_docs = nodes.get("contentDocumentIndex") or {}
        for node_i, child_doc_i in zip(
            content_docs.get("index") or [],
            content_docs.get("value") or [],
            strict=False,
        ):
            if (
                isinstance(node_i, int)
                and isinstance(child_doc_i, int)
                and 0 <= node_i < len(backend_ids)
                and 0 <= child_doc_i < len(doc_frame_ids)
                and isinstance(backend_ids[node_i], int)
                and doc_frame_ids[child_doc_i]
            ):
                owners[doc_frame_ids[child_doc_i]] = (parent_fid, backend_ids[node_i])
    return owners


def collect_descendant_bids(root_bid: int, parent_bids: dict[int, int]) -> set[int]:
    """Return ``root_bid`` and all descendant backend node IDs in ``parent_bids``."""
    children: dict[int, list[int]] = {}
    for bid, parent_bid in parent_bids.items():
        children.setdefault(parent_bid, []).append(bid)
    allowed = {root_bid}
    stack = [root_bid]
    while stack:
        curr = stack.pop()
        for child in children.get(curr, ()):
            if child not in allowed:
                allowed.add(child)
                stack.append(child)
    return allowed


SNAPSHOT_JS = """
({ selector, limit, depth, interactiveOnly, nameLimit }) => {
  const root = selector ? document.querySelector(selector) : (document.body || document.documentElement);
  if (!root) return [];

  const maxItems = Math.max(1, Number.isFinite(limit) ? Number(limit) : 200);
  const maxDepth = Math.max(1, Number.isFinite(depth) ? Math.floor(depth) : 12);

  const isInertOrAriaHidden = (el) => el.hasAttribute("inert") || el.getAttribute("aria-hidden") === "true";
  const opacityVal = (style) => {
    const val = Number.parseFloat(style.opacity);
    return Number.isFinite(val) ? val : 1;
  };
  const controlFlags = (el) => {
    const role = ((el.getAttribute("role") || "").trim().toLowerCase().split(/\\s+/)[0] || "");
    if (isInertOrAriaHidden(el) || role === "none" || role === "presentation") return [false, false];
    const type = el.tagName.toLowerCase() === "input" ? (el.getAttribute("type") || "").trim().toLowerCase() : "";
    const isToggle = type === "checkbox" || type === "radio";
    return [isToggle || type === "file" || role === "checkbox" || role === "radio" || role === "switch", isToggle];
  };
  const isVisible = (el, computedStyle) => {
    if (!(el instanceof HTMLElement) || isInertOrAriaHidden(el)) return false;
    const style = computedStyle || window.getComputedStyle(el);
    if (style.display === "none" || style.visibility === "hidden" || style.visibility === "collapse") return false;
    const [allowZeroOp, allowZeroSz] = controlFlags(el);
    if (opacityVal(style) <= 0 && !allowZeroOp) return false;
    const rect = el.getBoundingClientRect();
    return (rect.width > 0 && rect.height > 0) || (allowZeroSz && el.getClientRects().length > 0 && rect.width >= 0 && rect.height >= 0);
  };

  const isInteractive = (el) => {
    const tag = el.tagName.toLowerCase();
    if (["a", "button", "input", "select", "textarea", "summary", "option", "label"].includes(tag)) return true;
    if (el.hasAttribute("contenteditable")) return true;
    if (el.hasAttribute("onclick")) return true;
    const role = (el.getAttribute("role") || "").trim();
    return role.length > 0;
  };

  const inferRole = (el) => {
    const explicit = (el.getAttribute("role") || "").trim();
    if (explicit) return explicit;
    const tag = el.tagName.toLowerCase();
    if (tag === "a") return "link";
    if (tag === "button") return "button";
    if (tag === "input") return "input";
    if (tag === "select") return "select";
    if (tag === "textarea") return "textbox";
    return "";
  };

  const siblingCache = new WeakMap();
  const siblingsFor = (parent) => {
    let info = siblingCache.get(parent);
    if (!info) {
      const counts = new Map();
      const indices = new WeakMap();
      for (let child = parent.firstElementChild; child; child = child.nextElementSibling) {
        const tag = child.tagName;
        const index = (counts.get(tag) || 0) + 1;
        counts.set(tag, index);
        indices.set(child, index);
      }
      info = { counts, indices };
      siblingCache.set(parent, info);
    }
    return info;
  };

  const selectorFor = (el) => {
    const parts = [];
    let node = el;
    let safety = 0;
    while (node && node.nodeType === Node.ELEMENT_NODE && safety < 12) {
      if (node.id) {
        parts.unshift(`#${CSS.escape(node.id)}`);
        break;
      }
      const tag = node.tagName;
      let part = tag.toLowerCase();
      const parent = node.parentElement;
      if (parent) {
        const { counts, indices } = siblingsFor(parent);
        if (counts.get(tag) > 1) {
          part += `:nth-of-type(${indices.get(node)})`;
        }
      }
      parts.unshift(part);
      node = parent;
      safety += 1;
    }
    return parts.join(" > ");
  };

  for (let anc = root.parentElement; anc; anc = anc.parentElement) {
    const ancStyle = window.getComputedStyle(anc);
    if (isInertOrAriaHidden(anc) || ancStyle.display === "none" || opacityVal(ancStyle) <= 0) return [];
  }

  const stack = [[root, 0]];
  const rows = [];
  while (stack.length && rows.length < maxItems) {
    const [el, nodeDepth] = stack.pop();
    const style = el instanceof HTMLElement ? window.getComputedStyle(el) : null;
    const hideSubtree =
      style !== null && (style.display === "none" || opacityVal(style) <= 0 || isInertOrAriaHidden(el));
    // Traverse through non-HTML elements (e.g. SVG foreignObject) without emitting them.
    if (!hideSubtree && nodeDepth < maxDepth) {
      for (let child = el.lastElementChild; child; child = child.previousElementSibling) {
        stack.push([child, nodeDepth + 1]);
      }
    }
    if (!(el instanceof HTMLElement)) continue;
    if (interactiveOnly && !isInteractive(el)) continue;
    if (!isVisible(el, style)) continue;
    const inputType = (el.getAttribute("type") || "").trim();
    const autocomplete = (el.getAttribute("autocomplete") || "").trim();
    const isSensitive =
      inputType.toLowerCase() === "password" ||
      /(current-password|new-password|one-time-code|cc-number|cc-csc)/i.test(autocomplete);
    const text = (
      el.getAttribute("aria-label") ||
      el.getAttribute("alt") ||
      el.getAttribute("title") ||
      el.innerText ||
      el.textContent ||
      (isSensitive ? "" : el.getAttribute("value")) ||
      ""
    ).replace(/\\s+/g, " ").trim();
    rows.push({
      selector: selectorFor(el),
      role: inferRole(el),
      // Leave enough context past the display cap for server-side redaction.
      name: text.slice(0, 2 * nameLimit),
      tag: el.tagName.toLowerCase(),
      type: (el.getAttribute("type") || "").trim(),
    });
  }
  return rows;
}
"""


__all__ = [
    "SNAPSHOT_JS",
    "DomNodeInfo",
    "collect_descendant_bids",
    "extract_dom_frame_owners",
    "index_dom_snapshot_documents",
]
