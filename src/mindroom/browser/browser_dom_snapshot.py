"""Pure indexing of CDP ``DOMSnapshot.captureSnapshot`` documents."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable

_CSS_IDENT_SAFE_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_-]*$")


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
    selector: str | None
    in_shadow_dom: bool
    is_contenteditable: bool = False
    has_onclick: bool = False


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


def _build_dom_selector(
    node_idx: int,
    *,
    parent_indices: list[int],
    node_types: list[int],
    node_names: list[int],
    ids_by_node: dict[int, str],
    id_counts: dict[str, int],
    children_by_parent: dict[int, list[int]],
    strings: list[str],
) -> str | None:
    node_id = ids_by_node.get(node_idx)
    if node_id and id_counts.get(node_id) == 1:
        return _css_escape_id(node_id)
    parts: list[str] = []
    curr = node_idx
    for _ in range(12):
        if curr < 0 or curr >= len(node_types) or node_types[curr] != 1:
            break
        curr_id = ids_by_node.get(curr)
        if curr_id and id_counts.get(curr_id) == 1:
            parts.insert(0, _css_escape_id(curr_id))
            break
        tag = _safe_str(strings, node_names[curr]).lower()
        if not tag:
            break
        parent = parent_indices[curr] if curr < len(parent_indices) else -1
        part = tag
        if parent >= 0:
            same_tag = [
                sib
                for sib in children_by_parent.get(parent, ())
                if sib < len(node_types) and node_types[sib] == 1 and _safe_str(strings, node_names[sib]).lower() == tag
            ]
            if len(same_tag) > 1:
                part = f"{tag}:nth-of-type({same_tag.index(curr) + 1})"
        parts.insert(0, part)
        curr = parent
    return " > ".join(parts) if parts else None


def _parse_doc_nodes_metadata(
    nodes: dict[str, Any],
    strings: list[str],
    shadow_indices: set[int],
) -> tuple[list[dict[str, str]], dict[int, str], dict[str, int], dict[int, list[int]], dict[int, str]]:
    parent_indices: list[int] = nodes.get("parentIndex") or []
    backend_ids: list[int] = nodes.get("backendNodeId") or []
    attrs_list: list[list[int]] = nodes.get("attributes") or []
    input_val_map: dict[int, str] = {}
    input_values = nodes.get("inputValue") or {}
    for ni, vi in zip(input_values.get("index") or [], input_values.get("value") or [], strict=False):
        if isinstance(ni, int):
            input_val_map[ni] = _safe_str(strings, vi)

    ids_by_node: dict[int, str] = {}
    id_counts: dict[str, int] = {}
    parsed_attrs: list[dict[str, str]] = []
    children_by_parent: dict[int, list[int]] = {}
    for idx in range(len(backend_ids)):
        parent = parent_indices[idx] if idx < len(parent_indices) else -1
        if parent >= 0:
            children_by_parent.setdefault(parent, []).append(idx)
        raw_attrs = attrs_list[idx] if idx < len(attrs_list) else []
        attr_map: dict[str, str] = {}
        for pos in range(0, len(raw_attrs) - 1, 2):
            key = _safe_str(strings, raw_attrs[pos]).lower()
            if key:
                attr_map[key] = _safe_str(strings, raw_attrs[pos + 1])
        parsed_attrs.append(attr_map)
        if idx not in shadow_indices and (elem_id := attr_map.get("id")):
            ids_by_node[idx] = elem_id
            id_counts[elem_id] = id_counts.get(elem_id, 0) + 1
    return parsed_attrs, ids_by_node, id_counts, children_by_parent, input_val_map


def _make_subtree_hidden_checker(
    node_count: int,
    parent_indices: list[int],
    layout_by_node: dict[int, int],
    styles_list: list[Any],
    strings: list[str],
) -> Callable[[int], bool]:
    cache: dict[int, bool] = {}

    def _hidden(idx: int) -> bool:
        if idx < 0 or idx >= node_count:
            return False
        if (cached := cache.get(idx)) is not None:
            return cached
        li = layout_by_node.get(idx)
        hidden = False
        if li is not None and li < len(styles_list):
            st = styles_list[li]
            opacity = _parse_opacity(_safe_str(strings, st[0])) if len(st) > 0 else 1.0
            display = _safe_str(strings, st[2]).lower() if len(st) > 2 else ""
            hidden = opacity <= 0.0 or display == "none"
        if not hidden and idx < len(parent_indices) and parent_indices[idx] >= 0:
            hidden = _hidden(parent_indices[idx])
        cache[idx] = hidden
        return hidden

    return _hidden


def _compute_node_layout(
    idx: int,
    *,
    layout_by_node: dict[int, int],
    bounds_list: list[Any],
    styles_list: list[Any],
    strings: list[str],
    offset: tuple[float, float],
    hidden_fn: Callable[[int], bool],
) -> tuple[tuple[float, float, float, float] | None, bool]:
    li = layout_by_node.get(idx)
    if li is None or li >= len(bounds_list) or len(bounds_list[li]) < 4:
        return None, False
    ox, oy = offset
    bx, by, bw, bh = (float(v) for v in bounds_list[li][:4])
    vis_str = (
        _safe_str(strings, styles_list[li][1]).lower() if li < len(styles_list) and len(styles_list[li]) > 1 else ""
    )
    visible = bw > 0 and bh > 0 and vis_str not in {"hidden", "collapse"} and not hidden_fn(idx)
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
    shadow_indices = set((nodes.get("shadowRootType") or {}).get("index") or [])
    parsed_attrs, ids_by_node, id_counts, children_by_parent, input_val_map = _parse_doc_nodes_metadata(
        nodes,
        strings,
        shadow_indices,
    )
    layout_by_node = {ni: i for i, ni in enumerate(layout.get("nodeIndex") or []) if isinstance(ni, int)}
    styles_list, bounds_list = layout.get("styles") or [], layout.get("bounds") or []
    _hidden = _make_subtree_hidden_checker(len(backend_ids), parent_indices, layout_by_node, styles_list, strings)

    frame_nodes: dict[int, DomNodeInfo] = {}
    node_parent_bids: dict[int, int] = {}
    for idx, bid in enumerate(backend_ids):
        if not isinstance(bid, int):
            continue
        parent = parent_indices[idx] if idx < len(parent_indices) else -1
        if 0 <= parent < len(backend_ids) and isinstance(backend_ids[parent], int):
            node_parent_bids[bid] = backend_ids[parent]
        bounds, visible = _compute_node_layout(
            idx,
            layout_by_node=layout_by_node,
            bounds_list=bounds_list,
            styles_list=styles_list,
            strings=strings,
            offset=offset,
            hidden_fn=_hidden,
        )
        attr_map = parsed_attrs[idx]
        in_shadow = idx in shadow_indices
        selector = (
            _build_dom_selector(
                idx,
                parent_indices=parent_indices,
                node_types=node_types,
                node_names=node_names,
                ids_by_node=ids_by_node,
                id_counts=id_counts,
                children_by_parent=children_by_parent,
                strings=strings,
            )
            if is_main_doc and not in_shadow and idx < len(node_types) and node_types[idx] == 1
            else None
        )
        raw_val = input_val_map.get(idx) if idx in input_val_map else attr_map.get("value")
        frame_nodes[bid] = DomNodeInfo(
            backend_node_id=bid,
            tag=_safe_str(strings, node_names[idx]).lower() if idx < len(node_names) else "",
            input_type=attr_map.get("type", "").strip(),
            autocomplete=attr_map.get("autocomplete", "").strip(),
            raw_value=raw_val,
            visible=visible,
            bounds=bounds,
            selector=selector,
            in_shadow_dom=in_shadow,
            is_contenteditable=(
                "contenteditable" in attr_map and attr_map["contenteditable"].strip().lower() != "false"
            ),
            has_onclick="onclick" in attr_map,
        )
    return frame_id, frame_nodes, node_parent_bids


def index_dom_snapshot_documents(
    snapshot_payload: dict[str, Any],
    *,
    base_offset: tuple[float, float] = (0.0, 0.0),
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
            is_main_doc=doc_idx == 0 and base_offset == (0.0, 0.0),
        )
        if indexed is None:
            continue
        frame_id, frame_nodes, node_parent_bids = indexed
        by_frame[frame_id] = frame_nodes
        parents_by_frame[frame_id] = node_parent_bids
    return by_frame, parents_by_frame


def collect_descendant_bids(root_bid: int, parent_bids: dict[int, int]) -> set[int]:
    """Return ``root_bid`` and all descendant backend node IDs in ``parent_bids``."""
    allowed = {root_bid}
    for bid in parent_bids:
        curr: int | None = bid
        seen: set[int] = set()
        while curr is not None and curr not in seen:
            if curr == root_bid:
                allowed.add(bid)
                break
            seen.add(curr)
            curr = parent_bids.get(curr)
    return allowed


SNAPSHOT_JS = """
({ selector, limit, depth, interactiveOnly }) => {
  const root = selector ? document.querySelector(selector) : (document.body || document.documentElement);
  if (!root) return [];

  const maxItems = Math.max(1, Number.isFinite(limit) ? Number(limit) : 200);
  const maxDepth = Math.max(1, Number.isFinite(depth) ? Number(depth) : 12);

  const isVisible = (el) => {
    if (!(el instanceof HTMLElement)) return false;
    const style = window.getComputedStyle(el);
    if (style.display === "none" || style.visibility === "hidden" || style.opacity === "0") return false;
    const rect = el.getBoundingClientRect();
    return rect.width > 0 && rect.height > 0;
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

  const selectorFor = (el) => {
    if (el.id) return `#${CSS.escape(el.id)}`;
    const parts = [];
    let node = el;
    let safety = 0;
    while (node && node.nodeType === Node.ELEMENT_NODE && safety < 12) {
      let part = node.tagName.toLowerCase();
      const parent = node.parentElement;
      if (parent) {
        const siblings = Array.from(parent.children).filter((sib) => sib.tagName === node.tagName);
        if (siblings.length > 1) {
          const idx = siblings.indexOf(node) + 1;
          part += `:nth-of-type(${idx})`;
        }
      }
      parts.unshift(part);
      if (node.id) {
        parts[0] = `#${CSS.escape(node.id)}`;
        break;
      }
      node = parent;
      safety += 1;
    }
    return parts.join(" > ");
  };

  const depthFromRoot = (el) => {
    let d = 0;
    let node = el;
    while (node && node !== root) {
      d += 1;
      node = node.parentElement;
      if (d > 200) break;
    }
    return d;
  };

  const candidates = [root, ...root.querySelectorAll("*")];
  const rows = [];
  for (const el of candidates) {
    if (!(el instanceof HTMLElement)) continue;
    if (!isVisible(el)) continue;
    if (depthFromRoot(el) > maxDepth) continue;
    if (interactiveOnly && !isInteractive(el)) continue;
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
      name: text.slice(0, 140),
      tag: el.tagName.toLowerCase(),
      type: (el.getAttribute("type") || "").trim(),
    });
    if (rows.length >= maxItems) break;
  }
  return rows;
}
"""


__all__ = ["SNAPSHOT_JS", "DomNodeInfo", "collect_descendant_bids", "index_dom_snapshot_documents"]
