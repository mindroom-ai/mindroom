"""Batched macOS AX Mach IPC attribute reads, semantic condensation, focus preservation, and menu bar items."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

# PyObjC ApplicationServices/HIServices exposes dynamic runtime symbols.
# ruff: noqa: ANN401

FLATTENABLE_ANCESTOR_ROLES = frozenset({"AXButton", "AXLink", "AXRow", "AXCell", "AXMenuItem"})
MAX_MENU_BAR_TOP_ITEMS = 24
_AX_ERROR_VALUE_TYPE_DEFAULT = 5

_CORE_ATTR_SPECS: tuple[tuple[str, str, str], ...] = (
    ("role", "kAXRoleAttribute", "AXRole"),
    ("subrole", "kAXSubroleAttribute", "AXSubrole"),
    ("title", "kAXTitleAttribute", "AXTitle"),
    ("description", "kAXDescriptionAttribute", "AXDescription"),
    ("help", "kAXHelpAttribute", "AXHelp"),
    ("identifier", "kAXIdentifierAttribute", "AXIdentifier"),
    ("value", "kAXValueAttribute", "AXValue"),
    ("enabled", "kAXEnabledAttribute", "AXEnabled"),
    ("focused", "kAXFocusedAttribute", "AXFocused"),
    ("selected", "kAXSelectedAttribute", "AXSelected"),
    ("placeholder", "kAXPlaceholderValueAttribute", "AXPlaceholderValue"),
    ("position", "kAXPositionAttribute", "AXPosition"),
    ("size", "kAXSizeAttribute", "AXSize"),
    ("title_ui_element", "kAXTitleUIElementAttribute", "AXTitleUIElement"),
    ("busy", "kAXBusyAttribute", "AXBusy"),
)
_LABEL_ATTR_SPECS: tuple[tuple[str, str, str], ...] = (
    ("value", "kAXValueAttribute", "AXValue"),
    ("title", "kAXTitleAttribute", "AXTitle"),
    ("description", "kAXDescriptionAttribute", "AXDescription"),
)


def _copy_single_attribute(services: Any, reference: object, attribute: str) -> tuple[bool, object | None]:
    error, value = services.AXUIElementCopyAttributeValue(reference, attribute, None)
    if error == services.kAXErrorSuccess:
        return True, value
    return False, None


def _is_ax_error_sentinel(services: Any, value: object) -> bool:
    if value is None or isinstance(value, (str, int, float, bool, bytes, list, tuple, dict)):
        return False
    if type(value).__name__ == "NSNull":
        return True
    get_type = getattr(services, "AXValueGetType", None)
    if not callable(get_type):
        return False
    error_type = getattr(services, "kAXValueAXErrorType", _AX_ERROR_VALUE_TYPE_DEFAULT)
    try:
        return get_type(value) == error_type
    except (TypeError, ValueError):
        return False


def _copy_multiple_attributes(
    services: Any,
    reference: object,
    specs: Sequence[tuple[str, str, str]],
) -> dict[str, object] | None:
    multi = getattr(services, "AXUIElementCopyMultipleAttributeValues", None)
    if not callable(multi):
        hiservices = getattr(services, "HIServices", None)
        multi = getattr(hiservices, "AXUIElementCopyMultipleAttributeValues", None) if hiservices is not None else None
    if not callable(multi):
        return None
    attr_names = [getattr(services, const_name, fallback) for _, const_name, fallback in specs]
    try:
        result = multi(reference, attr_names, 0, None)
    except (TypeError, ValueError):
        return None
    if not isinstance(result, tuple) or len(result) != 2:
        return None
    error, values = result
    if (
        error != services.kAXErrorSuccess
        or not isinstance(values, Sequence)
        or isinstance(values, str)
        or len(values) != len(specs)
    ):
        return None
    attrs: dict[str, object] = {}
    for (key, _, _), raw_value in zip(specs, values, strict=True):
        attrs[key] = None if _is_ax_error_sentinel(services, raw_value) else raw_value
    return attrs


def read_element_attributes(services: Any, reference: object) -> dict[str, object]:
    """Read core AX attributes in one batched Mach IPC call, falling back cleanly to per-attribute reads."""
    batched = _copy_multiple_attributes(services, reference, _CORE_ATTR_SPECS)
    if batched is not None:
        if batched.get("role") == "AXSecureTextField" or batched.get("subrole") == "AXSecureTextField":
            batched["value"] = None
        return batched

    attrs: dict[str, object] = {}
    _, role = _copy_single_attribute(services, reference, getattr(services, "kAXRoleAttribute", "AXRole"))
    _, subrole = _copy_single_attribute(services, reference, getattr(services, "kAXSubroleAttribute", "AXSubrole"))
    attrs["role"] = role
    attrs["subrole"] = subrole
    secure = role == "AXSecureTextField" or subrole == "AXSecureTextField"

    for key, const_name, fallback in _CORE_ATTR_SPECS[2:]:
        if key == "value" and secure:
            attrs[key] = None
            continue
        if key == "title_ui_element" and (
            (isinstance(attrs.get("title"), str) and str(attrs["title"]).strip())
            or (isinstance(attrs.get("description"), str) and str(attrs["description"]).strip())
        ):
            attrs[key] = None
            continue
        _, value = _copy_single_attribute(services, reference, getattr(services, const_name, fallback))
        attrs[key] = value
    return attrs


def resolve_title_ui_element_text(
    services: Any,
    reference: object,
    title_ui_element: object,
) -> str | None:
    """Resolve non-empty label text from an element's ``AXTitleUIElement`` target."""
    if title_ui_element is None or title_ui_element == reference:
        return None
    batched = _copy_multiple_attributes(services, title_ui_element, _LABEL_ATTR_SPECS)
    candidates: tuple[object, ...]
    if batched is not None:
        candidates = (batched.get("value"), batched.get("title"), batched.get("description"))
    else:
        found: list[object] = []
        for _, const_name, fallback in _LABEL_ATTR_SPECS:
            _, value = _copy_single_attribute(services, title_ui_element, getattr(services, const_name, fallback))
            found.append(value)
        candidates = tuple(found)
    for candidate in candidates:
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()
    return None


def rect_coords_from_ax_values(
    services: Any,
    position: object,
    size: object,
) -> tuple[int, int, int, int] | None:
    """Decode ``(x, y, width, height)`` from already-fetched ``AXPosition`` and ``AXSize`` values."""
    if position is None or size is None:
        return None
    position_ok, point = services.AXValueGetValue(position, services.kAXValueCGPointType, None)
    size_ok, dimensions = services.AXValueGetValue(size, services.kAXValueCGSizeType, None)
    if not position_ok or not size_ok or point is None or dimensions is None:
        return None
    width = round(dimensions.width)
    height = round(dimensions.height)
    if width <= 0 or height <= 0:
        return None
    return round(point.x), round(point.y), width, height


def merge_flattened_static_text(
    ancestor_name: str | None,
    child_text: str | None,
    *,
    max_length: int,
) -> str | None:
    """Merge non-interactive child ``AXStaticText`` into its selectable/clickable ancestor name."""
    if child_text is None:
        return ancestor_name
    cleaned = child_text.strip()
    if not cleaned:
        return ancestor_name
    if ancestor_name is None:
        return cleaned[:max_length]
    ancestor_lower = ancestor_name.casefold()
    child_lower = cleaned.casefold()
    if child_lower in ancestor_lower:
        return ancestor_name
    if ancestor_lower in child_lower:
        return cleaned[:max_length]
    return f"{ancestor_name} {cleaned}"[:max_length]


def collect_focus_ancestor_chain(
    services: Any,
    app_element: object,
    root: object,
    included_refs: set[object],
    *,
    max_depth: int,
) -> tuple[object, list[object]] | None:
    """Trace ``AXFocusedUIElement`` upward to the nearest included ancestor inside ``root``."""
    focused_attr = getattr(services, "kAXFocusedUIElementAttribute", "AXFocusedUIElement")
    ok, focused = _copy_single_attribute(services, app_element, focused_attr)
    if not ok or focused is None or focused in included_refs:
        return None
    parent_attr = getattr(services, "kAXParentAttribute", "AXParent")
    missing_from_leaf: list[object] = [focused]
    seen: set[object] = {focused}
    cursor = focused
    for _ in range(max_depth):
        parent_ok, parent = _copy_single_attribute(services, cursor, parent_attr)
        if not parent_ok or parent is None or parent in seen:
            return None
        if parent in included_refs:
            return parent, list(reversed(missing_from_leaf))
        if parent == root:
            return root, list(reversed(missing_from_leaf))
        seen.add(parent)
        missing_from_leaf.append(parent)
        cursor = parent
    return None


def _select_evicted_tail_indices(
    parent_indices: Sequence[int | None],
    *,
    anchor_index: int,
    overflow: int,
) -> set[int]:
    protected: set[int] = {0}
    cursor: int | None = anchor_index
    while cursor is not None and cursor not in protected:
        protected.add(cursor)
        cursor = parent_indices[cursor]

    child_counts = [0] * len(parent_indices)
    for parent_idx in parent_indices:
        if parent_idx is not None:
            child_counts[parent_idx] += 1

    evicted: set[int] = set()
    for index in range(len(parent_indices) - 1, -1, -1):
        if len(evicted) >= overflow:
            break
        if index in protected or child_counts[index] > 0:
            continue
        evicted.add(index)
        parent_idx = parent_indices[index]
        if parent_idx is not None:
            child_counts[parent_idx] -= 1
    return evicted


def evict_tail_for_focus_path[E, I](
    elements: list[E],
    references: list[object],
    identities: list[I],
    *,
    parent_of: Callable[[E], int | None],
    reindex: Callable[[E, int, int | None], E],
    anchor_index: int,
    needed_slots: int,
    max_elements: int,
) -> tuple[list[E], list[object], list[I], int]:
    """Evict tail non-ancestor BFS leaves so focus-tree elements fit within ``max_elements``."""
    overflow = len(elements) + needed_slots - max_elements
    if overflow <= 0:
        return elements, references, identities, anchor_index
    parent_indices = [parent_of(element) for element in elements]
    evicted = _select_evicted_tail_indices(parent_indices, anchor_index=anchor_index, overflow=overflow)

    old_to_new: dict[int, int] = {}
    new_elements: list[E] = []
    new_references: list[object] = []
    new_identities: list[I] = []
    for old_index, (element, reference, identity) in enumerate(zip(elements, references, identities, strict=True)):
        if old_index in evicted:
            continue
        new_index = len(new_elements)
        old_to_new[old_index] = new_index
        old_parent = parent_of(element)
        new_parent = old_to_new[old_parent] if old_parent is not None else None
        new_elements.append(reindex(element, new_index, new_parent))
        new_references.append(reference)
        new_identities.append(identity)
    return new_elements, new_references, new_identities, old_to_new[anchor_index]


def read_top_level_menu_bar_items(
    services: Any,
    app_element: object,
    *,
    max_items: int = MAX_MENU_BAR_TOP_ITEMS,
) -> list[tuple[object, dict[str, object]]]:
    """Read immediate top-level ``AXMenuBarItem`` entries without ever expanding closed submenus."""
    menu_bar_attr = getattr(services, "kAXMenuBarAttribute", "AXMenuBar")
    ok, menu_bar = _copy_single_attribute(services, app_element, menu_bar_attr)
    if not ok or menu_bar is None:
        return []
    children_attr = getattr(services, "kAXChildrenAttribute", "AXChildren")
    children_ok, children = _copy_single_attribute(services, menu_bar, children_attr)
    if not children_ok or not isinstance(children, Sequence) or isinstance(children, str):
        return []
    items: list[tuple[object, dict[str, object]]] = []
    seen: set[object] = {menu_bar}
    for child in children:
        if len(items) >= max_items:
            break
        if child in seen:
            continue
        seen.add(child)
        attrs = read_element_attributes(services, child)
        if attrs.get("role") != "AXMenuBarItem":
            continue
        items.append((child, attrs))
    return items


__all__ = [
    "FLATTENABLE_ANCESTOR_ROLES",
    "MAX_MENU_BAR_TOP_ITEMS",
    "collect_focus_ancestor_chain",
    "evict_tail_for_focus_path",
    "merge_flattened_static_text",
    "read_element_attributes",
    "read_top_level_menu_bar_items",
    "rect_coords_from_ax_values",
    "resolve_title_ui_element_text",
]
