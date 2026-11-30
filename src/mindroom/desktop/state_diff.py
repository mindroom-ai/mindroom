"""Pure diffing and delta serialization for accessibility state snapshots."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mindroom.desktop.accessibility import AccessibilityElement, AccessibilityState, DesktopRect

type _ElementPathKey = tuple[tuple[str, str | None], ...]


@dataclass(frozen=True, slots=True)
class AccessibilityStateDiff:
    """Delta between a previous observation and a current observation of the same app."""

    base_state_id: str
    added: tuple[AccessibilityElement, ...]
    changed: tuple[AccessibilityElement, ...]
    removed: tuple[AccessibilityElement, ...]
    unchanged_count: int


def _element_paths(elements: tuple[AccessibilityElement, ...]) -> dict[int, _ElementPathKey]:
    """Build each element's root-to-element ``(role, name)`` path in one pass."""
    paths: dict[int, _ElementPathKey] = {}
    for element in elements:
        parent_path = paths.get(element.parent_index, ()) if element.parent_index is not None else ()
        paths[element.index] = (*parent_path, (element.role, element.name))
    return paths


def _group_by_path(
    elements: tuple[AccessibilityElement, ...],
    paths: dict[int, _ElementPathKey],
) -> dict[_ElementPathKey, list[AccessibilityElement]]:
    buckets: dict[_ElementPathKey, list[AccessibilityElement]] = defaultdict(list)
    for element in elements:
        buckets[paths[element.index]].append(element)
    return buckets


def _diff_element_content(element: AccessibilityElement) -> dict[str, object]:
    payload = element.to_result(include_bounds=True)
    payload.pop("index", None)
    payload.pop("parent_index", None)
    return payload


def _same_element_content(previous: AccessibilityElement, current: AccessibilityElement) -> bool:
    return type(previous.value) is type(current.value) and _diff_element_content(previous) == _diff_element_content(
        current,
    )


def _diff_states_with_paths(
    previous: AccessibilityState,
    current: AccessibilityState,
) -> tuple[AccessibilityStateDiff, dict[int, _ElementPathKey], dict[int, _ElementPathKey]]:
    prev_paths = _element_paths(previous.elements)
    curr_paths = _element_paths(current.elements)
    prev_buckets = _group_by_path(previous.elements, prev_paths)
    curr_buckets = _group_by_path(current.elements, curr_paths)

    added_indexes: set[int] = set()
    changed_indexes: set[int] = set()
    removed_indexes: set[int] = set()
    unchanged_count = 0

    for path_key in dict.fromkeys((*prev_buckets, *curr_buckets)):
        prev_group = prev_buckets.get(path_key, [])
        curr_group = curr_buckets.get(path_key, [])
        shared = min(len(prev_group), len(curr_group))
        for prev_el, curr_el in zip(prev_group[:shared], curr_group[:shared], strict=True):
            if _same_element_content(prev_el, curr_el):
                unchanged_count += 1
            else:
                changed_indexes.add(curr_el.index)
        added_indexes.update(element.index for element in curr_group[shared:])
        removed_indexes.update(element.index for element in prev_group[shared:])

    diff = AccessibilityStateDiff(
        base_state_id=previous.state_id,
        added=tuple(element for element in current.elements if element.index in added_indexes),
        changed=tuple(element for element in current.elements if element.index in changed_indexes),
        removed=tuple(element for element in previous.elements if element.index in removed_indexes),
        unchanged_count=unchanged_count,
    )
    return diff, prev_paths, curr_paths


def diff_accessibility_states(
    previous: AccessibilityState,
    current: AccessibilityState,
) -> AccessibilityStateDiff:
    """Return only what changed between a previous and current accessibility state.

    Elements are matched by their root-to-element ``(role, name)`` path via ``parent_index``;
    duplicate paths are matched pairwise in tree order. Matched elements are compared by
    their model-visible serialized fields (excluding ``index`` and ``parent_index``) so
    index shifts in unchanged subtrees do not mark descendants as changed while visible
    text, value, and bounds updates are always reported.
    """
    return _diff_states_with_paths(previous, current)[0]


def _diff_element_result(
    element: AccessibilityElement,
    *,
    ref: str,
    parent_path: _ElementPathKey,
    window: DesktopRect,
    include_bounds: bool = False,
) -> dict[str, object]:
    """Serialize one added or changed element for a delta reply.

    Omits ``index`` (delta elements are addressed by ``ref``) and replaces ``parent_index``
    with ``path``, which stops at the element's parent (``[]`` for root elements).
    """
    payload = element.to_result(window=window, include_bounds=include_bounds)
    payload.pop("index", None)
    payload.pop("parent_index", None)
    payload["path"] = [[role, name] for role, name in parent_path]
    payload["ref"] = ref
    return payload


def _removed_element_descriptor(
    element: AccessibilityElement,
    *,
    element_path: _ElementPathKey,
) -> dict[str, object]:
    """Build a compact descriptor for one removed element.

    Unlike added/changed elements whose ``path`` stops at their parent, a removed
    descriptor's ``path`` includes the removed element itself as its final ``[role, name]``
    entry so it uniquely identifies the removed element without stale refs or base indexes.
    """
    descriptor: dict[str, object] = {
        "role": element.role,
        "path": [[role, name] for role, name in element_path],
    }
    if element.name is not None:
        descriptor["name"] = element.name
    return descriptor


def diff_result_fields(
    previous: AccessibilityState,
    current: AccessibilityState,
    *,
    include_bounds: bool = False,
) -> dict[str, object]:
    """Build the ``elements``, ``diff``, and ``removed`` fields for a delta state reply.

    Delta elements omit ``index`` (address by ``ref``) and carry a root-to-parent ``path``,
    while removed descriptors carry a root-to-element ``path`` that includes the removed element.
    """
    diff, prev_paths, curr_paths = _diff_states_with_paths(previous, current)
    delta_indexes = {element.index for element in (*diff.added, *diff.changed)}
    refs = current.element_refs()
    return {
        "elements": [
            _diff_element_result(
                element,
                ref=refs[element.index],
                parent_path=curr_paths[element.index][:-1],
                window=current.window,
                include_bounds=include_bounds,
            )
            for element in current.elements
            if element.index in delta_indexes
        ],
        "diff": {
            "base_state_id": diff.base_state_id,
            "added": len(diff.added),
            "changed": len(diff.changed),
            "removed": len(diff.removed),
            "unchanged": diff.unchanged_count,
        },
        "removed": [
            _removed_element_descriptor(element, element_path=prev_paths[element.index]) for element in diff.removed
        ],
    }


__all__ = ["AccessibilityStateDiff", "diff_accessibility_states", "diff_result_fields"]
