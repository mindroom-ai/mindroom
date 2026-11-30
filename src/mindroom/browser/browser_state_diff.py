"""Incremental diffing and compact delta rendering for browser AX snapshots."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from mindroom.browser.browser_snapshot_models import (
    ActiveDialog,
    SnapshotElement,
    format_snapshot_element_line,
    format_virtual_dialog,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

DIFF_FULL_FALLBACK_RATIO = 0.60

type _ElementKey = tuple[str | None, str, str, int | None]
type _QueryKey = tuple[str, bool, str | None]


@dataclass(frozen=True, slots=True)
class SnapshotBaseline:
    """Previous snapshot state retained per tab for incremental diffing."""

    url: str
    origin: str
    title: str
    elements: tuple[SnapshotElement, ...]
    active_dialog: ActiveDialog | None
    revision: int
    next_ref_number: int
    query_key: _QueryKey


@dataclass(frozen=True, slots=True)
class BrowserSnapshotDiff:
    """Structured element-level delta between two browser snapshots."""

    base_revision: int
    revision: int
    added: tuple[SnapshotElement, ...]
    changed: tuple[SnapshotElement, ...]
    removed: tuple[SnapshotElement, ...]
    unchanged_count: int
    dialog_changed: bool = False


@dataclass(frozen=True, slots=True)
class BrowserSnapshotDiffResult:
    """Final full-or-delta snapshot decision, rendered text, live elements, and next baseline."""

    is_diff: bool
    revision: int
    elements: tuple[SnapshotElement, ...]
    text: str
    diff: BrowserSnapshotDiff | None
    baseline: SnapshotBaseline


def _url_origin(url: str) -> str:
    parsed = urlsplit(url)
    return f"{parsed.scheme}://{parsed.netloc}" if parsed.scheme and parsed.netloc else url


def _full_body_lines(elements: Sequence[SnapshotElement], active_dialog: ActiveDialog | None) -> list[str]:
    lines = [format_virtual_dialog(active_dialog)] if active_dialog is not None else []
    lines.extend(format_snapshot_element_line(el) for el in elements)
    return lines


def _delta_body_lines(diff: BrowserSnapshotDiff, active_dialog: ActiveDialog | None) -> list[str]:
    lines: list[str] = []
    if active_dialog is not None:
        lines.append(format_virtual_dialog(active_dialog))
    elif diff.dialog_changed:
        lines.append("Dialog: closed")
    for heading, prefix, items in (
        ("Added:", "+", diff.added),
        ("Changed:", "~", diff.changed),
        ("Removed:", "-", diff.removed),
    ):
        if items:
            lines.extend([heading, *(f"{prefix} {format_snapshot_element_line(el)}" for el in items)])
    return lines


def _render_delta_text(url: str, title: str, diff: BrowserSnapshotDiff, active_dialog: ActiveDialog | None) -> str:
    body = _delta_body_lines(diff, active_dialog)
    if not (diff.added or diff.changed or diff.removed or diff.dialog_changed):
        summary = f"Snapshot diff (rev {diff.revision}, base rev {diff.base_revision}): no changes ({diff.unchanged_count} unchanged)"
    else:
        summary = (
            f"Snapshot diff (rev {diff.revision}, base rev {diff.base_revision}): "
            f"+{len(diff.added)} added, ~{len(diff.changed)} changed, "
            f"-{len(diff.removed)} removed, {diff.unchanged_count} unchanged"
        )
    return "\n".join([f"URL: {url}", f"Title: {title}", summary, *body])


def _match_and_assign_refs(
    previous: SnapshotBaseline,
    current_elements: Sequence[SnapshotElement],
    *,
    revision: int,
    dialog_changed: bool,
) -> tuple[tuple[SnapshotElement, ...], BrowserSnapshotDiff, int]:
    prev_buckets: dict[_ElementKey, list[SnapshotElement]] = defaultdict(list)
    curr_buckets: dict[_ElementKey, list[tuple[int, SnapshotElement]]] = defaultdict(list)
    for prev_el in previous.elements:
        prev_buckets[(prev_el.frame_id, prev_el.role, prev_el.name, prev_el.backend_dom_node_id)].append(prev_el)
    for idx, curr_el in enumerate(current_elements):
        curr_buckets[(curr_el.frame_id, curr_el.role, curr_el.name, curr_el.backend_dom_node_id)].append((idx, curr_el))

    reassigned: list[SnapshotElement | None] = [None] * len(current_elements)
    added_idx: set[int] = set()
    changed_idx: set[int] = set()
    removed: list[SnapshotElement] = []
    unchanged = 0
    next_ref = previous.next_ref_number

    for key in dict.fromkeys((*prev_buckets, *curr_buckets)):
        prev_group = prev_buckets.get(key, [])
        curr_group = curr_buckets.get(key, [])
        shared = min(len(prev_group), len(curr_group))
        for prev_el, (curr_idx, curr_el) in zip(prev_group[:shared], curr_group[:shared], strict=True):
            stable_el = replace(curr_el, ref=prev_el.ref)
            reassigned[curr_idx] = stable_el
            if replace(prev_el, bounds=None, frame_url=None) == replace(stable_el, bounds=None, frame_url=None):
                unchanged += 1
            else:
                changed_idx.add(curr_idx)
        for curr_idx, curr_el in curr_group[shared:]:
            reassigned[curr_idx] = replace(curr_el, ref=f"e{next_ref}")
            next_ref += 1
            added_idx.add(curr_idx)
        removed.extend(prev_group[shared:])

    live = tuple(el for el in reassigned if el is not None)
    diff = BrowserSnapshotDiff(
        base_revision=previous.revision,
        revision=revision,
        added=tuple(live[i] for i in range(len(live)) if i in added_idx),
        changed=tuple(live[i] for i in range(len(live)) if i in changed_idx),
        removed=tuple(removed),
        unchanged_count=unchanged,
        dialog_changed=dialog_changed,
    )
    return live, diff, next_ref


def compute_snapshot_diff(
    previous: SnapshotBaseline | None,
    *,
    url: str,
    title: str,
    elements: Sequence[SnapshotElement],
    active_dialog: ActiveDialog | None,
    snapshot_format: str,
    interactive: bool,
    compact: bool,
    selector: str | None,
    diff_enabled: bool = True,
) -> BrowserSnapshotDiffResult:
    """Compute a full snapshot or compact incremental delta against ``previous``."""
    revision = 1 if previous is None else previous.revision + 1
    origin = _url_origin(url)
    query_key: _QueryKey = (snapshot_format, interactive, selector)
    if (
        diff_enabled
        and previous is not None
        and previous.url == url
        and previous.origin == origin
        and previous.query_key == query_key
    ):
        dialog_changed = previous.active_dialog != active_dialog
        live, diff, next_ref = _match_and_assign_refs(
            previous,
            elements,
            revision=revision,
            dialog_changed=dialog_changed,
        )
        has_el_changes = bool(diff.added or diff.changed or diff.removed)
        full_body = "\n".join(_full_body_lines(live, active_dialog))
        delta_body = "\n".join(_delta_body_lines(diff, active_dialog))
        if (not has_el_changes) or (bool(full_body) and len(delta_body) <= DIFF_FULL_FALLBACK_RATIO * len(full_body)):
            baseline = SnapshotBaseline(url, origin, title, live, active_dialog, revision, next_ref, query_key)
            text = _render_delta_text(url, title, diff, active_dialog)
            return BrowserSnapshotDiffResult(True, revision, live, text, diff, baseline)

    sequential = tuple(replace(el, ref=f"e{idx}") for idx, el in enumerate(elements, start=1))
    baseline = SnapshotBaseline(url, origin, title, sequential, active_dialog, revision, len(sequential) + 1, query_key)
    header = [f"URL: {url}", f"Title: {title}"] if compact else [f"URL: {url}", f"Title: {title}", "Elements:"]
    text = "\n".join([*header, *_full_body_lines(sequential, active_dialog)])
    return BrowserSnapshotDiffResult(False, revision, sequential, text, None, baseline)


__all__ = [
    "DIFF_FULL_FALLBACK_RATIO",
    "BrowserSnapshotDiff",
    "BrowserSnapshotDiffResult",
    "SnapshotBaseline",
    "compute_snapshot_diff",
]
