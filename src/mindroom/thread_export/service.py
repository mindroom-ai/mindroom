"""Public thread-export orchestration across Matrix account groups."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from typing import TYPE_CHECKING

from mindroom.logging_config import get_logger
from mindroom.room_model_policy import RoomLockState, room_lock_state
from mindroom.thread_export.execution import export_threads_for_targets_for_client, retract_room_export
from mindroom.thread_export.models import (
    ThreadExportAccumulator,
    ThreadExportGroup,
    ThreadExportRoom,
    ThreadExportSource,
    ThreadExportStats,
    ThreadExportTarget,
    failure_for_room,
    failure_for_target,
)
from mindroom.thread_export.policy import target_accepts_room
from mindroom.thread_export.selection import (
    build_export_groups,
    export_rooms,
    invited_export_rooms,
)
from mindroom.thread_export.storage import (
    canonicalize_output_dir,
    prepare_export_root,
    reconcile_room_directories,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence
    from pathlib import Path

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths

type _UnreadableRooms = Sequence[tuple[Sequence[ThreadExportRoom], str]]


logger = get_logger(__name__)


def _default_thread_export_dir(runtime_paths: RuntimePaths) -> Path:
    """Return the default thread export output directory."""
    return runtime_paths.storage_root / "thread_exports"


def _merge_accumulator(target: ThreadExportAccumulator, update: ThreadExportAccumulator) -> None:
    """Merge one account group's target-local result into the pass total."""
    target.rooms_exported += update.rooms_exported
    target.threads_seen += update.threads_seen
    target.threads_exported += update.threads_exported
    target.threads_unchanged += update.threads_unchanged
    target.truncated_rooms += update.truncated_rooms
    target.failed_items.extend(update.failed_items)
    target.retained_room_keys.update(update.retained_room_keys)


def _record_group_failure(
    accumulators: Sequence[ThreadExportAccumulator],
    rooms: Sequence[ThreadExportRoom],
    error: str,
    config: Config,
    runtime_paths: RuntimePaths,
) -> None:
    """Record an account-level failure without retracting rooms whose authorization is unknown."""
    for room in rooms:
        lock = room_lock_state(config, runtime_paths, room.room_id)
        for accumulator in accumulators:
            target = accumulator.target
            if not target_accepts_room(target, room, lock):
                retract_room_export(accumulator, room)
                continue
            accumulator.retained_room_keys.add(room.key)
            accumulator.failed_items.append(failure_for_room(room, error))


def _requested_invited_groups(
    discovered_groups: Sequence[tuple[str, Sequence[ThreadExportRoom]]],
    accumulators: Sequence[ThreadExportAccumulator],
) -> list[tuple[str, list[ThreadExportRoom]]]:
    """Retract rooms excluded by every target and return groups that need Matrix work."""
    requested_groups: list[tuple[str, list[ThreadExportRoom]]] = []
    for entity_name, rooms in discovered_groups:
        accepted_rooms: list[ThreadExportRoom] = []
        for room in rooms:
            if any(target_accepts_room(accumulator.target, room) for accumulator in accumulators):
                accepted_rooms.append(room)
            else:
                for accumulator in accumulators:
                    retract_room_export(accumulator, room)
        if accepted_rooms:
            requested_groups.append((entity_name, accepted_rooms))
    return requested_groups


def _reconcile_full_pass(accumulators: Sequence[ThreadExportAccumulator]) -> None:
    """Remove room directories that the completed full pass did not retain."""
    for accumulator in accumulators:
        output_dir = accumulator.target.output_dir
        try:
            if accumulator.rooms_exported == 0:
                logger.warning(
                    "Skipping thread export directory reconciliation without exported rooms",
                    output_dir=str(output_dir),
                    retained_rooms=len(accumulator.retained_room_keys),
                    failures=len(accumulator.failed_items),
                )
                continue
            reconcile_room_directories(
                output_dir,
                accumulator.retained_room_keys,
                trusted_root=accumulator.target.trusted_root,
            )
        except (OSError, RuntimeError) as exc:
            accumulator.failed_items.append(
                failure_for_target(f"Target reconciliation failed: {exc}"),
            )


def _validated_targets(
    accumulators: Sequence[ThreadExportAccumulator],
) -> tuple[ThreadExportAccumulator, ...]:
    """Reject every resolved overlap, then prepare only disjoint roots."""
    candidates: list[tuple[ThreadExportAccumulator, Path]] = []
    for accumulator in accumulators:
        authored_output_dir = accumulator.target.output_dir
        try:
            output_dir = canonicalize_output_dir(authored_output_dir)
            # Preparation never follows a link at the root's own entry, which worker code can replace
            # in its workspace, so resolving only the ancestors keeps a planted link from claiming
            # another target's directory.
            resolved_output_dir = output_dir.parent.resolve() / output_dir.name
        except (OSError, RuntimeError) as exc:
            accumulator.failed_items.append(failure_for_target(f"output directory validation failed: {exc}"))
            logger.warning(
                "Skipping thread export target whose output directory could not be validated",
                output_dir=str(authored_output_dir),
                error=str(exc),
            )
            continue
        accumulator.target = replace(accumulator.target, output_dir=output_dir)
        candidates.append((accumulator, resolved_output_dir))

    overlaps: dict[int, list[int]] = {}
    ancestors: list[tuple[int, Path]] = []
    # Path ordering groups descendants after their ancestors. Each disjoint
    # root leaves the stack once, avoiding all-pairs checks on every export.
    for index, (_, resolved_output_dir) in sorted(enumerate(candidates), key=lambda item: item[1][1]):
        while ancestors and not resolved_output_dir.is_relative_to(ancestors[-1][1]):
            ancestors.pop()
        for other_index, _ in ancestors:
            overlaps.setdefault(index, []).append(other_index)
            overlaps.setdefault(other_index, []).append(index)
        ancestors.append((index, resolved_output_dir))

    prepared: list[ThreadExportAccumulator] = []
    for index, (accumulator, resolved_output_dir) in enumerate(candidates):
        if overlapping := overlaps.get(index):
            overlapping_output_dirs = [candidates[other][0].target.output_dir for other in sorted(overlapping)]
            conflicting = ", ".join(str(path) for path in overlapping_output_dirs)
            accumulator.failed_items.append(
                failure_for_target(
                    f"output directory resolving to {resolved_output_dir} "
                    f"overlaps another enabled target: {conflicting}",
                ),
            )
            logger.warning(
                "Skipping thread export target with overlapping output directory",
                output_dir=str(accumulator.target.output_dir),
                resolved_output_dir=str(resolved_output_dir),
                overlapping_output_dirs=[str(path) for path in overlapping_output_dirs],
            )
            continue
        try:
            prepare_export_root(
                accumulator.target.output_dir,
                trusted_root=accumulator.target.trusted_root,
            )
        except (OSError, RuntimeError) as exc:
            accumulator.failed_items.append(failure_for_target(f"output directory preparation failed: {exc}"))
            logger.warning(
                "Skipping thread export target with unusable output directory",
                output_dir=str(accumulator.target.output_dir),
                error=str(exc),
            )
            continue
        prepared.append(accumulator)
    return tuple(prepared)


async def _run_export_source(
    source: ThreadExportSource,
    *,
    config: Config,
    runtime_paths: RuntimePaths,
    accumulators: Sequence[ThreadExportAccumulator],
    max_thread_roots: int,
) -> None:
    """Run one source without preventing later sources after a failure."""
    if source.target_output_dirs is not None:
        bound_output_dirs = _bound_output_dirs((source,))
        accumulators = tuple(
            accumulator for accumulator in accumulators if accumulator.target.output_dir in bound_output_dirs
        )
    if not accumulators:
        return
    if not source.rooms:
        return
    try:
        source_accumulators = await export_threads_for_targets_for_client(
            client=source.client,
            reader=source.reader,
            config=config,
            runtime_paths=runtime_paths,
            entity_name=source.entity_name,
            membership_index=source.membership_index,
            rooms=source.rooms,
            targets=tuple(accumulator.target for accumulator in accumulators),
            max_thread_roots=max_thread_roots,
            exported=source.exported,
        )
    except asyncio.CancelledError:
        # Each export source owns its hydrator, but borrows the client's and
        # principal's lifetime. Its shielded walks must end with the source.
        await source.reader.reader.hydrator.cancel_pending()
        raise
    except Exception as exc:
        await asyncio.to_thread(
            _record_group_failure,
            accumulators,
            source.rooms,
            f"Export group failed: {exc}",
            config,
            runtime_paths,
        )
        return
    for accumulator, source_accumulator in zip(accumulators, source_accumulators, strict=True):
        _merge_accumulator(accumulator, source_accumulator)


async def _export_sources(
    sources: Sequence[ThreadExportSource],
    *,
    config: Config,
    runtime_paths: RuntimePaths,
    accumulators: Sequence[ThreadExportAccumulator],
    unreadable_rooms: _UnreadableRooms,
    full_pass: bool,
    max_thread_roots: int,
) -> None:
    """Export every source into already-validated targets, then reconcile a full pass."""
    for rooms, error in unreadable_rooms:
        await asyncio.to_thread(_record_group_failure, accumulators, rooms, error, config, runtime_paths)
    for source in sources:
        await _run_export_source(
            source,
            config=config,
            runtime_paths=runtime_paths,
            accumulators=accumulators,
            max_thread_roots=max_thread_roots,
        )
    if full_pass:
        await asyncio.to_thread(_reconcile_full_pass, accumulators)


async def _validated_accumulators(
    targets: Sequence[ThreadExportTarget],
) -> tuple[tuple[ThreadExportAccumulator, ...], tuple[ThreadExportAccumulator, ...]]:
    """Return every target's accumulator and the subset whose output directory checked out."""
    accumulators = tuple(ThreadExportAccumulator(target=target) for target in targets)
    return accumulators, await asyncio.to_thread(_validated_targets, accumulators)


def _canonical_output_dirs(output_dirs: Iterable[Path]) -> frozenset[Path]:
    """Return the valid canonical paths from an output-directory collection."""
    canonical_dirs: set[Path] = set()
    for output_dir in output_dirs:
        try:
            canonical_dirs.add(canonicalize_output_dir(output_dir))
        except (OSError, RuntimeError):
            continue
    return frozenset(canonical_dirs)


def _bound_output_dirs(sources: Sequence[ThreadExportSource]) -> frozenset[Path]:
    """Return canonical target paths explicitly bound to a live source."""
    return _canonical_output_dirs(output_dir for source in sources for output_dir in source.target_output_dirs or ())


def _retract_confirmed_locks(
    config: Config,
    runtime_paths: RuntimePaths,
    rooms: Sequence[ThreadExportRoom],
    accumulators: Sequence[ThreadExportAccumulator],
) -> None:
    for room in rooms:
        if room_lock_state(config, runtime_paths, room.room_id) is RoomLockState.LOCKED:
            for accumulator in accumulators:
                retract_room_export(accumulator, room)


async def export_threads_to_sources(
    *,
    config: Config,
    runtime_paths: RuntimePaths,
    sources: Sequence[ThreadExportSource],
    targets: Sequence[ThreadExportTarget],
    unreadable_rooms: _UnreadableRooms = (),
    lock_candidates: Sequence[ThreadExportRoom] = (),
    full_pass: bool,
    max_thread_roots: int = 2000,
) -> tuple[ThreadExportStats, ...]:
    """Export threads from already-authenticated sources to their allowed targets.

    This is the in-process path: a running bot lends its client and its
    projection view, so no login, journal open, or bind happens here.
    An unbound source retains the existing all-target fan-out behavior.
    ``unreadable_rooms`` records a failure per room for rooms no source could
    read this pass, without retracting anything already exported for them.
    ``lock_candidates`` also retract known locks where no source is available.
    ``full_pass`` removes room directories the pass did not retain.
    """
    if not targets:
        return ()
    accumulators, validated_targets = await _validated_accumulators(targets)
    if validated_targets:
        if lock_candidates:
            await asyncio.to_thread(_retract_confirmed_locks, config, runtime_paths, lock_candidates, validated_targets)
        await _export_sources(
            sources,
            config=config,
            runtime_paths=runtime_paths,
            accumulators=validated_targets,
            unreadable_rooms=unreadable_rooms,
            full_pass=full_pass,
            max_thread_roots=max_thread_roots,
        )
    return tuple(accumulator.stats() for accumulator in accumulators)


async def export_threads_to_targets_once(
    *,
    source_provider: Callable[[ThreadExportGroup], ThreadExportSource],
    config: Config,
    runtime_paths: RuntimePaths,
    targets: Sequence[ThreadExportTarget],
    room_filter: str | None = None,
    max_thread_roots: int = 2000,
) -> tuple[ThreadExportStats, ...]:
    """Borrow running Matrix entities and export once to every target.

    Rooms come from ``matrix_state.yaml`` plus every entity's persisted invited rooms.
    Invited rooms are exported with the invited entity's own account, because the primary export
    account is not necessarily a member of user-created rooms.

    Thread bodies come from the journal's visible-message projection, read as the same principal a
    running bot writes it under, so an export reduces edits, redactions, and sidecars exactly the
    way the prompt path does. A thread nobody has read yet is hydrated from the homeserver once;
    after that the body costs no Matrix history call at all.

    Each source thread is fetched once per room and fanned out to every authorized target.
    Scoped targets export only rooms where every required member is currently joined.
    A failed membership check leaves prior exports untouched, records a failure, and writes nothing new.
    A successful check that proves any required member absent removes the prior room export.
    """
    if not targets:
        return ()
    accumulators, validated_targets = await _validated_accumulators(targets)
    if not validated_targets:
        return tuple(accumulator.stats() for accumulator in accumulators)

    state_rooms = export_rooms(runtime_paths, room_filter)
    discovered_invited_groups = invited_export_rooms(
        config,
        runtime_paths,
        room_filter,
        known_room_ids={room.room_id for room in state_rooms},
    )
    invited_groups = await asyncio.to_thread(_requested_invited_groups, discovered_invited_groups, validated_targets)
    export_groups = build_export_groups(
        state_rooms=state_rooms,
        invited_groups=invited_groups,
    )
    full_pass = room_filter is None

    if not export_groups:
        if full_pass:
            await asyncio.to_thread(_reconcile_full_pass, validated_targets)
        return tuple(accumulator.stats() for accumulator in accumulators)

    unreadable_rooms: list[tuple[Sequence[ThreadExportRoom], str]] = []
    sources: list[ThreadExportSource] = []
    for group in export_groups:
        try:
            sources.append(source_provider(group))
        except RuntimeError as exc:
            unreadable_rooms.append((group.rooms, str(exc)))
    await _export_sources(
        sources,
        config=config,
        runtime_paths=runtime_paths,
        accumulators=validated_targets,
        unreadable_rooms=unreadable_rooms,
        full_pass=full_pass,
        max_thread_roots=max_thread_roots,
    )

    return tuple(accumulator.stats() for accumulator in accumulators)


async def export_threads_once(
    *,
    source_provider: Callable[[ThreadExportGroup], ThreadExportSource],
    config: Config,
    runtime_paths: RuntimePaths,
    output_dir: Path | None = None,
    room_filter: str | None = None,
    max_thread_roots: int = 2000,
    required_member_user_ids: tuple[str, ...] = (),
    include_invited_rooms: bool = True,
) -> ThreadExportStats:
    """Run one thread export pass for a single destination."""
    stats = await export_threads_to_targets_once(
        source_provider=source_provider,
        config=config,
        runtime_paths=runtime_paths,
        targets=(
            ThreadExportTarget(
                output_dir=output_dir or _default_thread_export_dir(runtime_paths),
                required_member_user_ids=required_member_user_ids,
                include_invited_rooms=include_invited_rooms,
            ),
        ),
        room_filter=room_filter,
        max_thread_roots=max_thread_roots,
    )
    return stats[0]
