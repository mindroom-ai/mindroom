"""Persistent transcripts for MatrixRTC voice calls.

Each call writes a markdown transcript incrementally. File-memory agents keep
it in their workspace; other agents use the runtime call archive. When the
call ends, recoverable context is stored through the configured memory backend.
"""

from __future__ import annotations

import asyncio
import math
import os
import re
import time
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING
from uuid import uuid4

from mindroom.ai_policy import (
    AIPolicyError,
    agent_ai_policy_scope,
    is_mem0_extraction_allowed,
    require_embedder_allowed,
    require_mem0_llm_allowed,
    retained_destination,
)
from mindroom.config.resolution import memory_backend as agent_memory_backend
from mindroom.knowledge_graph.scope import authorized_graph_memory_scope
from mindroom.logging_config import get_logger
from mindroom.matrix_rtc.spoken_turns import spoken_continuation
from mindroom.memory.functions import MemorySource, add_agent_memory
from mindroom.memory.prompting import redact_memory_text
from mindroom.path_confinement import open_directory_within_root, open_regular_file_at, read_regular_file_within_root
from mindroom.runtime_resolution import resolve_agent_runtime
from mindroom.tool_system.plugins import config_plugins

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path
    from typing import TextIO

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.hooks.types import HookRoomStateEventsQuerier, HookRoomStateSnapshotQuerier
    from mindroom.tool_system.plugins import ConfigPlugins
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity

__all__ = ["CallTranscript"]

logger = get_logger(__name__)

_TRANSCRIPT_DIRNAME = "calls"


def _report_mem0_extraction_denial(config: Config, effective_config: Config) -> None:
    """Report the first refused destination as Mem0 would, using live trust for the call's pinned endpoints."""
    if effective_config is not config:
        llm = config.memory.llm
        memory = config.memory.model_copy(
            update={
                "embedder": retained_destination(config.memory.embedder, effective_config.memory.embedder),
                "llm": retained_destination(llm, effective_config.memory.llm) if llm is not None else None,
            },
        )
        effective_config = effective_config.model_copy(update={"memory": memory})
    with suppress(AIPolicyError):
        require_embedder_allowed(effective_config)
        require_mem0_llm_allowed(effective_config)


def _new_call_transcript_path(base: Path, *, room_id: str, started_at: datetime) -> Path:
    """Create one collision-safe transcript path under an already-resolved root."""
    safe_room = re.sub(r"[^A-Za-z0-9_.-]", "_", room_id)
    stamp = started_at.strftime("%Y-%m-%d_%H-%M-%S")
    return base / f"{stamp}_{uuid4().hex}_{safe_room}.md"


def _open_transcript_for_append(reference_root: Path, relative_path: Path) -> TextIO:
    """Open one transcript for appending through a no-follow walk from the workspace."""
    reference_root.mkdir(parents=True, exist_ok=True)
    with open_directory_within_root(reference_root, relative_path.parent, create=True) as directory_fd:
        descriptor = open_regular_file_at(directory_fd, relative_path.name, os.O_WRONLY | os.O_APPEND | os.O_CREAT)
    return os.fdopen(descriptor, "a", encoding="utf-8")


def _call_transcript_roots(
    *,
    agent_name: str,
    config: Config,
    runtime_paths: RuntimePaths,
    execution_identity: ToolExecutionIdentity | None,
) -> tuple[Path, Path]:
    """Resolve transcript storage and portable-reference roots for one caller scope."""
    agent_runtime = resolve_agent_runtime(
        agent_name,
        config,
        runtime_paths,
        execution_identity=execution_identity,
        create=True,
    )
    if agent_memory_backend(config, agent_name) == "file":
        workspace = agent_runtime.workspace
        return workspace.root / _TRANSCRIPT_DIRNAME, workspace.root
    if agent_runtime.execution.is_private:
        return agent_runtime.state_root / _TRANSCRIPT_DIRNAME, agent_runtime.state_root
    storage_root = runtime_paths.storage_root.expanduser().resolve()
    return storage_root / _TRANSCRIPT_DIRNAME / agent_name, storage_root


@dataclass
class CallTranscript:
    """Incrementally written markdown transcript of one voice call."""

    path: Path
    agent_name: str
    room_id: str
    room_display_name: str
    started_at: datetime
    reference_root: Path
    execution_identity: ToolExecutionIdentity | None
    id: str = field(default_factory=lambda: uuid4().hex, init=False)
    """Names this call while it is read live; each media session of a call has its own transcript."""
    _started_monotonic: float = field(default_factory=time.monotonic, init=False)
    #: Spoken items in arrival order: speaker, text, seconds from the call start, and whether it continued a turn.
    _spoken: list[tuple[str, str, float, bool]] = field(default_factory=list, init=False)
    _write_lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False)
    _pending: list[str] = field(default_factory=list, init=False)
    _header_written: bool = field(default=False, init=False)
    _open_speaker: str | None = field(default=None, init=False)
    _flush_task: asyncio.Task[None] | None = field(default=None, init=False)

    @classmethod
    def start(
        cls,
        *,
        agent_name: str,
        config: Config,
        runtime_paths: RuntimePaths,
        execution_identity: ToolExecutionIdentity | None,
        room_id: str,
        room_display_name: str,
    ) -> CallTranscript:
        """Create the transcript for a call starting now."""
        started_at = datetime.now(tz=UTC)
        transcript_root, reference_root = _call_transcript_roots(
            agent_name=agent_name,
            config=config,
            runtime_paths=runtime_paths,
            execution_identity=execution_identity,
        )
        path = _new_call_transcript_path(transcript_root, room_id=room_id, started_at=started_at)
        return cls(
            path=path,
            agent_name=agent_name,
            room_id=room_id,
            room_display_name=room_display_name,
            started_at=started_at,
            reference_root=reference_root,
            execution_identity=execution_identity,
        )

    def record(self, speaker: str, text: str, spoken_at: float) -> None:
        """Record one finalized item whose speech started at Unix time ``spoken_at`` (safe from sync callbacks).

        Consecutive items from the same speaker extend one turn, and its line stays open in the file until the turn ends.
        An item's start is held between the call's start and now.
        """
        text = " ".join(text.split())
        if not text:
            return
        continues = self._open_speaker == speaker
        since_start = max(0.0, spoken_at - self.started_at.timestamp())
        self._spoken.append((speaker, text, min(since_start, self.elapsed_seconds()), continues))
        if continues:
            self._pending.append(spoken_continuation(text))
        else:
            self._end_open_line()
            stamp = datetime.now(tz=UTC).strftime("%H:%M:%S")
            self._pending.append(f"- `{stamp}` **{speaker}**: {text}")
            self._open_speaker = speaker
        self._schedule_flush()

    def spoken_items(self) -> tuple[tuple[str, str, float], ...]:
        """Return each finalized item so far in arrival order: its speaker, its text, and the Unix time it started."""
        started_at = self.started_at.timestamp()
        return tuple((speaker, text, started_at + since_start) for speaker, text, since_start, _ in self._spoken)

    @property
    def spoken_turns(self) -> tuple[tuple[str, str, int], ...]:
        """Return the finalized spoken turns so far in spoken order, each with its start in whole seconds.

        Items are ordered by start first, so an item that continued its speaker's turn on arrival joins it only if
        nobody else started speaking in between.
        """
        turns: list[tuple[str, str, int]] = []
        for speaker, text, since_start, continues in sorted(self._spoken, key=lambda item: item[2]):
            if continues and turns and turns[-1][0] == speaker:
                turns[-1] = (speaker, turns[-1][1] + spoken_continuation(text), turns[-1][2])
            else:
                turns.append((speaker, text, math.floor(since_start)))
        return tuple(turns)

    def mark_call_active(self) -> None:
        """Start the call's clock now, when the agent can hear the caller, so joining time is not part of the call.

        Turns recorded before this were spoken before the clock started, so they stay at 0.
        """
        self.started_at = datetime.now(tz=UTC)
        self._started_monotonic = time.monotonic()
        self._spoken = [(speaker, text, 0.0, continues) for speaker, text, _, continues in self._spoken]

    def elapsed_seconds(self) -> float:
        """Return the seconds since the call started, on a clock that never goes back."""
        return time.monotonic() - self._started_monotonic

    def record_tool_use(self, tool_names: list[str]) -> None:
        """Record one realtime tool-execution round without counting it as speech."""
        if not tool_names:
            return
        self._end_open_line()
        stamp = datetime.now(tz=UTC).strftime("%H:%M:%S")
        self._pending.append(f"- `{stamp}` _tools used: {', '.join(tool_names)}_\n")
        self._schedule_flush()

    def _end_open_line(self) -> None:
        if self._open_speaker is not None:
            self._pending.append("\n")
            self._open_speaker = None

    def _schedule_flush(self) -> None:
        if self._flush_task is not None and not self._flush_task.done():
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            try:
                self._flush_sync()
            except OSError as error:
                logger.warning(
                    "call_transcript_flush_failed",
                    agent=self.agent_name,
                    room_id=self.room_id,
                    error=str(error),
                )
            return
        self._flush_task = loop.create_task(self._flush_background())

    async def _flush_background(self) -> None:
        try:
            await self._flush()
        except OSError as error:
            logger.warning(
                "call_transcript_flush_failed",
                agent=self.agent_name,
                room_id=self.room_id,
                error=str(error),
            )
        finally:
            self._flush_task = None

    async def _flush(self) -> None:
        async with self._write_lock:
            while self._pending:
                await asyncio.to_thread(self._flush_sync)

    def _flush_sync(self) -> None:
        lines = list(self._pending)
        if not lines:
            return
        with _open_transcript_for_append(self.reference_root, self.path.relative_to(self.reference_root)) as handle:
            if not self._header_written:
                started = self.started_at.strftime("%Y-%m-%d %H:%M:%S UTC")
                handle.write(
                    f"# Voice call in {self.room_display_name}\n\n"
                    f"- Room: `{self.room_id}`\n- Agent: {self.agent_name}\n- Started: {started}\n\n",
                )
            handle.writelines(lines)
        del self._pending[: len(lines)]
        self._header_written = True

    async def finalize(
        self,
        *,
        config: Config,
        runtime_paths: RuntimePaths,
        policy_config_provider: Callable[[], Config] | None = None,
        plugins: ConfigPlugins | None = None,
        room_state_events_querier: HookRoomStateEventsQuerier | None = None,
        room_state_snapshot_querier: HookRoomStateSnapshotQuerier | None = None,
    ) -> None:
        """Flush remaining turns and store a memory reference, unless disabled or Mem0 extraction is refused."""
        duration_minutes = max(1, round(self.elapsed_seconds() / 60))
        self._end_open_line()
        try:
            await self._flush()
        except OSError as error:
            logger.warning(
                "call_transcript_finalize_failed",
                agent=self.agent_name,
                room_id=self.room_id,
                error=str(error),
            )
            return
        if not self._spoken:
            return
        memory_backend = agent_memory_backend(config, self.agent_name)
        if memory_backend == "none":
            return
        transcript_path = self.path.relative_to(self.reference_root).as_posix()
        summary = (
            f"Joined a voice call in {self.room_display_name} ({self.room_id}): "
            f"{len(self.spoken_turns)} spoken turns over ~{duration_minutes} min. "
            f"Transcript: {transcript_path}"
        )
        try:
            memory_content = summary
            if memory_backend == "mem0":
                transcript = await asyncio.to_thread(
                    read_regular_file_within_root,
                    self.reference_root,
                    self.path.relative_to(self.reference_root),
                    truncate=True,
                )
                memory_content = f"{summary}\n\n{redact_memory_text(transcript.decode('utf-8', errors='replace'))}"
            effective_config = policy_config_provider() if policy_config_provider is not None else config
            if (
                memory_backend == "graph"
                and authorized_graph_memory_scope(
                    self.agent_name,
                    config,
                    runtime_paths,
                    self.execution_identity,
                    effective_config,
                )
                is None
            ):
                return
            with agent_ai_policy_scope(effective_config, self.agent_name):
                if memory_backend == "mem0" and not is_mem0_extraction_allowed(config, effective_config):
                    _report_mem0_extraction_denial(config, effective_config)
                    return
                if memory_backend == "file" and effective_config is not config:
                    # Keep the active call's workspace and embedder route, but check live permissions.
                    embedder = retained_destination(config.memory.embedder, effective_config.memory.embedder)
                    memory = config.memory.model_copy(update={"embedder": embedder})
                    config = config.model_copy(update={"ai_policy": effective_config.ai_policy, "memory": memory})
                await add_agent_memory(
                    memory_content,
                    self.agent_name,
                    config,
                    runtime_paths,
                    metadata={"source": "matrix_rtc_call", "transcript_path": transcript_path},
                    execution_identity=self.execution_identity,
                    source=MemorySource(
                        plugins or config_plugins(config, runtime_paths),
                        room_state_events_querier,
                        room_state_snapshot_querier,
                    ),
                )
        except Exception as exc:
            logger.warning(
                "call_memory_reference_failed",
                selector=memory_backend,
                operation="add",
                error_type=type(exc).__name__,
            )
