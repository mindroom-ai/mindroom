"""Tests for the generation-keyed cache around the Matrix state YAML."""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import Mock

from mindroom import constants, yaml_io
from mindroom.matrix import state as matrix_state
from mindroom.matrix.state import MatrixState, _load_matrix_state_file_cached, matrix_state_for_runtime
from tests.matrix_state_helpers import save_matrix_state
from tests.runtime_fixture_helpers import test_runtime_paths

if TYPE_CHECKING:
    import pytest


def test_cached_path_and_explicit_domain_still_use_the_shared_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The cache still keys by domain and receives every call, even after warming the env lookup."""
    paths = test_runtime_paths(tmp_path)
    assert constants.runtime_matrix_homeserver(paths) == "http://localhost:8008"
    assert constants.matrix_state_file(paths) is constants.matrix_state_file(paths)
    homeserver = Mock(return_value="https://elsewhere.example")
    monkeypatch.setattr(constants, "runtime_matrix_homeserver", homeserver)
    _load_matrix_state_file_cached.cache_clear()
    first = matrix_state_for_runtime(paths)
    assert matrix_state_for_runtime(paths, current_domain="elsewhere.example") is first
    assert matrix_state_for_runtime(paths, current_domain="localhost") is not first
    homeserver.assert_called_once_with(paths)
    info = _load_matrix_state_file_cached.cache_info()
    assert (info.hits, info.misses) == (1, 2)


def _seed_state(runtime_paths: constants.RuntimePaths, room_key: str, room_id: str) -> Path:
    """Persist one MatrixState and return the on-disk path used by the cache."""
    state = MatrixState()
    state.add_room(room_key, room_id=room_id, alias=f"#{room_key}:localhost", name=room_key)
    save_matrix_state(state, runtime_paths)
    return constants.matrix_state_file(runtime_paths=runtime_paths)


def test_matrix_state_cache_hits_when_file_unchanged(tmp_path: Path) -> None:
    """Two reads of an unmodified state file should return the same cached object."""
    runtime_paths = test_runtime_paths(tmp_path)
    _seed_state(runtime_paths, "dev", "!dev:localhost")
    _load_matrix_state_file_cached.cache_clear()

    first = matrix_state_for_runtime(runtime_paths)
    second = matrix_state_for_runtime(runtime_paths)

    assert first is second
    info = _load_matrix_state_file_cached.cache_info()
    assert info.hits == 1
    assert info.misses == 1


def test_matrix_state_cache_invalidates_after_write(tmp_path: Path) -> None:
    """An update should bypass the cache and make the next read fresh."""
    runtime_paths = test_runtime_paths(tmp_path)
    _seed_state(runtime_paths, "dev", "!dev:localhost")
    _load_matrix_state_file_cached.cache_clear()

    first = matrix_state_for_runtime(runtime_paths)
    assert first.get_room("dev") is not None
    assert first.get_room("research") is None
    assert matrix_state.resolve_room_id("research", runtime_paths) == "research"

    matrix_state.update_matrix_state(
        runtime_paths,
        lambda state: state.add_room("research", "!research:localhost", "#research:localhost", "research"),
    )

    second = matrix_state_for_runtime(runtime_paths)
    assert second is not first
    assert second.get_room("research") is not None
    assert matrix_state.resolve_room_id("research", runtime_paths) == "!research:localhost"


def test_matrix_state_load_returns_isolated_deep_copy(tmp_path: Path) -> None:
    """``MatrixState.load`` must return a fresh copy that mutators cannot leak through the cache."""
    runtime_paths = test_runtime_paths(tmp_path)
    _seed_state(runtime_paths, "dev", "!dev:localhost")
    _load_matrix_state_file_cached.cache_clear()

    mutated = MatrixState.load(runtime_paths=runtime_paths)
    mutated.add_room("scratch", room_id="!scratch:localhost", alias="#scratch:localhost", name="scratch")

    cached = matrix_state_for_runtime(runtime_paths)
    assert cached.get_room("scratch") is None
    assert mutated is not cached


def test_load_rooms_returns_isolated_dict(tmp_path: Path) -> None:
    """``load_rooms`` must hand back an isolated copy that mutators cannot leak via the cache."""
    runtime_paths = test_runtime_paths(tmp_path)
    _seed_state(runtime_paths, "dev", "!dev:localhost")
    _load_matrix_state_file_cached.cache_clear()

    rooms = matrix_state.load_rooms(runtime_paths)
    assert "dev" in rooms
    rooms.clear()
    rooms_after_mutation = matrix_state.load_rooms(runtime_paths)
    assert rooms_after_mutation.get("dev") is not None
    assert rooms_after_mutation["dev"].room_id == "!dev:localhost"


def test_load_rooms_room_value_is_isolated(tmp_path: Path) -> None:
    """Mutating a ``MatrixRoom`` returned by ``load_rooms`` must not leak into cached state."""
    runtime_paths = test_runtime_paths(tmp_path)
    _seed_state(runtime_paths, "dev", "!dev:localhost")
    _load_matrix_state_file_cached.cache_clear()

    rooms = matrix_state.load_rooms(runtime_paths)
    rooms["dev"].room_id = "!corrupted:localhost"
    rooms_after_mutation = matrix_state.load_rooms(runtime_paths)
    assert rooms_after_mutation["dev"].room_id == "!dev:localhost"


def test_resolve_room_aliases_accepts_room_key_and_full_alias(tmp_path: Path) -> None:
    """Room target resolution should accept both managed room keys and full aliases."""
    runtime_paths = test_runtime_paths(tmp_path)
    _seed_state(runtime_paths, "dev", "!dev:localhost")
    _load_matrix_state_file_cached.cache_clear()

    assert matrix_state.resolve_room_aliases(["dev", "#dev:localhost", "!external:localhost"], runtime_paths) == [
        "!dev:localhost",
        "!dev:localhost",
        "!external:localhost",
    ]


def test_resolve_room_aliases_does_not_reparse_yaml(
    tmp_path: Path,
    monkeypatch,  # noqa: ANN001
) -> None:
    """Repeated alias resolution must not re-invoke ``yaml.safe_load`` per call."""
    runtime_paths = test_runtime_paths(tmp_path)
    _seed_state(runtime_paths, "dev", "!dev:localhost")
    _load_matrix_state_file_cached.cache_clear()

    safe_load_calls = 0
    real_safe_load = yaml_io.safe_load

    def _counting_safe_load(stream: object) -> object:
        nonlocal safe_load_calls
        safe_load_calls += 1
        return real_safe_load(stream)

    monkeypatch.setattr(yaml_io, "safe_load", _counting_safe_load)

    matrix_state.resolve_room_aliases(["dev", "#external:localhost"], runtime_paths)
    matrix_state.resolve_room_aliases(["dev", "#external:localhost"], runtime_paths)
    matrix_state.resolve_room_aliases(["dev"], runtime_paths)

    assert safe_load_calls == 1


def test_matrix_state_cached_reads_do_not_stat_the_file(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    """Repeated reads of cached state must not stat the file."""
    runtime_paths = test_runtime_paths(tmp_path)
    state_file = _seed_state(runtime_paths, "dev", "!dev:localhost")
    _load_matrix_state_file_cached.cache_clear()
    monkeypatch.setattr(matrix_state, "monotonic", lambda: 0.0)
    first = matrix_state_for_runtime(runtime_paths)
    stat_calls = 0
    original_stat = Path.stat

    def counting_stat(self: Path, *args: object, **kwargs: object) -> os.stat_result:
        nonlocal stat_calls
        if self == state_file:
            stat_calls += 1
        return original_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", counting_stat)

    second = matrix_state_for_runtime(runtime_paths)
    third = matrix_state_for_runtime(runtime_paths)

    assert second is first
    assert third is first
    assert stat_calls == 0


def test_resolve_room_aliases_reuses_mapping_for_unchanged_state(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    """Repeated lookups must not rescan every persisted room for every agent."""
    runtime_paths = test_runtime_paths(tmp_path)
    _seed_state(runtime_paths, "dev", "!dev:localhost")
    builds = 0
    original_get_room_aliases = MatrixState.get_room_aliases

    def counted_get_room_aliases(self: MatrixState) -> dict[str, str]:
        nonlocal builds
        builds += 1
        return original_get_room_aliases(self)

    monkeypatch.setattr(MatrixState, "get_room_aliases", counted_get_room_aliases)

    for _ in range(20):
        resolved = matrix_state.resolve_room_aliases(["dev", "#dev:localhost", "!external:localhost"], runtime_paths)
        assert resolved == ["!dev:localhost", "!dev:localhost", "!external:localhost"]
        resolved.clear()
        assert matrix_state.get_room_alias_from_id("!dev:localhost", runtime_paths) == "dev"

    assert builds == 1


def test_room_alias_cache_isolates_runtimes(tmp_path: Path) -> None:
    """Identical aliases in separate runtime state files must resolve independently."""
    first_paths = test_runtime_paths(tmp_path / "first")
    second_paths = test_runtime_paths(tmp_path / "second")
    _seed_state(first_paths, "dev", "!first:localhost")
    _seed_state(second_paths, "dev", "!second:localhost")

    for _ in range(2):
        assert matrix_state.resolve_room_id("dev", first_paths) == "!first:localhost"
        assert matrix_state.resolve_room_id("dev", second_paths) == "!second:localhost"


def test_matrix_state_cache_observes_first_write_after_missing_read(tmp_path: Path) -> None:
    """A write must invalidate a cached empty state for a previously missing file."""
    runtime_paths = test_runtime_paths(tmp_path)
    _load_matrix_state_file_cached.cache_clear()

    missing = matrix_state_for_runtime(runtime_paths)
    assert missing.rooms == {}

    _seed_state(runtime_paths, "dev", "!dev:localhost")

    written = matrix_state_for_runtime(runtime_paths)
    assert written is not missing
    assert written.get_room("dev") is not None


def test_matrix_state_cache_keeps_a_local_write_across_the_stat_ttl(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    """State this process wrote stays one cached object after the stat TTL, so identity memos keyed on it hold."""
    runtime_paths = test_runtime_paths(tmp_path)
    now = 0.0
    monkeypatch.setattr(matrix_state, "monotonic", lambda: now)
    monkeypatch.setattr(matrix_state, "_MATRIX_STATE_STAT_TTL_SECONDS", 1.0)
    # The missing file's stat is cached before the write, as a first read at startup caches it.
    assert matrix_state_for_runtime(runtime_paths).rooms == {}
    _seed_state(runtime_paths, "dev", "!dev:localhost")
    written = matrix_state_for_runtime(runtime_paths)
    now = 1.0

    assert matrix_state_for_runtime(runtime_paths) is written


def test_matrix_state_cache_observes_a_local_write_that_keeps_size_and_mtime(tmp_path: Path) -> None:
    """A local write is seen at once even when the rewritten file keeps its size and modification time."""
    runtime_paths = test_runtime_paths(tmp_path)
    state_file = _seed_state(runtime_paths, "dev", "!aaa:localhost")
    assert matrix_state.get_room_id("dev", runtime_paths) == "!aaa:localhost"
    before = state_file.stat()

    def move_room(state: MatrixState) -> None:
        state.rooms["dev"].room_id = "!bbb:localhost"

    matrix_state.update_matrix_state(runtime_paths, move_room)
    os.utime(state_file, ns=(before.st_atime_ns, before.st_mtime_ns))

    assert state_file.stat().st_size == before.st_size
    assert matrix_state.get_room_id("dev", runtime_paths) == "!bbb:localhost"


def test_matrix_state_cache_observes_external_write_after_stat_ttl(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    """A write from another process must become visible after the stat TTL."""
    runtime_paths = test_runtime_paths(tmp_path)
    state_file = _seed_state(runtime_paths, "dev", "!dev:localhost")
    _load_matrix_state_file_cached.cache_clear()
    now = 0.0
    monkeypatch.setattr(matrix_state, "monotonic", lambda: now)
    monkeypatch.setattr(matrix_state, "_MATRIX_STATE_STAT_TTL_SECONDS", 1.0)

    first = matrix_state_for_runtime(runtime_paths)
    assert matrix_state.resolve_room_id("research", runtime_paths) == "research"
    external = first.model_copy(deep=True)
    external.add_room("research", room_id="!research:localhost", alias="#research:localhost", name="research")
    state_file.write_text(
        yaml_io.safe_dump(
            external.model_dump(mode="json"),
            default_flow_style=False,
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    now = 1.0

    second = matrix_state_for_runtime(runtime_paths)

    assert second is not first
    assert second.get_room("research") is not None
    assert matrix_state.resolve_room_id("research", runtime_paths) == "!research:localhost"
