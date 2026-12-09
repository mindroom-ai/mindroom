"""Record per-test-file execution and audit edges on Python 3.13 and merge full CI shard artifacts."""

from __future__ import annotations

import argparse
import ast
import gzip
import json
import os
import sys
import threading
from collections import defaultdict
from contextlib import contextmanager
from functools import cache
from inspect import unwrap
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, TypedDict

from scripts.testing.pytest_plan import _CONFTEST, _MODULE, _SCHEMA_VERSION, _conftest_owner, build_static_analysis

if TYPE_CHECKING:
    from collections.abc import Iterator
    from types import CodeType

    import pytest


_DIRECTORY_EVENTS = {"os.scandir", "pathlib.Path.glob", "pathlib.Path.rglob"}
_SPAWN_EVENTS = {"subprocess.Popen", "os.posix_spawn", "os.fork", "os.forkpty", "os.system", "os.exec"}
_IGNORED_DIRS = {".venv", ".git", ".pytest_cache", ".mindroom-ci", "__pycache__"}


class _Entry(TypedDict):
    executed: set[str]
    opened: set[str]
    dirs: set[str]
    spawns_subprocess: bool
    skipped: bool
    duration_s: float
    test_count: int


def _entry() -> _Entry:
    return _Entry(
        executed=set(),
        opened=set(),
        dirs=set(),
        spawns_subprocess=False,
        skipped=False,
        duration_s=0.0,
        test_count=0,
    )


def _serializable(files: dict[str, _Entry]) -> dict[str, dict]:
    return {
        path: {key: sorted(val) if isinstance(val, set) else val for key, val in row.items()}
        for path, row in sorted(files.items())
    }


_ACTIVE_PROBE: _Probe | None = None
_AUDIT_INSTALLED = False
_HARNESS_SPAWNS = threading.local()
_IGNORE_FIXTURE_REPLAY = threading.local()


@contextmanager
def ignore_harness_spawns() -> Iterator[None]:
    """Exclude known harness spawns on this thread without silencing other dependency edges."""
    depth = getattr(_HARNESS_SPAWNS, "depth", 0)
    _HARNESS_SPAWNS.depth = depth + 1
    try:
        yield
    finally:
        _HARNESS_SPAWNS.depth = depth


@contextmanager
def ignore_fixture_replay() -> Iterator[None]:
    """Keep harness-only fixture setup on this test without replaying it onto cache hits."""
    depth = getattr(_IGNORE_FIXTURE_REPLAY, "depth", 0)
    _IGNORE_FIXTURE_REPLAY.depth = depth + 1
    try:
        yield
    finally:
        _IGNORE_FIXTURE_REPLAY.depth = depth


def _dispatch_audit(event: str, args: tuple) -> None:
    if (probe := _ACTIVE_PROBE) is None or (row := probe.active) is None:
        return
    # A warm worker daemon can dispatch child work without another spawn.
    if event in _SPAWN_EVENTS or (event == "socket.connect" and len(args) > 1 and isinstance(args[1], (str, bytes))):
        if not getattr(_HARNESS_SPAWNS, "depth", 0):
            row["spawns_subprocess"] = True  # Never inspect the spawn details.
    elif event == "open" or event in _DIRECTORY_EVENTS:
        raw = "." if event == "os.scandir" and args[0] is None else args[0]
        if not isinstance(raw, (str, bytes, os.PathLike)):
            return
        try:
            absolute = os.path.abspath(os.fsdecode(raw))  # noqa: PTH100 - lexical, no per-event filesystem lookup.
        except (OSError, TypeError, ValueError):
            return  # E.g. a test removed its current directory.
        path = "." if absolute == str(probe.root) else absolute.removeprefix(probe.prefix)
        if path == absolute or path.endswith(".pyc") or not _IGNORED_DIRS.isdisjoint(path.split("/")):
            return
        if probe.files.get(path) is not row:
            row["opened" if event == "open" else "dirs"].add(path)


def _claim_tool() -> int:
    for tool in (4, 3, 2, 1, 0, 5):
        if sys.monitoring.get_tool(tool) is None:
            try:
                sys.monitoring.use_tool_id(tool, "mindroom-tia")
            except ValueError:  # Another tool acquired this slot first.
                continue
            return tool
    msg = "No sys.monitoring tool ID available for mindroom-tia"
    raise RuntimeError(msg)


def _conftest_lines(root: Path) -> dict[int, str]:
    path = root / _CONFTEST
    if not path.is_file():
        return {}
    owners = {}
    for node in ast.parse(path.read_bytes(), filename=_CONFTEST).body:
        key = f"{_CONFTEST}::{_conftest_owner(node)}"
        first = min((d.lineno for d in getattr(node, "decorator_list", ())), default=node.lineno)
        owners.update(dict.fromkeys(range(first, (node.end_lineno or node.lineno) + 1), key))
    return owners


class _Probe:
    def __init__(self, root: Path, output: Path) -> None:
        self.root, self.output = root, output
        self.files: dict[str, _Entry] = defaultdict(_entry)
        self.current = ""
        self.active: _Entry | None = None
        self.conftest_lines = _conftest_lines(root)
        self.fixture_dependencies: dict[pytest.FixtureDef[object], set[str]] = {}
        self.fixture_stack: list[set[str]] = []
        self.prefix = f"{root}/"
        prefix = self.prefix
        self.relative = cache(lambda filename: filename.removeprefix(prefix))
        tool = _claim_tool()
        self.tool: int | None = tool
        global _AUDIT_INSTALLED, _ACTIVE_PROBE
        try:
            sys.monitoring.register_callback(tool, sys.monitoring.events.PY_START, self._start)
            if not _AUDIT_INSTALLED:
                sys.addaudithook(_dispatch_audit)
                _AUDIT_INSTALLED = True
        except BaseException:
            self.close()
            raise
        _ACTIVE_PROBE = self

    def _start(self, code: CodeType, _offset: int) -> object:
        if (row := self.active) is None:
            return None  # Do not disable a location that may first run between tests.
        if code.co_name == "spawnv_passfds" and code.co_filename.endswith("multiprocessing/util.py"):
            row["spawns_subprocess"] = True
            return None  # multiprocessing spawn bypasses the subprocess audit events.
        path = self.relative(code.co_filename)
        if path != self.current and path.startswith(("src/", "tests/")) and path.endswith(".py"):
            key = self._conftest_key(code) if path == _CONFTEST else path
            row["executed"].add(key)
            if self.fixture_stack and not getattr(_IGNORE_FIXTURE_REPLAY, "depth", 0):
                for dependencies in self.fixture_stack:
                    dependencies.add(key)
        return None if self.fixture_stack else sys.monitoring.DISABLE

    def _conftest_key(self, code: CodeType) -> str:
        if code.co_name == _MODULE:
            return f"{_CONFTEST}::{_MODULE}"
        return self.conftest_lines.get(code.co_firstlineno, f"{_CONFTEST}::{_MODULE}")

    def _fixture_keys(self, fixturedef: pytest.FixtureDef[object]) -> Iterator[str]:
        code = getattr(unwrap(fixturedef.func), "__code__", None)
        if code is not None and self.relative(code.co_filename) == _CONFTEST:
            yield self._conftest_key(code)
        yield from self.fixture_dependencies.get(fixturedef, ())

    @contextmanager
    def _capture_fixture_dependencies(
        self,
        fixturedef: pytest.FixtureDef[object],
        request: pytest.FixtureRequest,
    ) -> Iterator[None]:
        self.fixture_dependencies.pop(fixturedef, None)  # Setup creates a new cache entry.
        if request.scope == "function":
            yield
            return

        from pytest import MonkeyPatch  # noqa: PLC0415, PT013 - the merge CLI is stdlib-only.

        # Cache hits repeat neither setup code nor dynamic requests. Cached dynamic fixtures
        # contribute their recorded dependencies even when they execute no code here.
        dependencies: set[str] = set()
        getfixturevalue = request.getfixturevalue

        def record(argname: str) -> object:
            value = getfixturevalue(argname)
            if (dependency := request._fixture_defs.get(argname)) is not None:
                dependencies.update(self._fixture_keys(dependency))
            return value

        with MonkeyPatch.context() as patch:
            patch.setitem(vars(request), "getfixturevalue", record)  # Shadow only this SubRequest.
            if not self.fixture_stack and self.tool is not None:
                sys.monitoring.restart_events()  # A helper may already have run in this test file.
            self.fixture_stack.append(dependencies)
            try:
                yield
            finally:
                self.fixture_stack.pop()
                if dependencies:
                    self.fixture_dependencies[fixturedef] = dependencies

    def _record_fixtures(self, item: pytest.Item) -> None:
        if (row := self.active) is not None and (request := getattr(item, "_request", None)) is not None:
            for fd in request._fixture_defs.values():
                row["executed"].update(self._fixture_keys(fd))

    def _activate(self, path: str) -> None:
        if not self.current and self.tool is not None and not sys.monitoring.get_events(self.tool):
            sys.monitoring.set_events(self.tool, sys.monitoring.events.PY_START)
        if path != self.current:
            self.current = path
            sys.monitoring.restart_events()  # Work stealing can revisit a file after running another.
        self.active = self.files[path]

    def pytest_runtest_logstart(self, nodeid: str) -> None:
        self._activate(nodeid.split("::", 1)[0])

    def pytest_runtest_logfinish(self) -> None:
        self.active = None

    def pytest_runtest_makereport(self, call: pytest.CallInfo[None]) -> None:
        row = self.files[self.current]
        row["duration_s"] += max(0.0, call.stop - call.start)
        row["test_count"] += call.when == "call"

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        if report.skipped:
            self.files[report.nodeid.split("::", 1)[0]]["skipped"] = True

    def close(self) -> None:
        self.active = None
        global _ACTIVE_PROBE
        if _ACTIVE_PROBE is self:
            _ACTIVE_PROBE = None
        if (tool := self.tool) is not None:
            sys.monitoring.set_events(tool, 0)
            sys.monitoring.register_callback(tool, sys.monitoring.events.PY_START, None)
            sys.monitoring.free_tool_id(tool)
            self.tool = None

    def pytest_sessionfinish(self) -> None:
        self.close()
        self.output.parent.mkdir(parents=True, exist_ok=True)
        temp = self.output.with_suffix(".tmp")
        temp.write_text(json.dumps(_serializable(self.files), separators=(",", ":")), encoding="utf-8")
        temp.replace(self.output)


def pytest_configure(config: pytest.Config) -> None:
    """Install the probe in workers or a non-distributed pytest process, never the controller."""
    if _ACTIVE_PROBE is not None:
        return  # Nested pytest runs belong to the active outer test, not a second report.
    worker = getattr(config, "workerinput", None)
    output = os.environ.get("MINDROOM_TIA_OUT")
    if not output or (worker is None and config.getoption("numprocesses", 0)):
        return
    # Resolve before tests replace temporary roots or change the current directory.
    target = Path(output).resolve() / f"{(worker or {}).get('workerid', 'master')}.json"
    from pytest import Collector, Module, hookimpl  # noqa: PLC0415, PT013 - the merge CLI is stdlib-only.

    class Probe(_Probe):
        @hookimpl(hookwrapper=True, tryfirst=True)
        def pytest_fixture_setup(
            self,
            fixturedef: pytest.FixtureDef[object],
            request: pytest.FixtureRequest,
        ) -> Iterator[None]:
            with self._capture_fixture_dependencies(fixturedef, request):
                yield

        @hookimpl(hookwrapper=True)
        def pytest_runtest_teardown(self, item: pytest.Item) -> Iterator[None]:
            self._record_fixtures(item)
            try:
                yield
            finally:
                self._record_fixtures(item)

        @hookimpl(hookwrapper=True)
        def pytest_make_collect_report(self, collector: Collector) -> Iterator[None]:
            module = collector.getparent(Module)
            prev_active, prev_current = self.active, self.current
            if module is not None and (path := module.path.resolve()).is_relative_to(self.root / "tests"):
                self._activate(path.relative_to(self.root).as_posix())
            try:
                yield
            finally:
                if prev_current and prev_current != self.current:
                    sys.monitoring.restart_events()
                self.active, self.current = prev_active, prev_current

    probe = Probe(config.rootpath.resolve(), target)
    config.add_cleanup(probe.close)
    config.pluginmanager.register(probe)


def _under(path: str, dirs: set[str]) -> bool:
    return any(parent.as_posix() in dirs for parent in PurePosixPath(path).parents)


def _merge(args: argparse.Namespace) -> None:
    files: dict[str, _Entry] = defaultdict(_entry)
    for shard in range(1, args.expected_shards + 1):
        found = False
        for report in sorted((args.input_dir / f"tia-shard-{shard}").glob("*.json")):
            for path, row in json.loads(report.read_text(encoding="utf-8")).items():
                if not path.startswith("tests/") or ".." in path or not (args.repo_root / path).is_file():
                    msg = f"Unexpected TIA test file {path!r} in {report}"
                    raise ValueError(msg)
                merged = files[path]
                for field in ("executed", "opened", "dirs"):
                    merged[field].update(row[field])
                merged["spawns_subprocess"] |= row["spawns_subprocess"]
                merged["skipped"] |= row["skipped"]
                merged["duration_s"] += row["duration_s"]
                merged["test_count"] += row["test_count"]
                found = True
        if not found:
            msg = f"Missing or empty TIA shard {shard}"
            raise ValueError(msg)
    # Ignore vanished scratch paths and keep only the outermost directory watchers.
    for row in files.values():
        dirs = {path for path in row["dirs"] if (args.repo_root / path).is_dir()}
        row["dirs"] = {path for path in dirs if not _under(path, dirs)}
        row["opened"] = {path for path in row["opened"] if not _under(path, dirs) and (args.repo_root / path).is_file()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.output, "wt", encoding="utf-8") as stream:
        data = {
            "schema_version": _SCHEMA_VERSION,
            "sha": args.sha,
            "python_version": args.python_version,
            "files": _serializable(files),
            "static_analysis": build_static_analysis(args.repo_root),
        }
        json.dump(data, stream, separators=(",", ":"))


def main() -> None:
    """Merge the artifacts from a successful full suite into a TIA map."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["merge"])
    for flag in ("input-dir", "output", "repo-root"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    for flag in ("sha", "python-version"):
        parser.add_argument(f"--{flag}", required=True)
    parser.add_argument("--expected-shards", type=int, choices=range(1, 7), required=True)
    _merge(parser.parse_args())


if __name__ == "__main__":
    main()
