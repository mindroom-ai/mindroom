"""Record per-test execution and audit edges on Python 3.13 and merge full CI shard artifacts."""

from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
from collections import defaultdict
from functools import cache
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, TypedDict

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
    duration_s: float
    test_count: int


def _entry() -> _Entry:
    return _Entry(executed=set(), opened=set(), dirs=set(), spawns_subprocess=False, duration_s=0.0, test_count=0)


def _serializable(files: dict[str, _Entry]) -> dict[str, dict]:
    return {
        path: {key: sorted(val) if isinstance(val, set) else val for key, val in row.items()}
        for path, row in sorted(files.items())
    }


_ACTIVE_PROBE: _Probe | None = None
_AUDIT_INSTALLED = False


def _dispatch_audit(event: str, args: tuple) -> None:
    if (probe := _ACTIVE_PROBE) is not None:
        probe._on_audit(event, args)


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


class _Probe:
    def __init__(self, root: Path, output: Path) -> None:
        self.root, self.output = root, output
        self.files: dict[str, _Entry] = defaultdict(_entry)
        self.current = ""
        self.active: _Entry | None = None
        self.prefix = f"{root}/"
        prefix = self.prefix
        self.relative = cache(lambda filename: filename.removeprefix(prefix))
        self.monitor = sys.monitoring
        tool = _claim_tool()
        self.tool: int | None = tool
        global _AUDIT_INSTALLED, _ACTIVE_PROBE
        try:
            self.monitor.register_callback(tool, self.monitor.events.PY_START, self._start)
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
        if code.co_name == "spawnv_passfds" and code.co_filename.replace("\\", "/").endswith("multiprocessing/util.py"):
            row["spawns_subprocess"] = True
            return None  # multiprocessing spawn bypasses the subprocess audit events.
        path = self.relative(code.co_filename)
        if path != self.current and path.startswith(("src/", "tests/")) and path.endswith(".py"):
            row["executed"].add(path)
        return self.monitor.DISABLE

    def _on_audit(self, event: str, args: tuple) -> None:
        if (row := self.active) is None:
            return
        # A warm worker daemon can dispatch child work without another spawn.
        if event in _SPAWN_EVENTS or (
            event == "socket.connect" and len(args) > 1 and isinstance(args[1], (str, bytes))
        ):
            row["spawns_subprocess"] = True  # Never inspect the spawn details.
        elif event == "open" or event in _DIRECTORY_EVENTS:
            raw = "." if event == "os.scandir" and args[0] is None else args[0]
            if not isinstance(raw, (str, bytes, os.PathLike)):
                return
            try:
                absolute = os.path.abspath(os.fsdecode(raw))  # noqa: PTH100 - lexical, no per-event filesystem lookup.
            except (OSError, TypeError, ValueError):
                return  # E.g. a test removed its current directory.
            path = "." if absolute == str(self.root) else absolute.removeprefix(self.prefix)
            if path == absolute or path.endswith(".pyc") or not _IGNORED_DIRS.isdisjoint(path.split("/")):
                return
            if self.files.get(path) is not row:
                row["opened" if event == "open" else "dirs"].add(path)

    def pytest_runtest_logstart(self, nodeid: str) -> None:
        path = nodeid.split("::", 1)[0]
        if not self.current and self.tool is not None:
            self.monitor.set_events(self.tool, self.monitor.events.PY_START)
        if path != self.current:
            self.current = path
            self.monitor.restart_events()  # Work stealing can revisit a file after running another.
        self.active = self.files[path]

    def pytest_runtest_logfinish(self) -> None:
        self.active = None

    def pytest_runtest_makereport(self, call: pytest.CallInfo[None]) -> None:
        row = self.files[self.current]
        row["duration_s"] += max(0.0, call.stop - call.start)
        row["test_count"] += call.when == "call"

    def close(self) -> None:
        self.active = None
        global _ACTIVE_PROBE
        if _ACTIVE_PROBE is self:
            _ACTIVE_PROBE = None
        if (tool := self.tool) is not None:
            self.monitor.set_events(tool, 0)
            self.monitor.register_callback(tool, self.monitor.events.PY_START, None)
            self.monitor.free_tool_id(tool)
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
    if (output := os.environ.get("MINDROOM_TIA_OUT")) and (
        worker is not None or not config.getoption("numprocesses", 0)
    ):
        # Resolve before tests replace temporary roots or change the current directory.
        target = Path(output).resolve() / f"{(worker or {}).get('workerid', 'master')}.json"
        import pytest  # noqa: PLC0415 - the merge CLI is stdlib-only.

        class Probe(_Probe):
            @pytest.hookimpl(hookwrapper=True)
            def pytest_make_collect_report(self, collector: pytest.Collector) -> Iterator[None]:
                module = collector if isinstance(collector, pytest.Module) else collector.getparent(pytest.Module)
                prev = self.active
                if module is not None and (path := module.path.resolve()).is_relative_to(self.root / "tests"):
                    self.active = self.files[path.relative_to(self.root).as_posix()]
                try:
                    yield
                finally:
                    self.active = prev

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
            "schema_version": 2,
            "sha": args.sha,
            "python_version": args.python_version,
            "files": _serializable(files),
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
