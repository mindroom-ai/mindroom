"""Exercise the Docker image cache and pull policy without a running daemon."""

from __future__ import annotations

import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from threading import Event
from typing import TYPE_CHECKING
from unittest.mock import call

import pytest

from mindroom import file_locks
from mindroom.file_locks import advisory_file_lock
from tests.support import postgres

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path
    from unittest.mock import Mock

    from pytest_mock import MockerFixture

_IMAGE = "nginx:alpine"
_PRIMARY = f"mirror.gcr.io/library/{_IMAGE}"
_FALLBACK = f"public.ecr.aws/docker/library/{_IMAGE}"
_OK = subprocess.CompletedProcess([], 0, "", "")
_MISS = subprocess.CompletedProcess([], 1, "", "No such image")


def _failure(error: str) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess([], 1, "", error)


@pytest.fixture
def docker(mocker: MockerFixture, tmp_path: Path) -> tuple[Mock, Mock]:
    """Stub local inspect and remote pull separately, leaving the real file lock in place."""
    inspect = mocker.Mock(return_value=_MISS)
    pull = mocker.Mock()

    def run(argv: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        match argv:
            case ["docker", "image", "inspect", image]:
                return inspect(image)
            case ["docker", "pull", "--quiet", image]:
                return pull(image)
            case _:
                pytest.fail(f"Unexpected Docker command: {argv}")

    mocker.patch.object(postgres.subprocess, "run", side_effect=run)
    mocker.patch.object(postgres, "_OWNER_PIPE_ROOT", tmp_path / "shared")
    return inspect, pull


@pytest.mark.parametrize("cached", [_PRIMARY, _FALLBACK])
def test_cached_image_needs_no_lock_or_pull(docker: tuple[Mock, Mock], mocker: MockerFixture, cached: str) -> None:
    """A warm fallback also bypasses the lock and registry."""
    inspect, pull = docker
    inspect.side_effect = lambda image: _OK if image == cached else _MISS
    lock = mocker.patch.object(file_locks, "advisory_file_lock")

    assert postgres.ensure_docker_library_image("docker", _IMAGE) == cached
    lock.assert_not_called()
    pull.assert_not_called()


def test_contending_workers_recheck_cache_and_share_one_pull(docker: tuple[Mock, Mock], mocker: MockerFixture) -> None:
    """The losing worker hits a held OS lock and reuses the winner's pull."""
    inspect, pull = docker
    pulling, contending = Event(), Event()

    @contextmanager
    def observe_lock(path: Path, *, exclusive: bool) -> Iterator[None]:
        if pulling.is_set():
            assert file_locks.file_lock_is_held(path)
            contending.set()
        with advisory_file_lock(path, exclusive=exclusive):
            yield

    def pull_image(_image: str) -> subprocess.CompletedProcess[str]:
        pulling.set()
        assert contending.wait(timeout=5)
        inspect.return_value = _OK
        return _OK

    mocker.patch.object(file_locks, "advisory_file_lock", side_effect=observe_lock)
    pull.side_effect = pull_image
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(postgres.ensure_docker_library_image, "docker", _IMAGE)
        assert pulling.wait(timeout=5)
        second = pool.submit(postgres.ensure_docker_library_image, "docker", _IMAGE)
        assert first.result(timeout=5) == second.result(timeout=5) == _PRIMARY
    pull.assert_called_once_with(_PRIMARY)


def test_rate_limit_falls_back_without_sleep(docker: tuple[Mock, Mock], mocker: MockerFixture) -> None:
    """Try the second registry in the same round, even when the primary is throttled."""
    _, pull = docker
    pull.side_effect = [_failure("429 Too Many Requests"), _OK]
    sleep = mocker.patch.object(postgres.time, "sleep")

    assert postgres.ensure_docker_library_image("docker", _IMAGE) == _FALLBACK
    assert pull.call_args_list == [call(_PRIMARY), call(_FALLBACK)]
    sleep.assert_not_called()


def test_lock_ignores_worker_tmpdir(docker: tuple[Mock, Mock], monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The first pull locks under the captured root, even after pytest-shm redirects TMPDIR."""
    _, pull = docker
    pull.return_value = _OK
    worker = tmp_path / "worker"
    monkeypatch.setenv("TMPDIR", str(worker))
    monkeypatch.setattr(tempfile, "tempdir", str(worker))

    assert postgres.ensure_docker_library_image("docker", _IMAGE) == _PRIMARY
    assert len(list((tmp_path / "shared").rglob("*.lock"))) == 1


@pytest.mark.parametrize("fallback_error", ["503 Service Unavailable", "403 Forbidden"])
def test_transient_rounds_back_off(docker: tuple[Mock, Mock], mocker: MockerFixture, fallback_error: str) -> None:
    """Retry if either or both mirrors fail transiently, even if the last error is permanent."""
    _, pull = docker
    pull.side_effect = [_failure("TLS Handshake Timeout"), _failure(fallback_error)] * 2 + [_OK]
    sleep = mocker.patch.object(postgres.time, "sleep")

    assert postgres.ensure_docker_library_image("docker", _IMAGE) == _PRIMARY
    assert pull.call_args_list == [call(_PRIMARY), call(_FALLBACK)] * 2 + [call(_PRIMARY)]
    assert sleep.call_args_list == [call(1.0), call(2.0)]


def test_permanent_failures_report_both_mirrors_without_retry(docker: tuple[Mock, Mock], mocker: MockerFixture) -> None:
    """Fail fast with the error from each registry when neither is retryable."""
    _, pull = docker
    pull.side_effect = [_failure("manifest unknown"), _failure("denied: access forbidden")]
    sleep = mocker.patch.object(postgres.time, "sleep")

    with pytest.raises(RuntimeError) as exc:
        postgres.ensure_docker_library_image("docker", _IMAGE)

    for ref, error in [(_PRIMARY, "manifest unknown"), (_FALLBACK, "denied: access forbidden")]:
        assert any(ref in line and error in line for line in str(exc.value).splitlines())
    assert pull.call_args_list == [call(_PRIMARY), call(_FALLBACK)]
    sleep.assert_not_called()
