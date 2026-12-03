"""Tests for optional worker backend capabilities."""

from types import SimpleNamespace

import pytest

from mindroom.workers.backend import worker_startup_timeout_seconds


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (1.5, 1.5),
        (2, 2.0),
        (0, None),
        (-1, None),
        (None, None),
        (True, None),
        ("2", None),
        (float("inf"), None),
        (float("nan"), None),
        pytest.param(10**400, None, id="out-of-float-range"),
    ],
)
def test_worker_startup_timeout_seconds(value: object, expected: float | None) -> None:
    """Only finite positive numbers represent a readiness timeout."""
    actual = worker_startup_timeout_seconds(SimpleNamespace(startup_timeout_seconds=value))
    assert actual == expected
    assert actual is None or isinstance(actual, float)


def test_worker_backend_without_startup_timeout() -> None:
    """A backend need not expose a startup budget."""
    assert worker_startup_timeout_seconds(object()) is None
