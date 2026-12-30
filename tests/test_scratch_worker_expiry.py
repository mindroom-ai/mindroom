"""Offline contract tests for the example namespace-limited scratch expiry job."""

from __future__ import annotations

import runpy
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlsplit

import pytest
import yaml

if TYPE_CHECKING:
    from collections.abc import Callable


@pytest.fixture
def sweep(tmp_path: Path) -> Callable[..., bool]:
    """Load the Python script actually run by the CronJob."""
    *_, job = yaml.safe_load_all(Path("cluster/k8s/scratch-workers/expiry.yaml").read_text())
    script = tmp_path / "expiry.py"
    script.write_text(job["spec"]["jobTemplate"]["spec"]["template"]["spec"]["containers"][0]["args"][0])
    return runpy.run_path(str(script))["sweep"]


def _scratch_object(
    name: str,
    hour: str,
    *,
    annotations: dict[str, str] | None = None,
    marked: bool = True,
) -> dict[str, object]:
    return {
        "metadata": {
            "name": name,
            "uid": f"uid-{name}",
            "creationTimestamp": f"2026-01-01T{hour}:00:00Z",
            "annotations": annotations if annotations is not None else {"mindroom.ai/scratch-ttl-seconds": "7200"},
            "labels": {"mindroom.ai/off-cluster-scratch": "true"} if marked else {},
        },
    }


def test_expiry_runs_outside_the_full_worker_namespace() -> None:
    """Scratch pods cannot consume the CronJob's namespace quota or widen its API grants."""
    account, role, binding, job = yaml.safe_load_all(Path("cluster/k8s/scratch-workers/expiry.yaml").read_text())
    worker_namespace = role["metadata"]["namespace"]
    assert role["kind"] == "Role"
    assert worker_namespace == "mindroom-scratch"
    job_namespace = job["metadata"]["namespace"]
    pod = job["spec"]["jobTemplate"]["spec"]["template"]["spec"]
    assert job_namespace != worker_namespace
    assert account["metadata"]["namespace"] == job_namespace
    assert pod["serviceAccountName"] == account["metadata"]["name"]
    assert binding["metadata"]["namespace"] == worker_namespace
    assert binding["roleRef"]["name"] == role["metadata"]["name"]
    assert binding["subjects"] == [
        {"kind": "ServiceAccount", "name": pod["serviceAccountName"], "namespace": job_namespace},
    ]
    assert pod["containers"][0]["args"][-1] == worker_namespace


@pytest.mark.parametrize("listing", ["mixed", "empty-namespace", "secret-only"])
def test_expiry_reaps_each_old_scratch_object_with_a_uid_fence(sweep: Callable[..., bool], listing: str) -> None:
    """A missing Deployment, including a null metadata list, does not prevent independent cleanup."""
    deleted = []

    def request(path: str, *, accept: str = "", body: dict[str, object] | None = None) -> dict[str, object]:
        assert "/namespaces/mindroom-scratch/" in path
        if body is not None:
            deleted.append((path.rsplit("/", 2)[-2:], body["preconditions"]))
            # The old Service was replaced between list and delete; its replacement is not deleted.
            raise HTTPError(path, 409 if path.endswith("/orphan-svc") else 404, "stale", {}, None)
        query = parse_qs(urlsplit(path).query)
        assert query["labelSelector"] == ["mindroom.ai/off-cluster-scratch=true"]
        assert "PartialObjectMetadataList" in accept
        if listing != "mixed":
            # Kubernetes v1.37 returns null items when there are no matching objects.
            return {
                "items": [_scratch_object("orphan-secret", "00")]
                if listing == "secret-only" and "/secrets?" in path
                else None,
            }
        if "/secrets?" in path and not query.get("continue"):
            return {"metadata": {"continue": "next"}, "items": [_scratch_object("other-secret", "00", marked=False)]}
        return {
            "items": [_scratch_object("orphan-secret", "00")]
            if "/secrets?" in path
            else (
                [_scratch_object("orphan-svc", "00")]
                if "/services?" in path
                else [_scratch_object("live", "03"), _scratch_object("old-deploy", "00")]
            ),
        }

    assert sweep(request, "mindroom-scratch", datetime(2026, 1, 1, 4, tzinfo=UTC))
    secret = (["secrets", "orphan-secret"], {"uid": "uid-orphan-secret"})
    expected = {
        "mixed": [
            (["deployments", "old-deploy"], {"uid": "uid-old-deploy"}),
            (["services", "orphan-svc"], {"uid": "uid-orphan-svc"}),
            secret,
        ],
        "empty-namespace": [],
        "secret-only": [secret],
    }
    assert deleted == expected[listing]


@pytest.mark.parametrize(
    ("created_at", "expired"),
    [
        # 1767225600 is 2026-01-01T00:00:00Z, exactly four hours before the sweep.
        pytest.param("1767225600.0", ["old", "replacement"], id="original-deadline"),
        pytest.param("1767225600.125", ["old"], id="before-original-deadline"),
        pytest.param("invalid", ["old"], id="malformed"),
        pytest.param("nan", ["old"], id="nan"),
        pytest.param("-inf", ["old"], id="negative-infinity"),
        pytest.param("inf", ["old"], id="positive-infinity"),
        pytest.param("1767243600.0", ["old"], id="future"),
    ],
)
def test_expiry_bounds_replaced_deployments_by_original_lifetime(
    sweep: Callable[..., bool],
    created_at: str,
    expired: list[str],
) -> None:
    """Use the primary's lifetime for a replacement, without postponing the object's own deadline."""
    deleted = []

    def request(path: str, *, body: dict[str, object] | None = None, **_kwargs: object) -> dict[str, object]:
        if body is not None:
            deleted.append(path.rsplit("/", 1)[-1])
            return {}
        if "/deployments?" not in path:
            return {"items": None}
        annotations = {"mindroom.ai/created-at": created_at, "mindroom.ai/scratch-ttl-seconds": "14400"}
        return {
            "items": [
                _scratch_object("old", "00", annotations=annotations),
                _scratch_object("replacement", "01", annotations=annotations),
            ],
        }

    assert sweep(request, "mindroom-scratch", datetime(2026, 1, 1, 4, tzinfo=UTC))
    assert deleted == expired
