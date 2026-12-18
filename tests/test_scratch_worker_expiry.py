"""Offline contract tests for the example namespace-limited scratch expiry job."""

from __future__ import annotations

import runpy
from datetime import UTC, datetime
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlsplit

import pytest
import yaml


def test_expiry_runs_outside_the_full_worker_namespace() -> None:
    """Scratch pods cannot consume the CronJob's namespace quota or widen its API grants."""
    account, role, binding, job = yaml.safe_load_all(Path("cluster/k8s/scratch-workers/expiry.yaml").read_text())
    worker_namespace = role["metadata"]["namespace"]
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
def test_expiry_reaps_each_old_scratch_object_with_a_uid_fence(tmp_path: Path, listing: str) -> None:
    """A missing Deployment, including a null metadata list, does not prevent independent cleanup."""
    _, role, _, job = yaml.safe_load_all(Path("cluster/k8s/scratch-workers/expiry.yaml").read_text())
    assert role["kind"] == "Role"
    assert role["metadata"]["namespace"] == "mindroom-scratch"
    script = tmp_path / "expiry.py"
    script.write_text(job["spec"]["jobTemplate"]["spec"]["template"]["spec"]["containers"][0]["args"][0])
    deleted = []

    def object_metadata(name: str, age: str, *, marked: bool = True) -> dict[str, object]:
        return {
            "metadata": {
                "name": name,
                "uid": f"uid-{name}",
                "creationTimestamp": f"2026-01-01T{age}:00:00Z",
                "annotations": {"mindroom.ai/scratch-ttl-seconds": "7200"},
                "labels": {"mindroom.ai/off-cluster-scratch": "true"} if marked else {},
            },
        }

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
                "items": [object_metadata("orphan-secret", "00")]
                if listing == "secret-only" and "/secrets?" in path
                else None,
            }
        if "/secrets?" in path and not query.get("continue"):
            return {"metadata": {"continue": "next"}, "items": [object_metadata("other-secret", "00", marked=False)]}
        return {
            "items": [object_metadata("orphan-secret", "00")]
            if "/secrets?" in path
            else (
                [object_metadata("orphan-svc", "00")]
                if "/services?" in path
                else [object_metadata("live", "03"), object_metadata("old-deploy", "00")]
            ),
        }

    sweep = runpy.run_path(str(script))["sweep"]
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
