"""Tests for the shared verifying TLS context."""

from __future__ import annotations

import ssl
from typing import TYPE_CHECKING

import certifi
import pytest

from mindroom.outbound_http import tls_trust

if TYPE_CHECKING:
    from pathlib import Path


def test_verifying_context_is_built_once_per_trust_choice(monkeypatch: pytest.MonkeyPatch) -> None:
    """Loading every CA is slow, so each trust choice loads them once; a new context is still available on request."""
    loaded: list[str] = []
    real_where = certifi.where
    monkeypatch.setattr(certifi, "where", lambda: loaded.append("certifi") or real_where())

    shared = tls_trust.verifying_ssl_context({})
    operator = tls_trust.verifying_ssl_context({"SSL_CERT_DIR": "/etc/ssl/certs"})

    assert tls_trust.verifying_ssl_context({"PATH": "/bin"}) is shared
    assert tls_trust.verifying_ssl_context({"SSL_CERT_FILE": "/etc/ssl/cert.pem"}) is operator
    assert operator is not shared
    assert loaded == ["certifi"]
    assert tls_trust.verifying_ssl_context({}, shared=False) is not shared
    assert loaded == ["certifi", "certifi"]


def test_httpx_ca_file_takes_precedence(tmp_path: Path) -> None:
    """Both overrides select only the CA file, and an empty file setting falls back to the directory."""
    root = tls_trust.httpx_ssl_context({}).get_ca_certs(binary_form=True)[0]
    ca_file = tmp_path / "ca.pem"
    ca_file.write_text(ssl.DER_cert_to_PEM_cert(root))
    ca_dir = tmp_path / "ca-dir"
    ca_dir.mkdir()
    env = {"SSL_CERT_FILE": str(ca_file), "SSL_CERT_DIR": str(ca_dir)}

    context = tls_trust.httpx_ssl_context(env)
    assert context.get_ca_certs(binary_form=True) == [root]
    assert tls_trust.httpx_ssl_context(env) is context

    dir_env = env | {"SSL_CERT_FILE": ""}
    directory_context = tls_trust.httpx_ssl_context(dir_env)
    assert directory_context.get_ca_certs() == []
    assert tls_trust.httpx_ssl_context(dir_env) is not directory_context


def test_httpx_ca_file_tracks_replacement_of_symlink_target(tmp_path: Path) -> None:
    """A stable symlink to a replaced bundle must invalidate the cached roots."""
    old_root, new_root = tls_trust.httpx_ssl_context({}).get_ca_certs(binary_form=True)[:2]
    ca_file = tmp_path / "ca.pem"
    ca_file.write_text(ssl.DER_cert_to_PEM_cert(old_root))
    link = tmp_path / "ca-link.pem"
    link.symlink_to(ca_file)
    env = {"SSL_CERT_FILE": str(link)}

    original = tls_trust.httpx_ssl_context(env)
    assert original.get_ca_certs(binary_form=True) == [old_root]

    replacement = tmp_path / "replacement.pem"
    replacement.write_text(ssl.DER_cert_to_PEM_cert(new_root))
    replacement.replace(ca_file)
    refreshed = tls_trust.httpx_ssl_context(env)
    assert refreshed.get_ca_certs(binary_form=True) == [new_root]
    assert tls_trust.httpx_ssl_context(env) is refreshed


def test_httpx_does_not_share_contexts_with_other_tls_clients() -> None:
    """HTTPX may set ALPN without changing the context used by Matrix or Realtime speech."""
    assert tls_trust.httpx_ssl_context({}) is not tls_trust.verifying_ssl_context({})


def test_httpx_missing_certifi_bundle_is_uncached(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A certifi path that cannot be stat'ed skips caching and reports the load failure."""
    monkeypatch.setattr(certifi, "where", lambda: str(tmp_path / "missing.pem"))

    assert tls_trust.httpx_trust_stamp({}) is None
    with pytest.raises(FileNotFoundError):
        tls_trust.httpx_ssl_context({})
