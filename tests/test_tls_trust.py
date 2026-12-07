"""Tests for the shared verifying TLS context."""

from __future__ import annotations

import ssl
from typing import TYPE_CHECKING

import certifi

from mindroom import tls_trust

if TYPE_CHECKING:
    from pathlib import Path

    import pytest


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
    assert context is tls_trust.httpx_ssl_context({"SSL_CERT_FILE": str(ca_file)})
    assert tls_trust.httpx_ssl_context(env | {"SSL_CERT_FILE": ""}).get_ca_certs() == []


def test_httpx_does_not_share_contexts_with_other_tls_clients() -> None:
    """HTTPX may set ALPN without changing the context used by Matrix or Realtime speech."""
    assert tls_trust.httpx_ssl_context({}) is not tls_trust.verifying_ssl_context({})
