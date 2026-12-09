"""Tests for the SPDX license policy applied to locked dependency releases."""

from __future__ import annotations

import importlib.util
import io
import json
from email.message import Message
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.error import HTTPError, URLError

import pytest

if TYPE_CHECKING:
    from urllib.request import Request

SCRIPT = Path(__file__).resolve().parents[1] / ".github/scripts/check_dependency_licenses.py"
SPEC = importlib.util.spec_from_file_location("dependency_license_checker", SCRIPT)
assert SPEC is not None
assert SPEC.loader is not None
checker = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(checker)


@pytest.fixture(autouse=True)
def _no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def unexpected_request(*_args: object, **_kwargs: object) -> None:
        pytest.fail("unit tests must not access the registry")

    monkeypatch.setattr(checker, "urlopen", unexpected_request)


def _lock(root: Path, filename: str, content: str) -> Path:
    path = root / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def _uv(name: str, source: str = 'registry = "https://pypi.org/simple"', version: str = "1.2.3") -> str:
    return f'\n[[package]]\nname = "{name}"\nversion = "{version}"\nsource = {{ {source} }}\n'


def test_uv_normalizes_and_deduplicates_registry_releases(tmp_path: Path) -> None:
    """Skip in-repository local sources and retain all references to a duplicate release."""
    first = _lock(
        tmp_path,
        "uv.lock",
        _uv("Example_Lib") + _uv("local-project", 'editable = "."') + _uv("extra-package", 'directory = "pkg"'),
    )
    second = _lock(
        tmp_path,
        "backend/uv.lock",
        _uv("example.lib") + _uv("example-lib", version="2.0") + _uv("local-project", 'virtual = "."'),
    )
    packages, errors = checker._collect([first, second])
    assert not errors
    assert packages == {
        checker.Package("pypi", "example-lib", "1.2.3"): {first, second},
        checker.Package("pypi", "example-lib", "2.0"): {second},
    }


@pytest.mark.parametrize(
    "source",
    [
        'git = "https://example.org/sample.git#badcab"',
        'url = "https://example.org/sample.whl"',
        'registry = "https://pypi.org.example.org/simple"',
        'registry = "http://pypi.org/simple"',
        'directory = "../outside"',
    ],
)
def test_uv_external_source_fails_closed(tmp_path: Path, capsys: pytest.CaptureFixture[str], source: str) -> None:
    """Registry metadata cannot substitute for an unsupported locked source."""
    lock = _lock(tmp_path, "uv.lock", _uv("example-lib", source))
    assert checker.main([str(lock)]) == 1
    assert "pypi:example-lib@1.2.3" in capsys.readouterr().err


def test_jsonc_preserves_strings_and_resolves_bun_aliases(tmp_path: Path) -> None:
    """The scanner removes JSONC syntax, not bytes in escaped strings or resolved names."""
    comments = r"""{
        "packages": {
            "@scope/pkg": ["@scope/pkg@1.2.3", "", {"https://example.org/\"//,},]/*" : "note",},],
            "@typescript/native": /* metadata with a quote " */ ["typescript@7.0.2", ""],
            "typescript": ["@typescript/typescript6@6.0.2", "",], // a line comment
            "local": ["local@workspace:packages/local"],
        }, /* final comment */
    }"""
    lock = _lock(tmp_path, "bun.lock", comments)
    assert list(checker._read_lockfile(lock)) == [
        checker.Package("npm", "@scope/pkg", "1.2.3"),
        checker.Package("npm", "typescript", "7.0.2"),
        checker.Package("npm", "@typescript/typescript6", "6.0.2"),
    ]
    # The same comment delimiters in entry[0] must not turn an external source into a registry lookup.
    external = _lock(tmp_path, "bun.lock", '{"packages":{"pkg":["pkg@https://ex.org/a,}.tgz"]}}')
    assert next(checker._read_lockfile(external)).source_issue


@pytest.mark.parametrize(
    "entry",
    [
        ["git+https://example.org/pkg.git#123"],
        ["pkg@github:org/pkg"],
        ["pkg@http://example.org/pkg.tgz"],
        ["pkg@https://example.org/pkg.tgz"],
        ["pkg@file:../pkg"],
        ["pkg@workspace:../pkg"],
        ["pkg@1.2.3", "https://example.org/pkg.tgz"],
    ],
)
def test_bun_external_source_fails_closed(tmp_path: Path, capsys: pytest.CaptureFixture[str], entry: list[str]) -> None:
    """External locators and tarball overrides are not checked as npm registry releases."""
    lock = _lock(tmp_path, "bun.lock", json.dumps({"packages": {"pkg": entry}}))
    assert checker.main([str(lock)]) == 1
    assert "npm:pkg@" in capsys.readouterr().err


@pytest.mark.parametrize(
    "expression",
    [
        "MIT",
        "Apache-2.0",
        "BSD-3-Clause",
        "ISC",
        "PSF-2.0",
        "LGPL-3.0-only",
        "MPL-2.0",
        "EPL-2.0",
        "BSL-1.0",
        "Lesser General Public License",
        "Library General Public License",
        "Apache-2.0 OR GPL-2.0",
        "EPL-2.0 OR GPL-3.0-or-later",
        "(MIT or AGPL-3.0-only) and Apache-2.0",
        "MIT OR GPL-2.0-only AND AGPL-3.0-only",
        "Apache-2.0 with LLVM-exception AND MIT",
    ],
)
def test_allowed_licenses(expression: str) -> None:
    """Permissive and weak copyleft licenses, including permitted alternatives, pass policy."""
    assert checker.license_allowed(expression)


@pytest.mark.parametrize(
    "expression",
    [
        "GPL",
        "GPLv2",
        "GPLv3",
        "GPL-2.0",
        "GPL-2.0-only",
        "GPL-3.0-or-later",
        "AGPL-3.0-only",
        "SSPL-1.0",
        "BUSL-1.1",
        "BSL-1.1",
        "Server Side Public License",
        "Business Source License",
        "GNU General Public License v3 (GPLv3)",
        "Affero",
        "GNU Affero General Public License",
        "BSD-3-Clause AND (SSPL-1.0 OR AGPL-3.0-only)",
        "MIT AND GPL-3.0-only",
        "GPL-2.0-only WITH Classpath-exception-2.0",
        "(MIT OR GPL-2.0-only) AND AGPL-3.0-only",
        "MIT OR (GPL-2.0-only AND)",
        "MIT OR GPL-2.0-only#suffix",
        "MIT WITH OR",
        "MIT WITH fake-exception+",
        "MIT OR",
        "(MIT OR GPL-2.0-only) WITH extra",
        "LicenseRef-unreviewed",
        "",
    ],
)
def test_rejected_licenses(expression: str) -> None:
    """Disallowed bases, unsatisfied conjunctions and malformed declarations fail policy."""
    assert not checker.license_allowed(expression)


@pytest.mark.parametrize(
    ("info", "allowed"),
    [
        (
            {
                "license_expression": "Apache-2.0",
                "classifiers": ["License :: OSI Approved :: GNU General Public License (GPL)"],
            },
            True,
        ),
        ({"license_expression": "GPL-3.0-only", "license": "BSD"}, False),
        ({"license": "UNKNOWN", "classifiers": ["License :: OSI Approved :: MIT License"]}, True),
        ({"license": "", "classifiers": ["License :: OSI Approved"]}, False),
        ({"license": "BSD 3-Clause OR Apache-2.0"}, True),
        ({"license": "MIT OR GPL-2.0-only", "classifiers": ["License :: OSI Approved :: MIT License"]}, True),
        ({"license": "Apache License\nVersion 2.0, January 2004\nThis boilerplate mentions GPL."}, True),
        (
            {
                "license": "Copyright (c) Example\nRedistribution and use in source and binary forms are permitted.\nGPL is mentioned here.",
            },
            True,
        ),
        ({"license": "MIT License\n\nExample mentions GPL as a separate project."}, True),
        (
            {
                "license": "GNU GENERAL PUBLIC LICENSE\nVersion 3, 29 June 2007",
                "classifiers": ["License :: MIT License"],
            },
            False,
        ),
        ({"license": "MIT License\n\nThird-party software\nLicense: GPL-2.0-only WITH GCC-exception-3.1"}, False),
        (
            {
                "license": "Business Source License 1.1\nNot a permissive license.",
                "classifiers": ["License :: MIT License"],
            },
            False,
        ),
        (
            {"license": "(MIT AND GPL-2.0-only)\nLicense terms follow.", "classifiers": ["License :: MIT License"]},
            False,
        ),
    ],
)
def test_pypi_metadata(info: dict[str, object], allowed: bool) -> None:
    """Prefer SPDX and use specific legacy declarations rather than mentions in prose."""
    assert checker.license_allowed(checker._pypi_license(info)) is allowed


@pytest.mark.parametrize(
    ("info", "expected"),
    [
        ({"license": "MIT OR GPL-2.0-only"}, "MIT OR GPL-2.0-only"),
        ({"license": {"type": "BSD License"}}, "BSD"),
        ({"licenses": [{"type": "MIT"}, {"type": "Apache-2.0"}]}, "(MIT) AND (Apache-2.0)"),
        ({"licenses": None}, ""),
    ],
)
def test_npm_metadata(info: dict[str, object], expected: str) -> None:
    """Current and deprecated fields produce evaluable declarations."""
    assert checker._npm_license(info) == expected


def test_cli_warm_cache_needs_no_network_and_prunes_inactive_entries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A default run checks all four lockfiles; the active cache contains only unique releases."""
    monkeypatch.setattr(checker, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(checker, "ALLOWLIST", {})
    _lock(tmp_path, "uv.lock", _uv("Example_Lib"))
    _lock(tmp_path, "saas-platform/platform-backend/uv.lock", _uv("example-lib"))
    for path in ("frontend/bun.lock", "saas-platform/platform-frontend/bun.lock"):
        _lock(tmp_path, path, '{"packages":{"pkg":["pkg@1.2.3"]}}')
    cache = tmp_path / "cache.json"
    checker._write_cache(cache, {"pypi:inactive@1.0": "MIT"})
    requested = []

    def fetch(package: checker.Package) -> str:
        requested.append(package.key)
        return "MIT"

    with monkeypatch.context() as patch:
        patch.setattr(checker, "fetch_license", fetch)
        assert checker.main(["--cache-file", str(cache)]) == 0
    assert sorted(requested) == ["npm:pkg@1.2.3", "pypi:example-lib@1.2.3"]
    assert checker._read_cache(cache) == dict.fromkeys(requested, "MIT")
    assert "4 lockfiles, 1 unique PyPI and 1 unique npm releases; cache 0 hits / 2 misses" in capsys.readouterr().out
    assert checker.main(["--cache-file", str(cache)]) == 0
    assert "cache 2 hits / 0 misses" in capsys.readouterr().out
    decoded = json.loads(cache.read_text(encoding="utf-8"))
    cache.write_text(json.dumps(decoded | {"schema": -1}), encoding="utf-8")
    assert checker._read_cache(cache) == {}


def test_cli_reports_all_violations_and_lookup_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Exceptions match ecosystem, normalized name, release and declaration, never lookup errors."""
    monkeypatch.setattr(
        checker,
        "ALLOWLIST",
        {("pypi", "build-tool"): ("1.2.3", "GPL-2.0-only"), ("pypi", "offline"): ("1.2.3", "")},
    )
    uv = _lock(tmp_path, "uv.lock", _uv("Build_Tool") + _uv("offline") + _uv("build-tool", version="2.0"))
    second = _lock(tmp_path, "second/uv.lock", _uv("build-tool", version="2.0"))
    bun = _lock(tmp_path, "bun.lock", '{"packages":{"build-tool":["build-tool@1.2.3"]}}')

    def fetch(package: checker.Package) -> str:
        if package.name == "offline":
            msg = "registry unavailable"
            raise URLError(msg)
        return "GPL-2.0-only"

    monkeypatch.setattr(checker, "fetch_license", fetch)
    assert checker.main(list(map(str, (uv, second, bun)))) == 1
    errors = capsys.readouterr().err.splitlines()
    assert len(errors) == 3
    assert "npm:build-tool@1.2.3" in errors[0]
    assert "GPL-2.0-only" in errors[0]
    assert all(part in errors[1] for part in ("pypi:build-tool@2.0", str(uv), str(second), "GPL-2.0-only"))
    assert "pypi:offline@1.2.3" in errors[2]
    assert "registry lookup failed" in errors[2]


def test_external_source_requires_a_source_specific_exception(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """An explicit external source exception does not need registry metadata."""
    lock = _lock(tmp_path, "uv.lock", _uv("example-lib", 'git = "https://example.org/sample.git#badcab"'))
    monkeypatch.setattr(checker, "ALLOWLIST", {("pypi", "example-lib"): ("1.2.3", "unsupported uv source (git)")})
    assert checker.main([str(lock)]) == 0
    assert "Allowlist: pypi:example-lib@1.2.3" in capsys.readouterr().out


def test_registry_retries_transient_failures_and_quotes_scoped_name(monkeypatch: pytest.MonkeyPatch) -> None:
    """Retry-After and exponential backoff delay retries without changing the metadata target."""
    headers = Message()
    headers["Retry-After"] = "2"
    responses = iter(
        [HTTPError(None, 429, "throttled", headers, None), TimeoutError(), io.BytesIO(b'{"license":"MIT"}')],
    )
    delays: list[float] = []

    def urlopen(request: Request, *, timeout: int) -> io.BytesIO:
        assert request.full_url == "https://registry.npmjs.org/@scope%2Fpkg/1.2.3%2Bmetadata"
        assert request.get_header("User-agent")
        assert timeout > 0
        response = next(responses)
        if isinstance(response, Exception):
            raise response
        return response

    monkeypatch.setattr(checker, "urlopen", urlopen)
    monkeypatch.setattr(checker.time, "sleep", delays.append)
    assert checker.fetch_license(checker.Package("npm", "@scope/pkg", "1.2.3+metadata")) == "MIT"
    assert delays == [2, 1]


@pytest.mark.parametrize(("status", "expected_delays"), [(404, []), (503, [0.5, 1, 2])])
def test_registry_fails_when_lookup_cannot_succeed(
    monkeypatch: pytest.MonkeyPatch,
    status: int,
    expected_delays: list[float],
) -> None:
    """A terminal error fails immediately; a persistent server error exhausts retries."""
    delays: list[float] = []

    def urlopen(request: Request, *, timeout: int) -> io.BytesIO:
        assert request.full_url == "https://pypi.org/pypi/example-lib/1.2.3/json"
        assert timeout > 0
        raise HTTPError(request.full_url, status, "registry error", Message(), None)

    monkeypatch.setattr(checker, "urlopen", urlopen)
    monkeypatch.setattr(checker.time, "sleep", delays.append)
    with pytest.raises(HTTPError) as exc:
        checker.fetch_license(checker.Package("pypi", "example-lib", "1.2.3"))
    assert exc.value.code == status
    assert delays == expected_delays
