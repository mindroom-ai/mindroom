"""Tests for the SPDX license policy applied to locked dependency releases."""

from __future__ import annotations

import importlib.util
import io
import json
from email.message import Message
from hashlib import sha256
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


@pytest.mark.parametrize(
    ("artifact", "allowed"),
    [
        ('sdist = { url = "https://files.pythonhosted.org.evil.example/example-lib.tar.gz" }', False),
        ('wheels = [{ url = "http://files.pythonhosted.org/example-lib.whl" }]', False),
        ('wheels = [{ url = "https://pypi.org@evil.example/example-lib.whl" }]', False),
        ('sdist = { url = "https://files.pythonhosted.org/example-lib.tar.gz" }', True),
        ('wheels = [{ url = "https://pypi.org/example-lib.whl" }]', True),
    ],
)
def test_uv_checks_registry_artifact_urls(tmp_path: Path, artifact: str, allowed: bool) -> None:
    """A PyPI registry declaration does not authorize artifacts from other origins."""
    lock = _lock(tmp_path, "uv.lock", _uv("example-lib") + artifact)
    packages, errors = checker._collect([lock])
    assert not errors
    issue = "" if allowed else "unsupported uv artifact URL"
    assert list(packages) == [checker.Package("pypi", "example-lib", "1.2.3", issue)]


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
    assert list(checker._bun_packages(comments, lock)) == [
        checker.Package("npm", "@scope/pkg", "1.2.3"),
        checker.Package("npm", "typescript", "7.0.2"),
        checker.Package("npm", "@typescript/typescript6", "6.0.2"),
    ]
    # The same comment delimiters in entry[0] must not turn an external source into a registry lookup.
    external = _lock(tmp_path, "bun.lock", '{"packages":{"pkg":["pkg@https://ex.org/a,}.tgz"]}}')
    assert next(checker._bun_packages(external.read_text(encoding="utf-8"), external)).source_issue


@pytest.mark.parametrize(
    ("resolved", "local"),
    [
        ("@scope/pkg@workspace:packages/@scope/pkg", True),
        ("@scope/pkg@workspace:../packages/@scope/pkg", False),
        ("@scope/pkg@https://example.org/@workspace:packages/pkg", False),
    ],
)
def test_bun_workspace_paths_with_at_signs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    resolved: str,
    local: bool,
) -> None:
    """An at-sign inside a scoped workspace path does not truncate the locator."""
    monkeypatch.setattr(checker, "REPO_ROOT", tmp_path)
    text = json.dumps({"packages": {"@scope/pkg": [resolved]}})
    lock = _lock(tmp_path, "bun.lock", text)
    packages = list(checker._bun_packages(text, lock))
    if local:
        assert not packages
    else:
        assert packages == [checker.Package("npm", "@scope/pkg", "", "unsupported Bun source")]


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
    ("license_id", "allowed"),
    [
        ("MIT", True),
        ("BSL-1.0", True),
        ("BSD-2-Clause-Views", True),
        ("MPL-2.0", True),
        ("MPL-2.0-no-copyleft-exception", True),
        ("EPL-2.0", True),
        ("CECILL-C", True),
        ("CC0-1.0", True),
        ("LicenseRef-scancode-adobe-dng-spec-patent", True),
        ("GPL-2.0+", False),
        ("GPL-3.0-with-GCC-exception", False),
        ("BSD-3-Clause-No-Military-License", False),
        ("eCos-2.0", False),
        ("LGPL-2.1+", True),
        ("AGPL-3.0", False),
        ("CAL-1.0", False),
        ("Hippocratic-2.1", False),
        ("BUSL-1.1", False),
        ("CECILL-2.1", False),
        ("CC-BY-NC-ND-4.0", False),
        ("PolyForm-Strict-1.0.0", False),
        ("FSL-1.1-MIT", False),
        ("LicenseRef-scancode-prosperity-1.0.1", False),
        ("LicenseRef-scancode-prosperity-3.0", False),
        ("LicenseRef-Prosperity-3.0.0", False),
        ("LicenseRef-scancode-bsl-1.1", False),
        ("LicenseRef-GPL", False),
        ("LicenseRef-Commons-Clause", False),
        ("DocumentRef-vendor:LicenseRef-Commons-Clause", False),
        ("Not-An-SPDX-Identifier", False),
    ],
)
def test_license_categories(license_id: str, allowed: bool) -> None:
    """Apply ScanCode classifications, including aliases and known restrictive references."""
    assert checker.license_allowed(license_id) is allowed


@pytest.mark.parametrize(
    ("expression", "allowed"),
    [
        ("GPL-3.0-only OR MIT", True),
        ("MIT or GPL-2.0-only and AGPL-3.0-only", True),
        ("(MIT OR GPL-2.0-only) AND AGPL-3.0-only", False),
        ("MIT AND (GPL-2.0-only OR AGPL-3.0-only)", False),
        ("LicenseRef-Proprietary", True),
        ("DocumentRef-vendor:LicenseRef-custom", True),
        ("Apache-2.0 AND LicenseRef-custom", True),
        ("GPL-3.0-only OR LicenseRef-Proprietary", False),
        ("DocumentRef-vendor:LicenseRef-custom OR GPL-3.0-only", False),
        ("GPL-3.0-only OR (MIT AND LicenseRef-custom)", False),
        ("GPL-3.0-only OR Commercial OR LicenseRef-scancode-nvidia-sdk-12.8", False),
    ],
)
def test_license_choices(expression: str, allowed: bool) -> None:
    """Only an allowed alternative rescues a denied branch; parentheses and precedence matter."""
    assert checker.license_allowed(expression) is allowed


@pytest.mark.parametrize(
    ("expression", "allowed"),
    [
        ("Apache-2.0 WITH LLVM-exception", True),
        ("LGPL-3.0-only WITH LGPL-3.0-linking-exception", True),
        ("LGPL-2.1-only WITH OCaml-LGPL-linking-exception AND MIT", True),
        ("GPL-3.0-or-later WITH GCC-exception-3.1", False),
        ("MIT OR (GPL-3.0-or-later WITH GCC-exception-3.1)", True),
        ("MIT WITH Commons-Clause", False),
        ("GPL-3.0-only OR (MIT WITH Commons-Clause)", False),
        ("MIT WITH LicenseRef-scancode-commons-clause", False),
        ("MIT WITH LicenseRef-scancode-ecma-no-patent", False),
        ("MIT WITH Custom-Restriction", False),
        ("MIT WITH Unknown-Exception", False),
        ("MIT OR (MIT WITH Custom-Exception)", True),
        ("MIT OR (GPL-3.0-only WITH Unknown-Exception)", True),
    ],
)
def test_license_exceptions(expression: str, allowed: bool) -> None:
    """Only known benign exceptions preserve the base license result."""
    assert checker.license_allowed(expression) is allowed


@pytest.mark.parametrize(
    "expression",
    [
        "",
        "MIT OR",
        "MIT OR GPL-3.0-only OR",
        "MIT AND (Apache-2.0) AND",
        "MIT OR GPL-2.0-only#suffix",
        "MIT OR (GPL-2.0-only AND)",
        "MIT OR (GPL-2.0-only",
        "MIT OR (AND Apache-2.0)",
        "MIT OR ()",
        "((MIT) GPL-2.0-only)",
        "MIT OR (GPL-2.0-only) Apache-2.0",
        "MIT WITH",
        "MIT WITH OR",
        "MIT WITH Apache-2.0",
        "MIT OR (MIT WITH Apache-2.0)",
        "Apache-2.0 WITH MPL-2.0-no-copyleft-exception",
        "MIT OR (Apache-2.0 WITH MPL-2.0-no-copyleft-exception)",
        "MIT OR (MIT WITH eCos-2.0)",
        "LLVM-exception",
        "MIT OR LLVM-exception",
        "MIT OR (Apache-2.0 AND LLVM-exception+)",
        "LLVM-exception WITH GCC-exception-3.1",
        "MIT OR (LLVM-exception+ WITH GCC-exception-3.1)",
        "MIT OR (Apache-2.0 WITH LLVM-exception+)",
        "(MIT OR GPL-2.0-only) WITH LLVM-exception",
        "MIT OR LicenseRef-",
        "MIT OR DocumentRef-vendor",
        "MIT OR DocumentRef-vendor:LicenseRef-",
        "MIT OR GPL-2.0++",
        "MIT\u017f",
        "MIT\u00a0OR GPL-3.0-only",
    ],
)
def test_malformed_spdx_fails_closed(expression: str) -> None:
    """Invalid syntax anywhere prevents an otherwise allowed choice from passing."""
    assert checker._expression(expression) is None
    assert not checker.license_allowed(expression)


@pytest.mark.parametrize(
    "placeholder",
    ["UNKNOWN", "NONE", "N/A", "NULL", "OTHER", "UNSPECIFIED", "SEE-LICENSE", "CUSTOM", "UNLICENSED"],
)
def test_placeholders_do_not_grant_permission(placeholder: str) -> None:
    """Placeholders are not licenses or valid alternatives in an SPDX expression."""
    assert not checker.license_allowed(placeholder)
    assert not checker.license_allowed(f"MIT OR {placeholder}")


@pytest.mark.parametrize("name", ["BSD", "MPL", "Artistic", "ZPL", "LGPL", "LGPL3", "Public-Domain"])
def test_unversioned_legacy_allowed(name: str) -> None:
    """Recognize unversioned permissive and limited-copyleft declarations."""
    assert checker.license_allowed(name)


@pytest.mark.parametrize(
    "name",
    ["GPL", "AGPL", "SSPL", "BUSL", "OSL", "CPAL", "RSAL", "Elastic", "FSL", "PolyForm", "CeCILL"],
)
def test_unversioned_legacy_denied(name: str) -> None:
    """Missing versions or wrapping a restrictive family in LicenseRef do not make it neutral."""
    assert not checker.license_allowed(name)
    assert not checker.license_allowed(f"LicenseRef-{name}")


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
        ({"license": "UNKNOWN"}, False),
        ({"license_expression": "N/A", "classifiers": ["License :: OSI Approved :: MIT License"]}, False),
        ({"license": "PSF License"}, True),
        ({"license": "PSFL v2"}, True),
        ({"license": "Python Software Foundation License Version 2"}, True),
        ({"license": "MIT OR Elastic License 2.0"}, True),
        ({"license": "BSD 3-Clause OR Apache-2.0"}, True),
        ({"license": "MIT OR GPL-2.0-only", "classifiers": ["License :: OSI Approved :: MIT License"]}, True),
        (
            {
                "license": "Apache-2.0 OR GPL-2.0",
                "classifiers": ["License :: OSI Approved :: GNU General Public License v2 (GPLv2)"],
            },
            True,
        ),
        (
            {"license": "MIT", "classifiers": ["License :: OSI Approved :: GNU General Public License v3 (GPLv3)"]},
            False,
        ),
        (
            {
                "license": "MIT OR (MIT WITH GPL-3.0-only)",
                "classifiers": ["License :: GNU General Public License v3 (GPLv3)"],
            },
            False,
        ),
        (
            {"license_expression": " ", "license": "MIT AND\nGPL-3.0-only", "classifiers": ["License :: MIT License"]},
            False,
        ),
        ({"license": "MIT\nAND GPL-3.0-only#suffix", "classifiers": ["License :: MIT License"]}, False),
        (
            {"license": "MIT) OR (GPL-3.0-only", "classifiers": ["License :: GNU General Public License v3 (GPLv3)"]},
            False,
        ),
        ({"license": "License: MIT\nOR BSD-3-Clause"}, True),
        ({"license": "SPDX-License-Identifier: MIT"}, True),
        ({"license": "GNU General Public License v3, June 2007\nBundled software\nLicense: MIT"}, False),
        ({"license": "BaKoMa Fonts Licence"}, True),
        ({"license": "MIT", "classifiers": ["License :: MIT WITH Commons-Clause"]}, False),
        ({"license": "License: MIT\nLicense: BSD-3-Clause"}, False),
        ({"license": "MIT\n\n\u201cCommons Clause\u201d License Condition v1.0"}, False),
        (
            {
                "license": "GNU GENERAL PUBLIC LICENSE\nVersion 3, 29 June 2007",
                "classifiers": ["License :: MIT License"],
            },
            False,
        ),
        ({"license": "MIT License\n\nThird-party software\nLicense: GPL-2.0-only WITH GCC-exception-3.1"}, False),
        ({"license": "MIT License\nBundled code:\nSPDX-License-Identifier: MIT\nAND AGPL-3.0-only"}, False),
        ({"license": "Bundled code follows:\nLicense: MIT\n\u00a0AND AGPL-3.0-only"}, False),
        ({"license": "Licensed under AGPL-3.0-only. Icon license: MIT"}, False),
        (
            {
                "license": "This package bundles several components:\n"
                "foo is distributed under GPL-3.0-only\nbar is distributed under license: MIT",
            },
            False,
        ),
        (
            {
                "license": "Licensed under AGPL-3.0-only.\nCopyright (c) bundled component.\n"
                "Redistribution and use in source and binary forms are permitted.\nLicense: MIT",
            },
            False,
        ),
        ({"license": "GNU AFFERO GENERAL PUBLIC LICENSE\nVersion 3, 19 November 2007"}, False),
        ({"license": "Server Side Public License\nVERSION 1, OCTOBER 16, 2018"}, False),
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
    """Prefer SPDX and reconcile complete legacy declarations with classifiers."""
    assert checker.license_allowed(checker._pypi_license(info)) is allowed


# Canonical SPDX text, with line wrapping: https://spdx.org/licenses/BSD-3-Clause-No-Military-License.html
BSD_NO_MILITARY_TEXT = """\
Copyright (c) year copyright holder. All Rights Reserved.

Redistribution and use in source and binary forms, with or without modification, are permitted provided
that the following conditions are met:

1.
Redistribution of source code must retain the above copyright notice, this list of conditions and the
following disclaimer.

2.
Redistribution in binary form must reproduce the above copyright notice, this list of conditions and
the following disclaimer in the documentation and/or other materials provided with the distribution.

3.
Neither the name of the copyright holder nor the names of its contributors may be used to endorse or
promote products derived from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED
WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR
TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF
ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

YOU ACKNOWLEDGE THAT THIS SOFTWARE IS NOT DESIGNED, LICENSED OR INTENDED FOR USE IN THE DESIGN,
CONSTRUCTION, OPERATION OR MAINTENANCE OF ANY MILITARY FACILITY.
"""


@pytest.mark.parametrize(
    "text",
    [
        pytest.param(BSD_NO_MILITARY_TEXT, id="bsd-no-military-full-text"),
        pytest.param(
            "Licensed under AGPL-3.0-only\n\nCopyright 2025 Example\n"
            "Redistribution and use in source and binary forms are permitted.",
            id="bsd-after-primary-license",
        ),
        pytest.param(
            "Permission is hereby granted, free of charge, to any person obtaining a copy of this software.\n\n"
            "Commercial use is prohibited.",
            id="mit-opening-with-extra-restriction",
        ),
        pytest.param("MIT\n\nGNU GENERAL PUBLIC LICENSE\nVersion 3", id="mit-heading-with-second-license"),
    ],
)
def test_pypi_rejects_restrictive_prose_despite_permissive_fragment(text: str) -> None:
    """A permissive fragment cannot override the rest of the declaration."""
    info = {"license": text, "classifiers": ["License :: OSI Approved :: BSD License"]}
    assert not checker.license_allowed(checker._pypi_license(info))


def test_pypi_spdx_preserves_authoritative_expression() -> None:
    """A well-formed SPDX declaration does not go through the prose normalizer."""
    expression = "(Apache-2.0 WITH LLVM-exception)\n OR MIT"
    assert checker._pypi_license({"license_expression": expression}) == expression
    assert checker.license_allowed(expression)


@pytest.mark.parametrize(
    ("title", "allowed"),
    [
        ("GNU Lesser General Public License v2 or later (LGPLv2+)", True),
        ("GNU Lesser General Public License v3 or later (LGPLv3+)", True),
        ("Eclipse Public License 1.0 (EPL-1.0)", True),
        ("Eclipse Public License 2.0 (EPL-2.0)", True),
        ("Mozilla Public License 1.0 (MPL)", True),
        ("Mozilla Public License 1.1 (MPL 1.1)", True),
        ("Mozilla Public License 2.0 (MPL 2.0)", True),
        ("MIT No Attribution License (MIT-0)", True),
        ("Zero-Clause BSD (0BSD)", True),
        ("Common Development and Distribution License 1.0 (CDDL-1.0)", True),
        ("Boost Software License 1.0 (BSL-1.0)", True),
        ("Universal Permissive License (UPL)", True),
        ("Academic Free License (AFL)", True),
        ("zlib/libpng License", True),
        ("Artistic License", True),
        ("Zope Public License", True),
        ("CC0 1.0 Universal (CC0 1.0) Public Domain Dedication", True),
        ("PostgreSQL License", True),
        ("W3C License", True),
        ("GNU General Public License v3 or later (GPLv3+)", False),
        ("GNU Affero General Public License v3 or later (AGPLv3+)", False),
        ("Open Software License 3.0 (OSL-3.0)", False),
        ("GNU General Public License v3 (MIT)", False),
        ("GNU Affero General Public License v3 (Apache-2.0)", False),
        ("MIT AND GPL-3.0-only (MIT)", False),
        ("GPL additional terms (MIT)", False),
    ],
)
def test_pypi_trove_classifier(title: str, allowed: bool) -> None:
    """Use standard classifier names without letting a conflicting label hide copyleft."""
    expression = checker._pypi_license({"classifiers": [f"License :: OSI Approved :: {title}"]})
    assert checker.license_allowed(expression) is allowed


@pytest.mark.parametrize(
    ("license_value", "title", "expected"),
    [
        ("EPL-2.0", "Eclipse Public License 2.0 (EPL-2.0)", "EPL-2.0"),
        ("MPL 1.1", "Mozilla Public License 1.1 (MPL 1.1)", "MPL-1.1"),
        ("LGPL v3", "GNU Lesser General Public License v3 or later (LGPLv3+)", "LGPL-3.0"),
        ("AAL", "Attribution Assurance License", "AAL"),
        ("CPL-1.0", "Common Public License", "CPL-1.0"),
        ("EUPL-1.0", "European Union Public Licence 1.0 (EUPL 1.0)", "EUPL-1.0"),
        ("EUPL-1.1", "European Union Public Licence 1.1 (EUPL 1.1)", "EUPL-1.1"),
        ("EUPL-1.2", "European Union Public Licence 1.2 (EUPL 1.2)", "EUPL-1.2"),
        ("IPL-1.0", "IBM Public License", "IPL-1.0"),
        ("Motosoto", "Motosoto License", "Motosoto"),
        ("NGPL", "Nethack General Public License", "NGPL"),
        ("Nokia", "Nokia Open Source License", "Nokia"),
        ("OGTSL", "Open Group Test Suite License", "OGTSL"),
        ("CNRI-Python", "Python License (CNRI Python License)", "CNRI-Python"),
        ("RSCPL", "Ricoh Source Code Public License", "RSCPL"),
        ("Sleepycat", "Sleepycat License", "Sleepycat"),
        ("SPL-1.0", "Sun Public License", "SPL-1.0"),
        ("NCSA", "University of Illinois/NCSA Open Source License", "NCSA"),
        ("VSL-1.0", "Vovida Software License 1.0", "VSL-1.0"),
    ],
)
def test_pypi_classifier_repeating_declared_family(license_value: str, title: str, expected: str) -> None:
    """A normalized classifier needn't be repeated alongside the declared license."""
    assert (
        checker._pypi_license({"license": license_value, "classifiers": [f"License :: OSI Approved :: {title}"]})
        == expected
    )


@pytest.mark.parametrize(
    ("info", "expected", "allowed"),
    [
        ({"license": "MIT OR GPL-2.0-only"}, "MIT OR GPL-2.0-only", True),
        ({"license": {"type": "BSD License"}}, "BSD", True),
        ({"license": "LGPL v3"}, "LGPL-3.0", True),
        ({"license": "GPL v3"}, "GPL-3.0", False),
        ({"license": "AGPL v3"}, "AGPL-3.0", False),
        ({"license": "MPL 1.1"}, "MPL-1.1", True),
        ({"license": "EPL 2.0"}, "EPL-2.0", True),
        ({"licenses": [{"type": "MIT"}, {"type": "Apache-2.0"}]}, "(MIT) AND (Apache-2.0)", True),
        ({"licenses": [{"type": "MIT"}, {"type": "GPL-3.0-only"}]}, "(MIT) AND (GPL-3.0-only)", False),
        ({"licenses": None}, "", False),
    ],
)
def test_npm_metadata(info: dict[str, object], expected: str, allowed: bool) -> None:
    """Current and deprecated fields produce evaluable declarations."""
    expression = checker._npm_license(info)
    assert expression == expected
    assert checker.license_allowed(expression) is allowed


def test_cli_warm_cache_reextracts_raw_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The defaults use the repo root, and cached raw declarations are always re-extracted."""
    repo = tmp_path / "repo"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(checker, "REPO_ROOT", repo)
    monkeypatch.setattr(checker, "ALLOWLIST", {})
    _lock(repo, "uv.lock", _uv("Example_Lib"))
    _lock(repo, "saas-platform/platform-backend/uv.lock", _uv("example-lib") + _uv("mine", 'editable = "../.."'))
    for path in ("frontend/bun.lock", "saas-platform/platform-frontend/bun.lock"):
        _lock(repo, path, '{"packages":{"pkg":["pkg@1.2.3"]}}')
    cache = _lock(tmp_path, "nested/cache.json", '{"schema":3,"entries":{"pypi:inactive@1.0":{"license":"MIT"}}}')
    requested = []

    def fetch(package: checker.Package) -> dict[str, object]:
        requested.append(package.key)
        return {"license": "MIT License"} if package.ecosystem == "pypi" else {"license": "MIT"}

    with monkeypatch.context() as patch:
        patch.setattr(checker, "fetch_metadata", fetch)
        assert checker.main(["--cache-file", str(cache)]) == 0
    assert sorted(requested) == ["npm:pkg@1.2.3", "pypi:example-lib@1.2.3"]
    assert checker._read_cache(cache) == {
        "npm:pkg@1.2.3": {"license": "MIT"},
        "pypi:example-lib@1.2.3": {"license": "MIT License"},
    }
    assert "4 lockfiles, 1 unique PyPI and 1 unique npm releases; cache 0 hits / 2 misses" in capsys.readouterr().out
    assert checker.main(["--cache-file", str(cache)]) == 0
    assert "cache 2 hits / 0 misses" in capsys.readouterr().out

    def changed_extraction(metadata: dict[str, object]) -> str:
        assert metadata == {"license": "MIT License"}
        return "AGPL-3.0-only"

    monkeypatch.setattr(checker, "_pypi_license", changed_extraction)
    assert checker.main(["--cache-file", str(cache)]) == 1
    assert "AGPL-3.0-only" in capsys.readouterr().err
    # Version 2 contains raw fields but did not verify the registry response identity.
    cache.write_text(json.dumps({"schema": 2, "entries": {"pypi:example-lib@1.2.3": {}}}), encoding="utf-8")
    assert checker._read_cache(cache) == {}
    cache.write_text('{"schema":3,"entries":', encoding="utf-8")
    assert checker._read_cache(cache) == {}


def test_cli_explicit_relative_lockfiles(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Resolve explicit paths from the caller's directory and local sources from each lockfile."""
    cwd = tmp_path / "cwd"
    _lock(cwd, "backend/uv.lock", _uv("local", 'editable = "pkg"'))
    _lock(cwd, "frontend/bun.lock", '{"packages":{"local":["local@workspace:pkg"]}}')
    monkeypatch.chdir(cwd)
    monkeypatch.setattr(checker, "REPO_ROOT", tmp_path / "repo")
    assert checker.main(["backend/uv.lock", "frontend/bun.lock"]) == 0


def test_cli_unversioned_allowlist_and_lookup_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Match exceptions by ecosystem, normalized name and expression, never by failed lookup."""
    monkeypatch.setattr(checker, "ALLOWLIST", {"pypi": {"build-tool": "GPL-2.0-only"}})
    lock = _lock(tmp_path, "uv.lock", _uv("Build_Tool") + _uv("build-tool", version="2.0"))

    def fetch(package: checker.Package) -> dict[str, object]:
        if package.version == "3.0":
            return {"license": "AGPL-3.0-only"}
        if package.version == "4.0":
            msg = "registry unavailable"
            raise URLError(msg)
        return {"license": "gpl-2.0-only"}

    monkeypatch.setattr(checker, "fetch_metadata", fetch)
    assert checker.main([str(lock)]) == 0
    assert "Allowlist: pypi:build-tool@1.2.3, pypi:build-tool@2.0" in capsys.readouterr().out
    changed = _lock(tmp_path, "backend/uv.lock", _uv("build-tool", version="3.0") + _uv("build-tool", version="4.0"))
    bun = _lock(tmp_path, "bun.lock", '{"packages":{"build-tool":["build-tool@1.2.3"]}}')
    assert checker.main(list(map(str, (lock, changed, bun)))) == 1
    errors = capsys.readouterr().err.splitlines()
    assert len(errors) == 3
    assert "npm:build-tool@1.2.3" in errors[0]
    assert all(part in errors[1] for part in ("pypi:build-tool@3.0", str(changed), "AGPL-3.0-only"))
    assert "pypi:build-tool@4.0" in errors[2]
    assert "registry lookup failed" in errors[2]


@pytest.mark.parametrize("fingerprint", [False, True], ids=["literal", "fingerprint"])
@pytest.mark.parametrize("extra_classifier", [None, "License :: GNU Affero General Public License v3 (AGPLv3)"])
def test_allowlist_matches_exact_non_spdx_declaration(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    extra_classifier: str | None,
    fingerprint: bool,
) -> None:
    """Review a stable legacy declaration without waiving a newly reported license."""
    declaration = "GPLv2 with permission to distribute the tool's output"
    if fingerprint:
        declaration += " (© Example)"
    reviewed = f"sha256:{sha256(declaration.encode()).hexdigest()}" if fingerprint else declaration
    lock = _lock(tmp_path, "uv.lock", _uv("build-tool"))
    monkeypatch.setattr(checker, "ALLOWLIST", {"pypi": {"build-tool": reviewed}})
    classifiers = ["License :: GNU General Public License v2 (GPLv2)"]
    if extra_classifier:
        classifiers.append(extra_classifier)
    monkeypatch.setattr(checker, "fetch_metadata", lambda _: {"license": declaration, "classifiers": classifiers})
    assert checker.main([str(lock)]) == int(extra_classifier is not None)
    captured = capsys.readouterr()
    if extra_classifier:
        assert "AGPL-3.0" in captured.err
        reconciled = f"{{{declaration}}} AND (AGPL-3.0)"
        assert f"sha256:{sha256(reconciled.encode()).hexdigest()}" in captured.err
    else:
        assert "Allowlist: pypi:build-tool@1.2.3" in captured.out


@pytest.mark.parametrize("classifier", [None, "License :: OSI Approved :: MIT License"], ids=["missing", "mit"])
def test_cli_dual_license_requires_specific_classifier(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    classifier: str | None,
) -> None:
    """A dual-license marker is not an undeclared license or a grant on its own."""
    lock = _lock(tmp_path, "uv.lock", _uv("example-lib"))
    metadata: dict[str, object] = {"license": "Dual License"}
    if classifier is not None:
        metadata["classifiers"] = [classifier]
    monkeypatch.setattr(checker, "fetch_metadata", lambda _: metadata)
    assert checker.main([str(lock)]) == int(classifier is None)
    if classifier is None:
        assert f"sha256:{sha256(b'Dual License').hexdigest()}" in capsys.readouterr().err


@pytest.mark.parametrize("use_pin_as_declaration", [False, True], ids=["changed-license", "hash-as-license"])
def test_cli_reports_changed_digest_pin(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    use_pin_as_declaration: bool,
) -> None:
    """A stale pin fails with the new digest, even for a short declaration."""
    reviewed = f"sha256:{sha256(b'MIT').hexdigest()}"
    text, reconciled = (reviewed, reviewed) if use_pin_as_declaration else ("GPL v3", "GPL-3.0")
    lock = _lock(tmp_path, "uv.lock", _uv("build-tool"))
    monkeypatch.setattr(checker, "ALLOWLIST", {"pypi": {"build-tool": reviewed}})
    monkeypatch.setattr(checker, "fetch_metadata", lambda _: {"license": text})
    assert checker.main([str(lock)]) == 1
    assert f"sha256:{sha256(reconciled.encode()).hexdigest()}" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("metadata", "undeclared", "neutral"),
    [
        ({"license": "", "classifiers": ["License :: OSI Approved"]}, 2, 0),
        ({"license": "MIT"}, 1, 0),
        ({"license": "NVIDIA Proprietary Software"}, 1, 1),
        ({"license_expression": "LicenseRef-vendor"}, 1, 1),
    ],
)
def test_cli_registry_summary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    metadata: dict[str, object],
    undeclared: int,
    neutral: int,
) -> None:
    """Distinguish neutral grants and missing declarations from permitted licenses."""
    lock = _lock(tmp_path, "uv.lock", _uv("example-lib") + _uv("other-lib"))

    def urlopen(request: Request, *, timeout: int) -> io.BytesIO:
        assert timeout > 0
        if "example-lib" in request.full_url:
            info = {"name": "Example.Lib", "version": " 1.2.3 ", "summary": "dropped", **metadata}
            return io.BytesIO(json.dumps({"info": info}).encode())
        return io.BytesIO(b'{"info":{"name":"other-lib","version":"1.2.3"}}')

    monkeypatch.setattr(checker, "urlopen", urlopen)
    cache = tmp_path / "cache.json"
    assert checker.main([str(lock), "--cache-file", str(cache)]) == 0
    summary, *details = capsys.readouterr().out.splitlines()
    assert summary.endswith(f"0 allowlisted, {undeclared} undeclared, {neutral} neutral/proprietary.")
    assert details == (["Neutral/proprietary: pypi:example-lib@1.2.3"] if neutral else [])
    assert checker._read_cache(cache) == {"pypi:example-lib@1.2.3": metadata, "pypi:other-lib@1.2.3": {}}


def test_cache_write_failure_is_nonfatal(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Failure to write the cache does not invalidate a clean check."""
    lock = _lock(tmp_path, "uv.lock", _uv("mine", 'editable = "."'))
    cache = tmp_path / "cache"
    cache.mkdir()
    assert checker.main([str(lock), "--cache-file", str(cache)]) == 0
    assert "Warning: could not write metadata cache" in capsys.readouterr().err
    assert sorted(tmp_path.iterdir()) == [cache, lock]


def test_registry_retries_transient_failures_and_quotes_scoped_name(monkeypatch: pytest.MonkeyPatch) -> None:
    """Retry-After and exponential backoff delay retries without changing the metadata target."""
    headers = Message()
    headers["Retry-After"] = "2"
    responses = iter(
        [
            HTTPError(None, 429, "throttled", headers, None),
            TimeoutError(),
            io.BytesIO(b"{"),
            io.BytesIO(b'{"name":"@Scope/Pkg","version":"1.2.3+metadata","license":"MIT"}'),
        ],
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
    assert checker.fetch_metadata(checker.Package("npm", "@scope/pkg", "1.2.3+metadata")) == {"license": "MIT"}
    assert delays == [2, 1, 2]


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
        checker.fetch_metadata(checker.Package("pypi", "example-lib", "1.2.3"))
    assert exc.value.code == status
    assert delays == expected_delays


@pytest.mark.parametrize(
    ("ecosystem", "payload"),
    [
        pytest.param("npm", {"message": "Service unavailable"}, id="npm-error-body"),
        pytest.param("pypi", {"message": "Service unavailable"}, id="pypi-error-body"),
        pytest.param("npm", {"name": "other-lib", "version": "1.2.3", "license": "MIT"}, id="npm-wrong-name"),
        pytest.param("npm", {"name": "example-lib", "version": "1.2.3 ", "license": "MIT"}, id="npm-wrong-version"),
        pytest.param(
            "pypi",
            {"info": {"name": "other-lib", "version": "1.2.3", "license": "MIT"}},
            id="pypi-wrong-name",
        ),
        pytest.param(
            "pypi",
            {"info": {"name": "example-lib", "version": "v1.2.3", "license": "MIT"}},
            id="pypi-wrong-version",
        ),
    ],
)
def test_cli_retries_and_rejects_unverified_registry_responses(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    ecosystem: str,
    payload: dict[str, object],
) -> None:
    """An HTTP 200 error body or wrong release is a lookup failure, not undeclared metadata."""
    lock = (
        _lock(tmp_path, "uv.lock", _uv("example-lib"))
        if ecosystem == "pypi"
        else _lock(tmp_path, "bun.lock", '{"packages":{"example-lib":["example-lib@1.2.3"]}}')
    )
    cache = tmp_path / "cache.json"
    requests: list[str] = []
    delays: list[float] = []

    def urlopen(request: Request, *, timeout: int) -> io.BytesIO:
        assert timeout > 0
        requests.append(request.full_url)
        return io.BytesIO(json.dumps(payload).encode())

    monkeypatch.setattr(checker, "urlopen", urlopen)
    monkeypatch.setattr(checker.time, "sleep", delays.append)
    assert checker.main([str(lock), "--cache-file", str(cache)]) == 1
    assert len(requests) == 4
    assert delays == [0.5, 1, 2]
    captured = capsys.readouterr()
    assert captured.out == ""
    assert f"{ecosystem}:example-lib@1.2.3" in captured.err
    assert "registry lookup failed" in captured.err
    assert checker._read_cache(cache) == {}
