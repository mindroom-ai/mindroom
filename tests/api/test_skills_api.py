"""Tests for skill API endpoints."""

import errno
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from structlog.testing import capture_logs

import mindroom.tool_system.skills as skills_module
from mindroom.api import skills as skills_api_module


def _write_skill(root: Path, name: str = "test-skill", description: str = "Test skill") -> Path:
    skill_dir = root / name
    skill_dir.mkdir(parents=True, exist_ok=True)
    skill_file = skill_dir / "SKILL.md"
    skill_file.write_text(
        "\n".join(
            [
                "---",
                f"name: {name}",
                f"description: {description}",
                "---",
                "",
                f"# {name}",
            ],
        ),
        encoding="utf-8",
    )
    return skill_file


def _use_skill_root(monkeypatch: pytest.MonkeyPatch, root: Path, *, user_dir: Path | None = None) -> None:
    """Make ``root`` the only skill root, and ``user_dir`` (``root`` by default) the user's skills directory."""
    user_skills_dir = root if user_dir is None else user_dir
    monkeypatch.setattr(skills_module, "default_skill_roots", lambda _plugin_skill_roots: [root])
    monkeypatch.setattr(skills_module, "get_user_skills_dir", lambda: user_skills_dir)


def test_list_skills(
    test_client: TestClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """List skills with metadata."""
    _write_skill(tmp_path)
    _use_skill_root(monkeypatch, tmp_path)

    response = test_client.get("/api/skills")
    assert response.status_code == 200

    data = response.json()
    assert len(data) == 1
    assert data[0]["name"] == "test-skill"
    assert data[0]["description"] == "Test skill"
    assert data[0]["can_edit"] is True


def test_get_skill(
    test_client: TestClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fetch skill content."""
    _write_skill(tmp_path)
    _use_skill_root(monkeypatch, tmp_path)

    response = test_client.get("/api/skills/test-skill")
    assert response.status_code == 200
    payload = response.json()
    assert payload["name"] == "test-skill"
    assert payload["content"].startswith("---")


def test_moving_skill_markdown_behind_a_link_invalidates_snapshot_and_api(
    test_client: TestClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A link to the same inode must not keep discovery or the API serving a cached skill."""
    root = tmp_path / "skills"
    skill_file = _write_skill(root)
    _use_skill_root(monkeypatch, root)
    assert test_client.get("/api/skills/test-skill").status_code == 200
    assert skills_module.get_skill_snapshot([root])

    outside = skill_file.rename(tmp_path / "outside.md")
    skill_file.symlink_to(outside)

    assert skills_module.get_skill_snapshot([root]) == ()
    assert test_client.get("/api/skills").json() == []
    assert test_client.get("/api/skills/test-skill").status_code == 404


def test_get_skill_refuses_a_link_swapped_in_after_discovery(
    test_client: TestClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A file that was regular at discovery must still be opened without following a replacement link."""
    root = tmp_path / "skills"
    skill_file = _write_skill(root)
    _use_skill_root(monkeypatch, root)
    real_lookup = skills_module.resolve_skill_listing

    def lookup_then_swap(name: str, roots: tuple[Path, ...]) -> skills_module.SkillListing | None:
        listing = real_lookup(name, roots)
        assert listing is not None
        outside = skill_file.rename(tmp_path / "outside.md")
        skill_file.symlink_to(outside)
        return listing

    monkeypatch.setattr(skills_api_module, "resolve_skill_listing", lookup_then_swap)
    assert test_client.get("/api/skills/test-skill").status_code == 404


@pytest.mark.parametrize("error_number", [errno.EACCES, errno.EIO])
def test_get_skill_reports_unexpected_read_errors(
    test_client: TestClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    error_number: int,
) -> None:
    """A skill that was found but could not be read returns a logged server error."""
    _write_skill(tmp_path)
    _use_skill_root(monkeypatch, tmp_path)

    def fail_read(_folder: Path) -> str:
        raise OSError(error_number, "Read failed")

    monkeypatch.setattr(skills_api_module, "read_operator_skill_markdown", fail_read)
    with capture_logs() as logs:
        response = test_client.get("/api/skills/test-skill")

    assert response.status_code == 500
    assert response.json() == {"detail": "Failed to read skill content"}
    assert any(log["event"] == "Failed to read skill content" and log["log_level"] == "warning" for log in logs)


def test_update_skill(
    test_client: TestClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Update the skill atomically without overwriting a similarly named supporting file."""
    skill_file = _write_skill(tmp_path)
    support_file = skill_file.with_name("SKILL.md.tmp")
    support_file.write_bytes(b"Supporting data\x00")
    _use_skill_root(monkeypatch, tmp_path)

    updated_content = "---\nname: test-skill\ndescription: Test skill\n---\n\n# Updated"
    response = test_client.put("/api/skills/test-skill", json={"content": updated_content})
    assert response.status_code == 200
    assert response.json()["success"] is True
    assert skill_file.read_text(encoding="utf-8") == updated_content
    assert support_file.read_bytes() == b"Supporting data\x00"
    assert sorted(skill_file.parent.iterdir()) == [skill_file, support_file]


@pytest.mark.parametrize(
    "frontmatter",
    [
        "",
        "---\nname: deploy-check\n---\n\n",
        "---\ndescription: ''\n---\n\n",
        "---\n---\n\n",
        "---\n# Handwritten skill\n---\n\n",
    ],
    ids=["plain-markdown", "missing-description", "fallback-name-and-description", "empty", "comment-only"],
)
def test_can_edit_installed_skills_with_discovery_fallbacks(
    test_client: TestClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    frontmatter: str,
) -> None:
    """GET and PUT agree on the identity and description of handwritten skills."""
    skill_file = _write_skill(tmp_path, name="deploy-check")
    original = frontmatter + "# Deployment checklist\n"
    skill_file.write_text(original, encoding="utf-8")
    _use_skill_root(monkeypatch, tmp_path)
    url = "/api/skills/deploy-check"

    response = test_client.get(url)
    assert response.status_code == 200
    skill = response.json()
    assert skill["can_edit"] is True
    assert skill["name"] == "deploy-check"
    assert skill["description"] == "deploy-check"
    assert skill["content"] == original

    edited = original + "\nCheck the alert dashboard.\n"
    assert test_client.put(url, json={"content": edited}).status_code == 200
    assert skill_file.read_text(encoding="utf-8") == edited
    assert test_client.get(url).json() == {**skill, "content": edited}


def test_can_edit_an_installed_skill_with_yaml_aliases(
    test_client: TestClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An installed skill may reuse its name or description through a YAML alias."""
    skill_file = _write_skill(tmp_path)
    original = "---\nlabel: &summary Verify a deploy\nname: test-skill\ndescription: *summary\n---\n# Checklist\n"
    skill_file.write_text(original, encoding="utf-8")
    _use_skill_root(monkeypatch, tmp_path)
    url = "/api/skills/test-skill"
    response = test_client.get(url)
    assert response.status_code == 200
    before = response.json()
    assert before["can_edit"] is True
    assert before["description"] == "Verify a deploy"
    assert before["content"] == original

    edited = original + "\nCheck the rollout status.\n"
    assert test_client.put(url, json={"content": edited}).status_code == 200
    assert skill_file.read_text(encoding="utf-8") == edited
    assert test_client.get(url).json() == {**before, "content": edited}


def test_update_skill_preserves_the_installed_identity_in_a_differently_named_directory(
    test_client: TestClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Users can edit the body of a skill whose configured identity differs from its folder's name."""
    old_location = _write_skill(tmp_path, name="deploy-check")
    directory = old_location.parent.rename(tmp_path / "deploy-pack")
    skill_file = directory / old_location.name
    _use_skill_root(monkeypatch, tmp_path)

    updated = skill_file.read_text().replace("# deploy-check", "Check the latest deployment.")
    response = test_client.put("/api/skills/deploy-check", json={"content": updated})
    assert response.status_code == 200
    assert skill_file.read_text() == updated
    assert test_client.get("/api/skills/deploy-check").json()["content"] == updated

    renamed = updated.replace("name: deploy-check", "name: deploy-pack")
    assert test_client.put("/api/skills/deploy-check", json={"content": renamed}).status_code == 422
    assert test_client.put("/api/skills/deploy-check", json={"content": "# No name"}).status_code == 422
    assert skill_file.read_text() == updated


def test_update_skill_forbidden(
    test_client: TestClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Block updates for read-only skills."""
    _write_skill(tmp_path)
    _use_skill_root(monkeypatch, tmp_path, user_dir=tmp_path / "other")

    response = test_client.put("/api/skills/test-skill", json={"content": "---"})
    assert response.status_code == 403


def test_get_skill_not_found(test_client: TestClient) -> None:
    """Return 404 when skill does not exist."""
    response = test_client.get("/api/skills/unknown")
    assert response.status_code == 404


@pytest.mark.parametrize(
    ("description_fields", "description"),
    [
        ({"description": "A test skill"}, "A test skill"),
        ({}, "my-skill"),
        ({"description": ""}, "my-skill"),
        ({"description": " "}, "my-skill"),
    ],
    ids=["specified", "omitted", "empty", "whitespace"],
)
def test_create_skill(
    test_client: TestClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    description_fields: dict[str, str],
    description: str,
) -> None:
    """Create a new skill via POST, defaulting a missing or blank description to its name."""
    user_dir = tmp_path / "user-skills"
    _use_skill_root(monkeypatch, user_dir)
    monkeypatch.setattr(skills_api_module, "get_user_skills_dir", lambda: user_dir)

    response = test_client.post("/api/skills", json={"name": "my-skill", **description_fields})
    assert response.status_code == 201
    data = response.json()
    assert data["name"] == "my-skill"
    assert data["description"] == description
    assert data["origin"] == "user"
    assert data["can_edit"] is True

    skill_file = user_dir / "my-skill" / "SKILL.md"
    assert skill_file.exists()
    content = skill_file.read_text(encoding="utf-8")
    assert "name: my-skill" in content
    assert f"description: {description}" in content


def test_create_skill_conflict(
    test_client: TestClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """POST with an existing name returns 409."""
    _write_skill(tmp_path)
    _use_skill_root(monkeypatch, tmp_path)

    response = test_client.post("/api/skills", json={"name": "test-skill", "description": "Dup"})
    assert response.status_code == 409


@pytest.mark.parametrize(
    "name",
    ["Bad Name!", "release--notes", "a" * 65, "Release-Notes"],
    ids=["invalid-name", "double-hyphen", "too-long", "uppercase"],
)
def test_create_skill_requires_a_valid_name(
    test_client: TestClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
) -> None:
    """Creating a skill still requires a valid directory name."""
    _use_skill_root(monkeypatch, tmp_path)

    response = test_client.post("/api/skills", json={"name": name})
    assert response.status_code == 422


def test_delete_skill(
    test_client: TestClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DELETE removes a user skill."""
    _write_skill(tmp_path)
    _use_skill_root(monkeypatch, tmp_path)
    monkeypatch.setattr(skills_api_module, "get_user_skills_dir", lambda: tmp_path)

    response = test_client.delete("/api/skills/test-skill")
    assert response.status_code == 200
    assert response.json()["success"] is True
    assert not (tmp_path / "test-skill").exists()


def test_delete_skill_root_level_blocked(
    test_client: TestClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DELETE on a root-level skill returns 400 to prevent deleting the entire skills dir."""
    # Place SKILL.md directly in the root (no subdirectory)
    skill_file = tmp_path / "SKILL.md"
    skill_file.write_text(
        "---\nname: root-skill\ndescription: Root skill\n---\n\n# root-skill",
        encoding="utf-8",
    )
    _use_skill_root(monkeypatch, tmp_path)
    monkeypatch.setattr(skills_api_module, "get_user_skills_dir", lambda: tmp_path)

    response = test_client.delete("/api/skills/root-skill")
    assert response.status_code == 400
    assert "root-level" in response.json()["detail"]
    # Ensure the directory was NOT deleted
    assert tmp_path.exists()


def test_delete_skill_forbidden(
    test_client: TestClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DELETE on a read-only skill returns 403."""
    _write_skill(tmp_path)
    _use_skill_root(monkeypatch, tmp_path, user_dir=tmp_path / "other")

    response = test_client.delete("/api/skills/test-skill")
    assert response.status_code == 403


@pytest.mark.parametrize(
    "content",
    [
        "---\nname: different\n---\nBody.\n",
        "---\nname: ''\n---\nBody.\n",
        "---\nname: test-skill\ndescription: Use when: broken YAML\n---\nBody.\n",
        "---\n- not a mapping\n---\nBody.\n",
        "---\nnull\n---\nBody.\n",
        "---\nfalse\n---\nBody.\n",
        "password = '" + "x" * 24 + "'\n",
        "Body with NUL bytes\x00",
        "x" * 100_001,
    ],
    ids=["rename", "blank-name", "malformed-yaml", "non-mapping", "null", "false", "credential", "binary", "oversized"],
)
def test_update_rejects_invalid_frontmatter_renames_and_unsafe_writes(
    test_client: TestClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    content: str,
) -> None:
    """The API can discover a lenient skill without letting clients save invalid replacements."""
    skill = _write_skill(tmp_path)
    original = skill.read_text()
    _use_skill_root(monkeypatch, tmp_path)
    response = test_client.put("/api/skills/test-skill", json={"content": content})
    assert response.status_code == 422
    assert skill.read_text() == original
