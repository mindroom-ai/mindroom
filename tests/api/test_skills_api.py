"""Tests for skill API endpoints."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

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


def test_update_skill(
    test_client: TestClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Update skill content when editable."""
    skill_file = _write_skill(tmp_path)
    _use_skill_root(monkeypatch, tmp_path)

    updated_content = "---\nname: test-skill\ndescription: Test skill\n---\n\n# Updated"
    response = test_client.put("/api/skills/test-skill", json={"content": updated_content})
    assert response.status_code == 200
    assert response.json()["success"] is True
    assert skill_file.read_text(encoding="utf-8") == updated_content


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


def test_create_skill(
    test_client: TestClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Create a new skill via POST."""
    user_dir = tmp_path / "user-skills"
    _use_skill_root(monkeypatch, user_dir)
    monkeypatch.setattr(skills_api_module, "get_user_skills_dir", lambda: user_dir)

    response = test_client.post("/api/skills", json={"name": "my-skill", "description": "A test skill"})
    assert response.status_code == 200
    data = response.json()
    assert data["name"] == "my-skill"
    assert data["description"] == "A test skill"
    assert data["origin"] == "user"
    assert data["can_edit"] is True

    skill_file = user_dir / "my-skill" / "SKILL.md"
    assert skill_file.exists()
    content = skill_file.read_text(encoding="utf-8")
    assert "name: my-skill" in content
    assert "description: A test skill" in content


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


def test_create_skill_invalid_name(
    test_client: TestClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """POST with an invalid name returns 422."""
    _use_skill_root(monkeypatch, tmp_path)

    response = test_client.post("/api/skills", json={"name": "Bad Name!", "description": "Nope"})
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
        "No frontmatter.",
        "---\nname: different\ndescription: Valid YAML\n---\nBody.\n",
        "---\nname: test-skill\ndescription: ''\n---\nBody.\n",
        "---\nname: test-skill\ndescription: Use when: broken YAML\n---\nBody.\n",
        "---\nname: test-skill\ndescription: Valid YAML\n---\npassword = '" + "x" * 24 + "'\n",
    ],
)
def test_update_requires_strict_agent_skills_content(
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
