"""The committed OpenAPI schema must match the live FastAPI app."""

import json
import subprocess
import sys
from pathlib import Path

from main import app

BACKEND_DIR = Path(__file__).parent.parent


def test_committed_openapi_schema_is_current(tmp_path: Path) -> None:
    """Exporting the schema in a clean interpreter must reproduce the committed openapi.json."""
    exported_path = tmp_path / "openapi.json"
    subprocess.run(
        [sys.executable, str(BACKEND_DIR / "scripts" / "export_openapi.py"), str(exported_path)],
        check=True,
        cwd=BACKEND_DIR,
    )
    exported = json.loads(exported_path.read_text())
    committed = json.loads((BACKEND_DIR / "openapi.json").read_text())
    assert exported == committed, "openapi.json is stale; regenerate with `just saas-openapi` and commit the result"


def test_validation_error_schema_matches_sanitized_responses() -> None:
    """The public checkout schema describes the same optional context as the sanitized 422 body."""
    schema = app.openapi()
    response = schema["paths"]["/stripe/checkout"]["post"]["responses"]["422"]
    components = schema["components"]["schemas"]
    response_name = response["content"]["application/json"]["schema"]["$ref"].rsplit("/", 1)[-1]
    detail_name = components[response_name]["properties"]["detail"]["items"]["$ref"].rsplit("/", 1)[-1]
    properties = components[detail_name]["properties"]

    assert "input" not in properties
    assert properties["ctx"]["additionalProperties"] is True
