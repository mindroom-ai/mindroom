"""TLS trust fixtures."""

import pytest


@pytest.fixture
def test_ca_pem() -> str:
    """Return a valid test CA certificate in PEM format."""
    from tests import test_helpers  # noqa: PLC0415

    return test_helpers.make_test_ca_pem()
