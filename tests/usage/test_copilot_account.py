"""The usage dashboard reports Copilot usage without assuming its billing plan."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from mindroom.config.main import Config
from mindroom.config.models import ModelConfig
from mindroom.usage.provider_limits import get_provider_usage_snapshot
from tests.runtime_fixture_helpers import test_runtime_paths

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.asyncio
async def test_copilot_and_alias_share_an_account_with_no_known_billing_plan(tmp_path: Path) -> None:
    """Discovery and probing leave the plan and label unset for the Copilot account."""
    config = Config(
        models={
            "copilot": ModelConfig(provider="github_copilot", id="gpt-5-mini"),
            "copilot_alias": ModelConfig(provider="copilot", id="gpt-5-mini"),
        },
    )

    snapshot = await get_provider_usage_snapshot(config=config, runtime_paths=test_runtime_paths(tmp_path))

    [account] = snapshot.accounts
    assert account.id == "github_copilot:default"
    assert account.display_name == "GitHub Copilot"
    assert account.model_keys == ("copilot", "copilot_alias")
    assert account.plan is None
    assert account.account_label is None
    assert account.unavailable_reason == "unsupported"
