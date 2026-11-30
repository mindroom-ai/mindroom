"""Runtime policy block reports are deduplicated without affecting offline checks."""

from structlog.testing import capture_logs

from mindroom.ai_policy import check_tags_allowed, reset_reported_blocks
from mindroom.config.ai_policy import AIPolicyConfig


def test_block_reporting_resets_for_a_reloaded_policy() -> None:
    """An identical reload gets its own report, while a check without a runtime site stays quiet."""
    policy = AIPolicyConfig(default=["local"])
    reloaded = AIPolicyConfig.model_validate(policy.model_dump())
    assert policy == reloaded
    with capture_logs() as logs:
        assert check_tags_allowed(policy, purpose="chat", destination="models.test", tags=[])
        for snapshot in (policy, policy, reloaded):
            assert check_tags_allowed(
                snapshot,
                purpose="chat",
                destination="models.test",
                tags=[],
                site="model_fallback",
                consequence="excluded_fallback",
            )
        assert check_tags_allowed(reloaded, purpose="chat", destination="models.test", tags=[], site="model_provider")
        reset_reported_blocks()
        assert check_tags_allowed(reloaded, purpose="chat", destination="models.test", tags=[], site="model_provider")
    assert [(event["site"], event["consequence"]) for event in logs] == [
        ("model_fallback", "excluded_fallback"),
        ("model_fallback", "excluded_fallback"),
        ("model_provider", "refused"),
        ("model_provider", "refused"),
    ]
