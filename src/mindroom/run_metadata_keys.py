"""Keys shared by persisted AI run metadata and its Matrix representation."""

__all__ = [
    "ABSENT_MENTIONED_ENTITIES_ENRICHMENT_KEY",
    "AI_RUN_METADATA_KEY",
    "AI_RUN_METADATA_VERSION",
    "AUTOMATION_ORIGIN_RUN_METADATA_KEY",
    "CONTINUED_RUNS_METADATA_KEY",
    "DIRECT_CHILD_RUNS_KEY",
    "GOAL_START_INVOCATION_METADATA_KEY",
    "HEADLESS_PROMPT_DIGEST_METADATA_KEY",
    "HEADLESS_RESULT_METADATA_KEY",
    "HOOK_SOURCE_RUN_METADATA_KEY",
    "LEGACY_COST_ID",
    "MATRIX_EVENT_ID_METADATA_KEY",
    "MATRIX_MESSAGE_TARGET_ENRICHMENT_KEY",
    "MATRIX_RESPONSE_EVENT_ID_METADATA_KEY",
    "MATRIX_SEEN_EVENT_IDS_METADATA_KEY",
    "MATRIX_SOURCE_EVENT_IDS_METADATA_KEY",
    "MATRIX_SOURCE_EVENT_PROMPTS_METADATA_KEY",
    "MATRIX_SOURCE_EVENT_REVISIONS_METADATA_KEY",
    "MATRIX_TURN_DISCOVERY_EVENT_IDS_METADATA_KEY",
    "MINDROOM_HISTORY_METADATA_KEY",
    "OWNER_RUN_METADATA_KEY",
    "PREPARED_HISTORY_MODEL_RUN_METADATA_KEY",
    "PRIOR_USAGE_BY_RUN_METADATA_KEY",
    "PRIOR_USAGE_RUN_METADATA_KEY",
    "RECEIVED_DELEGATIONS_KEY",
    "SCHEDULED_HISTORY_LIMIT_RUN_METADATA_KEY",
    "SCHEDULED_TASK_ID_RUN_METADATA_KEY",
    "SILENT_SCHEDULE_DELIVERY_ENRICHMENT_KEY",
    "SUBAGENT_COST_RUN_METADATA_KEY",
    "SUBAGENT_RECEIPTS_RUN_METADATA_KEY",
    "TURN_INTENT_RUN_METADATA_KEY",
]

AI_RUN_METADATA_VERSION = 1
AI_RUN_METADATA_KEY = "io.mindroom.ai_run"
HEADLESS_PROMPT_DIGEST_METADATA_KEY = "headless_prompt_digest"
HEADLESS_RESULT_METADATA_KEY = "headless_result"

# Run metadata key holding the trusted hook source of the message that started the run, such as an automation prompt.
HOOK_SOURCE_RUN_METADATA_KEY = "hook_source"
# Run metadata key holding trusted automation provenance, even when the router relayed the turn for a person.
AUTOMATION_ORIGIN_RUN_METADATA_KEY = "automation_origin"
# Run metadata key holding the intent of the message that started the run, such as a background job follow-up.
TURN_INTENT_RUN_METADATA_KEY = "turn_intent"
# The authorized schedule raw replay limit when this turn used a configured cap.
SCHEDULED_HISTORY_LIMIT_RUN_METADATA_KEY = "scheduled_history_limit"
SCHEDULED_TASK_ID_RUN_METADATA_KEY = "scheduled_task_id"
# Only persisted when the replay estimates were prepared for a different model than the answering model.
PREPARED_HISTORY_MODEL_RUN_METADATA_KEY = "prepared_history_model"
OWNER_RUN_METADATA_KEY = "mindroom_owner_run"
# Exact delivery and revision on which the goal proposal was offered.
GOAL_START_INVOCATION_METADATA_KEY = "goal_start_invocation"

# Run metadata key holding the usage of the attempts the run's turn spent before it, summed, as run metrics are stored.
PRIOR_USAGE_RUN_METADATA_KEY = "mindroom_prior_usage"
# Run metadata key holding that usage by the run id of each attempt, so two runs' views of one turn merge by attempt.
PRIOR_USAGE_BY_RUN_METADATA_KEY = "mindroom_prior_usage_by_run"
# Run metadata key holding what the subagent turns whose results the run's turn received cost so far, in USD.
SUBAGENT_COST_RUN_METADATA_KEY = "mindroom_subagent_cost_usd"
# Run metadata key holding that cost by the delegation id of each received turn, which the sum above totals.
SUBAGENT_RECEIPTS_RUN_METADATA_KEY = "mindroom_subagent_receipts"
RECEIVED_DELEGATIONS_KEY = "mindroom_received_delegations"
DIRECT_CHILD_RUNS_KEY = "mindroom_direct_child_runs"
# The id a turn's carried cost is kept under when it was stored as one sum, without the ids above.
LEGACY_COST_ID = "legacy"
# The recovered runs a turn's replay continued, which its answer's message is linked to as well.
CONTINUED_RUNS_METADATA_KEY = "mindroom_continued_runs"

MATRIX_TURN_DISCOVERY_EVENT_IDS_METADATA_KEY = "matrix_turn_discovery_event_ids"
MATRIX_EVENT_ID_METADATA_KEY = "matrix_event_id"
MATRIX_RESPONSE_EVENT_ID_METADATA_KEY = "matrix_response_event_id"
MATRIX_SEEN_EVENT_IDS_METADATA_KEY = "matrix_seen_event_ids"
MATRIX_SOURCE_EVENT_IDS_METADATA_KEY = "matrix_source_event_ids"
MATRIX_SOURCE_EVENT_PROMPTS_METADATA_KEY = "matrix_source_event_prompts"
MATRIX_SOURCE_EVENT_REVISIONS_METADATA_KEY = "matrix_source_event_revisions"
# Session metadata key holding the database owner's history state: its force-compaction flag.
MINDROOM_HISTORY_METADATA_KEY = "mindroom_history"
ABSENT_MENTIONED_ENTITIES_ENRICHMENT_KEY = "absent_mentioned_entities"
MATRIX_MESSAGE_TARGET_ENRICHMENT_KEY = "matrix_message_target"
SILENT_SCHEDULE_DELIVERY_ENRICHMENT_KEY = "silent_schedule_delivery"
