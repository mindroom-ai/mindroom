# How do I test this?

Find your question, open the test in the last column, and copy it.
Which seam a new test belongs at is in `AGENTS.md`, Step 4.

## Replies and tools

| Question | Helper | Test to copy |
|---|---|---|
| What does an agent answer, and what did the model get? | `_reply`, `_stream` in the test's file, around `ScriptedModel` (`tests/fakes/scripted_model.py`) and `install_model_providers` (`tests/support/turn_mocks.py`) | `tests/test_agent_turn_runtime.py::test_a_streamed_reply_runs_its_tool_calls_and_stores_one_completed_run` |
| Does a tool call wait for approval before it runs? | `_reply` with `approval_rules` in the test's file | `tests/test_agent_turn_runtime.py::test_an_approval_gated_call_pauses_the_run_before_it_executes` |
| How does an approved call go on? | `respond`, `approval_calls_for`, `resume` (`tests/delegation_helpers.py`) | `tests/test_approval_resume_model.py::test_an_agent_approval_resume_runs_its_tools_on_the_agent_s_model` |
| The same through a bot, its saved approval and its Matrix messages? | `setup_turn`, `install_approval_store`, `approve_call` (`tests/streaming_metadata_helpers.py`) | `tests/test_streaming_live_usage.py::test_approval_pause_and_resume_carry_live_usage` |
| How does a background job run, and how is it read? | `tool_job_runtime`, `start_job` (`tests/tool_job_helpers.py`) | `tests/test_job_tools.py::test_job_wait_waits_and_restores_rich_result` |
| What does a subagent do inside its parent's reply? | `ScriptedAgents`, `respond` (`tests/delegation_helpers.py`), and `_config` in the test's file | `tests/test_delegation_execution.py::test_inline_siblings_run_concurrently_without_child_approval_tools` |
| What does a subagent do as a background job? | `_Conversation` in the test's file | `tests/test_background_subagent_behavior.py::test_a_released_wait_answers_with_a_handle_that_names_the_subagent` |

## Restarts

| Question | Helper | Test to copy |
|---|---|---|
| Is a message answered once when the process dies at a commit? | `runtime` fixture in the test's file, which wraps `DiesAfterNextWriteCommit` (`tests/support/outbox_crashes.py`) | `tests/test_event_journal_crash_matrix.py::TestCrashMatrix::test_six_after_the_handoff_before_the_claim_commits` |
| What does the next reply read after a crash in the middle of a tool call? | `_crash_mid_call`, `_recover` in the test's file | `tests/test_run_checkpoint.py::test_a_recovered_turn_replays_the_bytes_the_crashed_run_sent` |
| What is left of a background job? | a second `tool_job_runtime` on the same path | `tests/test_background_subagents.py::test_restart_retains_result_and_marks_live_work_interrupted` |

## Matrix

| Question | Helper | Test to copy |
|---|---|---|
| What did a tool send to the room? | `make_chat_ui_context` (`tests/chat_ui_contract_fixture.py`), then `context.client.room_send` | `tests/test_react_tool.py::test_react_sends_annotation` |
| What did a reply send to the room? | `setup_turn`, `running_task`, `wait_for_writes` (`tests/streaming_metadata_helpers.py`), then `turn.homeserver.writes` | `tests/test_streaming_live_usage.py::test_mid_request_usage_reported_updates_live_edit_without_double_counting` |
| What happens when a person edits a message? | `_harness` in the test's file | `tests/test_edit_regenerator.py::test_simple_edit_regenerates_and_records_new_response` |
| What happens when a person deletes a message? | `_streaming_bot`, `_blocked_stream` in the test's file | `tests/test_reply_records_turns.py::test_deleting_the_prompt_mid_stream_removes_its_reply` |

## API, plugins, config, databases

| Question | Helper | Test to copy |
|---|---|---|
| What does a dashboard route answer? | `test_client` fixture (`tests/api/conftest.py`, so only under `tests/api/`) | `tests/api/test_api.py::test_get_tools` |
| What does a client route answer to a signed-in person? | `matrix_http_client`, `matrix_identity` (`tests/support/matrix_http.py`) | `tests/reminders/test_api.py::test_create_list_patch_delete_and_foreign_404` |
| What does a plugin's route answer, and to whom? | `load_plugin` (`src/mindroom/plugin_testing.py`), then `plugin.client` | `tests/test_plugin_testing.py::test_route_answers_a_signed_in_member_only` |
| Do a plugin's tools and hooks work? | `load_plugin`, then `plugin.call_tool` | `tests/test_plugin_testing.py::test_tool_call_answers_with_the_plugin_settings_and_the_gate_declines` |
| Does MindRoom call a hook, and what does it do with the result? | `_reply` with `plugins` in the test's file, and `_hook_plugin` (`tests/bot_helpers.py`) | `tests/test_agent_turn_runtime.py::test_plugin_hooks_gate_and_observe_every_tool_call_and_the_call_is_recorded` |
| Is this `config.yaml` accepted, and what does the error say? | `load_config_yaml` (`tests/support/config_reload.py`) | `tests/test_reasoning_levels.py::test_a_bare_yaml_off_says_to_quote_it` |
| Does a config edit apply without a restart? | `orchestrator_runtime_paths` (`tests/support/config_reload.py`), `write_config_yaml` (`tests/support/plugins.py`) | `tests/test_model_config_reload.py::test_model_reload_updates_next_response_without_restarting_bots` |
| Does the event journal do it on SQLite and Postgres? | `journal_store` fixture (`tests/pytest_fixtures/database.py`) | `tests/test_api_run_store.py::test_submit_is_idempotent_per_caller` |
| Do stored conversations do it on both? | `conversation_database` fixture, same file | `tests/test_conversation_backends.py::test_full_conversation_round_trip` |
| Do workflows do it on both? | `workflow_database` fixture, same file | `tests/test_workflow_gateway.py::test_gateway_round_trips_nuls_in_progress_and_errors` |

The Postgres half starts a container and is skipped on a machine without Docker, so read the skips (`-rs`) before you call it tested.

## Which files to run

- Run the tests that name the module you changed: search `tests/` for its dotted path and for imports of its name from its package.
  For `src/mindroom/tool_jobs/consumption.py` that is `git grep -lE 'mindroom\.tool_jobs(\.consumption| import .*\bconsumption)\b' tests`.
  This misses a module on its own line of an import in parentheses.
  When it lists a helper, also run the tests that import the helper.
  When the list is long, search for the function or class you changed instead, and leave the rest to CI.
- For a moved module or a new import, also run `tests/test_import_graph.py`, `tests/test_package_boundaries.py` and `tests/test_reexport_ratchet.py`.
  They are slow, so on a slow machine add `--timeout 600`.
- For a change in a prompt, a tool schema or a provider request, run `python -m tests.agno_parity.regenerate_goldens` and read the diff; `tests/fixtures/agno_parity/README.md` explains the files.
- Run one test with `uv run pytest tests/<file>.py::<test> -n 0 --no-cov`; without `-n 0`, `pytest` starts a worker for each core.

## What CI checks beyond the tests

- `pre-commit` runs on all files and also type-checks `tests/`, for Linux and macOS; `.pre-commit-config.yaml` has the command of each check.
- It also fails on unused code (`vulture`), names that should be private (`privata`), undeclared imports (`tach`) and generated files that are out of date.
- A test that changes a tracked file fails the job even when it passes.
- CI selects the core tests a pull request affects, which can be none, so a green pull request does not mean that the full suite passed; the summary of the `plan` job says how many it selected.
  When you need a result for the full core suite, add the label `ci:full-pytest` before a push, because adding it starts no run.

## Traps

- Hundreds of tests patch private names by text, such as `patch("mindroom.module._name")`, which no import or type check sees.
  Before you rename, move or delete a name, run `git grep -nw _name` on the whole repository, because `scripts/` and `evals/` import private names too.
- An async test needs `@pytest.mark.asyncio`: `addopts` in `pyproject.toml` sets strict mode over the `auto` above it.
- Tests let every sender through; request the `enforce_turn_authorization` fixture when the test is about who may talk to an agent.

## Never

- Never run the whole suite on your machine; run the files above, and leave the rest to CI.
  On a pull request, the tests CI selects must pass too before the work is done.
- Never reach the real network: a test fails when `httpx` dials out, but `aiohttp`, `requests` and raw sockets are not caught, so fake those yourself (`aioresponse` fixture for `aiohttp`).
- Never sleep for a guessed time: wait for an `asyncio.Event`, which a scripted model can hold or set with `Await`.
  When there is no event to wait for, poll the condition under `asyncio.wait_for`, or use `wait_for_writes` for Matrix writes, so that the test fails when it never comes.
