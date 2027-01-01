"""One inbound turn, from its Matrix callback through the coalescing gate to its recorded outcome.

Inbound Matrix turn pipeline (paths relative to src/mindroom)::

    Owned Nio sync batch
      -> matrix/durable_ingestion.py (validate, commit to the journal, acknowledge, wake dispatch)
      -> pending_event_worker.py (drain pending events by room and retry unsettled work)
      -> journal_dispatch.py (rebuild the Matrix event and call its typed callback)
      -> bot.py (AgentBot delegates text and media callbacks)
      -> turns/ingress.py
           -> ingress_validation.py (classify provenance once)
           -> text: try personal-room commands, then approval replies
              (a reply to a live approval card reserves its place first)
           -> ingress_validation.py (precheck self-echo, dedup, and access)
           -> coalescing/ingress_ticket.py (reserve receipt order and hold the claim and any queued notice)
           -> edits: update a queued prompt or hand off to edit_regenerator.py
           -> new prompts: claim the event and resolve the conversation before shaping the input
                -> voice/ingress.py (resolve the thread and start transcription readiness)
                -> text and sidecar text previews: conversation_resolver.py -> inbound_turn_normalizer.py
                -> images, videos, and other files: resolve the thread and queue prepare_media_ingress(event)
           -> commands: enter turns/dispatch.py directly, bypassing the gate
           -> interactive answers: turns/interactive_selection.py admits them in receipt order
           -> coalescing/ingress_lanes.py (wait for readiness, then hand off in per-room, per-sender order)
           -> coalescing/gate.py (ordinary text needs no debounce; adaptive text and media can wait)
      -> turns/dispatch.py
           -> selections: hand back to turns/interactive_selection.py to start the response
           -> other turns: merge claims, prepare context, and recheck access
                -> commands/turn_executor.py for commands; otherwise turn_policy.py decides ignore, route, or respond
                -> turn_store.py records a pending response in event_journal/turn_rows.py before handoff
      -> response_runner.py (take the conversation lock, prepare the response, and run it)
           -> response_payload_preparation.py calls inbound_turn_normalizer.py to register queued media
           -> reply_turn/locked_turn.py (run the attempt and settle the reply; also used for approval resumes)
                -> ai.py or teams/envelope.py -> response_turn.py (shared stream driver and run record)
                -> delivery_gateway.py -> streaming.py for live progress
                -> delivery_gateway.py records the final write in the outbox before sending it to Matrix
                     -> event_journal/matrix_delivery_rows.py settles the sources in that transaction

See docs/architecture/bot-runtime.md for the reasons behind these boundaries.
"""
