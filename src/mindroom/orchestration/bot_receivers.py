"""Wire the auxiliary Matrix receivers for an owned bot session."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

from mindroom.desktop.pairing_receiver import register_desktop_pairing_receiver
from mindroom.email_invites.receiver import register_email_invite_receiver
from mindroom.matrix.http_protocol import matrix_http_enabled
from mindroom.matrix.http_receiver import MatrixHttpReceiver
from mindroom.orchestration.catalogs.command_receiver import register_command_catalog_receiver
from mindroom.orchestration.catalogs.model_receiver import register_model_catalog_receiver
from mindroom.room_steward import can_answer_room_hello
from mindroom.usage.limits_receiver import register_provider_usage_receiver

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from mindroom.bot import AgentBot
    from mindroom.config.main import Config
    from mindroom.matrix.client_session import MindRoomAsyncClient

__all__ = ["register_bot_receivers"]

type _Callback = Callable[..., Awaitable[None]]


async def register_bot_receivers(
    bot: AgentBot,
    client: MindRoomAsyncClient,
    *,
    callback_wrapper: Callable[[_Callback], _Callback],
) -> None:
    """Attach the auxiliary receivers in startup order, with live config and room ownership lookups."""
    runtime_paths = bot.runtime_paths
    membership_index = bot.orchestrator.agent_reply_memberships

    def config_getter() -> Config:
        return bot.config

    def answers_in_room(room_id: str) -> bool:
        return bot.orchestrator.room_poster(room_id) is bot

    register_desktop_pairing_receiver(
        bot.config,
        client=client,
        agent_name=bot.agent_name,
        runtime_paths=runtime_paths,
        callback_wrapper=callback_wrapper,
        config_getter=config_getter,
        applied_config_getter=bot.orchestrator.applied_config,
        membership_index=membership_index,
    )
    register_model_catalog_receiver(
        client=client,
        runtime_paths=runtime_paths,
        config_getter=config_getter,
        membership_index=membership_index,
        answers_in_room=answers_in_room,
        callback_wrapper=callback_wrapper,
    )
    register_command_catalog_receiver(
        client=client,
        runtime_paths=runtime_paths,
        config_getter=config_getter,
        membership_index=membership_index,
        answers_in_room=answers_in_room,
        callback_wrapper=callback_wrapper,
    )
    if matrix_http_enabled(runtime_paths):
        client.on_matrix_http_event = MatrixHttpReceiver(
            client=client,
            runtime_paths=runtime_paths,
            is_steward=lambda room_id: bot.orchestrator.http_room_steward(room_id) is bot,
            answers_in_room=lambda room_id: can_answer_room_hello(bot, room_id, runtime_paths),
            # Addressed RPCs can arrive before the first sync frame settles.
            target_getter=lambda: bot.orchestrator.matrix_http_target if bot.running and bot.accepting_work else None,
            start_task=partial(bot.create_owned_task, name="matrix_http"),
        ).receive
    register_provider_usage_receiver(
        client=client,
        runtime_paths=runtime_paths,
        config_getter=config_getter,
        answers_in_room=answers_in_room,
        callback_wrapper=callback_wrapper,
    )
    await register_email_invite_receiver(
        client=client,
        agent_name=bot.agent_name,
        runtime_paths=runtime_paths,
        config_getter=config_getter,
        callback_wrapper=callback_wrapper,
    )
