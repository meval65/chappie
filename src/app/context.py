from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.config import BotConfig
from src.services.agent import ChatHandler

@dataclass(slots=True)
class BotRuntimeServices:
    bot_config: BotConfig
    chat_handler: ChatHandler


def attach_runtime_services(bot: Any, services: BotRuntimeServices) -> None:
    """Attach services directly as a bot attribute."""
    bot.services = services
    bot._startup_ready = False


def get_runtime_services(bot: Any) -> BotRuntimeServices:
    """Retrieve services from bot instance.

    Accepts either the bot directly or any object with a .bot attribute
    (e.g., interaction.client) for convenience in handler code.
    """
    resolved = getattr(bot, "bot", bot)
    services = getattr(resolved, "services", None)
    if not isinstance(services, BotRuntimeServices):
        raise RuntimeError("Runtime services not initialized.")
    return services


def mark_startup_ready(bot: Any, ready: bool = True) -> None:
    bot._startup_ready = bool(ready)
