from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional


@dataclass(slots=True)
class RuntimeState:
    """Per-bot runtime state, stored as a bot attribute."""
    message_map: Dict[int, Dict[str, Any]] = field(default_factory=dict)


def attach_runtime_state(bot: Any, state: Optional[RuntimeState] = None) -> RuntimeState:
    runtime_state = state or RuntimeState()
    bot.runtime_state = runtime_state
    return runtime_state


def get_runtime_state(bot: Any) -> RuntimeState:
    resolved = getattr(bot, "bot", bot)
    state = getattr(resolved, "runtime_state", None)
    if not isinstance(state, RuntimeState):
        raise RuntimeError("Runtime state not initialized.")
    return state
