from __future__ import annotations

# --- Bot ---
from .config_parts.bot import (
    BotConfig,
)

# --- Credentials ---
from .config_parts.credentials import (
    ADMIN_DISCORD_ID,
    BOT_DISPLAY_NAME,
    METEOSOURCE_API_KEY,
    TIMEZONE,
    WEATHER_PLACE_ID,
    ROUTER_API_KEY,
    ROUTER_BASE_URL,
)

# --- LLM ---
from .config_parts.llm import (
    LLM_API_KEYS,
)

from .config_parts.limits import (
    ALLOWED_EXTENSIONS,
    HISTORY_RECENT_MEDIA_WINDOW,
    HISTORY_SUMMARY_MIN_EXTRACT,
    MAX_FILE_SIZE,
    MAX_HISTORY_LEN,
    MAX_IMAGE_PIXELS,
    MAX_MEMORIES_DISPLAY,
    OUTBOUND_FILE_MAX_BYTES,
    OUTBOUND_FILE_MAX_ITEMS,
    OUTBOUND_MEDIA_MAX_ITEMS,
    TERMINAL_TIMEOUT_DEFAULT,
    TERMINAL_TIMEOUT_MAX,
    TERMINAL_TOOL_MAX_OUTPUT_CHARS,
    TOOL_MAX_REMOTE_CALLS,
)

# --- Paths ---
from .config_parts.paths import (
    LOG_DIR,
    RUNTIME_DIR,
    SESSION_DIR,
    STORAGE_DIR,
    TEMP_INBOUND_DIR,
    AI_WORKSPACE_DIR,
    DATABASE_DIR,
    ensure_storage_layout,
)

ensure_storage_layout()

__all__ = [
    "BotConfig",
    "ADMIN_DISCORD_ID",
    "BOT_DISPLAY_NAME",
    "METEOSOURCE_API_KEY",
    "TIMEZONE",
    "WEATHER_PLACE_ID",
    "LLM_API_KEYS",
    "ROUTER_API_KEY",
    "ROUTER_BASE_URL",
    "ALLOWED_EXTENSIONS",
    "HISTORY_RECENT_MEDIA_WINDOW",
    "HISTORY_SUMMARY_MIN_EXTRACT",
    "MAX_FILE_SIZE",
    "MAX_HISTORY_LEN",
    "MAX_IMAGE_PIXELS",
    "MAX_MEMORIES_DISPLAY",
    "MAX_MSG_LEN",
    "OUTBOUND_FILE_MAX_BYTES",
    "OUTBOUND_FILE_MAX_ITEMS",
    "OUTBOUND_MEDIA_MAX_ITEMS",
    "TERMINAL_TIMEOUT_DEFAULT",
    "TERMINAL_TIMEOUT_MAX",
    "TERMINAL_TOOL_MAX_OUTPUT_CHARS",
    "TOOL_MAX_REMOTE_CALLS",
    "LOG_DIR",
    "RUNTIME_DIR",
    "SESSION_DIR",
    "STORAGE_DIR",
    "TEMP_INBOUND_DIR",
    "AI_WORKSPACE_DIR",
    "ensure_storage_layout",
]
