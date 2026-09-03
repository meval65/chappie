import json
import logging
import os
import time
from typing import Any, Dict, List, Optional
from dotenv import load_dotenv

logger = logging.getLogger(__name__)

ENV_FILE = ".env"
_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_ENV_PATH = os.path.join(_root, ENV_FILE)
load_dotenv(_ENV_PATH, override=True, encoding="utf-8-sig")

def _resolve_storage_dir() -> str:
    raw = str(os.getenv("STORAGE_DIR", "") or "").strip()
    norm = os.path.normpath(raw) if raw else ""
    placeholders = {"", ".", "storage", os.path.normpath("./storage"), os.path.normpath(".\\storage")}
    if norm in placeholders:
        return "storage"
    return raw

STORAGE_DIR = _resolve_storage_dir()
RUNTIME_DIR = os.path.join(STORAGE_DIR, "runtime")
DATABASE_DIR = os.path.join(STORAGE_DIR, "database")
TERMINAL_DIR = os.path.join(RUNTIME_DIR, "terminal")
AI_WORKSPACE_DIR = os.path.join(TERMINAL_DIR, "workspace")
LOG_DIR = os.path.join(AI_WORKSPACE_DIR, "logs")
SESSION_DIR = os.path.join(STORAGE_DIR, "sessions")

def ensure_storage_layout() -> None:
    os.makedirs(STORAGE_DIR, exist_ok=True)
    os.makedirs(RUNTIME_DIR, exist_ok=True)
    os.makedirs(TERMINAL_DIR, exist_ok=True)
    os.makedirs(AI_WORKSPACE_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)
    os.makedirs(SESSION_DIR, exist_ok=True)
    os.makedirs(DATABASE_DIR, exist_ok=True)

_keys_str = os.getenv("GOOGLE_API_KEY", "")
GOOGLE_API_KEYS = [k.strip() for k in _keys_str.split(",") if k.strip()]
GOOGLE_API_KEY = GOOGLE_API_KEYS[0] if GOOGLE_API_KEYS else None
LLM_API_KEYS = GOOGLE_API_KEYS

ADMIN_DISCORD_ID = os.getenv("ADMIN_DISCORD_ID", "").strip()
METEOSOURCE_API_KEY = os.getenv("METEOSOURCE_API_KEY", "").strip()
WEATHER_PLACE_ID = os.getenv("WEATHER_PLACE_ID", "").strip()
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "").strip()
TIMEZONE = os.getenv("TIMEZONE", "Asia/Jakarta")
BOT_DISPLAY_NAME = os.getenv("BOT_NAME", "Chappie").strip()

MAX_MEMORIES_DISPLAY = 12
MAX_FILE_SIZE = 20 * 1024 * 1024
MAX_HISTORY_LEN = 50
HISTORY_SUMMARY_MIN_EXTRACT = 30
MAX_IMAGE_PIXELS = 2048
TOOL_MAX_REMOTE_CALLS = 15
TERMINAL_TOOL_MAX_OUTPUT_CHARS = 12000
TERMINAL_TIMEOUT_DEFAULT = 45
TERMINAL_TIMEOUT_MAX = 300
OUTBOUND_FILE_MAX_BYTES = 10 * 1024 * 1024
OUTBOUND_FILE_MAX_ITEMS = 5
OUTBOUND_MEDIA_MAX_ITEMS = 8

ALLOWED_EXTENSIONS = {
    ".txt", ".md", ".pdf", ".py", ".json", ".csv", ".html",
    ".js", ".css", ".xml", ".yaml", ".yml", ".log", ".ini",
    ".mp3", ".wav", ".m4a", ".aac", ".ogg", ".flac",
    ".mp4", ".mpeg", ".mpg", ".mov", ".avi", ".webm", ".mkv",
}

def _as_bool(value: Any, default: bool = True) -> bool:
    if isinstance(value, bool):
        return value
    clean = str(value if value is not None else "").strip().lower()
    if not clean:
        return bool(default)
    return clean not in {"0", "false", "no", "off", "disable", "disabled"}

def _clean_model_name(value: Any) -> str:
    return " ".join(str(value or "").split()).strip()[:160]

class BotConfig:
    def __init__(self, storage_dir: Optional[str] = None):
        self.storage_dir = storage_dir or STORAGE_DIR
        self.config_path = os.path.join(self.storage_dir, "bot_config.json")
        self.include_thoughts = True
        self.thinking_level = "high"
        self.chat_model = "models/gemini-3.5-flash"
        self.background_model = "models/gemini-3.1-flash-lite"
        self._last_loaded_config_mtime = None
        self._last_loaded_inst_mtime = None
        self._last_check_ts = 0.0

        inst_path = os.path.join(self.storage_dir, "soul.md")
        if not os.path.exists(inst_path):
            try:
                with open(inst_path, "w", encoding="utf-8") as f:
                    f.write("")
            except Exception:
                pass

        self.load()

    @property
    def instruction(self) -> str:
        inst_path = os.path.join(self.storage_dir, "soul.md")
        if os.path.isfile(inst_path):
            try:
                with open(inst_path, "r", encoding="utf-8") as f:
                    return f.read().strip()
            except Exception as e:
                logger.warning("Gagal membaca soul.md: %s", e)
        return ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "runtime": {
                "thinking_level": self.thinking_level,
                "include_thoughts": self.include_thoughts,
            },
            "llm": {
                "chat_model": self.chat_model,
                "background_model": self.background_model,
            },
        }

    def load(self) -> None:
        if not os.path.exists(self.config_path):
            self.save()
            return
        try:
            with open(self.config_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            runtime = data.get("runtime") if isinstance(data.get("runtime"), dict) else data
            self.thinking_level = runtime.get("thinking_level", self.thinking_level)
            self.include_thoughts = _as_bool(runtime.get("include_thoughts", True), True)

            llm_settings = data.get("llm") if isinstance(data.get("llm"), dict) else {}
            self.chat_model = _clean_model_name(llm_settings.get("chat_model")) or self.chat_model
            self.background_model = _clean_model_name(llm_settings.get("background_model")) or self.background_model

            try:
                self._last_loaded_config_mtime = os.path.getmtime(self.config_path) if os.path.exists(self.config_path) else None
                inst_path = os.path.join(self.storage_dir, "soul.md")
                self._last_loaded_inst_mtime = os.path.getmtime(inst_path) if os.path.exists(inst_path) else None
            except Exception:
                pass
        except Exception as e:
            logger.warning("Failed to load config: %s", e)

    def save(self) -> None:
        os.makedirs(os.path.dirname(self.config_path), exist_ok=True)
        try:
            payload = self.to_dict()
            with open(self.config_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
            try:
                self._last_loaded_config_mtime = os.path.getmtime(self.config_path) if os.path.exists(self.config_path) else None
                inst_path = os.path.join(self.storage_dir, "soul.md")
                self._last_loaded_inst_mtime = os.path.getmtime(inst_path) if os.path.exists(inst_path) else None
            except Exception:
                pass
            self._last_check_ts = time.time()
        except Exception as e:
            logger.warning("Failed to save config: %s", e)

    def set_chat_model(self, model: str) -> None:
        clean = _clean_model_name(model)
        if clean:
            self.chat_model = clean
            self.save()

    def set_background_model(self, model: str) -> None:
        clean = _clean_model_name(model)
        if clean:
            self.background_model = clean
            self.save()

    def set_include_thoughts(self, val: bool) -> None:
        self.include_thoughts = bool(val)
        self.save()

    def set_instruction(self, val: str) -> None:
        inst_path = os.path.join(self.storage_dir, "soul.md")
        try:
            with open(inst_path, "w", encoding="utf-8") as f:
                f.write(val)
        except Exception as e:
            logger.warning("Gagal menulis ke soul.md: %s", e)
        self.save()

    def check_and_reload(self) -> None:
        now = time.time()
        if now - self._last_check_ts < 2.0:
            return
        self._last_check_ts = now

        try:
            config_mtime = os.path.getmtime(self.config_path) if os.path.exists(self.config_path) else None
            inst_path = os.path.join(self.storage_dir, "soul.md")
            inst_mtime = os.path.getmtime(inst_path) if os.path.exists(inst_path) else None

            if config_mtime != self._last_loaded_config_mtime or inst_mtime != self._last_loaded_inst_mtime:
                logger.warning("Perubahan file konfigurasi terdeteksi! Memuat ulang secara dinamis...")
                self.load()
                self._last_loaded_config_mtime = config_mtime
                self._last_loaded_inst_mtime = inst_mtime
        except Exception as e:
            logger.warning("Gagal melakukan hot swap konfigurasi: %s", e)

ensure_storage_layout()

__all__ = [
    "BotConfig",
    "ADMIN_DISCORD_ID",
    "BOT_DISPLAY_NAME",
    "METEOSOURCE_API_KEY",
    "TAVILY_API_KEY",
    "TIMEZONE",
    "WEATHER_PLACE_ID",
    "GOOGLE_API_KEY",
    "GOOGLE_API_KEYS",
    "LLM_API_KEYS",
    "ALLOWED_EXTENSIONS",
    "HISTORY_SUMMARY_MIN_EXTRACT",
    "MAX_FILE_SIZE",
    "MAX_HISTORY_LEN",
    "MAX_IMAGE_PIXELS",
    "MAX_MEMORIES_DISPLAY",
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
    "AI_WORKSPACE_DIR",
    "DATABASE_DIR",
    "ensure_storage_layout",
]
