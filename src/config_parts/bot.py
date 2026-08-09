import json
import time
import os
from typing import Any, Dict, Optional

from . import env
from . import llm
from . import paths


def _as_bool(value: Any, default: bool = True) -> bool:
    if isinstance(value, bool):
        return value
    clean = str(value if value is not None else "").strip().lower()
    if not clean:
        return bool(default)
    return clean not in {"0", "false", "no", "off", "disable", "disabled"}


def _clean_model_name(value: Any) -> str:
    return " ".join(str(value or "").split()).strip()[:160]


def _normalize_llm_settings(data: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    source = data if isinstance(data, dict) else {}

    chat_model = _clean_model_name(source.get("chat_model")) or llm.LLM_CHAT_MODEL

    bg_val = source.get("background_model")
    if bg_val is None:
        legacy_list = source.get("background_models")
        if isinstance(legacy_list, list) and legacy_list:
            bg_val = legacy_list[0]

    background_model = _clean_model_name(bg_val) or llm.LLM_BACKGROUND_MODELS[0]

    return {
        "chat_model": chat_model,
        "background_model": background_model,
    }


class BotConfig:
    def __init__(self, storage_dir=None):
        self.storage_dir = storage_dir or paths.STORAGE_DIR
        self.config_path = os.path.join(self.storage_dir, "bot_config.json")
        self.include_thoughts = True
        self.thinking_level = "high"
        default_llm = _normalize_llm_settings(None)
        self.chat_model = default_llm["chat_model"]
        self.background_model = default_llm["background_model"]

        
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
                env.logger.warning(f"[BOT-CONFIG] Gagal membaca soul.md: {e}")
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

    def load(self):
        if not os.path.exists(self.config_path):
            self.save()
            return
        try:
            with open(self.config_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            runtime = data.get("runtime") if isinstance(data.get("runtime"), dict) else data
            self.thinking_level = runtime.get("thinking_level", self.thinking_level)
            self.include_thoughts = _as_bool(runtime.get("include_thoughts", True), True)

            llm_settings = _normalize_llm_settings(data.get("llm"))
            self.chat_model = llm_settings["chat_model"]
            self.background_model = llm_settings["background_model"]
            
            try:
                self._last_loaded_config_mtime = os.path.getmtime(self.config_path) if os.path.exists(self.config_path) else None
                inst_path = os.path.join(self.storage_dir, "soul.md")
                self._last_loaded_inst_mtime = os.path.getmtime(inst_path) if os.path.exists(inst_path) else None
            except Exception:
                pass
        except Exception as e:
            env.logger.warning(f"[BOT-CONFIG] Failed to load config: {e}")

    def save(self):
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
            env.logger.warning(f"[BOT-CONFIG] Failed to save config: {e}")

    def set_include_thoughts(self, val: bool):
        self.include_thoughts = bool(val)
        self.save()

    def set_instruction(self, val: str):
        inst_path = os.path.join(self.storage_dir, "soul.md")
        try:
            with open(inst_path, "w", encoding="utf-8") as f:
                f.write(val)
        except Exception as e:
            env.logger.warning(f"[BOT-CONFIG] Gagal menulis ke soul.md: {e}")
        self.save()

    def check_and_reload(self):
        now = time.time()
        if now - self._last_check_ts < 2.0:
            return
        self._last_check_ts = now

        try:
            config_mtime = os.path.getmtime(self.config_path) if os.path.exists(self.config_path) else None
            inst_path = os.path.join(self.storage_dir, "soul.md")
            inst_mtime = os.path.getmtime(inst_path) if os.path.exists(inst_path) else None
            
            if config_mtime != self._last_loaded_config_mtime or inst_mtime != self._last_loaded_inst_mtime:
                env.logger.warning("[BOT-CONFIG] Perubahan file konfigurasi terdetexti! Memuat ulang secara dinamis (hot swap)...")
                self.load()
                self._last_loaded_config_mtime = config_mtime
                self._last_loaded_inst_mtime = inst_mtime
        except Exception as e:
            env.logger.warning(f"[BOT-CONFIG] Gagal melakukan hot swap konfigurasi: {e}")
