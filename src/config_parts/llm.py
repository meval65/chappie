import os

from .credentials import GOOGLE_API_KEY, GOOGLE_API_KEYS
from .models import (
    AVAILABLE_CHAT_MODELS,
    CHAT_MODEL,
    DEFAULT_BACKGROUND_MODELS,
)


def _dedupe(items: list[str]) -> list[str]:
    merged = []
    for item in items or []:
        clean = str(item or "").strip()
        if clean and clean not in merged:
            merged.append(clean)
    return merged


def _parse_csv_list(raw_value: str) -> list[str]:
    return _dedupe(str(raw_value or "").replace("\n", ",").split(","))


def _env_list(*names: str, default: list[str] | None = None) -> list[str]:
    for name in names:
        raw_value = os.getenv(name, "")
        values = _parse_csv_list(raw_value)
        if values:
            return values
    return _dedupe(default or [])


_DEFAULT_GOOGLE_CHAT_MODELS = _dedupe(AVAILABLE_CHAT_MODELS)
_DEFAULT_GOOGLE_BACKGROUND_MODELS = _dedupe(DEFAULT_BACKGROUND_MODELS)

LLM_API_KEYS = _env_list(
    "LLM_API_KEYS",
    "LLM_API_KEY",
    default=GOOGLE_API_KEYS or ([GOOGLE_API_KEY] if GOOGLE_API_KEY else []),
)
LLM_CHAT_MODEL = str(os.getenv("LLM_CHAT_MODEL") or CHAT_MODEL or "").strip()
LLM_AVAILABLE_CHAT_MODELS = _env_list(
    "LLM_CHAT_MODELS",
    default=[LLM_CHAT_MODEL, *_DEFAULT_GOOGLE_CHAT_MODELS],
)
if LLM_CHAT_MODEL and LLM_CHAT_MODEL not in LLM_AVAILABLE_CHAT_MODELS:
    LLM_AVAILABLE_CHAT_MODELS.insert(0, LLM_CHAT_MODEL)
if not LLM_CHAT_MODEL and LLM_AVAILABLE_CHAT_MODELS:
    LLM_CHAT_MODEL = LLM_AVAILABLE_CHAT_MODELS[0]

LLM_BACKGROUND_MODELS = _env_list(
    "LLM_BACKGROUND_MODELS",
    default=_DEFAULT_GOOGLE_BACKGROUND_MODELS,
)