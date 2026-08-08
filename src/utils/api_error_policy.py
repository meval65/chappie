import logging
import re
import time
from typing import Any, Callable, Dict, Iterable, Optional

logger = logging.getLogger(__name__)


def _extract_status_code(error_obj: Any, text: str) -> int:
    status_code = int(getattr(error_obj, "status_code", 0) or 0)
    if status_code:
        return status_code
    match = re.search(r"\b(4\d{2}|5\d{2})\b", text or "")
    if match:
        try:
            return int(match.group(1))
        except Exception:
            return 0
    return 0


def _walk_strings(node: Any) -> Iterable[str]:
    if isinstance(node, str):
        yield node
        return
    if isinstance(node, dict):
        for v in node.values():
            yield from _walk_strings(v)
        return
    if isinstance(node, (list, tuple, set)):
        for v in node:
            yield from _walk_strings(v)


def _extract_response_json(error_obj: Any) -> Dict[str, Any]:
    payload = getattr(error_obj, "response_json", None)
    if isinstance(payload, dict):
        return payload
    alt = getattr(error_obj, "response", None)
    if isinstance(alt, dict):
        return alt
    return {}


def classify_api_error(error_obj: Any) -> Dict[str, Any]:
    raw_text = str(error_obj or "")
    response_json = _extract_response_json(error_obj)
    extra_text = " ".join(_walk_strings(response_json))
    text = f"{raw_text} {extra_text}".lower()
    status_code = _extract_status_code(error_obj, text)
    api_status = str(
        ((response_json.get("error") or {}) if isinstance(response_json, dict) else {}).get("status")
        or ""
    ).upper()

    def has(*parts: str) -> bool:
        return any(p in text for p in parts)

    is_invalid_argument = status_code == 400 or has("invalid argument")
    is_auth = status_code in (401, 403) or api_status in {"PERMISSION_DENIED", "UNAUTHENTICATED"} or has(
        "permission denied",
        "unauthorized",
        "forbidden",
        "invalid api key",
        "api key was reported as leaked",
    )
    is_rpd = status_code == 429 and has(
        "requests per day",
        "request per day",
        "rpd",
        "daily limit",
    )
    is_tpm_rpm = status_code == 429 and has(
        "tokens per minute",
        "requests per minute",
        "tpm",
        "rpm",
        "quota metric",
        "rate_limit_exceeded",
        "rate limit",
        "too many requests",
    )
    is_quota = (
        has("resource exhausted", "quota")
        or (status_code == 429 and api_status == "RESOURCE_EXHAUSTED" and not (is_rpd or is_tpm_rpm))
    )
    is_high_demand = (
        (status_code == 503 and has("unavailable"))
        or has("high demand", "overloaded", "model is currently experiencing high demand")
    )
    is_server_error = status_code >= 500 or api_status in {"INTERNAL", "UNAVAILABLE"} or has(
        "internal error",
        "backend error",
    )
    is_rate_limit = (status_code == 429) and not (is_rpd or is_tpm_rpm or is_quota)

    if is_invalid_argument:
        reason_code = "invalid_argument"
    elif is_auth:
        reason_code = "auth_key"
    elif is_rpd:
        reason_code = "rpd_limit"
    elif is_tpm_rpm:
        reason_code = "tpm_rpm_limit"
    elif is_quota:
        reason_code = "quota_exhausted"
    elif is_high_demand:
        reason_code = "high_demand"
    elif is_server_error:
        reason_code = "server_error"
    elif is_rate_limit:
        reason_code = "rate_limit"
    else:
        reason_code = "other"

    return {
        "reason_code": reason_code,
        "status_code": status_code,
        "text": text,
        "raw_text": raw_text,
    }


def handle_api_error_retry(rotate_api_key_fn: Optional[Callable[[], bool]] = None) -> bool:
    if callable(rotate_api_key_fn) and rotate_api_key_fn():
        time.sleep(0.1)
        return True
    return False
