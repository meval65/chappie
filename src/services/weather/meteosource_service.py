import email.utils
import gzip
import json
import logging
import threading
import time
import urllib.parse
import urllib.request
from typing import Dict, Optional, Tuple

from src.config import METEOSOURCE_API_KEY, TIMEZONE, WEATHER_PLACE_ID

logger = logging.getLogger(__name__)

_METEOSOURCE_BASE_URL = "https://www.meteosource.com/api/v1/free"
_DEFAULT_WEATHER_TTL_SEC = 10 * 60.0
_MIN_WEATHER_TTL_SEC = 2 * 60.0
_MAX_WEATHER_TTL_SEC = 30 * 60.0


def _safe_float(value) -> Optional[float]:
    try:
        return float(value)
    except Exception:
        return None


def _parse_expires_header(value: str) -> float:
    text = str(value or "").strip()
    if not text:
        return 0.0
    try:
        dt = email.utils.parsedate_to_datetime(text)
    except Exception:
        return 0.0
    if dt is None:
        return 0.0
    try:
        return float(dt.timestamp())
    except Exception:
        return 0.0


def _normalize_location_label(location: Dict) -> str:
    parts = []
    for key in ("name", "adm_area1", "country"):
        value = str(location.get(key) or "").strip()
        if value and value not in parts:
            parts.append(value)
    return ", ".join(parts)


class MeteosourceWeatherService:
    def __init__(
        self,
        api_key: str = METEOSOURCE_API_KEY,
        default_place_id: str = WEATHER_PLACE_ID,
        timezone_name: str = TIMEZONE,
    ):
        self.api_key = str(api_key or "").strip()
        self.timezone_name = str(timezone_name or "").strip() or "Asia/Jakarta"
        self.default_place_id = str(default_place_id or "").strip()
        self._lock = threading.Lock()
        self._weather_cache: Dict[str, Tuple[float, str]] = {}

    def build_context(self) -> str:
        if not self.api_key:
            return ""

        location = self._resolve_default_location()
        if not location:
            return ""

        place_id = str(location.get("place_id") or "").strip()
        if not place_id:
            return ""

        now_ts = time.time()
        with self._lock:
            cached = self._weather_cache.get(place_id)
            if cached and now_ts < cached[0]:
                return cached[1]

        payload, expires_at = self._fetch_point_weather(place_id)
        if not payload:
            return ""

        context_text = self._build_weather_context(location, payload)
        if not context_text:
            return ""

        ttl_sec = _DEFAULT_WEATHER_TTL_SEC
        if expires_at > now_ts:
            ttl_sec = max(_MIN_WEATHER_TTL_SEC, min(_MAX_WEATHER_TTL_SEC, expires_at - now_ts))

        with self._lock:
            self._weather_cache[place_id] = (time.time() + ttl_sec, context_text)
        return context_text

    def _resolve_default_location(self) -> Optional[Dict]:
        if not self.default_place_id:
            return None
        return {
            "name": self.default_place_id,
            "place_id": self.default_place_id,
            "adm_area1": "",
            "country": "",
            "timezone": self.timezone_name,
        }

    def _fetch_point_weather(self, place_id: str) -> tuple[Optional[Dict], float]:
        try:
            payload, headers = self._request_json(
                "/point",
                {
                    "place_id": place_id,
                    "sections": "current",
                    "timezone": self.timezone_name,
                    "units": "metric",
                    "language": "en",
                    "key": self.api_key,
                },
            )
        except Exception as e:
            logger.warning("[WEATHER] Failed fetching weather for '%s': %s", place_id, e)
            return None, 0.0
        expires_at = _parse_expires_header(headers.get("Expires", ""))
        return payload if isinstance(payload, dict) else None, expires_at

    def _build_weather_context(self, location: Dict, payload: Dict) -> str:
        current = payload.get("current") if isinstance(payload.get("current"), dict) else {}
        if not current:
            return ""

        summary = str(current.get("summary") or "").strip()
        temperature = _safe_float(current.get("temperature"))
        cloud_cover = _safe_float(current.get("cloud_cover"))

        wind = current.get("wind") if isinstance(current.get("wind"), dict) else {}
        wind_speed = _safe_float(wind.get("speed"))
        wind_dir = str(wind.get("dir") or "").strip().upper()

        precipitation = current.get("precipitation") if isinstance(current.get("precipitation"), dict) else {}
        precip_total = _safe_float(precipitation.get("total"))
        precip_type = str(precipitation.get("type") or "").strip().lower()

        location_label = _normalize_location_label(location) or str(location.get("place_id") or "").strip()
        timezone_name = str(payload.get("timezone") or location.get("timezone") or self.timezone_name).strip()

        lines = [
            f"lokasi:{location_label}",
            f"timezone:({timezone_name}).",
        ]

        headline_bits = []
        if summary:
            headline_bits.append(summary)
        if temperature is not None:
            headline_bits.append(f"{temperature:.1f}°C")
        if headline_bits:
            lines.append(f"Cuaca saat ini di lokasi acuan bot: {', '.join(headline_bits)}.")

        detail_bits = []
        if wind_speed is not None:
            wind_text = f"angin {wind_speed:.1f} m/s"
            if wind_dir:
                wind_text += f" {wind_dir}"
            detail_bits.append(wind_text)
        if cloud_cover is not None:
            detail_bits.append(f"awan {cloud_cover:.0f}%")
        if precip_total is not None:
            precip_text = f"presipitasi {precip_total:.1f} mm"
            if precip_type and precip_type != "none":
                precip_text += f" ({precip_type})"
            detail_bits.append(precip_text)
        if detail_bits:
            lines.append("Detail cepat: " + ", ".join(detail_bits) + ".")
        return "\n".join(lines)

    def _request_json(self, path: str, params: Dict[str, str]) -> tuple[object, Dict[str, str]]:
        query = urllib.parse.urlencode(params)
        url = f"{_METEOSOURCE_BASE_URL}{path}?{query}"
        request = urllib.request.Request(
            url,
            headers={
                "Accept": "application/json",
                "Accept-Encoding": "gzip",
                "User-Agent": "Chappie/1.0",
            },
        )
        with urllib.request.urlopen(request, timeout=15) as response:
            body = response.read()
            if str(response.headers.get("Content-Encoding") or "").strip().lower() == "gzip":
                body = gzip.decompress(body)
            payload = json.loads(body.decode("utf-8"))
            return payload, dict(response.headers.items())
