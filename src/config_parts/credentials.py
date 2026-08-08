import os


_keys_str = os.getenv("GOOGLE_API_KEY", "")
GOOGLE_API_KEYS = [k.strip() for k in _keys_str.split(",") if k.strip()]
GOOGLE_API_KEY = GOOGLE_API_KEYS[0] if GOOGLE_API_KEYS else None

ADMIN_DISCORD_ID = os.getenv("ADMIN_DISCORD_ID", "").strip()

METEOSOURCE_API_KEY = os.getenv("METEOSOURCE_API_KEY", "").strip()
WEATHER_PLACE_ID = os.getenv("WEATHER_PLACE_ID", "").strip()

TIMEZONE = os.getenv("TIMEZONE", "Asia/Jakarta")
BOT_DISPLAY_NAME = (os.getenv("BOT_NAME", "Chappie")).strip()

ROUTER_BASE_URL = os.getenv("ROUTER_BASE_URL", "").strip()
ROUTER_API_KEY = os.getenv("ROUTER_API_KEY", "").strip()