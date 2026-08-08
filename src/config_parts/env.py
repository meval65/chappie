import logging
import os

from dotenv import load_dotenv

logger = logging.getLogger(__name__)

ENV_FILE = ".env"

_root = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
_ENV_PATH = os.path.join(_root, ENV_FILE)

load_dotenv(_ENV_PATH, override=True, encoding="utf-8-sig")
