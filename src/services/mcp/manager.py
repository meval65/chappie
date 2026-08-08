import os
import json
import logging
import threading
from typing import Dict, Any, List

from src.config import STORAGE_DIR

logger = logging.getLogger(__name__)

class MCPManager:
    """Manages MCP Server configurations and lifecycle."""
    def __init__(self, config_path: str = None):
        self.config_path = config_path or os.path.join(STORAGE_DIR, "mcp_servers.json")
        self._lock = threading.RLock()
        self._servers_cache: Dict[str, Any] = {}
        self.load_config()

    def load_config(self) -> Dict[str, Any]:
        with self._lock:
            if not os.path.exists(self.config_path):
                self._servers_cache = {}
                return self._servers_cache
            try:
                with open(self.config_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    self._servers_cache = data.get("mcpServers", {})
            except Exception as e:
                logger.error(f"[MCP] Failed to load config: {e}")
                self._servers_cache = {}
            return self._servers_cache

    def save_config(self):
        with self._lock:
            try:
                os.makedirs(os.path.dirname(self.config_path), exist_ok=True)
                with open(self.config_path, "w", encoding="utf-8") as f:
                    json.dump({"mcpServers": self._servers_cache}, f, indent=4)
            except Exception as e:
                logger.error(f"[MCP] Failed to save config: {e}")

    def add_server(self, name: str, command: str = "", args: List[str] = None, env: Dict[str, str] = None, url: str = "") -> bool:
        if not name or (not command and not url):
            return False
        with self._lock:
            self._servers_cache[name] = {
                "command": command or "",
                "args": args or [],
                "env": env or {},
                "url": url or ""
            }
        self.save_config()
        return True

    def remove_server(self, name: str) -> bool:
        with self._lock:
            if name in self._servers_cache:
                del self._servers_cache[name]
                self.save_config()
                return True
            return False

    def get_servers(self) -> Dict[str, Any]:
        return dict(self._servers_cache)
