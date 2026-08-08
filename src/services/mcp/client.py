import asyncio
import contextlib
import logging
import threading
import traceback
from typing import Any, Dict, List, Optional

from mcp import ClientSession
from mcp.client.sse import sse_client
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.client.streamable_http import streamable_http_client

from src.services.mcp.manager import MCPManager

logger = logging.getLogger(__name__)


class MCPEngine:
    _instance = None
    _lock = threading.Lock()

    def __new__(cls, *args, **kwargs):
        with cls._lock:
            if not cls._instance:
                cls._instance = super(MCPEngine, cls).__new__(cls)
                cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        self._initialized = True

        self.manager = MCPManager()
        self._state_lock = threading.RLock()
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._start_loop, daemon=True)
        self._thread.start()

        self._sessions: Dict[str, ClientSession] = {}
        self._tasks: Dict[str, asyncio.Task] = {}
        self._tools_cache: Dict[str, List[Dict[str, Any]]] = {}

        asyncio.run_coroutine_threadsafe(self._initialize_all_servers(), self._loop)

    def _start_loop(self):
        asyncio.set_event_loop(self._loop)
        self._loop.run_forever()

    async def _initialize_all_servers(self):
        servers = self.manager.get_servers()
        for name, cfg in servers.items():
            await self._spawn_server_task(name, cfg)

    async def _spawn_server_task(self, name: str, cfg: dict):
        """Create a dedicated task for one server (idempotent)."""
        with self._state_lock:
            if name in self._tasks and not self._tasks[name].done():
                return
        task = self._loop.create_task(
            self._run_server_task(name, cfg),
            name=f"mcp-{name}",
        )
        with self._state_lock:
            self._tasks[name] = task

    async def _open_http_transport(
        self, exit_stack: contextlib.AsyncExitStack, url: str, name: str
    ):
        """Try Streamable HTTP first (MCP 2025-03-26+), fall back to SSE on 4xx."""
        try:
            transport = await exit_stack.enter_async_context(streamable_http_client(url))
            read, write = transport[0], transport[1]
            logger.info(f"[MCP] '{name}' connected via Streamable HTTP")
            return read, write
        except Exception as e:
            err_str = str(e).lower()
            if any(code in err_str for code in ("405", "404", "method not allowed", "not found")):
                logger.warning(
                    f"[MCP] '{name}' Streamable HTTP rejected ({e}), retrying with SSE"
                )
                sse_transport = await exit_stack.enter_async_context(sse_client(url))
                read, write = sse_transport[0], sse_transport[1]
                logger.info(f"[MCP] '{name}' connected via SSE")
                return read, write
            raise

    async def _run_server_task(self, name: str, cfg: dict):
        """
        Long-lived task that owns the full connection lifecycle for one server.
        The AsyncExitStack (and any anyio cancel scopes inside it) is always
        entered AND exited within THIS task, avoiding the cross-task cancel scope error.
        """
        try:
            async with contextlib.AsyncExitStack() as exit_stack:
                if cfg.get("url"):
                    read, write = await self._open_http_transport(
                        exit_stack, cfg["url"], name
                    )
                else:
                    server_params = StdioServerParameters(
                        command=cfg.get("command", ""),
                        args=cfg.get("args", []),
                        env=cfg.get("env", None),
                    )
                    stdio_transport = await exit_stack.enter_async_context(
                        stdio_client(server_params)
                    )
                    read, write = stdio_transport[0], stdio_transport[1]

                session = await exit_stack.enter_async_context(ClientSession(read, write))
                await session.initialize()

                tools_response = await session.list_tools()
                tools_cache = [
                    {
                        "name": getattr(t, "name", ""),
                        "description": getattr(t, "description", ""),
                        "inputSchema": getattr(t, "inputSchema", {}),
                    }
                    for t in (getattr(tools_response, "tools", []) or [])
                ]

                with self._state_lock:
                    self._sessions[name] = session
                    self._tools_cache[name] = tools_cache
                logger.info(
                    f"[MCP] Connected: '{name}' ({len(tools_cache)} tools)"
                )

                await asyncio.get_running_loop().create_future()

        except asyncio.CancelledError:
            logger.info(f"[MCP] Server task cancelled: '{name}'")
        except Exception as e:
            logger.error(
                f"[MCP] Failed to connect to server '{name}': {e}\n{traceback.format_exc()}"
            )
        finally:
            with self._state_lock:
                self._sessions.pop(name, None)
                self._tools_cache.pop(name, None)
                self._tasks.pop(name, None)

    async def _cancel_server_task(self, name: str):
        """Cancel the server task and wait for it to finish cleanly."""
        with self._state_lock:
            task = self._tasks.get(name)
        if task is None or task.done():
            return
        task.cancel()
        try:
            await asyncio.wait_for(asyncio.shield(task), timeout=10.0)
        except (asyncio.CancelledError, asyncio.TimeoutError, Exception):
            pass

    def refresh_server(self, name: str):
        """Called synchronously to disconnect and reconnect a server."""
        async def _refresh():
            await self._cancel_server_task(name)
            self.manager.load_config()
            servers = self.manager.get_servers()
            if name in servers:
                await self._spawn_server_task(name, servers[name])

        asyncio.run_coroutine_threadsafe(_refresh(), self._loop)

    def get_all_tools(self) -> List[Dict[str, Any]]:
        """Returns cached tools from all connected servers."""
        all_tools = []
        with self._state_lock:
            snapshot = {
                srv: [dict(t) for t in tools]
                for srv, tools in self._tools_cache.items()
            }
        for srv_name, tools in snapshot.items():
            for t in tools:
                entry = dict(t)
                entry["original_name"] = t["name"]
                entry["server_name"] = srv_name
                entry["gemini_name"] = f"mcp_{srv_name}_{t['name']}".replace("-", "_")
                all_tools.append(entry)
        return all_tools

    def get_tool_by_gemini_name(self, gemini_name: str) -> Optional[Dict[str, str]]:
        """Looks up a tool by its gemini_name."""
        with self._state_lock:
            snapshot = {
                srv: [dict(t) for t in tools]
                for srv, tools in self._tools_cache.items()
            }
        for srv_name, tools in snapshot.items():
            for t in tools:
                if f"mcp_{srv_name}_{t['name']}".replace("-", "_") == gemini_name:
                    return {"server_name": srv_name, "original_name": t["name"]}
        return None

    def execute_tool(
        self, server_name: str, tool_name: str, arguments: Dict[str, Any]
    ) -> str:
        """Synchronously executes a tool via threadsafe asyncio."""
        async def _exec():
            with self._state_lock:
                session = self._sessions.get(server_name)
            if not session:
                return f"Error: MCP Server '{server_name}' is not connected."
            try:
                result = await session.call_tool(tool_name, arguments)
                content_parts = getattr(result, "content", []) or []
                is_error = getattr(result, "isError", False)
                texts = [
                    str(getattr(p, "text", ""))
                    for p in content_parts
                    if getattr(p, "type", "") == "text"
                ]
                output = "\n".join(texts) if texts else "Tool executed. No text response."
                return f"[TOOL ERROR] {output}" if is_error else output
            except Exception as e:
                return f"Error executing tool '{tool_name}' on '{server_name}': {e}"

        future = asyncio.run_coroutine_threadsafe(_exec(), self._loop)
        try:
            return future.result(timeout=60.0)
        except Exception as e:
            logger.error(f"[MCP] Timeout or error executing {tool_name}: {e}")
            return f"Error: Tool execution timed out or failed: {e}"


mcp_engine = MCPEngine()
