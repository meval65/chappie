from __future__ import annotations

import inspect
import json
import logging
import os
from typing import Any, Callable, Dict, List, Optional

from google.genai import types
from src.services.agent.internal_tags import INTERNAL_NOTE, block

logger = logging.getLogger(__name__)

def build_tool_history_entry(name: str, args: Any, output: Any) -> Dict[str, str]:
    clean_name = str(name or "").strip()
    clean_args = _format_tool_args(args)
    clean_output = " ".join(str(output or "").split()).strip()
    if len(clean_output) > 240:
        clean_output = clean_output[:237].rstrip() + "..."
    return {
        "name": clean_name,
        "args": clean_args,
        "output": clean_output,
    }


def build_tool_history_note(history: List[Dict[str, str]], max_items: int = 8) -> str:
    entries = [item for item in (history or []) if isinstance(item, dict) and str(item.get("name") or "").strip()]
    if not entries:
        return ""
    selected = entries[-max(1, int(max_items or 1)) :]
    lines = ["Riwayat tool pada request ini."]
    for idx, item in enumerate(selected, start=1):
        line = f"{idx}. {str(item.get('name') or '').strip()}"
        args_text = str(item.get("args") or "").strip()
        output_text = str(item.get("output") or "").strip()
        if args_text:
            line += f" | args={args_text}"
        if output_text:
            line += f" | output={output_text}"
        lines.append(line)
    return block(INTERNAL_NOTE, lines, attrs={"type": "tool_history_request"})

def _format_tool_args(args: Any) -> str:
    if isinstance(args, dict):
        normalized = {}
        for key, value in args.items():
            if isinstance(value, str):
                normalized[str(key)] = " ".join(value.split()).strip()
            elif isinstance(value, list):
                normalized[str(key)] = [str(item) for item in value[:5]]
            else:
                normalized[str(key)] = value
        try:
            text = json.dumps(normalized, ensure_ascii=False, separators=(",", ":"))
        except Exception:
            text = str(normalized)
    else:
        text = str(args or "").strip()
    if len(text) > 240:
        return text[:237].rstrip() + "..."
    return text




def build_tool_registry(tools: Optional[list]) -> Dict[str, Callable]:
    registry: Dict[str, Callable] = {}
    for fn in (tools or []):
        name = str(getattr(fn, "__name__", "") or "").strip()
        if name:
            registry[name] = fn
            registry[name.lower()] = fn
    return registry


def sanitize_tool_kwargs(fn: Callable, raw_args: Optional[dict]) -> dict:
    args = raw_args if isinstance(raw_args, dict) else {}
    try:
        sig = inspect.signature(fn)
    except Exception:
        return args

    if any(param.kind == inspect.Parameter.VAR_KEYWORD for param in sig.parameters.values()):
        return args

    allowed = {
        param.name
        for param in sig.parameters.values()
        if param.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    }
    return {k: v for k, v in args.items() if k in allowed}


def run_single_tool(tool_registry: dict, name: str, args: Optional[dict]) -> str:
    if name.startswith("mcp_"):
        try:
            from src.services.mcp.client import mcp_engine

            target = mcp_engine.get_tool_by_gemini_name(name)
            if target:
                return mcp_engine.execute_tool(target["server_name"], target["original_name"], args or {})
            return f"[TOOL_ERROR {name}] MCP Tool tidak ditemukan."
        except Exception as e:
            return f"[TOOL_ERROR {name}] Failed executing MCP tool: {e}"

    fn = tool_registry.get(name) or tool_registry.get(name.lower())
    if fn is None:
        for k, v in tool_registry.items():
            if k.lower() == name.lower():
                fn = v
                break
    if fn is None:
        return f"[TOOL_ERROR {name}] Tool tidak ditemukan."
    try:
        kwargs = sanitize_tool_kwargs(fn, args)
        result = fn(**kwargs)
        return str(result) if result is not None else ""
    except Exception as e:
        logger.error("[TOOL %s] Execution failed: %s", name, e)
        return f"[TOOL_ERROR {name}] {e}"


def execute_tool_calls(
    tool_registry: dict,
    function_calls: List[types.FunctionCall],
) -> List[dict]:
    prepared = []
    for function_call in function_calls:
        name = str(getattr(function_call, "name", "") or "").strip()
        if name:
            prepared.append({"name": name, "args": getattr(function_call, "args", None)})

    results: List[dict] = []
    for item in prepared:
        results.append(
            {
                "name": item["name"],
                "output": run_single_tool(tool_registry, item["name"], item["args"]),
                "parallel": False,
            }
        )
    return results
