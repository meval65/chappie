import logging
from typing import Dict, List, Optional

from google.genai import types

logger = logging.getLogger(__name__)

NON_BUDGETED_TOOL_NAMES = frozenset()


def _string_schema(description: str = "", enum: Optional[List[str]] = None) -> types.Schema:
    kwargs = {
        "type": types.Type.STRING,
        "nullable": False,
    }
    if description:
        kwargs["description"] = description
    if enum:
        kwargs["enum"] = list(enum)
    return types.Schema(**kwargs)


def _integer_schema(description: str = "", minimum: Optional[int] = None, maximum: Optional[int] = None) -> types.Schema:
    kwargs = {
        "type": types.Type.INTEGER,
        "nullable": False,
    }
    if description:
        kwargs["description"] = description
    if minimum is not None:
        kwargs["minimum"] = minimum
    if maximum is not None:
        kwargs["maximum"] = maximum
    return types.Schema(**kwargs)


def _string_array_schema(description: str = "") -> types.Schema:
    kwargs = {
        "type": types.Type.ARRAY,
        "items": types.Schema(type=types.Type.STRING, nullable=False),
        "nullable": False,
    }
    if description:
        kwargs["description"] = description
    return types.Schema(**kwargs)


def _boolean_schema(description: str = "") -> types.Schema:
    kwargs = {
        "type": types.Type.BOOLEAN,
        "nullable": False,
    }
    if description:
        kwargs["description"] = description
    return types.Schema(**kwargs)


def _object_schema(properties: Dict[str, types.Schema], required: Optional[List[str]] = None, description: str = "") -> types.Schema:
    kwargs = {
        "type": types.Type.OBJECT,
        "properties": properties,
        "nullable": False,
    }
    if required:
        kwargs["required"] = list(required)
    if description:
        kwargs["description"] = description
    return types.Schema(**kwargs)


def _convert_json_schema_to_gemini(schema: dict) -> types.Schema:
    if not schema:
        return types.Schema(type=types.Type.OBJECT, properties={})

    def _map_type(type_input) -> types.Type:
        if isinstance(type_input, list):
            type_str = next((str(t).lower() for t in type_input if str(t).lower() != "null"), "string")
        else:
            type_str = str(type_input).lower()
        
        if type_str == "object":
            return types.Type.OBJECT
        if type_str == "array":
            return types.Type.ARRAY
        if type_str in {"string", "enum"}:
            return types.Type.STRING
        if type_str == "integer":
            return types.Type.INTEGER
        if type_str == "number":
            return types.Type.NUMBER
        if type_str == "boolean":
            return types.Type.BOOLEAN
        return types.Type.STRING

    def _convert(curr: dict) -> types.Schema:
        kwargs = {"type": _map_type(curr.get("type", "string"))}
        if curr.get("description"):
            kwargs["description"] = curr["description"]
        if curr.get("enum"):
            kwargs["enum"] = list(curr["enum"])
        if isinstance(curr.get("items"), dict):
            kwargs["items"] = _convert(curr["items"])
        if isinstance(curr.get("properties"), dict):
            kwargs["properties"] = {key: _convert(value) for key, value in curr["properties"].items()}
        if isinstance(curr.get("required"), list):
            kwargs["required"] = list(curr["required"])
        return types.Schema(**kwargs)

    return _convert(schema)


_FUNCTION_DECLARATION_MAP: Dict[str, types.FunctionDeclaration] = {
    "read_file": types.FunctionDeclaration(
        name="read_file",
        description=(
            "Reads the content of text/code files (e.g., .py, .js, .json, .yaml, .log) or passes media files (e.g., .png, .jpg, .webp) to the model for visual analysis. "
            "Must be called before analyzing, modifying, or discussing file contents. "
            "For large files, use start_line and end_line to read only the relevant parts and save tokens."
        ),
        parameters=_object_schema(
            properties={
                "file_path": _string_schema("Absolute file path or relative to the current working directory."),
                "start_line": _integer_schema("Starting line for reading (1-indexed). Combine with end_line to read a specific range in large files.", minimum=1),
                "end_line": _integer_schema("Ending line for reading, inclusive (1-indexed). Combine with start_line to read a specific range in large files.", minimum=1),
            },
            required=["file_path"],
        ),
    ),
    "terminal": types.FunctionDeclaration(
        name="terminal",
        description=(
            "Executes shell/CLI commands on the local host operating system (e.g., git, python, pip, ls, pytest, etc.). "
            "Use for system operations such as package installation, script execution, directory structure viewing, or running tests. "
            "Use the cwd parameter to specify the working directory instead of relying on cd commands."
        ),
        parameters=_object_schema(
            properties={
                "command": _string_schema("Shell command to be executed."),
                "timeout_sec": _integer_schema("Execution timeout in seconds (maximum 300). Increase for long-running commands like installation or builds.", minimum=1, maximum=300),
                "cwd": _string_schema("Working directory for this command (relative or absolute). Use this instead of cd commands."),
            },
            required=["command"],
        ),
    ),
    "send_files": types.FunctionDeclaration(
        name="send_files",
        description="Sends physical files from the host computer to the user on Discord. Use only if the user explicitly requests file delivery or if you have finished modifying/creating files for them.",
        parameters=_object_schema(
            properties={"file_paths": _string_array_schema("List of file paths on the host to send to the user.")},
            required=["file_paths"],
        ),
    ),
    "manage_mcp_servers": types.FunctionDeclaration(
        name="manage_mcp_servers",
        description=(
            "Manages MCP (Model Context Protocol) servers — external plugins that extend the model's capabilities. "
            "Use 'list' to view active servers, 'add' to register a new server, "
            "'remove' to unregister one, and 'restart' to reload a misbehaving server. "
            "Call this tool when the user asks to add, remove, or inspect external plugins or tools."
        ),
        parameters=_object_schema(
            properties={
                "action": _string_schema("The action to perform.", enum=["add", "remove", "list", "restart"]),
                "payload": _string_schema("JSON string of the server configuration (required for 'add'). Must include 'name' and either 'command' (for stdio) or 'url' (for SSE/HTTP). Not required for 'list', 'remove', or 'restart'."),
            },
            required=["action"],
        ),
    ),
    "write_file": types.FunctionDeclaration(
        name="write_file",
        description=(
            "Writes or appends text content to a file. "
            "Use mode 'overwrite' to create a new file or replace its entire contents, "
            "or 'append' to add content to the end of an existing file. "
            "Relative paths are resolved against the workspace directory."
        ),
        parameters=_object_schema(
            properties={
                "file_path": _string_schema("Destination file path (relative to the workspace or absolute)."),
                "content": _string_schema("Text content to write to the file."),
                "mode": _string_schema("Write mode: 'overwrite' (default) replaces all content or creates the file, 'append' adds content to the end of an existing file.", enum=["overwrite", "append"]),
            },
            required=["file_path", "content"],
        ),
    ),
    "memory_worker": types.FunctionDeclaration(
        name="memory_worker",
        description=(
            "Stores, retrieves, or manages long-term memory about the user, their preferences, important facts, or context from previous conversations. "
            "Use to persist information that should be retained across sessions (e.g. name, preferences, habits, active projects). "
            "Also use to look up previously stored information before answering questions that require historical context."
        ),
        parameters=_object_schema(
            properties={
                "input": _string_schema("A clear natural-language instruction for the Memory Worker. Examples: 'Save that the user prefers concise answers', 'Find the user\\'s language preference', 'Delete memory about project X'.")
            },
            required=["input"],
        ),
    ),
    "web_search": types.FunctionDeclaration(
        name="web_search",
        description=(
            "Searches for up-to-date information, news, documentation, or references on the internet in real time. "
            "Use when the model's knowledge may be outdated or when the user needs current data. "
            "Not needed for general questions already covered by the model's training knowledge."
        ),
        parameters=_object_schema(
            properties={
                "query": _string_schema("Keywords or a question to search for on the web. Use specific queries for more relevant results."),
                "search_depth": _string_schema("Search depth: 'basic' for fast results, 'advanced' for a more thorough analysis with richer context.", enum=["basic", "advanced"]),
                "max_results": _integer_schema("Maximum number of results to return (range 1-10).", minimum=1, maximum=10),
                "include_images": _boolean_schema("Set to True if the search requires visual references. Images found will be available for the model to analyze."),
            },
            required=["query"],
        ),
    ),
}


def build_function_declaration_tools(tools: Optional[list]) -> List[types.Tool]:
    declarations: List[types.FunctionDeclaration] = []
    for fn in (tools or []):
        name = str(getattr(fn, "__name__", "") or "").strip()
        if not name:
            continue
        declaration = _FUNCTION_DECLARATION_MAP.get(name) or _FUNCTION_DECLARATION_MAP.get(name.lower())
        if declaration is None:
            for k, v in _FUNCTION_DECLARATION_MAP.items():
                if k.lower() == name.lower():
                    declaration = v
                    break
        if declaration is None:
            logger.warning("[TOOLS] Missing manual declaration for tool '%s'", name)
            continue
        declarations.append(declaration)

    try:
        from src.services.mcp.client import mcp_engine

        for tool in mcp_engine.get_all_tools():
            try:
                declarations.append(
                    types.FunctionDeclaration(
                        name=tool["gemini_name"],
                        description=tool.get("description", f"Tool {tool['gemini_name']}"),
                        parameters=_convert_json_schema_to_gemini(tool.get("inputSchema", {})),
                    )
                )
            except Exception as e:
                logger.error("[TOOLS] Failed converting schema for %s: %s", tool.get("gemini_name"), e)
    except Exception as e:
        logger.error("[TOOLS] Failed integrating MCP schemas: %s", e)

    return [types.Tool(function_declarations=declarations)] if declarations else []
