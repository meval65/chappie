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
            "Membaca isi berkas text/kode (seperti .py, .js, .json, .yaml, .log) atau mengumpankan berkas media native (seperti .png, .jpg, .webp) ke model. "
            "Gunakan start_line dan end_line secara spesifik untuk berkas besar agar menghemat kapasitas token. Wajib dipanggil sebelum menganalisis isi berkas."
        ),
        parameters=_object_schema(
            properties={
                "file_path": _string_schema("Path absolut berkas atau relatif terhadap working directory saat ini."),
                "start_line": _integer_schema("Baris awal pembacaan (1-indexed). Gunakan ini untuk partial read berkas besar.", minimum=1),
                "end_line": _integer_schema("Baris akhir inklusif pembacaan (1-indexed). Gunakan ini untuk partial read berkas besar.", minimum=1),
            },
            required=["file_path"],
        ),
    ),
    "terminal": types.FunctionDeclaration(
        name="terminal",
        description=(
            "Menjalankan perintah shell/CLI pada sistem operasi host lokal (seperti git, python, pip, ls, run tests, dll.). "
            "Gunakan untuk interaksi sistem, navigasi direktori, instalasi package, dan eksekusi skrip."
        ),
        parameters=_object_schema(
            properties={
                "command": _string_schema("Perintah shell yang akan dieksekusi."),
                "timeout_sec": _integer_schema("Batas waktu eksekusi dalam detik (default 45, maksimal 300).", minimum=1, maximum=300),
                "cwd": _string_schema("Working directory opsional untuk perintah ini (relatif atau absolut)."),
            },
            required=["command"],
        ),
    ),
    "send_files": types.FunctionDeclaration(
        name="send_files",
        description="Mengirim berkas fisik dari komputer host ke pengguna di Discord. Gunakan hanya jika pengguna secara eksplisit meminta pengiriman berkas atau jika Anda selesai memodifikasi/membuat berkas untuk mereka.",
        parameters=_object_schema(
            properties={"file_paths": _string_array_schema("Daftar path berkas di host yang ingin dikirim ke user.")},
            required=["file_paths"],
        ),
    ),
    "manage_mcp_servers": types.FunctionDeclaration(
        name="manage_mcp_servers",
        description="Mengelola plugin eksternal Model Context Protocol (MCP) dengan mendaftarkan (add), menghapus (remove), merestart, atau melihat daftar server MCP.",
        parameters=_object_schema(
            properties={
                "action": _string_schema("Aksi pengelolaan MCP.", enum=["add", "remove", "list", "restart"]),
                "payload": _string_schema("JSON konfigurasi server MCP (wajib berisi 'name' dan salah satu dari 'command' atau 'url' untuk aksi add)."),
            },
            required=["action"],
        ),
    ),
    "write_file": types.FunctionDeclaration(
        name="write_file",
        description=(
            "Menulis atau menambahkan konten text ke sebuah berkas di workspace. "
            "Gunakan mode 'overwrite' untuk mengganti seluruh isi berkas, atau 'append' untuk menambahkan ke akhir berkas. "
            "Path relatif diselesaikan terhadap direktori workspace terminal. Gunakan ini untuk menulis ke note.md atau berkas text lainnya."
        ),
        parameters=_object_schema(
            properties={
                "file_path": _string_schema("Path berkas tujuan (relatif terhadap workspace atau absolut)."),
                "content": _string_schema("Konten text yang akan ditulis ke berkas."),
                "mode": _string_schema("Mode penulisan: 'overwrite' (default) mengganti seluruh isi, 'append' menambahkan ke akhir.", enum=["overwrite", "append"]),
            },
            required=["file_path", "content"],
        ),
    ),
    "Ellen": types.FunctionDeclaration(
        name="Ellen",
        description=(
            "Ellen adalah sub-agent yang menjadi assistant pribadi kamu yang memiliki kemampuan reasoning lebih tinggi dan akses ke database internal, kamu bisa memintanya untuk mengerjakan sesuatu atau mencari tau sesuatu, Ellen memiliki banyak worker yang bekerja di domain spesifik untuk tugas spesifik."
        ),
        parameters=_object_schema(
            properties={
                "input": _string_schema("perintah yang akan di lakukan oleh ellen bisa berupa pertanyaan atau perintah, isi dengan instruksi yang jelas, singkat dan tidak ambigu")
            },
            required=["input"],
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
