import json
import logging
import os
from typing import List

from src.services.agent.generation_ops import preserve_tool_call_local

from src.config import (
    OUTBOUND_FILE_MAX_BYTES,
    OUTBOUND_FILE_MAX_ITEMS,
    TERMINAL_TOOL_MAX_OUTPUT_CHARS,
    TERMINAL_TIMEOUT_DEFAULT,
    TERMINAL_TIMEOUT_MAX,
)
from src.services.media.native import classify_media, is_native_media, native_inline_limit_bytes

_READ_FILE_MAX_BYTES = 256 * 1024
_NATIVE_MEDIA_MAX_COUNT = 6
_READ_FILE_TEXT_EXTENSIONS = {
    ".txt", ".md", ".py", ".js", ".ts", ".jsx", ".tsx",
    ".json", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".env",
    ".sh", ".bash", ".zsh", ".bat", ".ps1", ".cmd",
    ".c", ".h", ".cpp", ".hpp", ".rs", ".go", ".java", ".cs",
    ".rb", ".php", ".swift", ".kt", ".scala", ".r",
    ".html", ".css", ".xml", ".svg", ".csv", ".log",
    ".ino", ".hex", ".sql", ".vue", ".svelte",
    ".dockerfile", ".gitignore", ".gitattributes", ".editorconfig",
    ".lock", ".conf",
}
_READ_FILE_TEXT_FILENAMES = {"dockerfile", ".gitignore", ".gitattributes", ".editorconfig"}
_EXT_TO_LANG = {
    ".py": "python", ".js": "javascript", ".ts": "typescript",
    ".jsx": "jsx", ".tsx": "tsx", ".json": "json",
    ".yaml": "yaml", ".yml": "yaml", ".toml": "toml",
    ".md": "markdown", ".html": "html", ".css": "css",
    ".xml": "xml", ".svg": "xml", ".sh": "bash", ".bash": "bash", ".zsh": "bash",
    ".bat": "batch", ".ps1": "powershell",
    ".c": "c", ".h": "c", ".cpp": "cpp", ".hpp": "cpp",
    ".rs": "rust", ".go": "go", ".java": "java", ".cs": "csharp",
    ".rb": "ruby", ".php": "php", ".swift": "swift",
    ".kt": "kotlin", ".scala": "scala", ".r": "r",
    ".sql": "sql", ".vue": "vue", ".svelte": "svelte", ".ino": "cpp",
}
logger = logging.getLogger(__name__)



def _stage_native_media_for_model(handler, file_path: str, max_bytes: int = 0) -> str:
    raw_path = str(file_path or "").strip()
    if not raw_path or not os.path.isfile(raw_path):
        return "Gagal membaca file: file tidak ditemukan."

    media = classify_media(raw_path)
    kind = str(media.get("kind") or "").strip().lower()
    mime_type = str(media.get("mime_type") or "").strip().lower()
    if not is_native_media(kind, mime_type):
        return f"Gagal membaca file: tipe MIME '{mime_type}' tidak didukung sebagai media native."

    limit = int(max_bytes or native_inline_limit_bytes(mime_type))
    resolved = handler.terminal_service.resolve_file_for_discord(raw_path, max_bytes=limit)
    if not isinstance(resolved, dict) or not resolved.get("ok"):
        reason = resolved.get("error") if isinstance(resolved, dict) else "resolve gagal"
        return f"Gagal menyiapkan media native: {reason}"

    local_path = str(resolved.get("path") or "").strip()
    if not local_path or not os.path.isfile(local_path):
        return "Gagal menyiapkan media native: file hasil copy tidak ditemukan."

    staged = getattr(handler._tool_call_local, "native_media_inputs", None)
    if not isinstance(staged, list):
        staged = []
    if len(staged) >= _NATIVE_MEDIA_MAX_COUNT:
        return f"Gagal menyiapkan media native: batas maksimal {_NATIVE_MEDIA_MAX_COUNT} media per request telah tercapai."

    with open(local_path, "rb") as f:
        data = f.read()
    if not data:
        return "Gagal menyiapkan media native: file kosong."

    staged.append(
        {
            "data": data,
            "mime_type": mime_type,
            "kind": kind,
            "path": local_path,
            "ai_workspace_path": str(resolved.get("ai_workspace_path") or "").strip(),
        }
    )
    handler._tool_call_local.native_media_inputs = staged
    if local_path != raw_path:
        try:
            os.remove(local_path)
        except Exception:
            pass
    filename = str(resolved.get("filename") or os.path.basename(raw_path)).strip()
    size_str = _format_file_size(os.path.getsize(raw_path))
    return f"Media '{filename}' ({kind}, {mime_type}, {size_str}) siap dianalisis native oleh model. Lanjutkan dengan analisis isi media."


def _format_file_size(size: int) -> str:
    if size < 1024:
        return f"{size} B"
    elif size < 1024 * 1024:
        return f"{size / 1024:.1f} KB"
    elif size < 1024 * 1024 * 1024:
        return f"{size / (1024 * 1024):.1f} MB"
    return f"{size / (1024 * 1024 * 1024):.1f} GB"


def _record_called_tool(handler, name: str):
    called_tools = getattr(handler._tool_call_local, "called_tools", None)
    if isinstance(called_tools, set):
        called_tools.add(name)


def build_python_tools(handler) -> list:
    def _resolve_outbound_file_item(raw_path: str):
        raw = str(raw_path or "").strip()
        if not raw:
            return None, "file_path kosong"
        default_cwd = str(getattr(handler._tool_call_local, "last_terminal_cwd", "") or "").strip()
        resolved = handler.terminal_service.resolve_file_for_discord(
            raw,
            max_bytes=OUTBOUND_FILE_MAX_BYTES,
            default_cwd=default_cwd,
        )
        if not isinstance(resolved, dict) or not resolved.get("ok"):
            reason = resolved.get("error") if isinstance(resolved, dict) else "resolve gagal"
            return None, reason
        candidate = str(resolved.get("path") or "").strip()
        return {
            "path": candidate,
            "filename": str(resolved.get("filename") or os.path.basename(candidate)).strip() or os.path.basename(candidate),
            "caption": "",
            "cleanup_after_send": bool(resolved.get("cleanup")),
            "ai_workspace_path": str(resolved.get("ai_workspace_path") or "").strip(),
            "mime_type": str(resolved.get("mime_type") or "").strip().lower(),
            "media_kind": str(resolved.get("media_kind") or "").strip().lower(),
        }, ""


    def terminal(command: str, timeout_sec: int = TERMINAL_TIMEOUT_DEFAULT, cwd: str = "") -> str:
        _record_called_tool(handler, "terminal")
        try:
            sandbox_ok, sandbox_reason = handler.terminal_service.get_sandbox_status()
            cmd = str(command or "").strip()
            if not sandbox_ok:
                return f"Tool terminal ditolak: {sandbox_reason}"
            if not cmd:
                return "Gagal menjalankan command: command kosong."
            timeout = max(1, min(TERMINAL_TIMEOUT_MAX, int(timeout_sec or TERMINAL_TIMEOUT_DEFAULT)))
            bridge = getattr(handler._tool_call_local, "request_bridge", None)
            def is_cancelled_fn():
                return bool(bridge and getattr(bridge, "is_cancelled", False))
            effective_cwd = str(cwd or "").strip()
            if not effective_cwd:
                effective_cwd = str(getattr(handler._tool_call_local, "last_terminal_cwd", "") or "").strip()
                if not effective_cwd and hasattr(handler, "session_manager"):
                    effective_cwd = handler.session_manager.get_active_cwd()

            exec_result = handler.terminal_service.execute(
                command=cmd,
                timeout_sec=timeout,
                cwd=effective_cwd,
                source="ai",
                output_limit_chars=TERMINAL_TOOL_MAX_OUTPUT_CHARS,
                is_cancelled_fn=is_cancelled_fn,
            )
            new_cwd = str(exec_result.get("cwd") or "").strip()
            handler._tool_call_local.last_terminal_cwd = new_cwd
            if new_cwd and hasattr(handler, "session_manager"):
                handler.session_manager.set_active_cwd(new_cwd)
            run_id = str(exec_result.get("id") or "")
            exit_code = exec_result.get("exit_code")
            timed_out = bool(exec_result.get("timed_out"))
            output = str(exec_result.get("output") or "").strip()
            err = str(exec_result.get("error") or "").strip()
            if exit_code is None and err and not timed_out:
                return f"Gagal menjalankan command terminal: {err}"
            if timed_out:
                return f"Terminal timeout. id={run_id}, duration_ms={exec_result.get('duration_ms')}, cwd={exec_result.get('cwd')}\n" + (output or err or "Tidak ada output.")
            if exit_code == 0:
                return f"Terminal success. id={run_id}, exit=0, duration_ms={exec_result.get('duration_ms')}, cwd={exec_result.get('cwd')}\n" + (output or "(tanpa output)")
            return f"Terminal failed. id={run_id}, exit={exit_code}, duration_ms={exec_result.get('duration_ms')}, cwd={exec_result.get('cwd')}\n" + (output or err or "Tidak ada output error.")
        except Exception as e:
            logger.error("[TOOL terminal] Failed: %s", e)
            return f"Gagal menjalankan command terminal: {e}"

    def send_files(file_paths: List[str]) -> str:
        _record_called_tool(handler, "send_files")
        try:
            sandbox_ok, sandbox_reason = handler.terminal_service.get_sandbox_status()
            if not sandbox_ok:
                return f"Gagal kirim file: {sandbox_reason}"
            if not isinstance(file_paths, list) or not file_paths:
                return "Gagal kirim file: `file_paths` wajib berupa list dan tidak boleh kosong."

            staged_items = []
            failures = []
            for idx, raw_path in enumerate(file_paths, start=1):
                if idx > OUTBOUND_FILE_MAX_ITEMS:
                    failures.append(f"{idx}:dilewati karena batas maksimal {OUTBOUND_FILE_MAX_ITEMS} file per request")
                    continue
                item, reason = _resolve_outbound_file_item(raw_path)
                if item:
                    staged_items.append(item)
                else:
                    failures.append(f"{idx}:{reason}")

            if not staged_items:
                detail = "; ".join(failures[:3]).strip()
                return "Gagal kirim file: tidak ada file valid yang bisa di-stage." + (f" Detail: {detail}" if detail else "")

            staged_count = int(handler.stage_outbound_files(staged_items[:OUTBOUND_FILE_MAX_ITEMS]) or 0)
            if staged_count <= 0:
                detail = "; ".join(failures[:3]).strip()
                return "Gagal kirim file: antrean outbound file penuh atau semua file ditolak." + (f" Detail: {detail}" if detail else "")

            staged_effective = staged_items[:staged_count]
            names = ", ".join(str(item.get("filename") or "").strip() for item in staged_effective if item.get("filename"))
            response = f"{len(staged_effective)} file siap dikirim ke user"
            if names:
                response += f": {names}"
            if failures:
                response += f". Sebagian gagal di-resolve ({'; '.join(failures[:3])})"
            return response + "."
        except Exception as e:
            logger.error("[TOOL send_files] Failed: %s", e)
            return f"Gagal kirim file: {e}"

    def read_file(file_path: str, start_line: int = 0, end_line: int = 0) -> str:
        _record_called_tool(handler, "read_file")
        try:
            raw = str(file_path or "").strip()
            if not raw:
                return "Gagal membaca file: file_path kosong."

            default_cwd = str(getattr(handler._tool_call_local, "last_terminal_cwd", "") or "").strip()
            if os.path.isabs(raw):
                resolved_path = os.path.normpath(raw)
            elif default_cwd:
                resolved_path = os.path.normpath(os.path.join(default_cwd, raw))
            else:
                resolved_path = os.path.normpath(os.path.join(handler.terminal_service.workspace_dir, raw))

            if not os.path.isfile(resolved_path):
                return f"Gagal membaca file: tidak ditemukan di '{resolved_path}'."

            ext = os.path.splitext(resolved_path)[1].lower()
            filename = os.path.basename(resolved_path).lower()
            media = classify_media(resolved_path)
            if bool(media.get("native")) and is_native_media(str(media.get("kind") or ""), str(media.get("mime_type") or "")):
                return _stage_native_media_for_model(
                    handler,
                    resolved_path,
                    max_bytes=native_inline_limit_bytes(str(media.get("mime_type") or "")),
                )

            if ext not in _READ_FILE_TEXT_EXTENSIONS and filename not in _READ_FILE_TEXT_FILENAMES:
                return f"Gagal membaca file: ekstensi '{ext}' tidak didukung sebagai text dan bukan media native Gemini."

            size = os.path.getsize(resolved_path)
            if size == 0:
                return f"File '{os.path.basename(resolved_path)}' kosong (0 bytes)."
            s_line = int(start_line or 0)
            e_line = int(end_line or 0)
            has_partial_range = s_line > 0 or e_line > 0
            if size > _READ_FILE_MAX_BYTES and not has_partial_range:
                return (
                    f"Gagal membaca file: ukuran {_format_file_size(size)} melebihi batas "
                    f"{_READ_FILE_MAX_BYTES // 1024} KB. "
                    f"Gunakan start_line/end_line untuk membaca sebagian, atau terminal untuk partial read."
                )

            if has_partial_range:
                for enc in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
                    try:
                        selected_lines = []
                        total_lines = 0
                        with open(resolved_path, "r", encoding=enc, newline="") as f:
                            for line_no, line in enumerate(f, start=1):
                                total_lines = line_no
                                if (s_line <= 0 or line_no >= s_line) and (e_line <= 0 or line_no <= e_line):
                                    selected_lines.append(line)
                        s_idx = max(0, s_line - 1) if s_line > 0 else 0
                        e_idx = min(total_lines, e_line) if e_line > 0 else total_lines
                        content = "".join(selected_lines)
                        metadata = (
                            f"  [{_format_file_size(size)}, {total_lines} baris, encoding={enc}"
                            f" | baris {s_idx + 1}-{e_idx} dari {total_lines}]"
                        )
                        lang = _EXT_TO_LANG.get(ext, "")
                        return f"Isi file '{resolved_path}':\n{metadata}\n```{lang}\n{content}\n```"
                    except UnicodeDecodeError:
                        continue
                return "Gagal membaca file: encoding file tidak didukung untuk pembacaan parsial."

            with open(resolved_path, "rb") as f:
                raw_data = f.read()

            encoding_used = "utf-8"
            content = None
            for enc in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
                try:
                    content = raw_data.decode(enc)
                    encoding_used = enc
                    break
                except UnicodeDecodeError:
                    continue
            if content is None:
                content = raw_data.decode("ascii", errors="ignore")
                encoding_used = "ascii (lossy)"

            all_lines = content.splitlines(keepends=True)
            total_lines = len(all_lines)
            lang = _EXT_TO_LANG.get(ext, "")
            metadata = f"  [{_format_file_size(size)}, {total_lines} baris, encoding={encoding_used}]"
            return f"Isi file '{resolved_path}':\n{metadata}\n```{lang}\n{content}\n```"

        except Exception as e:
            logger.error("[TOOL read_file] Failed: %s", e)
            return f"Gagal membaca file: {e}"

    def manage_mcp_servers(action: str, payload: str = "{}") -> str:
        _record_called_tool(handler, "manage_mcp_servers")
        try:
            from src.services.mcp.client import mcp_engine

            action_clean = str(action or "").strip().lower()
            parsed_payload = {}
            try:
                parsed_payload = json.loads(payload) if payload and payload.strip() else {}
                if not isinstance(parsed_payload, dict):
                    parsed_payload = {}
            except Exception:
                return "Gagal: payload harus berformat JSON yang valid."

            if action_clean == "list":
                servers = mcp_engine.manager.get_servers()
                if not servers:
                    return "Tidak ada server MCP yang berjalan atau dikonfigurasi saat ini."
                
                lines = ["Daftar Server MCP:"]
                for name, sv in servers.items():
                    if sv.get("url"):
                        lines.append(f"- {name}: [SSE] {sv.get('url')}")
                    else:
                        lines.append(f"- {name}: [STDIO] {sv.get('command')} {' '.join(sv.get('args', []))}")
                
                return "\n".join(lines)

            if action_clean == "add":
                name_val = parsed_payload.get("name")
                cmd_val = parsed_payload.get("command")
                url_val = parsed_payload.get("url")
                
                if not name_val or (not cmd_val and not url_val):
                    return "Gagal: 'name' dan salah satu dari ('command' atau 'url') wajib diisi untuk aksi add."
                    
                ok = mcp_engine.manager.add_server(
                    name=name_val,
                    command=cmd_val,
                    args=parsed_payload.get("args", []),
                    env=parsed_payload.get("env"),
                    url=url_val,
                )
                if ok:
                    mcp_engine.refresh_server(parsed_payload["name"])
                    return f"Berhasil menambahkan server MCP '{parsed_payload['name']}' dan memicu koneksi di background."
                return "Gagal menyimpan konfigurasi server MCP."

            if action_clean == "remove":
                if not parsed_payload.get("name"):
                    return "Gagal: 'name' wajib diisi untuk aksi remove."
                ok = mcp_engine.manager.remove_server(parsed_payload["name"])
                if ok:
                    mcp_engine.refresh_server(parsed_payload["name"])
                    return f"Berhasil menghapus server MCP '{parsed_payload['name']}' dan memutus koneksi."
                return f"Gagal: server '{parsed_payload['name']}' tidak ditemukan."

            if action_clean == "restart":
                if not parsed_payload.get("name"):
                    return "Gagal: 'name' wajib diisi untuk aksi restart."
                mcp_engine.refresh_server(parsed_payload["name"])
                return f"Request restart untuk server '{parsed_payload['name']}' diterima."

            return f"Aksi '{action_clean}' tidak dikenal. Gunakan list, add, remove, atau restart."
        except Exception as e:
            logger.error("[TOOL manage_mcp_servers] Failed: %s", e)
            return f"Gagal mengelola server MCP: {e}"

    def write_file(file_path: str, content: str, mode: str = "overwrite") -> str:
        _record_called_tool(handler, "write_file")
        try:
            raw = str(file_path or "").strip()
            if not raw:
                return "Gagal menulis file: file_path kosong."
            if os.path.isabs(raw):
                resolved_path = os.path.normpath(raw)
            else:
                resolved_path = os.path.normpath(os.path.join(handler.terminal_service.workspace_dir, raw))
            os.makedirs(os.path.dirname(resolved_path), exist_ok=True)
            clean_mode = str(mode or "overwrite").strip().lower()
            file_mode = "a" if clean_mode == "append" else "w"
            with open(resolved_path, file_mode, encoding="utf-8") as f:
                f.write(str(content or ""))
            size = os.path.getsize(resolved_path)
            return f"Berhasil menulis ke '{resolved_path}' (mode={clean_mode}, size={size}B)."
        except Exception as e:
            logger.error("[TOOL write_file] Failed: %s", e)
            return f"Gagal menulis file: {e}"

    def memory_worker(input: str) -> str:
        _record_called_tool(handler, "memory_worker")
        try:
            from src.services.agent.handler import ScopedAgentHandler
            with preserve_tool_call_local(handler):
                result, _ = MemoryWorker(ScopedAgentHandler(handler)).run(input)
                return str(result or "Memory Worker tidak melempar respon.")
        except Exception as e:
            logger.error("[TOOL memory_worker] Execution failed: %s", e)
            return f"Gagal mengeksekusi sub-agent Memory Worker: {e}"

    def web_search(query: str, search_depth: str = "basic", max_results: int = 5, include_images: bool = False) -> str:
        _record_called_tool(handler, "web_search")
        try:
            from src.services.search.web_search import perform_web_search, download_web_images
            result = perform_web_search(
                query=query,
                search_depth=search_depth,
                max_results=max_results,
                include_images=include_images,
            )
            if not result.get("ok"):
                return f"Pencarian web gagal: {result.get('error')}"

            answer = result.get("answer", "")
            results_text = result.get("results_text", "")
            output_parts = []
            if answer:
                output_parts.append(f"Jawaban Langsung:\n{answer}\n")
            output_parts.append(f"Hasil Pencarian:\n{results_text}")

            image_urls = result.get("image_urls") or []
            if include_images and image_urls:
                downloaded = download_web_images(image_urls, max_count=2)
                staged_msgs = []
                for img_path in downloaded:
                    stage_res = _stage_native_media_for_model(handler, img_path)
                    staged_msgs.append(f"- {img_path}: {stage_res}")
                if staged_msgs:
                    output_parts.append("\nGambar Web Diunduh & Dimuat ke Visual Input:\n" + "\n".join(staged_msgs))
                elif image_urls:
                    output_parts.append("\nURL Gambar Ditemukan:\n" + "\n".join(f"- {u}" for u in image_urls[:5]))

            return "\n".join(output_parts)
        except Exception as e:
            logger.error("[TOOL web_search] Execution failed: %s", e)
            return f"Gagal mengeksekusi web_search: {e}"

    tools = [
        manage_mcp_servers,
        terminal,
        read_file,
        write_file,
        send_files,
        memory_worker,
        web_search,
    ]

    logger.info("[TOOLS] Active=%s", ", ".join(getattr(fn, "__name__", "") for fn in tools) or "(none)")
    return tools

