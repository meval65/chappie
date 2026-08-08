import json
import mimetypes
import os
import shutil
import subprocess
import threading
import time
import uuid
from datetime import datetime, timezone
from typing import Callable, Dict, Optional

WORKSPACE_MEDIA_HASH_LEN = 6
_HISTORY_MAX_LINES = 500
_EXECUTE_TIMEOUT_CAP = 600


class HostTerminalService:
    """Terminal service yang menjalankan command langsung di host OS.

    Interface dijaga stabil agar handler dan tool chat cukup berbicara
    ke runtime terminal host tanpa lapisan kompatibilitas lain.
    """

    def __init__(
        self,
        bot_id: str,
        runtime_dir: str,
        storage_dir: str,
        **kwargs,
    ):
        self.bot_id = str(bot_id or "bot").strip() or "bot"
        self.runtime_dir = os.path.abspath(str(runtime_dir or "").strip() or ".")
        self.storage_dir = os.path.abspath(str(storage_dir or "").strip() or ".")

        self.terminal_dir = os.path.join(self.runtime_dir, "terminal")
        self.workspace_dir = os.path.join(self.terminal_dir, "workspace")
        self.history_path = os.path.join(self.terminal_dir, "commands.jsonl")
        self.temp_dir = os.path.join(self.runtime_dir, "temp")
        self.inbound_temp_dir = os.path.join(self.temp_dir, "inbound")
        self.outbound_temp_dir = os.path.join(self.temp_dir, "outbound")

        os.makedirs(self.terminal_dir, exist_ok=True)
        os.makedirs(self.temp_dir, exist_ok=True)
        os.makedirs(self.inbound_temp_dir, exist_ok=True)
        os.makedirs(self.workspace_dir, exist_ok=True)
        os.makedirs(self.outbound_temp_dir, exist_ok=True)
        self._io_lock = threading.RLock()

    def get_sandbox_status(self) -> tuple[bool, str]:
        """Host selalu tersedia untuk runtime ini."""
        return True, ""

    def execute(
        self,
        command: str,
        timeout_sec: int = 45,
        cwd: str = "",
        source: str = "unknown",
        output_limit_chars: int = 12000,
        env: Optional[Dict[str, str]] = None,
        is_cancelled_fn: Optional[Callable[[], bool]] = None,
    ) -> Dict:
        cmd = str(command or "").strip()
        if not cmd:
            return {
                "ok": False,
                "error": "Command kosong.",
                "exit_code": None,
                "output": "",
                "timed_out": False,
                "duration_ms": 0,
            }

        timeout = max(1, min(_EXECUTE_TIMEOUT_CAP, int(timeout_sec or 45)))
        try:
            work_dir = self._resolve_cwd(cwd, strict=True)
        except ValueError as e:
            return {
                "ok": False,
                "error": str(e),
                "exit_code": None,
                "output": "",
                "timed_out": False,
                "duration_ms": 0,
                "cwd": "",
                "command": cmd,
            }

        started = time.time()
        started_iso = datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
        run_id = str(uuid.uuid4())
        timed_out = False
        exit_code = None

        merged_env: Optional[dict] = None
        if env and isinstance(env, dict):
            merged_env = {**os.environ, **{str(k): str(v) for k, v in env.items() if k and v is not None}}
        try:
            proc = subprocess.Popen(
                cmd,
                shell=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                cwd=work_dir,
                encoding="utf-8",
                errors="replace",
                env=merged_env,
            )
            sleep_interval = 0.1
            elapsed = 0.0
            cancelled = False
            while True:
                if is_cancelled_fn and is_cancelled_fn():
                    cancelled = True
                    if os.name == "nt":
                        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    else:
                        proc.terminate()
                    try:
                        proc.wait(timeout=1.0)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                    break
                try:
                    stdout_str, stderr_str = proc.communicate(timeout=sleep_interval)
                    break
                except subprocess.TimeoutExpired:
                    elapsed += sleep_interval
                    if elapsed >= timeout:
                        if os.name == "nt":
                            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                        else:
                            proc.terminate()
                        try:
                            proc.wait(timeout=1.0)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                        out_str, err_str = proc.communicate()
                        raise subprocess.TimeoutExpired(cmd=cmd, timeout=timeout, output=out_str, stderr=err_str)

            if cancelled:
                result = {
                    "id": run_id,
                    "bot_id": self.bot_id,
                    "started_at": started_iso,
                    "duration_ms": int((time.time() - started) * 1000.0),
                    "source": str(source or "unknown"),
                    "mode": "host",
                    "cwd": work_dir,
                    "command": cmd,
                    "ok": False,
                    "exit_code": None,
                    "timed_out": False,
                    "error": "Command dibatalkan oleh user.",
                    "output": "Command dibatalkan.",
                }
                self._append_history(result)
                return result

            exit_code = int(proc.returncode)
            out_str = str(stdout_str or "").strip()
            err_str = str(stderr_str or "").strip()
            if out_str and err_str:
                output = f"{out_str}\n\n[stderr]\n{err_str}"
            elif out_str:
                output = out_str
            else:
                output = err_str
            ok = exit_code == 0
            error = ""
        except subprocess.TimeoutExpired as e:
            timed_out = True
            out_str = str(getattr(e, "stdout", "") or "").strip()
            err_str = str(getattr(e, "stderr", "") or "").strip()
            if out_str and err_str:
                output = f"{out_str}\n\n[stderr]\n{err_str}"
            elif out_str:
                output = out_str
            else:
                output = err_str
            ok = False
            error = f"Command timeout setelah {timeout} detik."
        except Exception as e:
            output = ""
            ok = False
            error = str(e)

        duration_ms = int(max(0.0, (time.time() - started) * 1000.0))
        max_chars = max(200, int(output_limit_chars or 12000))
        s_out = str(output or "")
        if len(s_out) <= max_chars:
            limited_output = s_out
        else:
            marker = "\n\n...[output dipotong]...\n\n"
            available = max(0, max_chars - len(marker))
            head_len = max(40, available // 2)
            tail_len = max(40, available - head_len)
            if head_len + tail_len > len(s_out):
                head_len = max(0, len(s_out) - tail_len)
            limited_output = s_out[:head_len] + marker + s_out[-tail_len:]
        result = {
            "id": run_id,
            "bot_id": self.bot_id,
            "started_at": started_iso,
            "duration_ms": duration_ms,
            "source": str(source or "unknown"),
            "mode": "host",
            "cwd": work_dir,
            "command": cmd,
            "ok": ok,
            "exit_code": exit_code,
            "timed_out": timed_out,
            "error": str(error or ""),
            "output": limited_output,
        }
        self._append_history(result)
        return result

    def resolve_file_for_discord(self, file_path: str, max_bytes: int, default_cwd: str = "") -> Dict:
        raw = self._sanitize_path(file_path)
        if not raw:
            return {"ok": False, "error": "file_path kosong"}

        host_path = self._resolve_host_path(raw, default_cwd=default_cwd)

        if not os.path.isfile(host_path):
            return {"ok": False, "error": f"file tidak ditemukan ({host_path})"}

        basename = os.path.basename(host_path) or "file.bin"
        mime_type, _ = mimetypes.guess_type(basename)
        mime_type = str(mime_type or "").strip().lower()
        media_kind = "image" if mime_type.startswith("image/") else "file"

        size = 0
        try:
            size = int(os.path.getsize(host_path))
        except Exception:
            return {"ok": False, "error": "gagal membaca ukuran file"}

        if size <= 0:
            return {"ok": False, "error": "file kosong"}
        if size > int(max_bytes):
            return {"ok": False, "error": f"ukuran {size} bytes melebihi batas {int(max_bytes)} bytes"}

        os.makedirs(self.outbound_temp_dir, exist_ok=True)
        local_name = f"{uuid.uuid4().hex[:10]}_{basename}"
        local_path = os.path.join(self.outbound_temp_dir, local_name)
        try:
            shutil.copy2(host_path, local_path)
        except Exception as e:
            return {"ok": False, "error": f"gagal menyalin file: {e}"}

        return {
            "ok": True,
            "path": local_path,
            "filename": basename,
            "size": size,
            "cleanup": True,
            "ai_workspace_path": host_path,
            "mime_type": mime_type,
            "media_kind": media_kind,
        }

    def stage_local_file_to_workspace(
        self, local_path: str, media_kind: str = "file", original_name: str = ""
    ) -> Dict:
        source_path = os.path.abspath(str(local_path or "").strip())
        if not source_path or not os.path.isfile(source_path):
            return {"ok": False, "error": "file lokal tidak ditemukan"}

        kind = str(media_kind or "file").strip().lower()
        if kind not in {"image", "file"}:
            kind = "file"

        subdir_map = {"image": ("images", "img"), "file": ("files", "file")}
        subdir, filename_prefix = subdir_map[kind]
        ext = os.path.splitext(source_path)[1].lower() or ""
        short_digest = uuid.uuid4().hex[:WORKSPACE_MEDIA_HASH_LEN]

        safe_orig = "".join(c for c in str(original_name or "").strip() if c.isalnum() or c in "._- ")
        if safe_orig:
            orig_no_ext = os.path.splitext(safe_orig)[0]
            name_part = f"{filename_prefix}_{orig_no_ext}_{short_digest}{ext}"
        else:
            name_part = f"{filename_prefix}_{short_digest}{ext}"

        rel_path = os.path.join("inbox", "media", subdir, name_part)
        host_path = os.path.join(self.workspace_dir, rel_path)
        os.makedirs(os.path.dirname(host_path), exist_ok=True)

        try:
            if not os.path.isfile(host_path):
                shutil.copy2(source_path, host_path)
        except Exception as e:
            return {"ok": False, "error": f"gagal menyalin file ke workspace: {e}"}

        return {
            "ok": True,
            "host_path": host_path,
            "workspace_path": host_path,
            "relative_path": rel_path,
            "filename": os.path.basename(host_path),
        }

    def _sanitize_path(self, value: object) -> str:
        text = str(value or "").strip()
        if len(text) >= 2 and text[0] == text[-1] and text[0] in {'"', "'"}:
            return text[1:-1].strip()
        return text

    def _resolve_cwd(self, cwd: str, strict: bool = False) -> str:
        raw = self._sanitize_path(cwd)
        if not raw:
            return self.workspace_dir
        candidate = os.path.normpath(os.path.abspath(raw)) if os.path.isabs(raw) else os.path.normpath(os.path.join(self.workspace_dir, raw))
        if strict and not os.path.isdir(candidate):
            raise ValueError(f"cwd tidak ditemukan atau bukan folder: {candidate}")
        return candidate if os.path.isdir(candidate) else self.workspace_dir

    def _resolve_host_path(self, path: str, default_cwd: str = "") -> str:
        raw = self._sanitize_path(path)
        if not raw:
            return self.workspace_dir
        if os.path.isabs(raw):
            return os.path.normpath(os.path.abspath(raw))
        clean_cwd = self._sanitize_path(default_cwd)
        base_dir = self._resolve_cwd(clean_cwd) if clean_cwd else self.workspace_dir
        return os.path.normpath(os.path.join(base_dir, raw))

    def _append_history(self, payload: Dict):
        try:
            line = json.dumps(payload, ensure_ascii=False)
            with self._io_lock:
                with open(self.history_path, "a", encoding="utf-8") as f:
                    f.write(line + "\n")
                self._maybe_rotate_history()
        except Exception:
            pass

    def _maybe_rotate_history(self) -> None:
        """Potong history jika melebihi batas — dipanggil di dalam _io_lock."""
        try:
            if os.path.getsize(self.history_path) < 2 * 1024 * 1024:  # < 2 MB, skip
                return
            with open(self.history_path, "r", encoding="utf-8", errors="replace") as f:
                lines = f.readlines()
            if len(lines) > _HISTORY_MAX_LINES:
                with open(self.history_path, "w", encoding="utf-8") as f:
                    f.writelines(lines[-_HISTORY_MAX_LINES:])
        except Exception:
            pass

