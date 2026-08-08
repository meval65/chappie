import atexit
import json
import os
import logging
import threading
import datetime
from collections import deque
from typing import List, Optional, Dict, Any

from src.config import (
    SESSION_DIR,
    MAX_HISTORY_LEN,
    HISTORY_SUMMARY_MIN_EXTRACT,
)
from src.utils.time_utils import format_human_time, now_local

logger = logging.getLogger(__name__)
ROLLING_SUMMARY_LIMIT = 5

_PERSISTED_EXTRA_METADATA_KEYS = set()

class SessionManager:
    def __init__(self, max_history: int = MAX_HISTORY_LEN, session_dir: Optional[str] = None):
        self.session_data: deque = deque()
        self.meta_data: Dict[str, Any] = {}
        self.rolling_summaries: List[Dict[str, Any]] = []
        self._next_rolling_summary_order = 0
        self.lock = threading.RLock()

        self.MAX_HISTORY = max_history
        self.HISTORY_SUMMARY_MIN_EXTRACT = max(2, int(HISTORY_SUMMARY_MIN_EXTRACT))
        self.SESSION_DIR = session_dir or SESSION_DIR
        self.SESSION_FILE = os.path.join(self.SESSION_DIR, "session.json")
        atexit.register(self.flush)

        os.makedirs(self.SESSION_DIR, exist_ok=True)
        self._is_loaded = False
        self._load_session()

    def get_lock(self) -> threading.RLock:
        return self.lock

    def get_session(self) -> deque:
        if not self._is_loaded:
            self._load_session()
        return self.session_data

    def get_metadata(self, key: str, default: Any = None) -> Any:
        if not self._is_loaded:
            self._load_session()
        return self.meta_data.get(key, default)

    def set_metadata(self, key: str, value: Any, persist: bool = True):
        with self.get_lock():
            if not self._is_loaded:
                self._load_session()
            self.meta_data[key] = value
            if persist:
                self._save_session_to_disk()

    def update_session(
        self,
        user_text: str,
        ai_text: str,
        image_path: str = None,
        image_paths: Optional[List[str]] = None,
        document_paths: Optional[List[str]] = None,
        interaction_source: str = "user",
        tool_history: Optional[List[Dict]] = None,
    ):
        with self.get_lock():
            if not self._is_loaded:
                self._load_session()

            now_time = format_human_time(now_local())
            user_message = self._build_user_message(
                user_text=user_text,
                image_path=image_path,
                image_paths=image_paths,
                document_paths=document_paths,
                now_time=now_time,
            )
            model_text = "" if ai_text is None else str(ai_text)
            self.session_data.append(user_message)
            self.session_data.append({
                "role": "model",
                "parts": [model_text],
                "time": now_time,
                "media_refs": [],
                "tool_history": tool_history or []
            })

            extracted = self._handle_history_limit()
            self._update_interaction_time(interaction_source=interaction_source)
            self._save_session_to_disk()
            return extracted

    def attach_latest_model_media_refs(self, media_refs: List[Any]) -> bool:
        with self.get_lock():
            if not self._is_loaded:
                self._load_session()

            clean_refs = self._normalize_media_ref_items(media_refs, default_role="model")
            if not clean_refs:
                return False

            for msg in reversed(self.session_data):
                if not isinstance(msg, dict) or msg.get("role") != "model":
                    continue
                existing_refs = self._normalize_media_refs(msg)
                existing_keys = {
                    (
                        str(ref.get("kind") or "").strip().lower(),
                        str(ref.get("host_path") or "").strip(),
                        str(ref.get("ai_workspace_path") or "").strip(),
                        str(ref.get("role") or "").strip().lower(),
                    )
                    for ref in existing_refs
                    if isinstance(ref, dict)
                }
                changed = False
                for ref in clean_refs:
                    dedupe_key = (
                        str(ref.get("kind") or "").strip().lower(),
                        str(ref.get("host_path") or "").strip(),
                        str(ref.get("ai_workspace_path") or "").strip(),
                        str(ref.get("role") or "").strip().lower(),
                    )
                    if dedupe_key in existing_keys:
                        continue
                    existing_refs.append(ref)
                    existing_keys.add(dedupe_key)
                    changed = True
                if changed:
                    msg["media_refs"] = self._dedupe_media_refs(existing_refs)
                    self._save_session_to_disk()
                    return True
                return False
        return False

    def attach_latest_model_image_paths(self, image_paths: List[Any]) -> bool:
        return self.attach_latest_model_media_refs(image_paths)

    def _build_user_message(
        self,
        user_text: str,
        image_path: Optional[str],
        now_time: str,
        image_paths: Optional[List[str]] = None,
        document_paths: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        from src.utils import normalize_image_paths
        base_text = str(user_text or "").strip()
        u_parts = [base_text] if base_text else []
        media_refs = []
        
        paths = normalize_image_paths(image_path, image_paths)
                
        for path in paths:
            if not path or not os.path.exists(path):
                continue
            media_refs.append(
                {
                    "kind": "image",
                    "host_path": path,
                    "ai_workspace_path": "",
                    "role": "user",
                }
            )
        for path in document_paths or []:
            clean = str(path or "").strip()
            if not clean:
                continue
            ext = os.path.splitext(clean)[1].lower()
            kind = "audio" if ext in {".mp3", ".wav", ".m4a", ".aac", ".ogg", ".flac"} else "video" if ext in {".mp4", ".mpeg", ".mpg", ".mov", ".avi", ".webm", ".mkv"} else "document"
            media_refs.append(
                {
                    "kind": kind,
                    "host_path": clean,
                    "ai_workspace_path": "",
                    "role": "user",
                }
            )
        return {"role": "user", "parts": u_parts, "time": now_time, "media_refs": media_refs}

    def _normalize_media_refs(self, msg: Dict[str, Any]) -> List[Dict[str, str]]:
        refs = self._normalize_media_ref_items(
            msg.get("media_refs", []),
            default_role=str(msg.get("role") or "user"),
        )
        return self._dedupe_media_refs(refs)

    @staticmethod
    def _dedupe_media_refs(refs: List[Dict[str, str]]) -> List[Dict[str, str]]:
        deduped = []
        seen = set()
        for ref in refs:
            key = (
                ref.get("kind", ""),
                ref.get("host_path", ""),
                ref.get("ai_workspace_path", ""),
                ref.get("role", ""),
            )
            if key in seen:
                continue
            seen.add(key)
            deduped.append(ref)
        return deduped

    @staticmethod
    def _normalize_media_ref_items(items: Any, default_role: str = "user") -> List[Dict[str, str]]:
        refs: List[Dict[str, str]] = []
        raw_refs = items if isinstance(items, list) else []
        fallback_role = str(default_role or "user").strip().lower() or "user"
        for item in raw_refs:
            if not isinstance(item, dict):
                continue
            kind = str(item.get("kind") or "").strip().lower()
            if kind not in {"image", "document", "audio", "video"}:
                continue
            host_path = str(item.get("host_path") or "").strip()
            ai_workspace_path = str(item.get("ai_workspace_path") or "").strip()
            role = str(item.get("role") or fallback_role).strip().lower() or fallback_role
            if role == "model":
                if not ai_workspace_path and not host_path:
                    continue
            elif not host_path and not ai_workspace_path:
                continue
            refs.append(
                {
                    "kind": kind,
                    "host_path": host_path,
                    "ai_workspace_path": ai_workspace_path,
                    "role": role,
                }
            )
        return refs

    def _handle_history_limit(self) -> List[Dict]:
        extracted = []
        removed_count = 0
        if len(self.session_data) > self.MAX_HISTORY:
            for _ in range(self.HISTORY_SUMMARY_MIN_EXTRACT):
                item = self._pop_oldest_message()
                if item is not None:
                    extracted.append(item)
                    removed_count += 1
        while len(self.session_data) > self.MAX_HISTORY:
            item = self._pop_oldest_message()
            if item is None:
                break
            extracted.append(item)
            removed_count += 1

        return extracted

    def _update_interaction_time(self, interaction_source: str = "user"):
        now = now_local()
        source = (interaction_source or "user").strip().lower()
        if source == "user":
            self.meta_data["last_user_interaction"] = now

    def clear_session(self):
        with self.get_lock():
            self._init_empty_session()
            if os.path.exists(self.SESSION_FILE):
                try:
                    os.remove(self.SESSION_FILE)
                except OSError as e:
                    logger.error(f"Clear error: {e}")

    def _load_session(self):
        with self.get_lock():
            if self._is_loaded:
                return

            if os.path.exists(self.SESSION_FILE):
                try:
                    with open(self.SESSION_FILE, "r", encoding="utf-8") as f:
                        data = json.load(f)

                    self.session_data = deque(data.get("history", []))
                    self.meta_data = self._parse_metadata(data)
                    self.rolling_summaries = self._normalize_rolling_summary_entries(data.get("rolling_summaries", []))
                    self._is_loaded = True
                    return

                except (json.JSONDecodeError, OSError) as e:
                    logger.error(f"Load error: {e}")

            self._init_empty_session()
            self._is_loaded = True

    def _parse_metadata(self, data: Dict) -> Dict[str, Any]:
        meta = {
            "last_user_interaction": None,
        }

        ts = data.get("last_user_interaction_ts")
        if ts:
            try:
                parsed = datetime.datetime.fromisoformat(ts)
                meta["last_user_interaction"] = parsed
            except ValueError:
                pass

        extra_meta = data.get("meta", {})
        if isinstance(extra_meta, dict):
            for k, v in extra_meta.items():
                if not isinstance(k, str) or k not in _PERSISTED_EXTRA_METADATA_KEYS:
                    continue
                meta[k] = v

        return meta

    def _init_empty_session(self):
        self.session_data.clear()
        self.rolling_summaries = []
        self._next_rolling_summary_order = 0
        self.meta_data = {
            "last_user_interaction": None,
        }

    def _save_session_to_disk(self):
        try:
            last_user_int = self.meta_data.get("last_user_interaction")

            core_keys = {
                "last_user_interaction",
            }
            extra_meta = {}
            for k, v in self.meta_data.items():
                if k in core_keys:
                    continue
                if k not in _PERSISTED_EXTRA_METADATA_KEYS:
                    continue
                if isinstance(v, datetime.datetime):
                    extra_meta[k] = v.isoformat()
                elif isinstance(v, (str, int, float, bool, list, dict)) or v is None:
                    extra_meta[k] = v

            data = {
                "last_user_interaction_ts": last_user_int.isoformat() if isinstance(last_user_int, datetime.datetime) else None,
                "meta": extra_meta,
                "rolling_summaries": [{"order": item["order"], "text": item["text"]} for item in self.rolling_summaries],
                "history": list(self.session_data),
            }

            self._atomic_write(self.SESSION_FILE, data)

        except Exception as e:
            logger.error(f"Save error: {e}")

    def flush(self):
        with self.get_lock():
            if self._is_loaded:
                self._save_session_to_disk()

    def _atomic_write(self, path: str, data: Dict):
        tmp_path = f"{path}.tmp"
        os.makedirs(os.path.dirname(path), exist_ok=True)
        try:
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)

            os.replace(tmp_path, path)
        except Exception:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
            raise

    def reserve_rolling_summary_order(self) -> int:
        with self.get_lock():
            order = int(self._next_rolling_summary_order)
            self._next_rolling_summary_order += 1
            return order

    def append_rolling_summary(self, new_summary: str, order: Optional[int] = None):
        with self.get_lock():
            summary_text = " ".join(str(new_summary or "").split()).strip()
            if not summary_text:
                return
            if order is None:
                summary_order = int(self._next_rolling_summary_order)
                self._next_rolling_summary_order += 1
            else:
                summary_order = max(0, int(order))
                self._next_rolling_summary_order = max(self._next_rolling_summary_order, summary_order + 1)
            self.rolling_summaries.append({"order": summary_order, "text": summary_text})
            self.rolling_summaries = sorted(
                self.rolling_summaries,
                key=lambda item: (int(item.get("order", 0)), str(item.get("text", ""))),
            )[-ROLLING_SUMMARY_LIMIT:]
            self._save_session_to_disk()

    def get_rolling_summaries(self) -> List[str]:
        if not self._is_loaded:
            self._load_session()
        return [str(item.get("text") or "").strip() for item in self.rolling_summaries if str(item.get("text") or "").strip()]

    def _normalize_rolling_summary_entries(self, raw_summaries: Any) -> List[Dict[str, Any]]:
        entries: List[Dict[str, Any]] = []
        next_order = 0
        if isinstance(raw_summaries, list):
            for idx, item in enumerate(raw_summaries):
                text = ""
                order = idx
                if isinstance(item, dict):
                    text = " ".join(str(item.get("text") or "").split()).strip()
                    try:
                        order = max(0, int(item.get("order", idx)))
                    except (TypeError, ValueError):
                        order = idx
                else:
                    text = " ".join(str(item or "").split()).strip()
                if not text:
                    continue
                entries.append({"order": order, "text": text})
                next_order = max(next_order, order + 1)
        self._next_rolling_summary_order = next_order
        return sorted(
            entries,
            key=lambda item: (int(item.get("order", 0)), str(item.get("text", ""))),
        )[-ROLLING_SUMMARY_LIMIT:]

    def _pop_oldest_message(self) -> Optional[Dict]:
        if not self.session_data:
            return None
        return self.session_data.popleft()
