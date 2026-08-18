import logging
import os
from typing import Dict, List, Optional

from google.genai import types
from src.services.agent.internal_tags import INTERNAL_ARTIFACT, INTERNAL_NOTE, tag
from src.services.media.native import classify_media, is_native_media

logger = logging.getLogger(__name__)


def native_part_from_path(path: str) -> Optional[types.Part]:
    clean = str(path or "").strip()
    if not clean or not os.path.isfile(clean):
        return None
    media = classify_media(clean)
    kind = str(media.get("kind") or "").strip().lower()
    mime_type = str(media.get("mime_type") or "").strip().lower()
    if not bool(media.get("native")) or not is_native_media(kind, mime_type):
        return None
    try:
        if os.path.getsize(clean) > 52428800:
            logger.warning("[MEDIA-LOAD] File media %s > 50MB, skipping", clean)
            return None
    except Exception:
        return None
    with open(clean, "rb") as f:
        data = f.read()
    if not data:
        return None
    return types.Part.from_bytes(data=data, mime_type=mime_type)


def _iter_media_refs(msg: Dict) -> List[Dict]:
    refs = []
    if not isinstance(msg, dict):
        return refs
    raw_refs = msg.get("media_refs", [])
    if isinstance(raw_refs, list):
        for item in raw_refs:
            if isinstance(item, dict):
                refs.append(item)
    return refs


def build_gemini_history(history) -> List[types.Content]:
    gemini_history: List[types.Content] = []
    seen_history_media: set = set()
    history_items = list(history or [])
    tool_history_start_idx = max(0, len(history_items) - 100)
    short_tool_window_start = max(0, len(history_items) - 6)

    for msg_index, msg in enumerate(history_items):
        role = msg.get("role", "user")
        parts = msg.get("parts", [])
        if not isinstance(parts, list):
            parts = []

        content_parts: List[types.Part] = []
        announced_ai_image_paths: set = set()
        for ref in _iter_media_refs(msg):
            kind = str(ref.get("kind") or "").strip().lower()
            if kind not in {"image", "document", "audio", "video"}:
                continue
            host_path = str(ref.get("host_path") or "").strip()
            ai_path = str(ref.get("ai_workspace_path") or "").strip()
            ref_role = str(ref.get("role") or role).strip().lower()

            if ai_path and ai_path not in announced_ai_image_paths:
                artifact_type = "workspace_image" if kind == "image" else f"workspace_{kind}"
                content_parts.append(
                    types.Part(
                        text=(
                            f'{tag(INTERNAL_ARTIFACT, ai_path, {"type": artifact_type})}\n'
                            f'{tag(INTERNAL_NOTE, f"[Riwayat: File {kind} tersedia di workspace: {ai_path}]")}'
                        )
                    )
                )
                announced_ai_image_paths.add(ai_path)

            if not host_path or host_path in seen_history_media:
                continue

            if not ai_path:
                artifact_type = "host_image_path" if kind == "image" else f"host_{kind}_path"
                content_parts.append(
                    types.Part(
                        text=f'{tag(INTERNAL_ARTIFACT, host_path, {"type": artifact_type})}\n{tag(INTERNAL_NOTE, f"[Riwayat: {ref_role} menyertakan {kind} di {host_path}]")}'
                    )
                )

            if ref_role == "model" and msg_index >= short_tool_window_start and os.path.exists(host_path):
                try:
                    native_part = native_part_from_path(host_path)
                    if native_part is not None:
                        content_parts.append(
                            types.Part(text=tag(INTERNAL_NOTE, f"[Konteks visual aktif dari tool: {os.path.basename(host_path)}]"))
                        )
                        content_parts.append(native_part)
                except Exception as e:
                    logger.warning("[MEDIA-HISTORY] Failed to load tool history media %s: %s", host_path, e)

            seen_history_media.add(host_path)

        if role == "model" and msg_index >= tool_history_start_idx:
            turn_tools = msg.get("tool_history", [])
            if turn_tools:
                tool_notes = ["Riwayat eksekusi tool pada putaran ini:"]
                for t in turn_tools:
                    tool_notes.append(
                        f"- Tool: {t.get('name')} | args: {t.get('args')} -> output: {t.get('output')}"
                    )
                content_parts.append(types.Part(text=tag(INTERNAL_NOTE, "\n".join(tool_notes))))

        for part in parts:
            if isinstance(part, str):
                content_parts.append(types.Part(text=part))

        if not content_parts:
            continue
        gemini_history.append(types.Content(role="user" if role == "user" else "model", parts=content_parts))

    return gemini_history
