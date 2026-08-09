import logging
import mimetypes
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from google.genai import types as genai_types

from src.services.agent.context import build_system_prompt
from src.services.agent.workspace_context import build_workspace_snapshot
from src.config import MAX_MEMORIES_DISPLAY

logger = logging.getLogger(__name__)

_SCORE_THRESHOLD_TEXT = 0.5
_SCORE_THRESHOLD_MEDIA = 0.4
_MAX_RETRIEVED_MEDIA = 2

@dataclass
class PromptState:
    session_data: Dict
    relevant_memories: List[Dict]
    weather_context: str
    system_context: str
    system_prompt: str


def retrieve_memories(
    handler,
    query_text: str,
    stored_image_paths: List[str] = None,
) -> Tuple[List[Dict], List[genai_types.Part]]:
    try:
        from src.services.database.memory import memory_db

        image_binary = None
        img_mime_type = None
        if stored_image_paths:
            first = stored_image_paths[0]
            if os.path.isfile(first):
                with open(first, "rb") as f:
                    image_binary = f.read()
                img_mime_type = mimetypes.guess_type(first)[0] or "image/png"

        clean_text = str(query_text or "").strip() or None
        if not clean_text and not image_binary:
            return [], []

        results = memory_db.semantic_search(
            text=clean_text,
            image_binary=image_binary,
            mime_type=img_mime_type,
            limit=MAX_MEMORIES_DISPLAY + _MAX_RETRIEVED_MEDIA,
        )

        text_memories: List[Dict] = []
        media_parts: List[genai_types.Part] = []

        for r in results:
            score = float(r.get("score") or 0)
            memory_type = str(r.get("type") or "")

            if memory_type == "media":
                path = str(r.get("path") or "")
                category = str(r.get("category") or "image/png")
                record_id = str(r.get("id") or "")

                if path and not os.path.isfile(path):
                    if record_id:
                        try:
                            memory_db.delete([record_id])
                            logger.info("Auto-deleted dead media reference id=%s path=%s", record_id, path)
                        except Exception:
                            pass
                    continue

                if score < _SCORE_THRESHOLD_MEDIA or len(media_parts) >= _MAX_RETRIEVED_MEDIA:
                    continue

                if path and os.path.isfile(path):
                    with open(path, "rb") as f:
                        data = f.read()
                    if data:
                        media_parts.append(genai_types.Part.from_bytes(data=data, mime_type=category))
            else:
                if score < _SCORE_THRESHOLD_TEXT or len(text_memories) >= MAX_MEMORIES_DISPLAY:
                    continue
                text = str(r.get("text") or "").strip()
                if text:
                    text_memories.append({"summary": text})

        return text_memories, media_parts

    except Exception as e:
        logger.warning("retrieve_memories failed: %s", e)
        return [], []


def gather_session_data(handler) -> Dict:
    return {
        "history": handler.session_manager.get_session(),
        "last_interaction": handler.session_manager.get_metadata("last_user_interaction"),
        "rolling_summaries": handler.session_manager.get_rolling_summaries(),
        "user_profile_context": handler.session_manager.get_metadata("user_profile_context", ""),
    }


def build_prompt_state(
    handler,
    query_text: str,
    user_profile_context: Optional[str] = None,
    session_data: Optional[Dict] = None,
    relevant_memories: Optional[List[Dict]] = None,
    extra_instruction: Optional[str] = None,
) -> PromptState:
    if session_data is None:
        session_data = gather_session_data(handler)

    if relevant_memories is None:
        relevant_memories = []

    weather_context = handler._weather.build_context()
    persisted_user_profile = " ".join(
        str((session_data or {}).get("user_profile_context") or "").split()
    ).strip()
    profile_parts = []
    if current_up := (user_profile_context.strip() if user_profile_context else ""):
        profile_parts.append(current_up)
    elif persisted_user_profile:
        profile_parts.append(persisted_user_profile)

    combined_user_profile = "\n\n".join(profile_parts).strip()

    workspace_snapshot = build_workspace_snapshot(handler._workspace_dir)

    system_context, system_prompt = build_system_prompt(
        relevant_memories=relevant_memories,
        last_interaction=(session_data or {}).get("last_interaction"),
        weather_context=weather_context,
        user_profile_context=combined_user_profile,
        rolling_summaries=(session_data or {}).get("rolling_summaries", []),
        base_instruction=handler.get_effective_instruction(),
        workspace_snapshot=workspace_snapshot,
        extra_instruction=extra_instruction,
    )

    return PromptState(
        session_data=session_data,
        relevant_memories=relevant_memories,
        weather_context=weather_context,
        system_context=system_context,
        system_prompt=system_prompt,
    )
