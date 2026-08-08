import logging
import os
from dataclasses import dataclass
from typing import Dict, List, Optional

from src.services.agent.context import build_system_prompt
from src.services.agent.workspace_context import build_workspace_snapshot



logger = logging.getLogger(__name__)

@dataclass
class PromptState:
    session_data: Dict
    relevant_memories: List[Dict]
    weather_context: str
    system_context: str
    system_prompt: str

#TODO: Implement memory retrieval logic based on the query_text and session data.
def retrieve_memories(handler, query_text: str) -> List[Dict]:
    return []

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
        relevant_memories = retrieve_memories(handler, query_text)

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
