import re
from typing import Iterable, Mapping, Optional

INTERNAL_CONTEXT = "ob_internal_context"
SYSTEM_FRAME = "ob_system_frame"
LIVE_CONTEXT = "ob_live_context"
STABLE_MEMORY = "ob_stable_memory"
USER_PROFILE = "ob_user_profile"
USER_LOCAL_TIME = "ob_user_local_time"
LAST_USER_INTERACTION_GAP = "ob_last_user_interaction_gap"
INTERNAL_NOTE = "ob_internal_note"
INTERNAL_ARTIFACT = "ob_internal_artifact"
BOT_INSTRUCTION = "ob_bot_instruction"
WORKSPACE_CONTEXT = "ob_workspace_context"
EXTRA_INSTRUCTION = "ob_extra_instruction"
RESPONSE_POLICY = "ob_response_policy"
MEMORY_ITEM = "ob_item"
WEATHER = "ob_weather"

INTERNAL_TAG_NAMES = {
    INTERNAL_CONTEXT,
    SYSTEM_FRAME,
    LIVE_CONTEXT,
    STABLE_MEMORY,
    USER_PROFILE,
    USER_LOCAL_TIME,
    LAST_USER_INTERACTION_GAP,
    INTERNAL_NOTE,
    INTERNAL_ARTIFACT,
    BOT_INSTRUCTION,
    WORKSPACE_CONTEXT,
    EXTRA_INSTRUCTION,
    RESPONSE_POLICY,
    MEMORY_ITEM,
    WEATHER,
}



_LABEL_OVERRIDES = {
    INTERNAL_CONTEXT: "INTERNAL CONTEXT",
    SYSTEM_FRAME: "SYSTEM FRAME",
    LIVE_CONTEXT: "LIVE CONTEXT",
    STABLE_MEMORY: "STABLE MEMORY",
    USER_PROFILE: "USER PROFILE",
    USER_LOCAL_TIME: "USER LOCAL TIME",
    LAST_USER_INTERACTION_GAP: "LAST USER INTERACTION GAP",
    INTERNAL_NOTE: "INTERNAL NOTE",
    INTERNAL_ARTIFACT: "INTERNAL ARTIFACT",
    BOT_INSTRUCTION: "BOT INSTRUCTION",
    WORKSPACE_CONTEXT: "WORKSPACE CONTEXT",
    EXTRA_INSTRUCTION: "EXTRA INSTRUCTION",
    RESPONSE_POLICY: "RESPONSE POLICY",
    MEMORY_ITEM: "ITEM",
    WEATHER: "WEATHER",
}

_INTERNAL_TAG_PATTERN = "|".join(
    sorted((re.escape(name) for name in INTERNAL_TAG_NAMES), key=len, reverse=True)
)
_PAIRED_INTERNAL_BLOCK_RE = re.compile(
    rf"<(?P<name>{_INTERNAL_TAG_PATTERN})\b[^>]*>.*?</(?P=name)\s*>",
    re.IGNORECASE | re.DOTALL,
)
_ANY_INTERNAL_TAG_RE = re.compile(
    rf"</?(?:{_INTERNAL_TAG_PATTERN}|internal_[a-z0-9_:-]+)\b[^>]*?/?>",
    re.IGNORECASE,
)
_INTERNAL_BLOCK_LABEL_PATTERN = "|".join(
    sorted((re.escape(value) for value in _LABEL_OVERRIDES.values()), key=len, reverse=True)
)
_PLAIN_INTERNAL_BLOCK_RE = re.compile(
    rf"(?ms)^[ \t]*(?P<label>{_INTERNAL_BLOCK_LABEL_PATTERN}):\n.*?^[ \t]*END (?P=label)[ \t]*$"
)
_ORPHAN_BLOCK_RE = re.compile(
    rf"(?ms)^[ \t]*(?:{_INTERNAL_BLOCK_LABEL_PATTERN}):.*$",
    re.IGNORECASE,
)
_ORPHAN_END_RE = re.compile(
    rf"(?m)^[ \t]*END (?:{_INTERNAL_BLOCK_LABEL_PATTERN})[ \t]*$",
    re.IGNORECASE,
)
_EXCESS_BLANK_LINES_RE = re.compile(r"\n{3,}")
_TOOL_PARAMETER_LEAK_RE = re.compile(
    r"\A(?:[ \t]*(?:file_path|start_line|end_line|command|cwd|timeout_sec)[ \t]*:[^\n]*\n?)+",
    re.IGNORECASE
)




def tag(name: str, content: object = "", attrs: Optional[Mapping[str, object]] = None) -> str:
    return block(name, [content], attrs=attrs)


def block(name: str, lines: Iterable[object], attrs: Optional[Mapping[str, object]] = None) -> str:
    clean_name = str(name or "").strip().lower()
    if not clean_name:
        clean_name = "block"

    attr_parts = []
    if attrs:
        for key, value in attrs.items():
            clean_key = str(key or "").strip().lower()
            clean_value = str(value or "").strip()
            clean_value = clean_value.replace('"', '&quot;')
            if clean_key:
                attr_parts.append(f'{clean_key}="{clean_value}"')
    
    attr_str = f" {' '.join(attr_parts)}" if attr_parts else ""
    
    body_lines = []
    for line in lines:
        text = str(line or "").strip()
        if text:
            body_lines.append(text)
            
    content = "\n".join(body_lines)
    if not content:
        return f"<{clean_name}{attr_str} />"
    
    if len(body_lines) == 1 and "\n" not in content:
        return f"<{clean_name}{attr_str}>{content}</{clean_name}>"
        
    return f"<{clean_name}{attr_str}>\n{content}\n</{clean_name}>"


def strip_internal_markup(text: object) -> str:
    cleaned = str(text or "")
    if not cleaned:
        return ""

    previous = None
    iterations = 0
    while cleaned != previous and iterations < 20:
        previous = cleaned
        cleaned = _PAIRED_INTERNAL_BLOCK_RE.sub("", cleaned)
        cleaned = _PLAIN_INTERNAL_BLOCK_RE.sub("", cleaned)
        iterations += 1

    cleaned = _ORPHAN_BLOCK_RE.sub("", cleaned)
    cleaned = _ORPHAN_END_RE.sub("", cleaned)
    cleaned = _ANY_INTERNAL_TAG_RE.sub("", cleaned)
    cleaned = _TOOL_PARAMETER_LEAK_RE.sub("", cleaned)
    cleaned = re.sub(r"[ \t]+\n", "\n", cleaned)
    cleaned = re.sub(r"\n[ \t]+", "\n", cleaned)
    cleaned = _EXCESS_BLANK_LINES_RE.sub("\n\n", cleaned)
    return cleaned.strip()
