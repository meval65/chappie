import logging
from typing import List, Optional, Tuple

import discord

logger = logging.getLogger(__name__)

_PREFERRED_SPLIT_MARKERS: Tuple[str, ...] = ("\n\n", "\n", ". ", "! ", "? ", "; ", ": ", ", ", " ")


def escape_markdown(text: str) -> str:
    """Escapes markdown characters in text for Discord."""
    return discord.utils.escape_markdown(str(text or ""))


def split_text_once(text: str, limit: int) -> Tuple[str, str]:
    clean_text = str(text or "")
    if limit <= 0 or len(clean_text) <= limit:
        return clean_text, ""

    split_idx = -1
    for marker in _PREFERRED_SPLIT_MARKERS:
        idx = clean_text.rfind(marker, 0, limit + 1)
        if idx > 0:
            split_idx = idx + (0 if marker.isspace() else len(marker))
            break

    if split_idx <= 0:
        split_idx = limit

    head = clean_text[:split_idx].rstrip()
    tail = clean_text[split_idx:].lstrip()

    if not head:
        head = clean_text[:limit].rstrip()
        tail = clean_text[limit:].lstrip()
    return head, tail


def split_text_chunks(text: str, limit: int) -> List[str]:
    """Splits text into chunks respecting the limit (e.g. 2000 chars for Discord)."""
    clean_text = str(text or "").strip()
    if not clean_text:
        return []

    chunks: List[str] = []
    remaining = clean_text
    while remaining:
        chunk, remaining = split_text_once(remaining, limit)
        chunk = str(chunk or "").strip()
        if not chunk:
            break
        chunks.append(chunk)
    return chunks


def normalize_image_paths(
    primary: Optional[str],
    extras: Optional[List[str]] = None,
) -> List[str]:
    """Deduplicate and combine image paths, inserting primary at front."""
    result: List[str] = []
    for candidate in extras or []:
        clean = str(candidate or "").strip()
        if clean and clean not in result:
            result.append(clean)
    fallback = str(primary or "").strip()
    if fallback and fallback not in result:
        result.insert(0, fallback)
    return result
