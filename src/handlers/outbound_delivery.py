import asyncio
import io
import logging
import mimetypes
import os
from typing import Awaitable, Callable, Optional

import discord

from src.utils import split_text_once

DISCORD_CAPTION_LIMIT = 2000

async def deliver_outbound_content(
    chat_handler,
    text: str,
    send_with_files: Callable[[str, list[discord.File]], Awaitable[object]],
    send_text: Callable[[str], Awaitable[object]],
    logger: Optional[logging.Logger] = None,
    log_prefix: str = "outbound",
    file_prefix: str = "media",
) -> bool:
    """Flush outbound queue then send media, files, and text using Discord.

    Returns (delivered_any: bool, remaining_text: str).
    """
    try:
        outbound_media = chat_handler.pop_pending_outbound_media()
    except Exception:
        outbound_media = []
    try:
        outbound_files = chat_handler.pop_pending_outbound_files()
    except Exception:
        outbound_files = []

    delivered_any = False
    remaining_text = str(text or "").strip()

    if outbound_media:
        sent_ok, sent_paths = await send_outbound_media_with_caption(
            outbound_media,
            remaining_text,
            send_with_files=send_with_files,
            send_text=send_text,
            file_prefix=file_prefix,
        )
        if sent_ok:
            delivered_any = True
            remaining_text = ""
            try:
                chat_handler.session_manager.attach_latest_model_image_paths(sent_paths)
            except Exception as meta_err:
                if logger:
                    logger.warning("Failed to persist model image paths: %s", meta_err)

    if outbound_files:
        sent_ok, sent_refs = await send_outbound_files_with_caption(
            outbound_files,
            remaining_text,
            send_with_files=send_with_files,
            send_text=send_text,
            logger=logger,
            log_prefix=log_prefix,
        )
        if sent_ok:
            delivered_any = True
            remaining_text = ""
            try:
                chat_handler.session_manager.attach_latest_model_media_refs(sent_refs)
            except Exception as meta_err:
                if logger:
                    logger.warning("Failed to persist model file refs: %s", meta_err)

    return delivered_any, remaining_text

async def safe_send_text(
    text: str,
    send_plain: Callable[[str], Awaitable[object]],
):
    clean = str(text or "").strip()
    if not clean:
        return
    await send_plain(clean)


async def send_outbound_media_with_caption(
    media_items: list,
    text: str,
    send_with_files: Callable[[str, list[discord.File]], Awaitable[object]],
    send_text: Callable[[str], Awaitable[object]],
    file_prefix: str = "media",
):
    if not media_items:
        return False, []

    safe_text = str(text or "").strip()
    caption, remain = split_text_once(safe_text, DISCORD_CAPTION_LIMIT)

    discord_files = []
    sent_media_refs = []
    
    # Discord limit is 10 files per message
    for idx, item in enumerate(media_items[:10]):
        if not isinstance(item, dict):
            continue
        data = item.get("data")
        if not isinstance(data, (bytes, bytearray)) or not data:
            continue
        mime = str(item.get("mime_type") or "image/jpeg").strip().lower()
        ext = ".png" if "png" in mime else ".jpg"
        bio = io.BytesIO(bytes(data))
        bio.name = f"{file_prefix}_{idx + 1}{ext}"
        bio.seek(0)
        
        discord_files.append(discord.File(fp=bio, filename=bio.name))
        
        host_path = str(item.get("path") or "").strip()
        ai_workspace_path = str(item.get("ai_workspace_path") or "").strip()
        if host_path or ai_workspace_path:
            sent_media_refs.append(
                {
                    "kind": "image",
                    "host_path": host_path,
                    "ai_workspace_path": ai_workspace_path,
                    "role": "model",
                }
            )

    if not discord_files:
        return False, []

    await send_with_files(caption, discord_files)

    if remain:
        await send_text(remain)
    return True, sent_media_refs


async def send_outbound_files_with_caption(
    file_items: list,
    text: str,
    send_with_files: Callable[[str, list[discord.File]], Awaitable[object]],
    send_text: Callable[[str], Awaitable[object]],
    logger: Optional[logging.Logger] = None,
    log_prefix: str = "outbound",
) -> tuple[bool, list]:
    if not file_items:
        return False, []

    safe_text = str(text or "").strip()
    caption, remain = split_text_once(safe_text, DISCORD_CAPTION_LIMIT)

    discord_files = []
    sent_media_refs = []
    opened_files = []
    items_to_cleanup = []

    # Discord limit is 10 attachments
    for item in file_items[:10]:
        if not isinstance(item, dict):
            continue
        path = str(item.get("path") or "").strip()
        if not path or not await asyncio.to_thread(os.path.isfile, path):
            continue
        
        filename = str(item.get("filename") or "").strip() or os.path.basename(path)
        guessed_mime_type, _ = mimetypes.guess_type(path)
        mime_type = str(item.get("mime_type") or guessed_mime_type or "").strip().lower()
        is_image = mime_type.startswith("image/") or filename.lower().endswith((".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"))
        kind = "image" if is_image else "document"

        try:
            fp = open(path, "rb")
            opened_files.append(fp)
            discord_files.append(discord.File(fp=fp, filename=filename))
            
            sent_media_refs.append(
                {
                    "kind": kind,
                    "host_path": path,
                    "ai_workspace_path": str(item.get("ai_workspace_path") or "").strip(),
                    "role": "model",
                }
            )
            if bool(item.get("cleanup_after_send")):
                items_to_cleanup.append(path)
        except Exception as e:
            if logger:
                logger.error(f"Failed to prepare {log_prefix} file '{path}': {e}")

    if not discord_files:
        return False, []

    sent_ok = False
    try:
        await send_with_files(caption, discord_files)
        sent_ok = True
    except Exception as e:
        if logger:
            logger.error(f"Failed sending {log_prefix} files: {e}")
    finally:
        for fp in opened_files:
            try:
                fp.close()
            except Exception:
                pass
        if sent_ok:
            for path_to_clean in items_to_cleanup:
                try:
                    if await asyncio.to_thread(os.path.isfile, path_to_clean):
                        await asyncio.to_thread(os.remove, path_to_clean)
                except Exception:
                    pass

    if not sent_ok:
        return False, []

    if remain:
        await send_text(remain)
    return True, sent_media_refs
