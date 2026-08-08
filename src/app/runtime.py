from __future__ import annotations

import asyncio
import logging
import os
import re
from typing import Optional

import threading

import discord

from src.app.context import BotRuntimeServices, get_runtime_services

from src.config import ADMIN_DISCORD_ID, AI_WORKSPACE_DIR, ALLOWED_EXTENSIONS, BotConfig, MAX_FILE_SIZE, TEMP_INBOUND_DIR
from src.handlers.outbound_delivery import deliver_outbound_content
from src.services.agent import ChatHandler
from src.services.agent import internal_tags as it

from src.services.media.image_service import validate_image_file
from src.services.media.native import classify_media, native_inline_limit_bytes

logger = logging.getLogger(__name__)

CHUNK_MSG = 2000

def _safe_attachment_name(filename: str, fallback_prefix: str, ext: str) -> str:
    raw_name = os.path.basename(str(filename or "").strip())
    stem, raw_ext = os.path.splitext(raw_name)
    clean_ext = str(ext or raw_ext or "").strip().lower()
    if clean_ext and not clean_ext.startswith("."):
        clean_ext = f".{clean_ext}"
    clean_stem = "".join(c for c in stem if c.isalnum() or c in "._- ").strip(" ._-")
    if not clean_stem:
        clean_stem = fallback_prefix
    return f"{clean_stem}{clean_ext}"


def _make_unique_path(path: str) -> str:
    if not os.path.exists(path):
        return path
    dir_name, file_name = os.path.split(path)
    stem, ext = os.path.splitext(file_name)
    counter = 1
    while True:
        new_name = f"{stem}_{counter}{ext}"
        new_path = os.path.join(dir_name, new_name)
        if not os.path.exists(new_path):
            return new_path
        counter += 1


def _attachment_size_error(attachment_size: object, max_bytes: int = MAX_FILE_SIZE) -> str:
    try:
        size = int(attachment_size or 0)
    except (TypeError, ValueError):
        size = 0
    if size > int(max_bytes):
        return f"ukuran file {size} bytes melebihi batas {int(max_bytes)} bytes"
    return ""


def _build_attachment_save_plan(
    *,
    target_dir: str,
    filename: str,
    content_type: str,
    attachment_size: object,
    force_image: bool = False,
) -> dict:
    mime = str(content_type or "").strip().lower()
    raw_filename = str(filename or "").strip()
    _, raw_ext = os.path.splitext(raw_filename)
    ext = raw_ext.lower()
    media = classify_media(raw_filename, mime)
    kind = str(media.get("kind") or "document")
    media_mime = str(media.get("mime_type") or mime).strip().lower()
    native = bool(media.get("native"))
    max_bytes = native_inline_limit_bytes(media_mime) if native else MAX_FILE_SIZE
    size_error = _attachment_size_error(attachment_size, max_bytes=max_bytes)
    if size_error:
        return {"ok": False, "error": size_error}

    if force_image or kind == "image":
        image_ext = ext or str(media.get("ext") or ".png")
        image_dir = os.path.join(target_dir, "images")
        return {
            "ok": True,
            "kind": "image",
            "mime_type": media_mime,
            "native": True,
            "target_dir": image_dir,
            "save_path": os.path.join(image_dir, _safe_attachment_name(raw_filename, "img", image_ext)),
        }

    if not ext or ext not in ALLOWED_EXTENSIONS:
        return {"ok": False, "error": f"ekstensi '{ext or '(kosong)'} tidak didukung"}

    subdir = "audio" if kind == "audio" else "videos" if kind == "video" else "files"
    prefix = "audio" if kind == "audio" else "video" if kind == "video" else "doc"
    doc_dir = os.path.join(target_dir, subdir)
    return {
        "ok": True,
        "kind": kind,
        "mime_type": media_mime,
        "native": native,
        "target_dir": doc_dir,
        "save_path": os.path.join(doc_dir, _safe_attachment_name(raw_filename, prefix, ext)),
    }


class RequestLiveStatusController:
    def __init__(self, *, loop: asyncio.AbstractEventLoop, source_message: discord.Message):
        self.is_cancelled = False
        self.cancel_event = threading.Event()
        self.task: Optional[asyncio.Task] = None
        self.message: Optional[discord.Message] = source_message
        self.loop = loop

    def cancel(self) -> None:
        self.is_cancelled = True
        self.cancel_event.set()


def initialize_runtime_services() -> BotRuntimeServices:
    chat_handler = ChatHandler()
    return BotRuntimeServices(
        bot_config=BotConfig(),
        chat_handler=chat_handler,
    )


def shutdown_runtime_services(bot) -> None:
    try:
        services = get_runtime_services(bot)
    except RuntimeError:
        return
    try:
        services.chat_handler.shutdown()
    except Exception:
        pass


def should_process_message(
    *,
    is_dm: bool,
    author_id: int,
    bot_user_id: Optional[int],
    admin_discord_id: str = "",
) -> bool:
    if bot_user_id and int(author_id) == int(bot_user_id):
        return False
    if not is_dm:
        return False
    owner_id = str(admin_discord_id or "").strip()
    if owner_id and str(author_id) != owner_id:
        return False
    return True


async def handle_incoming_message(bot, message: discord.Message) -> None:
    import discord as _discord

    is_dm = isinstance(message.channel, _discord.DMChannel)
    bot_user_id = getattr(getattr(bot, "user", None), "id", None)
    author_id = int(getattr(message.author, "id", 0) or 0)
    if not should_process_message(
        is_dm=is_dm,
        author_id=author_id,
        bot_user_id=bot_user_id,
        admin_discord_id=ADMIN_DISCORD_ID,
    ):
        return
    await _handle_text_message(bot, message)



async def _handle_text_message(bot, message: discord.Message) -> None:
    try:
        services = get_runtime_services(bot)
    except RuntimeError:
        logger.error("handle_text_message: runtime services not available")
        return

    chat_handler = services.chat_handler
    text_input = str(message.content or "").strip()

    if bot.user:
        text_input = (
            text_input.replace(f"<@{bot.user.id}>", "")
            .replace(f"<@!{bot.user.id}>", "")
            .strip()
        )

    reply_image_paths: list[str] = []
    using_workspace = False
    target_dir = TEMP_INBOUND_DIR
    if message.reference and message.reference.resolved:
        replied = message.reference.resolved
        replied_text = str(getattr(replied, "content", "") or "").strip()
        replied_author = getattr(getattr(replied, "author", None), "display_name", "someone")
        if bot.user and replied_author == bot.user.display_name:
            replied_author = "Kamu"
        if replied_text:
            preview = replied_text[:200] + ("..." if len(replied_text) > 200 else "")
            text_input = f"[Membalas pesan dari {replied_author}: '{preview}']\n{text_input}".strip()

        reply_attachments = getattr(replied, "attachments", []) or []
        for att in reply_attachments:
            plan = _build_attachment_save_plan(
                target_dir=TEMP_INBOUND_DIR,
                filename=str(att.filename or "").strip(),
                content_type=str(att.content_type or "").strip(),
                attachment_size=getattr(att, "size", 0),
            )
            if not plan.get("ok") or plan.get("kind") != "image":
                continue
            try:
                await asyncio.to_thread(os.makedirs, plan["target_dir"], exist_ok=True)
                save_path = _make_unique_path(str(plan["save_path"]))
                await att.save(save_path)
                validation = await asyncio.to_thread(validate_image_file, save_path)
                if not validation.get("ok"):
                    logger.warning("Reply image invalid, skipping: %s", validation.get("error") or "unknown")
                    await asyncio.to_thread(os.remove, save_path)
                    continue
                reply_image_paths.append(save_path)
                logger.info("Reply image downloaded: %s", save_path)
            except Exception as e:
                logger.warning("Failed to download reply attachment: %s", e)

    img_path = None
    img_paths = []
    document_paths = []
    native_media_paths = []
    invalid_image_count = 0
    rejected_attachment_count = 0
    
    try:
        workspace_dir = chat_handler.terminal_service.workspace_dir
        target_dir = os.path.join(workspace_dir, "inbox", "media")
        using_workspace = True
    except Exception:
        target_dir = TEMP_INBOUND_DIR
        using_workspace = False

    await asyncio.to_thread(os.makedirs, target_dir, exist_ok=True)

    for att in message.attachments:
        plan = _build_attachment_save_plan(
            target_dir=target_dir,
            filename=str(att.filename or "").strip(),
            content_type=str(att.content_type or "").strip(),
            attachment_size=getattr(att, "size", 0),
        )
        if not plan.get("ok"):
            rejected_attachment_count += 1
            logger.warning("Attachment rejected: %s", plan.get("error") or "unknown")
            continue

        await asyncio.to_thread(os.makedirs, plan["target_dir"], exist_ok=True)
        save_path = _make_unique_path(str(plan["save_path"]))

        if plan.get("kind") == "image":
            await att.save(save_path)
            validation = await asyncio.to_thread(validate_image_file, save_path)
            
            if not validation.get("ok"):
                invalid_image_count += 1
                logger.warning("Invalid image attachment skipped: %s", validation.get("error") or "unknown")
                try:
                    await asyncio.to_thread(os.remove, save_path)
                except OSError:
                    pass
                continue
                
            if not img_path:
                img_path = save_path
            img_paths.append(save_path)
            continue

        await att.save(save_path)
        document_paths.append(save_path)
        if plan.get("native"):
            native_media_paths.append(save_path)

        plan_kind = str(plan.get("kind") or "document").strip().lower()
        artifact_type = f"workspace_{plan_kind}" if using_workspace else f"host_{plan_kind}_path"
        doc_msg = (
            f'{it.tag(it.INTERNAL_ARTIFACT, save_path, {"type": artifact_type})}\n'
            f'{it.tag(it.INTERNAL_NOTE, "File user disimpan dan bisa dianalisis langsung oleh model jika formatnya didukung native.")}'
        )
        text_input = f"{text_input}\n\n{doc_msg}".strip()

    if not text_input and not img_path:
        if invalid_image_count > 0:
            await _send_chunked(message, "Maaf, gambar yang dikirim tidak valid atau tidak bisa dibaca.")
        elif rejected_attachment_count > 0:
            await _send_chunked(message, "Maaf, file yang dikirim tidak didukung atau melebihi batas ukuran.")
        return

    user_profile = await _build_user_profile_context(bot, message)
    loop = asyncio.get_running_loop()
    live_status = RequestLiveStatusController(loop=loop, source_message=message)
    chat_handler.set_active_request_bridge(live_status)

    async with message.channel.typing():
        async def run_message_process():
            return await loop.run_in_executor(
                None,
                chat_handler.process_message,
                text_input,
                img_path,
                img_paths,
                reply_image_paths or None,
                user_profile,
                document_paths,
                native_media_paths,
            )

        processing_task = asyncio.create_task(run_message_process())
        live_status.task = processing_task
        
        try:
            result_dict = await processing_task
        except asyncio.CancelledError:
            logger.info("Request dibatalkan oleh user.")
            return
        except Exception as e:
            logger.error("ChatHandler error: %s", e, exc_info=True)
            result_dict = {"thought": "", "answer": "Maaf, terjadi kesalahan sistem."}
        finally:
            chat_handler.clear_active_request_bridge(live_status)

        if live_status.is_cancelled:
            return

    if not result_dict or not isinstance(result_dict, dict):
        result_dict = {"thought": "", "answer": "Maaf, ada kesalahan sistem internal."}

    thought_text = str(result_dict.get("thought") or "").strip()
    answer_text = str(result_dict.get("answer") or "").strip()
    if not answer_text:
        answer_text = "Maaf, ada kesalahan sistem internal."

    delivered_any = False
    try:
        include_thoughts = getattr(services.bot_config, "include_thoughts", True)
        if thought_text and include_thoughts:
            await _send_chunked(message, thought_text, is_thought=True)

        async def _send_with_files(caption_text, discord_files):
            await message.channel.send(caption_text, files=discord_files)

        delivered_any, remaining = await deliver_outbound_content(
            chat_handler=chat_handler,
            text=answer_text,
            send_with_files=_send_with_files,
            send_text=lambda partial_text: _send_chunked(message, partial_text),
            logger=logger,
        )
        if delivered_any:
            remaining = str(remaining or "").strip()
        if remaining:
            await _send_chunked(message, remaining)
            delivered_any = True
    except Exception as e:
        logger.error("Delivery error: %s", e)
        if not delivered_any:
            await _send_chunked(message, answer_text)
        else:
            await _send_chunked(message, "Maaf, terjadi kesalahan saat mengirim berkas/media sisa.")
    finally:
        if not using_workspace:
            for path in img_paths + document_paths:
                try:
                    await asyncio.to_thread(os.remove, path)
                except Exception:
                    pass
            try:
                if os.path.exists(target_dir) and not os.listdir(target_dir):
                    await asyncio.to_thread(os.rmdir, target_dir)
            except Exception:
                pass
        for path in reply_image_paths:
            try:
                await asyncio.to_thread(os.remove, path)
            except Exception:
                pass


async def _send_to_channel_chunked(channel, text: str, is_thought: bool = False) -> None:
    from src.utils import split_text_chunks

    clean = str(text or "").strip()
    if not clean:
        return

    if is_thought:
        clean = re.sub(r'`{3,}', lambda m: '\u200b'.join(m.group(0)), clean)
        wrapper_overhead = 16
        chunks = split_text_chunks(clean, CHUNK_MSG - wrapper_overhead)
        chunks = [f"```thinking\n{chunk}\n```" for chunk in chunks if chunk]
    else:
        chunks = split_text_chunks(clean, CHUNK_MSG)

    if not chunks:
        return

    for idx, chunk in enumerate(chunks):
        if not chunk:
            continue
        try:
            await channel.send(chunk)
        except Exception as e:
            logger.error("Send error (chunk %d): %s", idx, e)
        if idx < len(chunks) - 1:
            await asyncio.sleep(0.3)


async def _send_chunked(message: discord.Message, text: str, is_thought: bool = False) -> None:
    await _send_to_channel_chunked(message.channel, text, is_thought)


async def _build_user_profile_context(bot, message: discord.Message) -> Optional[str]:
    user = message.author
    if not user:
        return None
    name = getattr(user, "display_name", None) or getattr(user, "name", None) or "User"

    avatar_path = "Tidak ada avatar"
    avatar = getattr(user, "avatar", None)
    if avatar is not None:
        try:
            avatar_dir = os.path.join(AI_WORKSPACE_DIR, "inbox", "media", "images")
            os.makedirs(avatar_dir, exist_ok=True)
            avatar_path = os.path.join(avatar_dir, f"avatar_{user.id}.png")
            await avatar.save(avatar_path)
        except Exception as e:
            logger.warning("Failed to download user avatar: %s", e)
            avatar_path = "Tidak ada avatar"

    return f"Nama Panggilan: {name}\nPath Avatar: {avatar_path}"

