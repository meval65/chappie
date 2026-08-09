import logging
import os
from typing import Dict, List, Optional

from google.genai import types

from src.config import BOT_DISPLAY_NAME
from src.services.agent import generation_ops, media_ops
from src.services.agent import internal_tags as it
from src.services.agent.image_pipeline import (
    build_user_message_parts,
    prepare_image_inputs,
    schedule_image_postprocess,
)
from src.services.agent.prompt_pipeline import build_prompt_state, gather_session_data, retrieve_memories
from src.services.agent.tool_declarations import build_function_declaration_tools, _FUNCTION_DECLARATION_MAP

class LLMGenerationError(Exception):
    pass

logger = logging.getLogger(__name__)


def execute_chat_flow(
    handler,
    user_text: str,
    image_path: Optional[str] = None,
    image_paths: Optional[List[str]] = None,
    reply_image_paths: Optional[List[str]] = None,
    user_profile_context: Optional[str] = None,
    document_paths: Optional[List[str]] = None,
    native_media_paths: Optional[List[str]] = None,
    request_id: str = "",
    proactive_trigger_note: Optional[str] = None,
    extra_instruction: Optional[str] = None,
) -> dict:
    trace = str(request_id or "").strip()
    trace_prefix = f"[FLOW][{trace}]" if trace else "[FLOW]"

    prepared_images = prepare_image_inputs(
        user_text=user_text,
        image_path=image_path,
        image_paths=image_paths,
        reply_image_paths=reply_image_paths,
        native_media_paths=native_media_paths,
        document_paths=document_paths,
    )
    if (image_path or image_paths) and not prepared_images.primary_image_parts:
        raise LLMGenerationError("Gambar yang dikirim tidak bisa diproses sebagai input visual.")

    session_data = gather_session_data(handler)
    logger.info("%s session gathered | history=%d", trace_prefix, len(session_data.get("history", [])))

    text_memories, retrieved_media_parts = retrieve_memories(
        handler,
        user_text,
        stored_image_paths=prepared_images.stored_image_paths,
    )

    prompt_state = build_prompt_state(
        handler,
        query_text=user_text,
        user_profile_context=user_profile_context,
        session_data=session_data,
        relevant_memories=text_memories,
        extra_instruction=extra_instruction or proactive_trigger_note,
    )

    gemini_history = media_ops.build_gemini_history(session_data["history"])
    logger.info(
        "%s history built | gemini_history=%d | primary_images=%d | reply_images=%d",
        trace_prefix,
        len(gemini_history),
        len(prepared_images.primary_image_parts),
        len(prepared_images.reply_visual_parts),
    )

    user_parts = build_user_message_parts(
        user_text=prepared_images.user_text,
        primary_image_parts=prepared_images.primary_image_parts,
        reply_visual_parts=prepared_images.reply_visual_parts,
        native_media_parts=prepared_images.native_media_parts,
        image_paths=prepared_images.stored_image_paths,
    )

    if retrieved_media_parts:
        logger.info("%s injecting %d retrieved media part(s) from LTM", trace_prefix, len(retrieved_media_parts))
        user_parts.append(types.Part(text=it.tag(it.INTERNAL_NOTE, "Gambar berikut ditemukan dari memori visual yang relevan dengan pertanyaan kamu:")))
        user_parts.extend(retrieved_media_parts)

    logger.info(
        "%s generation input ready | text_len=%d | history_images=%d | reply_visual=%d | ltm_media=%d",
        trace_prefix,
        len(str(getattr(user_parts[0], "text", "") or "")),
        len(prepared_images.stored_image_paths),
        len(prepared_images.reply_visual_parts),
        len(retrieved_media_parts),
    )

    include_thoughts = getattr(handler.bot_config, "include_thoughts", True)
    config = types.GenerateContentConfig(
        system_instruction=handler.bot_config.instruction,
        thinking_config=types.ThinkingConfig(
            thinking_level=handler.bot_config.thinking_level,
            include_thoughts=include_thoughts,
        ),
        tool_config=types.ToolConfig(
            function_calling_config=types.FunctionCallingConfig(
                mode=types.FunctionCallingConfigMode.AUTO
            )
        ),
        automatic_function_calling=types.AutomaticFunctionCallingConfig(
            disable=True,
        ),
        tools=build_function_declaration_tools(handler._tools),
    )

    answer_text, thought_text = generation_ops.generate(
        handler,
        model=generation_ops.select_chat_model_for_attempt(handler),
        config=config,
        history=gemini_history,
        user_parts=user_parts,
        request_id=trace,
        tools=handler._tools,
        max_tool_rounds=15,
    )
    logger.info("%s model returned text_len=%d thought_len=%d", trace_prefix, len(str(answer_text or "")), len(str(thought_text or "")))

    if str(answer_text or "").strip():
        logger.info("%s post-processing response", trace_prefix)
        persist_response(
            handler,
            user_text=prepared_images.user_text.strip(),
            response_text=answer_text,
            image_paths=prepared_images.stored_image_paths,
            document_paths=document_paths,
        )
        schedule_image_postprocess(
            image_paths=[*prepared_images.stored_image_paths, *(reply_image_paths or [])],
            request_id=trace,
        )
        if prepared_images.stored_image_paths:
            caption = _build_media_caption(user_text, answer_text)
            handler._bg_executor.submit(
                _save_media_to_ltm,
                prepared_images.stored_image_paths,
                caption,
            )
    else:
        logger.warning("%s empty final response after sanitization", trace_prefix)

    logger.info("%s flow completed", trace_prefix)

    has_content = bool(str(answer_text or "").strip()) or bool(str(thought_text or "").strip())
    if not has_content:
        return {"thought": "", "answer": "Tidak bisa membuat respons. Coba lagi."}
    return {"thought": thought_text, "answer": answer_text}


def _build_media_caption(user_text: str, answer_text: str) -> str:
    user_part = str(user_text or "").strip()[:300]
    model_part = str(answer_text or "").strip()[:500]
    parts = []
    if user_part:
        parts.append(f"User: {user_part}")
    if model_part:
        parts.append(f"Assistant: {model_part}")
    return "\n".join(parts)


def _save_media_to_ltm(image_paths: List[str], caption: str) -> None:
    try:
        from src.services.database.memory import memory_db
        memory_db.add_media(path=image_paths, caption=caption)
        logger.info("[LTM] Saved %d media file(s) to LTM", len(image_paths))
    except Exception as e:
        logger.error("[LTM] Failed to save media to LTM: %s", e)


def persist_response(
    handler,
    user_text: str,
    response_text: str,
    image_paths: Optional[List[str]] = None,
    document_paths: Optional[List[str]] = None,
):
    tool_history = getattr(handler._tool_call_local, "tool_history", [])
    extracted = handler.session_manager.update_session(
        user_text,
        response_text,
        image_path=(image_paths or [None])[0],
        image_paths=image_paths,
        document_paths=document_paths,
        tool_history=tool_history,
    )
    handler._tool_call_local.tool_history = []
    if extracted:
        summary_order = handler.session_manager.reserve_rolling_summary_order()
        handler._bg_executor.submit(
            generate_rolling_summary,
            handler,
            extracted,
            summary_order,
        )


def generate_rolling_summary(handler, extracted_messages: list, summary_order: Optional[int] = None):
    try:
        text_lines = []
        for message in extracted_messages:
            role = "User" if message.get("role") == "user" else BOT_DISPLAY_NAME
            parts = message.get("parts", [])
            text_part = " ".join(part for part in parts if isinstance(part, str))
            media_refs = message.get("media_refs", []) if isinstance(message, dict) else []
            media_summary_parts: List[str] = []
            if isinstance(media_refs, list) and media_refs:
                kind_counts: Dict[str, int] = {}
                for ref in media_refs:
                    if not isinstance(ref, dict):
                        continue
                    kind = str(ref.get("kind") or "").strip().lower()
                    if kind not in {"image", "document", "audio", "video"}:
                        continue
                    kind_counts[kind] = kind_counts.get(kind, 0) + 1
                label_map = {
                    "image": "gambar",
                    "document": "file",
                    "audio": "audio",
                    "video": "video",
                }
                for kind in ("image", "document", "audio", "video"):
                    count = kind_counts.get(kind, 0)
                    if count > 0:
                        media_summary_parts.append(f"{count} {label_map[kind]}")
            combined_bits = []
            if text_part:
                combined_bits.append(text_part)
            if media_summary_parts:
                combined_bits.append("media: " + ", ".join(media_summary_parts))
            if combined_bits:
                text_lines.append(f"{role}: {' | '.join(combined_bits)}")

        conversation_text = "\n".join(text_lines)
        if not conversation_text:
            return

        prompt = (
            "You are an assistant that summarizes old conversation segments between a user and a bot.\n\n"
            f"Conversation segment:\n{conversation_text}\n\n"
            "Create a factual summary in concise bullet points (maximum 5-7 points).\n\n"
            "Include the following if present:\n"
            "- Main topic or task discussed\n"
            "- Explicit decisions, commitments, or conclusions reached\n"
            "- Specific file names, commands, or technical terms referenced\n"
            "- Unresolved questions from the user\n\n"
            "Rules:\n"
            "- Only include facts explicitly stated in the conversation. Do not infer motivations or preferences.\n"
            "- Omit generic or non-specific information that lacks context.\n"
            "- Write the output in the dominant language of the conversation segment above.\n"
            "- Output only the bullet points, with no introduction or closing remarks."
        )

        response = generation_ops.call_background_generate_content(
            handler,
            contents=[types.Content(role="user", parts=[types.Part(text=prompt)])],
        )
        text = " ".join(str(getattr(response, "text", "") or "").split()).strip()
        if text:
            handler.session_manager.append_rolling_summary(text, order=summary_order)

    except Exception as e:
        logger.error("Rolling summary process failed: %s", e)