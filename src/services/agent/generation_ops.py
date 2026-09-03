import logging
import time
from contextlib import contextmanager
from typing import List, Optional

from google import genai
from google.genai import types

from src.utils.api_error_policy import (
    classify_api_error,
    handle_api_error_retry,
)
from src.services.agent.internal_tags import strip_internal_markup
from src.services.agent.tool_runtime import build_tool_history_entry
from src.services.agent.tool_runtime import (
    build_tool_registry,
    execute_tool_calls,
)

logger = logging.getLogger(__name__)

_global_client = None

@contextmanager
def preserve_tool_call_local(handler):
    local_obj = getattr(handler, "_tool_call_local", None)
    if local_obj is None:
        yield
        return
    saved = {
        "called_tools": getattr(local_obj, "called_tools", None),
        "tool_history": getattr(local_obj, "tool_history", None),
        "native_media_inputs": getattr(local_obj, "native_media_inputs", None),
        "last_terminal_cwd": getattr(local_obj, "last_terminal_cwd", None),
        "request_bridge": getattr(local_obj, "request_bridge", None),
    }
    local_obj.called_tools = set()
    local_obj.tool_history = []
    local_obj.native_media_inputs = []
    local_obj.last_terminal_cwd = ""
    try:
        yield
    finally:
        staged_in_scope = list(getattr(local_obj, "native_media_inputs", []) or [])
        if saved["called_tools"] is not None:
            local_obj.called_tools = saved["called_tools"]
        if saved["tool_history"] is not None:
            local_obj.tool_history = saved["tool_history"]
        if saved["native_media_inputs"] is not None:
            local_obj.native_media_inputs = list(saved["native_media_inputs"]) + staged_in_scope
        else:
            local_obj.native_media_inputs = staged_in_scope
        if saved["last_terminal_cwd"] is not None:
            local_obj.last_terminal_cwd = saved["last_terminal_cwd"]
        if saved["request_bridge"] is not None:
            local_obj.request_bridge = saved["request_bridge"]

def set_global_client(client) -> None:
    global _global_client
    _global_client = client

def get_global_client():
    return _global_client

def _format_clean_error(e: Exception) -> str:
    raw_str = str(e or "").strip()
    if not raw_str:
        return type(e).__name__
    clean_lines = [line.strip() for line in raw_str.splitlines() if line.strip()]
    first_line = clean_lines[0] if clean_lines else raw_str
    if len(first_line) > 250:
        first_line = first_line[:247] + "..."
    return first_line

def _merge_text_segments(parts: List[str]) -> str:
    return "".join(str(part or "") for part in parts).strip()

def get_client_snapshot(handler) -> tuple[int, object]:
    with handler._client_state_lock:
        key_index = int(handler.current_key_index)
        client = handler.client
    return key_index, client

def select_chat_model_for_attempt(handler) -> str:
    return str(getattr(handler, "chat_model_name", "")).strip()

def select_background_model_for_attempt(handler) -> str:
    model = str(getattr(handler, "background_model_name", "")).strip()
    if not model:
        raise ValueError("No background model configured")
    return model

def _extract_function_calls(response) -> List[types.FunctionCall]:
    calls = []

    direct_calls = getattr(response, "function_calls", None)
    if isinstance(direct_calls, list):
        for item in direct_calls:
            if item is not None:
                calls.append(item)
    if calls:
        return calls

    candidates = getattr(response, "candidates", None) or []
    for candidate in candidates:
        content = getattr(candidate, "content", None)
        parts = getattr(content, "parts", None) or []
        for part in parts:
            fc = getattr(part, "function_call", None)
            if fc is not None:
                calls.append(fc)
    return calls

def _extract_response_text_parts(response) -> tuple[str, str]:
    thought_texts: List[str] = []
    answer_texts: List[str] = []
    candidates = getattr(response, "candidates", None) or []
    for candidate in candidates:
        content = getattr(candidate, "content", None)
        parts = getattr(content, "parts", None) or []
        for part in parts:
            text = getattr(part, "text", None)
            if text:
                if bool(getattr(part, "thought", False)):
                    thought_texts.append(str(text))
                else:
                    answer_texts.append(str(text))

    return _merge_text_segments(thought_texts), _merge_text_segments(answer_texts)

def _complete_chat_response(chat, message_parts) -> dict:
    response = chat.send_message(message_parts)
    thought_text, answer_text = _extract_response_text_parts(response)
    finish_reason = None
    candidates = getattr(response, "candidates", None) or []
    for candidate in candidates:
        candidate_finish = getattr(candidate, "finish_reason", None)
        if candidate_finish:
            finish_reason = candidate_finish
            break

    return {
        "text": answer_text.strip(),
        "thought_text": thought_text.strip(),
        "function_calls": list(_extract_function_calls(response) or []),
        "finish_reason": finish_reason,
        "malformed_function_call": _has_malformed_function_call_response(response),
        "usage_response": response,
    }


def _summarize_empty_response(response) -> str:
    if response is None:
        return "response=None"
    candidates = getattr(response, "candidates", None) or []
    reasons = [str(getattr(c, "finish_reason", "?")) for c in candidates[:2]]
    return f"type={type(response).__name__} candidates={len(candidates)} finish_reasons={reasons}"


def _has_malformed_function_call_response(response) -> bool:
    try:
        candidates = getattr(response, "candidates", None) or []
        for candidate in candidates:
            finish_reason = str(getattr(candidate, "finish_reason", "") or "").upper()
            if "MALFORMED_FUNCTION_CALL" in finish_reason:
                return True
    except Exception:
        return False
    return False



def _cancel_event(handler):
    """Return the cancellation Event for the active request, or None."""
    bridge = getattr(handler._tool_call_local, "request_bridge", None)
    return getattr(bridge, "cancel_event", None) if bridge else None


def _is_cancelled(handler) -> bool:
    bridge = getattr(handler._tool_call_local, "request_bridge", None)
    return bool(bridge and getattr(bridge, "is_cancelled", False))


def _sleep_or_cancel(handler, seconds: float) -> None:
    """Sleep, but return early (raising cancellation) if the user cancels.

    Replaces bare time.sleep so a /cancel during the retry backoff is honored
    immediately instead of waiting out the full delay.
    """
    event = _cancel_event(handler)
    if event is not None:
        event.wait(seconds)
        if event.is_set():
            raise RuntimeError("cancelled")
    else:
        time.sleep(seconds)
    if _is_cancelled(handler):
        raise RuntimeError("cancelled")


def _raise_if_cancelled(handler) -> None:
    """Raise RuntimeError('cancelled') if the active request was cancelled.

    Call this between attempts (before continue / sleep) so a /cancel issued
    during an API call is honored at the start of the next attempt, not only
    after a retry backoff.
    """
    if _is_cancelled(handler):
        raise RuntimeError("cancelled")

def _consume_staged_native_media_parts(handler, attr_name: str) -> List[types.Part]:
    staged = getattr(handler._tool_call_local, attr_name, None)
    setattr(handler._tool_call_local, attr_name, [])
    if not isinstance(staged, list) or not staged:
        return []
    parts: List[types.Part] = []
    for item in staged[:6]:
        if not isinstance(item, dict):
            continue
        data = item.get("data")
        mime = str(item.get("mime_type") or "").strip().lower()
        if not isinstance(data, (bytes, bytearray)) or not data or not mime:
            continue
        try:
            parts.append(types.Part.from_bytes(data=bytes(data), mime_type=mime))
        except Exception:
            continue
    return parts


def initialize_client(handler):
    try:
        with handler._client_state_lock:
            handler.client = genai.Client(api_key=handler.api_keys[handler.current_key_index])
            set_global_client(handler.client)
    except Exception as e:
        logger.critical("Inisialisasi client chat gagal: %s", e)
        raise


def rotate_api_key(handler) -> bool:
    with handler._client_state_lock:
        total_keys = len(handler.api_keys)
        if total_keys <= 1:
            return False
        current_index = int(handler.current_key_index)
        new_key_index = (current_index + 1) % total_keys

    try:
        with handler._client_state_lock:
            handler.current_key_index = new_key_index
            handler.client = genai.Client(api_key=handler.api_keys[handler.current_key_index])
            set_global_client(handler.client)
            active_index = int(handler.current_key_index)
        logger.warning(
            "berpindah ke API key #%d",active_index + 1,
        )
        return True
    except Exception as e:
        logger.error("Gagal mengganti API key chat: %s", e)
        return False

def call_background_generate_content(handler, contents: list, config=None):
    attempt = 0
    total_keys = len(getattr(handler, "api_keys", []) or [])
    max_attempts = max(2, total_keys * 2)
    while attempt < max_attempts:
        model = select_background_model_for_attempt(handler)
        try:
            request_key_index, request_client = get_client_snapshot(handler)
            response = request_client.models.generate_content(
                model=model,
                contents=contents,
                config=config,
            )

            logger.info(
                "mode=background_generate_content model=%s",
                model,
            )
            return response
        except Exception as e:
            error_msg = str(e).lower()
            classify_api_error(e)
            logger.warning(
                "Percobaan background %d gagal ( API key #%d, model %s): %s",
                attempt + 1,
                request_key_index + 1,
                model,
                e,
            )
            if "400" in error_msg or "invalid argument" in error_msg:
                logger.error(
                    "Request background tidak valid untuk model %s (API key #%d), percobaan dihentikan.",
                    model,
                    request_key_index + 1,
                )
                raise

            if attempt + 1 >= max_attempts:
                raise

            if handle_api_error_retry(rotate_api_key_fn=lambda: rotate_api_key(handler)):
                _raise_if_cancelled(handler)
                attempt += 1
                continue

            _sleep_or_cancel(handler, 2.0)
            attempt += 1

def _sanitize_resume_history(contents: List[types.Content]) -> List[types.Content]:
    if not contents:
        return []
    cleaned = list(contents)
    while cleaned:
        last = cleaned[-1]
        role = getattr(last, "role", "")
        parts = getattr(last, "parts", []) or []
        has_unanswered_fc = role == "model" and any(getattr(p, "function_call", None) is not None for p in parts)
        if has_unanswered_fc:
            cleaned.pop()
        else:
            break
    return cleaned

def generate(
    handler,
    model: str,
    config: types.GenerateContentConfig,
    history: List[types.Content],
    user_parts: List[types.Part],
    request_id: str = "",
    tools: Optional[list] = None,
    max_tool_rounds: int = 15,
) -> tuple[str, str]:
    trace = str(request_id or "").strip()
    trace_prefix = f"[GEN][{trace}]" if trace else "[GEN]"
    logger.info("%s generate start | history=%d | user_parts=%d", trace_prefix, len(history or []), len(user_parts or []))

    handler._tool_call_local.called_tools = set()
    handler._tool_call_local.tool_history = []
    handler._tool_call_local.native_media_inputs = []
    if not getattr(handler._tool_call_local, "last_terminal_cwd", ""):
        handler._tool_call_local.last_terminal_cwd = getattr(handler.session_manager, "get_active_cwd", lambda: "")()
    gen_t0 = time.perf_counter()
    attempt = 0
    total_keys = len(getattr(handler, "api_keys", []) or [])
    max_attempts = max(2, total_keys * 2)
    remote_calls = 0
    accumulated_thoughts: List[str] = []
    accumulated_contents: List[types.Content] = []
    pending_parts = user_parts
    try:
        while attempt < max_attempts:
            tool_rounds = 0
            bridge = getattr(handler._tool_call_local, "request_bridge", None)
            if _is_cancelled(handler):
                logger.warning("%s Request cancelled by user", trace_prefix)
                raise RuntimeError("cancelled")

            att_t0 = time.perf_counter()
            request_key_index = int(handler.current_key_index)
            logger.info("%s attempt=%d/%d | model=%s | key=%d", trace_prefix, attempt + 1, max_attempts, model, request_key_index + 1)

            try:
                if not any(getattr(c, "role", "") == "model" for c in accumulated_contents):
                    accumulated_contents = []

                request_key_index, request_client = get_client_snapshot(handler)
                sanitized_history = _sanitize_resume_history(accumulated_contents)
                resume_history = sanitized_history if sanitized_history else history
                logger.info("%s create_chat (resume=%s)", trace_prefix, bool(sanitized_history))
                chat = request_client.chats.create(
                    model=model,
                    history=resume_history,
                    config=config,
                )
                tool_registry = []
                if tools:
                    tool_registry = build_tool_registry(tools)

                while True:
                    bridge = getattr(handler._tool_call_local, "request_bridge", None)
                    if bridge and getattr(bridge, "is_cancelled", False):
                        logger.warning("%s Request cancelled by user in tool loop", trace_prefix)
                        raise RuntimeError("cancelled")

                    tool_rounds += 1
                    if tool_rounds > max_tool_rounds:
                        logger.error("%s tool round limit exceeded", trace_prefix)
                        raise RuntimeError("tool_round_limit_exceeded")

                    logger.info("%s round=%d send_message", trace_prefix, tool_rounds)
                    pending_parts_list = list(pending_parts)
                    stream_result = _complete_chat_response(
                        chat,
                        pending_parts,
                    )
                    if not accumulated_contents or accumulated_contents[-1].role != "user" or accumulated_contents[-1].parts != pending_parts_list:
                        accumulated_contents.append(types.Content(role="user", parts=pending_parts_list))
                    function_calls = list(stream_result.get("function_calls") or [])
                    round_thought = str(stream_result.get("thought_text") or "").strip()
                    if round_thought:
                        accumulated_thoughts.append(round_thought)
                        logger.debug("%s round=%d captured thought_len=%d", trace_prefix, tool_rounds, len(round_thought))
                    planned_tool_names = []
                    seen_names = set()
                    for fc in function_calls:
                        fn_name = str(getattr(fc, "name", "") or "").strip()
                        if fn_name and fn_name not in seen_names:
                            planned_tool_names.append(fn_name)
                            seen_names.add(fn_name)
                    if function_calls:
                        logger.info("%s round=%d model requested %d tool call(s)", trace_prefix, tool_rounds, len(function_calls))
                        budgeted_calls = [
                            fc for fc in function_calls
                            if str(getattr(fc, "name", "") or "").strip()
                        ]
                        remaining_budget = max_tool_rounds - remote_calls
                        if budgeted_calls and remaining_budget <= 0:
                            raise ValueError("Maximum remote tool calls reached before final response.")

                        called_tools = getattr(handler._tool_call_local, "called_tools", None)
                        if isinstance(called_tools, set):
                            for fc in function_calls:
                                fn_name = str(getattr(fc, "name", "") or "").strip()
                                if fn_name:
                                    called_tools.add(fn_name)

                        bridge = getattr(handler._tool_call_local, "request_bridge", None)
                        if bridge and getattr(bridge, "is_cancelled", False):
                            logger.warning("%s Request cancelled by user before executing tool calls", trace_prefix)
                            raise RuntimeError("cancelled")

                        model_content = None
                        usage_resp = stream_result.get("usage_response")
                        candidates = getattr(usage_resp, "candidates", None) or []
                        if candidates and getattr(candidates[0], "content", None):
                            model_content = candidates[0].content

                        if not model_content or not getattr(model_content, "parts", None):
                            model_content = types.Content(
                                role="model",
                                parts=[types.Part(function_call=fc) for fc in function_calls],
                            )
                        accumulated_contents.append(model_content)
                        tool_results = execute_tool_calls(
                            tool_registry,
                            function_calls,
                        )
                        logger.info("%s round=%d executed %d tool result(s)", trace_prefix, tool_rounds, len(tool_results))
                        budgeted_executed = sum(
                            1 for item in tool_results
                            if str(item.get("name") or "").strip()
                        )
                        remote_calls += budgeted_executed
                        if not tool_results:
                            raise ValueError("Tool call detected but no valid executable function was found.")

                        pending_parts = [
                            types.Part.from_function_response(
                                name=item["name"],
                                response={"result": item["output"]},
                            )
                            for item in tool_results
                        ]
                        tool_history = getattr(handler._tool_call_local, "tool_history", None)
                        if isinstance(tool_history, list):
                            for idx, item in enumerate(tool_results):
                                raw_args = getattr(function_calls[idx], "args", None) if idx < len(function_calls) else None
                                tool_history.append(
                                    build_tool_history_entry(
                                        name=item.get("name"),
                                        args=raw_args,
                                        output=item.get("output"),
                                    )
                                )

                        logger.info(
                            "[TOOL-CALL] Executed %d tool call(s), parallel=%s, round=%d/%d",
                            len(tool_results),
                            any(item.get("parallel") for item in tool_results),
                            tool_rounds,
                            max_tool_rounds,
                        )
                        continue

                    response_text = strip_internal_markup(stream_result.get("text"))
                    staged_native_parts = _consume_staged_native_media_parts(handler, "native_media_inputs")
                    if staged_native_parts:
                        logger.info("%s round=%d sending %d staged native media part(s) in next turn", trace_prefix, tool_rounds, len(staged_native_parts))
                        if stream_result.get("text"):
                            accumulated_contents.append(
                                types.Content(
                                    role="model",
                                    parts=[types.Part.from_text(text=str(stream_result.get("text")))],
                                )
                            )
                        pending_parts = staged_native_parts + [types.Part(text="[Sistem: Berikut adalah file media yang Anda minta untuk dianalisis.]")]
                        continue

                    if response_text:
                        logger.info("%s round=%d model returned final text_len=%d", trace_prefix, tool_rounds, len(response_text))

                        logger.info(
                            "[CHAT] mode=%s model=%s",
                            "chat_with_tools",
                            model,
                        )
                        logger.info(
                            "%s [LATENCY] generate success in %.1fms",
                            trace_prefix,
                            (time.perf_counter() - gen_t0) * 1000.0,
                        )
                        all_thoughts = _merge_text_segments(accumulated_thoughts)
                        logger.info("%s thought captured: rounds=%d total_thought_len=%d", trace_prefix, tool_rounds, len(all_thoughts))
                        return response_text, all_thoughts
                    empty_summary = _summarize_empty_response(stream_result.get("usage_response"))
                    logger.warning(
                        "%s model gave no final answer in tools mode (batch_tool=%d, pending=%d). Detail: %s",
                        trace_prefix,
                        remote_calls,
                        len(pending_parts or []),
                        empty_summary,
                    )
                    if bool(stream_result.get("malformed_function_call")):
                        called_tools = getattr(handler._tool_call_local, "called_tools", None)
                        called_list = sorted(list(called_tools)) if isinstance(called_tools, set) else []
                        logger.error(
                            "%s [MALFORMED-FC] planned_tools=%s | called_tools=%s | remote_calls=%d | pending_parts=%d",
                            trace_prefix,
                            planned_tool_names,
                            called_list,
                            remote_calls,
                            len(pending_parts or []),
                        )
                        raise RuntimeError("malformed_function_call")
                    raise ValueError("Empty response received")
            except Exception as e:
                error_msg = str(e).lower()
                if "cancelled" in error_msg:
                    raise

                classified = classify_api_error(e)
                logger.warning(
                    "%s generate failed (attempt %d model=%s key #%d): %s",
                    trace_prefix,
                    attempt + 1,
                    model,
                    request_key_index + 1,
                    _format_clean_error(e),
                )

                needs_fallback = (
                    "tool_round_limit_exceeded" in error_msg
                    or "malformed_function_call" in error_msg
                    or status_code == 400
                    or reason_code == "invalid_argument"
                )
                if needs_fallback:
                    logger.error("%s tool execution failed (%s), running fallback without tools", trace_prefix, _format_clean_error(e))
                    try:
                        fallback_config = types.GenerateContentConfig(
                            system_instruction=getattr(config, "system_instruction", None),
                            thinking_config=getattr(config, "thinking_config", None),
                        )
                        fallback_resp = request_client.models.generate_content(
                            model=model,
                            contents=[*history, types.Content(role="user", parts=user_parts)],
                            config=fallback_config,
                        )
                        f_thought, f_answer = _extract_response_text_parts(fallback_resp)
                        clean_answer = strip_internal_markup(f_answer)
                        if clean_answer:
                            all_thoughts = _merge_text_segments([*accumulated_thoughts, f_thought])
                            return clean_answer, all_thoughts
                    except Exception as fallback_err:
                        logger.error("%s fallback without tools failed: %s", trace_prefix, fallback_err)
                    break

                if attempt + 1 >= max_attempts:
                    break

                if handle_api_error_retry(rotate_api_key_fn=lambda: rotate_api_key(handler)):
                    _raise_if_cancelled(handler)
                    attempt += 1
                    continue

                _sleep_or_cancel(handler, 2.0)
                attempt += 1
            finally:
                logger.debug(
                    "[LATENCY] generate took %.1fms",
                    (time.perf_counter() - att_t0) * 1000.0,
                )
    except Exception as e:
        logger.error("%s generate failed after all attempts: %s", trace_prefix, e)
    finally:
        handler._tool_call_local.called_tools = set()
        handler._tool_call_local.native_media_inputs = []

    return "", ""