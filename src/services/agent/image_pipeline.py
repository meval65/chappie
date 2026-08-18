import logging
import os
from dataclasses import dataclass
from typing import List, Optional

from google.genai import types

from src.services.agent import internal_tags as it
from src.services.agent.media_ops import native_part_from_path
from src.services.media.image_service import resize_image_if_needed, validate_image_file
from src.services.media.native import IMAGE_EXTENSIONS
from src.utils import normalize_image_paths

logger = logging.getLogger(__name__)


@dataclass
class PreparedImageInputs:
    user_text: str
    primary_image_parts: List[types.Part]
    reply_visual_parts: List[types.Part]
    native_media_parts: List[types.Part]
    stored_image_paths: List[str]


def prepare_image_inputs(
    user_text: str,
    image_path: Optional[str],
    image_paths: Optional[List[str]] = None,
    reply_image_paths: Optional[List[str]] = None,
    native_media_paths: Optional[List[str]] = None,
) -> PreparedImageInputs:
    combined_user_text = str(user_text or "")
    primary_image_parts: List[types.Part] = []
    reply_visual_parts: List[types.Part] = []
    native_media_parts: List[types.Part] = []
    stored_image_paths: List[str] = []

    inbound_image_paths = normalize_image_paths(image_path, image_paths)

    for candidate_path in inbound_image_paths:
        if not os.path.isfile(candidate_path):
            continue
        try:
            native_part = native_part_from_path(candidate_path)
            if native_part is None:
                raise ValueError("file tidak bisa disiapkan sebagai media native")
            primary_image_parts.append(native_part)
            stored_image_paths.append(candidate_path)
        except Exception as e:
            logger.error("Failed ingesting inbound media %s: %s", candidate_path, e)

    for candidate_path in reply_image_paths or []:
        clean = str(candidate_path or "").strip()
        if not clean or not os.path.isfile(clean):
            continue
        try:
            validation = validate_image_file(clean)
            if not validation.get("ok"):
                raise ValueError(str(validation.get("error") or "invalid image"))
            native_part = native_part_from_path(clean)
            if native_part is None:
                raise ValueError("gambar reply tidak bisa disiapkan sebagai media native")
            reply_visual_parts.append(
                types.Part(
                    text=it.tag(it.INTERNAL_NOTE, "Kontext: ini media visual dari pesan yang direply user, bukan upload baru pada request saat ini.")
                )
            )
            reply_visual_parts.append(native_part)
        except Exception as e:
            logger.error("Failed ingesting reply image %s: %s", clean, e)

    for candidate_path in native_media_paths or []:
        clean = str(candidate_path or "").strip()
        if not clean or not os.path.isfile(clean):
            continue
        try:
            native_part = native_part_from_path(clean)
            if native_part is not None:
                native_media_parts.append(native_part)
        except Exception as e:
            logger.error("Failed ingesting native media %s: %s", clean, e)

    return PreparedImageInputs(
        user_text=combined_user_text,
        primary_image_parts=primary_image_parts,
        reply_visual_parts=reply_visual_parts,
        native_media_parts=native_media_parts,
        stored_image_paths=stored_image_paths,
    )


def build_user_message_parts(
    user_text: str,
    primary_image_parts: List[types.Part],
    reply_visual_parts: List[types.Part],
    native_media_parts: List[types.Part],
    image_paths: List[str],
    doc_artifact_tags: Optional[List[str]] = None,
) -> List[types.Part]:
    combined_text = str(user_text or "")
    media_path_lines: List[str] = []

    for idx, path in enumerate(image_paths, start=1):
        media_path_lines.append(it.tag(it.INTERNAL_ARTIFACT, path, {"type": "workspace_image", "id": idx}))
        media_path_lines.append(
            it.tag(it.INTERNAL_NOTE, "File gambar ini tersedia di workspace host dan boleh kamu akses langsung via tools yang tersedia.")
        )

    for doc_tag in doc_artifact_tags or []:
        if doc_tag and str(doc_tag).strip():
            media_path_lines.append(str(doc_tag).strip())

    if media_path_lines:
        path_block = "\n".join(media_path_lines)
        combined_text = f"{combined_text}\n\n{path_block}".strip() if combined_text else path_block

    user_parts: List[types.Part] = [types.Part(text=combined_text)]
    user_parts.extend(primary_image_parts)
    user_parts.extend(reply_visual_parts)
    user_parts.extend(native_media_parts)
    return user_parts


def schedule_image_postprocess(image_paths: Optional[List[str]], request_id: str = "") -> List[str]:
    paths: List[str] = []
    for item in image_paths or []:
        clean = str(item or "").strip()
        if clean and clean not in paths:
            paths.append(clean)
    if not paths:
        return []

    for path in paths:
        try:
            ext = os.path.splitext(path)[1].lower()
            if os.path.isfile(path) and ext in IMAGE_EXTENSIONS:
                resize_image_if_needed(path)
        except Exception as e:
            logger.warning("[POST-IMG][%s] Failed normalizing '%s': %s", request_id, path, e)
    return paths
