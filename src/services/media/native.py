import mimetypes
import os
from typing import Dict


NATIVE_INLINE_MAX_BYTES = 100 * 1024 * 1024
NATIVE_INLINE_PDF_MAX_BYTES = 50 * 1024 * 1024

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".heic", ".heif"}
PDF_EXTENSIONS = {".pdf"}
AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".aac", ".ogg", ".flac", ".webm"}
VIDEO_EXTENSIONS = {".mp4", ".mpeg", ".mpg", ".mov", ".avi", ".webm", ".mkv"}

_MIME_BY_EXT = {
    ".pdf": "application/pdf",
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
    ".m4a": "audio/mp4",
    ".aac": "audio/aac",
    ".ogg": "audio/ogg",
    ".flac": "audio/flac",
    ".mp4": "video/mp4",
    ".mpeg": "video/mpeg",
    ".mpg": "video/mpeg",
    ".mov": "video/quicktime",
    ".avi": "video/x-msvideo",
    ".webm": "video/webm",
    ".mkv": "video/x-matroska",
}


def classify_media(filename: str = "", content_type: str = "") -> Dict[str, object]:
    raw_filename = str(filename or "").strip()
    mime = str(content_type or "").strip().lower()
    ext = os.path.splitext(raw_filename)[1].lower()
    guessed_mime, _ = mimetypes.guess_type(raw_filename)
    resolved_mime = mime or _MIME_BY_EXT.get(ext) or str(guessed_mime or "").strip().lower()

    if resolved_mime.startswith("image/") or ext in IMAGE_EXTENSIONS:
        return {"kind": "image", "mime_type": resolved_mime or "image/jpeg", "native": True, "ext": ext}
    if resolved_mime == "application/pdf" or ext in PDF_EXTENSIONS:
        return {"kind": "document", "mime_type": "application/pdf", "native": True, "ext": ext or ".pdf"}
    if resolved_mime.startswith("audio/") or ext in AUDIO_EXTENSIONS:
        return {"kind": "audio", "mime_type": resolved_mime or _MIME_BY_EXT.get(ext) or "audio/mpeg", "native": True, "ext": ext}
    if resolved_mime.startswith("video/") or ext in VIDEO_EXTENSIONS:
        return {"kind": "video", "mime_type": resolved_mime or _MIME_BY_EXT.get(ext) or "video/mp4", "native": True, "ext": ext}

    return {"kind": "document", "mime_type": resolved_mime or "application/octet-stream", "native": False, "ext": ext}


def native_inline_limit_bytes(mime_type: str) -> int:
    if str(mime_type or "").strip().lower() == "application/pdf":
        return NATIVE_INLINE_PDF_MAX_BYTES
    return NATIVE_INLINE_MAX_BYTES


def is_native_media(kind: str, mime_type: str = "") -> bool:
    clean_kind = str(kind or "").strip().lower()
    clean_mime = str(mime_type or "").strip().lower()
    if clean_kind == "image" or clean_mime.startswith("image/"):
        return True
    if clean_kind == "document" and clean_mime == "application/pdf":
        return True
    if clean_kind == "audio" or clean_mime.startswith("audio/"):
        return True
    if clean_kind == "video" or clean_mime.startswith("video/"):
        return True
    return False
