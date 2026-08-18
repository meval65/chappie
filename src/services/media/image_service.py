import os
import logging
from typing import Dict

import PIL.Image

from src.config import (
    MAX_IMAGE_PIXELS,
    MAX_FILE_SIZE,
)

logger = logging.getLogger(__name__)


def validate_image_file(path: str, max_bytes: int = MAX_FILE_SIZE) -> Dict:
    candidate = str(path or "").strip()
    if not candidate:
        return {"ok": False, "error": "path gambar kosong"}
    if not os.path.isfile(candidate):
        return {"ok": False, "error": "file gambar tidak ditemukan"}
    try:
        size_bytes = os.path.getsize(candidate)
    except OSError as e:
        return {"ok": False, "error": f"gagal membaca ukuran file: {e}"}
    if size_bytes <= 0:
        return {"ok": False, "error": "file gambar kosong"}
    if max_bytes > 0 and size_bytes > int(max_bytes):
        return {"ok": False, "error": f"ukuran file melebihi batas {int(max_bytes)} bytes"}
    try:
        with PIL.Image.open(candidate) as img:
            width, height = img.size
            if width <= 0 or height <= 0:
                return {"ok": False, "error": "dimensi gambar tidak valid"}
            frame_count = int(getattr(img, "n_frames", 1) or 1)
            return {
                "ok": True,
                "path": candidate,
                "size_bytes": int(size_bytes),
                "width": int(width),
                "height": int(height),
                "megapixels": float((width * height) / 1_000_000.0),
                "is_animated": bool(getattr(img, "is_animated", False)),
                "frame_count": frame_count,
            }
    except Exception as e:
        return {"ok": False, "error": f"file bukan gambar yang valid: {e}"}


def resize_image_if_needed(path: str, max_dim: int = MAX_IMAGE_PIXELS) -> None:
    try:
        with PIL.Image.open(path) as img:
            if getattr(img, "is_animated", False):
                logger.info(f"[IMG-RESIZE] Skip animated image: {path}")
                return
            if max(img.size) > max_dim:
                ext = os.path.splitext(path)[1].lower()
                target_mode = "RGBA" if ext in (".png", ".webp") and img.mode in ("RGBA", "LA", "P") else "RGB"
                img_converted = img.convert(target_mode)
                img_converted.thumbnail((max_dim, max_dim), PIL.Image.LANCZOS)
                if ext in (".jpg", ".jpeg"):
                    img_converted.save(path, format="JPEG", quality=85, optimize=True)
                elif ext == ".webp":
                    img_converted.save(path, format="WEBP", quality=85, method=6)
                elif ext == ".png":
                    img_converted.save(path, format="PNG", optimize=True)
                else:
                    img_converted.save(path, format="JPEG", quality=85, optimize=True)
                logger.info(f"[IMG-RESIZE] Resized to max {max_dim}px (ext={ext or 'n/a'}): {path}")
    except Exception as e:
        logger.warning(f"[IMG-RESIZE] Failed: {e}")
