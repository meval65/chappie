from src.services.agent.generation_ops import get_global_client
from google.genai import types
from src.config import DATABASE_DIR
from diskcache import Cache
import hashlib
import os

class Embedding:
    def __init__(self):
        self.cache = Cache(os.path.join(DATABASE_DIR, "./cache"))
        self.model = "gemini-embedding-2"
        self.dimension = 1536

    def vector(self, text: str = None, image_binary: bytes = None, mime_type: str = None) -> list[float]:
        parts = []
        if text:
            parts.append(types.Part.from_text(text=text))
        if image_binary:
            resolved_mime = mime_type or "image/png"
            parts.append(types.Part.from_bytes(data=image_binary, mime_type=resolved_mime))

        if not parts:
            raise ValueError("At least one of text or image_binary must be provided.")

        cache_key = _build_cache_key(text, image_binary)
        cached = self.cache.get(cache_key)
        if cached is not None:
            return cached

        client = get_global_client()
        if client is None:
            raise RuntimeError("Global client belum diinisialisasi.")

        response = client.models.embed_content(
            model=self.model,
            contents=parts,
            config=types.EmbedContentConfig(
                output_dimensionality=self.dimension
            )
        )
        vec = list(response.embeddings[0].values)
        self.cache.set(cache_key, vec)
        return vec


def _build_cache_key(text: str = None, image_binary: bytes = None) -> str:
    parts = []
    if text:
        # Truncate to avoid huge diskcache keys (text can be 2k+ chars)
        clean = str(text).strip()
        if len(clean) > 2000:
            parts.append(f"t:{hashlib.sha256(clean.encode('utf-8')).hexdigest()}")
        else:
            parts.append(f"t:{clean}")
    if image_binary:
        parts.append(f"i:{hashlib.sha256(image_binary).hexdigest()}")
    return "|".join(parts)
