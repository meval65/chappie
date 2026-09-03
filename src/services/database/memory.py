import logging
import os
import threading
import time
import uuid
import mimetypes
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct, Filter, FieldCondition, Range, PointIdsList, PayloadSchemaType
from src.config import DATABASE_DIR, STORAGE_DIR
from src.services.database.embedding import Embedding
from src.utils.time_utils import now_local

logger = logging.getLogger(__name__)

_MEDIA_MAX_BYTES = 20 * 1024 * 1024


class Memory:
    def __init__(self):
        self.collection = "LTM"
        self.client = QdrantClient(path=os.path.join(DATABASE_DIR, "memory"))
        self.embedding = Embedding()
        self._lock = threading.RLock()
        self._categories: set[str] = set()
        self._types: set[str] = set()
        if not self.client.collection_exists(collection_name=self.collection):
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config=VectorParams(size=self.embedding.dimension, distance=Distance.COSINE)
            )
        self._ensure_payload_indexes()
        self._refresh_categories_and_types()

    def _ensure_payload_indexes(self) -> None:
        return

    def _refresh_categories_and_types(self) -> None:
        categories = set()
        types = set()
        offset = None
        while True:
            records, next_offset = self.client.scroll(
                collection_name=self.collection,
                with_payload=True,
                limit=250,
                offset=offset,
            )
            for record in records:
                payload = getattr(record, "payload", None) or {}
                cat = payload.get("category")
                t = payload.get("type")
                if cat:
                    categories.add(str(cat))
                if t:
                    types.add(str(t))
            if not next_offset or len(records) < 250:
                break
            offset = next_offset
        self._categories = categories
        self._types = types

    def _resolve_media_path(self, stored_path: str) -> str:
        """Stored path is relative to STORAGE_DIR (new) or absolute (legacy). Resolve to absolute."""
        raw = str(stored_path or "").strip()
        if not raw:
            return ""
        # Legacy absolute path — use as-is if exists, otherwise try relative fallback
        if os.path.isabs(raw):
            if os.path.exists(raw):
                return raw
            # Try to interpret as relative to STORAGE_DIR if file moved
            try:
                rel = os.path.relpath(raw, STORAGE_DIR)
                candidate = os.path.join(STORAGE_DIR, rel)
                if os.path.exists(candidate):
                    return candidate
            except Exception:
                pass
            return raw
        return os.path.normpath(os.path.join(STORAGE_DIR, raw))

    def _to_relative(self, abs_path: str) -> str:
        try:
            return os.path.relpath(os.path.abspath(abs_path), os.path.abspath(STORAGE_DIR))
        except Exception:
            return str(abs_path)

    def clear(self) -> None:
        with self._lock:
            if self.client.collection_exists(collection_name=self.collection):
                self.client.delete_collection(collection_name=self.collection)
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config=VectorParams(size=self.embedding.dimension, distance=Distance.COSINE)
            )
            self._ensure_payload_indexes()
            try:
                self.embedding.cache.clear()
            except Exception as e:
                logger.warning("Failed to clear embedding cache: %s", e)
            self._categories.clear()
            self._types.clear()

    def add_media(self, path: list[str], caption: str = None) -> list[str]:
        if not isinstance(path, list) or not path:
            raise ValueError("path must be a non-empty list")
        points: list[PointStruct] = []
        ids: list[str] = []
        for source_path in path:
            clean = str(source_path or "").strip()
            if not clean:
                continue
            if not os.path.exists(clean):
                raise FileNotFoundError(f"Media file not found: {clean}")
            size = os.path.getsize(clean)
            if size <= 0:
                raise ValueError(f"Media file empty: {clean}")
            if size > _MEDIA_MAX_BYTES:
                raise ValueError(f"Media file {size} bytes exceeds limit {_MEDIA_MAX_BYTES} bytes: {clean}")
            with open(clean, "rb") as f:
                data = f.read()
            mime = mimetypes.guess_type(clean)[0] or "image/png"
            vectors = self.embedding.vector(text=caption, image_binary=data, mime_type=mime)
            point_id = str(uuid.uuid4())
            ids.append(point_id)
            stored_path = self._to_relative(clean)
            payload = {
                "type": "media",
                "category": mime,
                "path": stored_path,
                "created_at": now_local().isoformat()
            }
            points.append(PointStruct(id=point_id, vector=vectors, payload=payload))
            self._categories.add(mime)
            self._types.add("media")
        if points:
            self.client.upsert(collection_name=self.collection, points=points)
        return ids

    def list_category(self) -> list[str]:
        return sorted(self._categories)

    def list_type(self) -> list[str]:
        return sorted(self._types)

    def view_memory(self, ids: list[str]) -> list[dict]:
        if not isinstance(ids, list) or not ids:
            return []
        clean_ids = [str(i).strip() for i in ids if str(i).strip()]
        if not clean_ids:
            return []
        retrieved = self.client.retrieve(collection_name=self.collection, ids=clean_ids, with_payload=True)
        return [{"id": record.id, **(record.payload or {})} for record in retrieved]

    def view_media(self, ids: list[str]) -> list[dict]:
        if not isinstance(ids, list) or not ids:
            return []
        clean_ids = [str(i).strip() for i in ids if str(i).strip()]
        if not clean_ids:
            return []
        retrieved = self.client.retrieve(
            collection_name=self.collection,
            ids=clean_ids,
            with_payload=True,
        )
        result_info: list[dict] = []
        for item in retrieved:
            payload = getattr(item, "payload", None) or {}
            if payload.get("type") != "media":
                continue
            stored_path = payload.get("path", "")
            abs_path = self._resolve_media_path(stored_path)
            mime_type = payload.get("category", "image/png")
            if not abs_path or not os.path.exists(abs_path):
                result_info.append({"id": item.id, "path": stored_path, "status": "file tidak ditemukan"})
                continue
            try:
                if os.path.getsize(abs_path) > _MEDIA_MAX_BYTES:
                    result_info.append({"id": item.id, "path": stored_path, "status": "file terlalu besar"})
                    continue
            except Exception:
                pass
            result_info.append({"id": item.id, "path": abs_path, "mime_type": mime_type, "status": "ready"})
        return result_info

    def list_memories(self, limit: int = 5):
        lim = max(1, min(int(limit or 5), 50))
        records, _ = self.client.scroll(
            collection_name=self.collection,
            with_payload=True,
            limit=lim
        )
        return [{"id": record.id, **(record.payload or {})} for record in records]

    def add_memory(self, text: str, type: str, category: str, weight: float = 0.5) -> str:
        clean_text = str(text or "").strip()
        clean_type = str(type or "").strip()
        clean_category = str(category or "").strip()
        if not clean_text:
            raise ValueError("text tidak boleh kosong")
        if not clean_type:
            raise ValueError("type tidak boleh kosong")
        if not clean_category:
            raise ValueError("category tidak boleh kosong")
        try:
            w = float(weight)
        except Exception:
            raise ValueError("weight harus angka 0.0-1.0")
        if not (0.0 <= w <= 1.0):
            raise ValueError("weight harus di rentang 0.0-1.0")
        vector = self.embedding.vector(text=clean_text)
        point_id = str(uuid.uuid4())
        payload = {
            "text": clean_text,
            "type": clean_type,
            "category": clean_category,
            "weight": w,
            "created_at": now_local().isoformat(),
            "updated_at": now_local().isoformat()
        }

        point = PointStruct(
            id=point_id, 
            vector=vector, 
            payload=payload
        )
        self.client.upsert(collection_name=self.collection, points=[point])
        self._categories.add(clean_category)
        self._types.add(clean_type)
        return f"Memori berhasil disimpan (ID: {point_id})."

    def category_search(self, category: str, limit: int = 5) -> list[dict]:
        clean = str(category or "").strip()
        if not clean:
            return []
        lim = max(1, min(int(limit or 5), 50))
        records, _ = self.client.scroll(
            collection_name=self.collection,
            scroll_filter=Filter(
                must=[
                    FieldCondition(
                        key="category",
                        match={"value": clean}
                    )
                ]
            ),
            with_payload=True,
            limit=lim
        )
        return [{"id": record.id, **(record.payload or {})} for record in records]

    def type_search(self, type: str, limit: int = 5) -> list[dict]:
        clean = str(type or "").strip()
        if not clean:
            return []
        lim = max(1, min(int(limit or 5), 50))
        records, _ = self.client.scroll(
            collection_name=self.collection,
            scroll_filter=Filter(
                must=[
                    FieldCondition(
                        key="type",
                        match={"value": clean}
                    )
                ]
            ),
            with_payload=True,
            limit=lim
        )
        return [{"id": record.id, **(record.payload or {})} for record in records]

    def weight_search(self, min_weight: float = 0.0, max_weight: float = 1.0, limit: int = 5) -> list[dict]:
        try:
            lo = float(min_weight)
            hi = float(max_weight)
        except Exception:
            raise ValueError("min_weight/max_weight harus angka")
        if lo > hi:
            lo, hi = hi, lo
        lo = max(0.0, min(lo, 1.0))
        hi = max(0.0, min(hi, 1.0))
        lim = max(1, min(int(limit or 5), 50))
        records, _ = self.client.scroll(
            collection_name=self.collection,
            scroll_filter=Filter(
                must=[
                    FieldCondition(
                        key="weight",
                        range=Range(
                            gte=lo,
                            lte=hi
                        )
                    )
                ]
            ),
            with_payload=True,
            limit=lim
        )
        return [{"id": record.id, **(record.payload or {})} for record in records]

    def semantic_search(self, text: str = None, limit: int = 5, category: str = None, type: str = None, image_binary: bytes = None, mime_type: str = None) -> list[dict]:
        if not text and not image_binary:
            return []
        clean_text = str(text).strip() if isinstance(text, str) else text
        if isinstance(clean_text, str) and not clean_text.strip() and not image_binary:
            return []
        vector = self.embedding.vector(text=clean_text if isinstance(clean_text, str) and clean_text.strip() else None, image_binary=image_binary, mime_type=mime_type)
        
        must_conditions = []
        if category and str(category).strip():
            must_conditions.append(FieldCondition(key="category", match={"value": str(category).strip()}))
        if type and str(type).strip():
            must_conditions.append(FieldCondition(key="type", match={"value": str(type).strip()}))

        query_filter = Filter(must=must_conditions) if must_conditions else None
        lim = max(1, min(int(limit or 5), 50))

        results = self.client.query_points(
            collection_name=self.collection,
            query=vector,
            query_filter=query_filter,
            limit=lim,
            with_payload=True
        )
        points = results.points if hasattr(results, "points") else results
        return [{"id": point.id, "score": point.score, **(point.payload or {})} for point in points]

    def delete(self, ids: list[str]) -> str:
        if not isinstance(ids, list) or not ids:
            raise ValueError("ids harus list tidak kosong")
        clean = [str(i).strip() for i in ids if str(i).strip()]
        if not clean:
            raise ValueError("ids tidak boleh kosong")
        self.client.delete(
            collection_name=self.collection,
            points_selector=PointIdsList(points=clean)
        )
        self._refresh_categories_and_types()
        return f"Berhasil menghapus {len(clean)} data memori."

    def update(self, id: str, text: str = None, weight: float = None, category: str = None, type: str = None) -> dict:
        clean_id = str(id or "").strip()
        if not clean_id:
            raise ValueError("id tidak boleh kosong")
        retrieved = self.client.retrieve(collection_name=self.collection, ids=[clean_id])
        if not retrieved:
            raise ValueError(f"Memory with id {clean_id} not found.")

        existing_payload = dict(getattr(retrieved[0], "payload", None) or {})
        if existing_payload.get("type") == "media":
            raise ValueError("Type is media, not support to update.")
        new_payload = dict(existing_payload)

        if weight is not None:
            try:
                w = float(weight)
            except Exception:
                raise ValueError("weight harus angka 0.0-1.0")
            if not (0.0 <= w <= 1.0):
                raise ValueError("weight harus 0.0-1.0")
            new_payload["weight"] = w
        if category is not None:
            clean_cat = str(category).strip()
            if not clean_cat:
                raise ValueError("category tidak boleh kosong jika di-update")
            new_payload["category"] = clean_cat
        if type is not None:
            clean_type = str(type).strip()
            if not clean_type:
                raise ValueError("type tidak boleh kosong jika di-update")
            new_payload["type"] = clean_type

        new_payload["updated_at"] = now_local().isoformat()

        if text is not None:
            clean_text = str(text).strip()
            if not clean_text:
                raise ValueError("text tidak boleh kosong jika di-update")
            new_payload["text"] = clean_text
            vector = self.embedding.vector(text=clean_text)
            point = PointStruct(
                id=clean_id,
                vector=vector,
                payload=new_payload
            )
            self.client.upsert(collection_name=self.collection, points=[point])
        else:
            self.client.set_payload(
                collection_name=self.collection,
                payload=new_payload,
                points=[clean_id]
            )

        if category is not None:
            self._categories.add(new_payload["category"])
        if type is not None:
            self._types.add(new_payload["type"])
        return new_payload

memory_db = Memory()
