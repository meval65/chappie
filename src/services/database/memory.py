import os
import uuid
import mimetypes
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct, Filter, FieldCondition, Range, PointIdsList
from src.config import DATABASE_DIR
from src.services.database.embedding import Embedding
from src.utils.time_utils import now_local

class Memory:
    def __init__(self):
        self.collection = "LTM"
        self.client = QdrantClient(path=os.path.join(DATABASE_DIR, "memory"))
        self.embedding = Embedding()
        if not self.client.collection_exists(collection_name=self.collection):
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config=VectorParams(size=self.embedding.dimension, distance=Distance.COSINE)
            )

    def add_media(self, path: list[str], caption: str = None) -> list[str]:
        ids = []
        for source_path in path:
            if not os.path.exists(source_path):
                raise FileNotFoundError(f"Media file not found: {source_path}")
            with open(source_path, "rb") as f:
                data = f.read()
            mime = mimetypes.guess_type(source_path)[0] or "image/png"
            vectors = self.embedding.vector(text=caption, image_binary=data, mime_type=mime)
            point_id = str(uuid.uuid4())
            ids.append(point_id)
            payload = {
                "type": "media",
                "category": mime,
                "path": source_path,
                "created_at": now_local().isoformat()
            }
            self.client.upsert(collection_name=self.collection, points=[PointStruct(id=point_id, vector=vectors, payload=payload)])
        return ids


    def list_category(self) -> list[str]:
        records, _ = self.client.scroll(
            collection_name=self.collection,
            with_payload=True,
            limit=10000
        )
        categories = set()
        for record in records:
            cat = record.payload.get("category")
            if cat:
                categories.add(cat)
        return list(categories)
    
    def list_type(self) -> list[str]:
        records, _ = self.client.scroll(
            collection_name=self.collection,
            with_payload=True,
            limit=10000
        )
        types = set()
        for record in records:
            t = record.payload.get("type")
            if t:
                types.add(t)
        return list(types)

    def view_memory(self, id: list[str]) -> list[dict]:
        retrieved = self.client.retrieve(collection_name=self.collection, ids=id)
        return [{"id": record.id, **record.payload} for record in retrieved]

    def view_media(self, handler, id: list[str]) -> list[dict]:
        retrieved = self.client.retrieve(
            collection_name=self.collection, 
            ids=id, 
            with_payload=True,
        )
        result_info = []
        staged = getattr(handler._tool_call_local, "native_media_inputs", [])
        if not isinstance(staged, list):
            staged = []

        for i in retrieved:
            if i.payload.get("type") == "media":
                file_path = i.payload.get("path")
                mime_type = i.payload.get("category", "image/png")
                if os.path.exists(file_path):
                    with open(file_path, "rb") as f:
                        media_bytes = f.read()
                    staged.append({
                        "data": media_bytes,
                        "mime_type": mime_type,
                        "kind": "image",
                        "path": file_path,
                    })
                    result_info.append({"id": i.id, "path": file_path, "status": "gambar berhasil di load"})

        handler._tool_call_local.native_media_inputs = staged
        return result_info

    def list_memories(self, limit: int = 5):
        records, _ = self.client.scroll(
            collection_name=self.collection,
            limit=limit
        )
        return [{"id": record.id, **record.payload} for record in records]

    def add_memory(self, text: str, type: str, category: str, weight: float = 0.5) -> str:
        vector = self.embedding.vector(text=text)
        point_id = str(uuid.uuid4())
        payload = {
            "text": text,
            "type": type,
            "category": category,
            "weight": weight,
            "created_at": now_local().isoformat(),
            "updated_at": now_local().isoformat()
        }

        point = PointStruct(
            id=point_id, 
            vector=vector, 
            payload=payload
        )
        self.client.upsert(collection_name=self.collection, points=[point])
        return point_id

    def category_search(self, category: str, limit: int = 5) -> list[dict]:
        records, _ = self.client.scroll(
            collection_name=self.collection,
            scroll_filter=Filter(
                must=[
                    FieldCondition(
                        key="category",
                        match={"value": category}
                    )
                ]
            ),
            limit=limit
        )
        return [{"id": record.id, **record.payload} for record in records]

    def type_search(self, type: str, limit: int = 5) -> list[dict]:
        records, _ = self.client.scroll(
            collection_name=self.collection,
            scroll_filter=Filter(
                must=[
                    FieldCondition(
                        key="type",
                        match={"value": type}
                    )
                ]
            ),
            limit=limit
        )
        return [{"id": record.id, **record.payload} for record in records]

    def weight_search(self, min_weight: float = 0.0, max_weight: float = 1.0, limit: int = 5) -> list[dict]:
        records, _ = self.client.scroll(
            collection_name=self.collection,
            scroll_filter=Filter(
                must=[
                    FieldCondition(
                        key="weight",
                        range=Range(
                            gte=min_weight,
                            lte=max_weight
                        )
                    )
                ]
            ),
            limit=limit
        )
        return [{"id": record.id, **record.payload} for record in records]

    def semantic_search(self, text: str = None, limit: int = 5, category: str = None, type: str = None, image_binary: bytes = None, mime_type: str = None) -> list[dict]:
        if not text and not image_binary:
            return []
        vector = self.embedding.vector(text=text, image_binary=image_binary, mime_type=mime_type)
        
        must_conditions = []
        if category:
            must_conditions.append(FieldCondition(key="category", match={"value": category}))
        if type:
            must_conditions.append(FieldCondition(key="type", match={"value": type}))

        query_filter = Filter(must=must_conditions) if must_conditions else None

        results = self.client.query_points(
            collection_name=self.collection,
            query=vector,
            query_filter=query_filter,
            limit=limit,
            with_payload=True
        )
        points = results.points if hasattr(results, "points") else results
        return [{"id": point.id, "score": point.score, **(point.payload or {})} for point in points]

    def delete(self, ids: list[str]) -> None:
        self.client.delete(
            collection_name=self.collection,
            points_selector=PointIdsList(points=ids)
        )

    def update(self, id: str, text: str = None, weight: float = None, category: str = None, type: str = None) -> dict:
        retrieved = self.client.retrieve(collection_name=self.collection, ids=[id])
        if not retrieved:
            raise ValueError(f"Memory with id {id} not found.")

        existing_payload = retrieved[0].payload
        if existing_payload["type"] == "media":
            raise ValueError("Type is media, not support to update.")
        new_payload = dict(existing_payload)

        if weight is not None:
            new_payload["weight"] = weight
        if category is not None:
            new_payload["category"] = category
        if type is not None:
            new_payload["type"] = type

        new_payload["updated_at"] = now_local().isoformat()

        if text is not None:
            new_payload["text"] = text
            vector = self.embedding.vector(text=text)
            point = PointStruct(
                id=id,
                vector=vector,
                payload=new_payload
            )
            self.client.upsert(collection_name=self.collection, points=[point])
        else:
            self.client.set_payload(
                collection_name=self.collection,
                payload=new_payload,
                points=[id]
            )

        return new_payload

memory_db = Memory()