import os
import uuid
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct, Filter, FieldCondition, Range, PointIdsList
from src.config import DATABASE_DIR
from src.services.database.embedding import Embedding
from src.utils.time_utils import now_local
import shutil
import mimetypes

class Memory:
    def __init__(self):
        self.collection = "LTM"
        self.client = QdrantClient(path=DATABASE_DIR)
        self.media_path = os.path.join(DATABASE_DIR, "media")
        if not os.path.exists(self.media_path):
            os.makedirs(self.media_path)
        self.embedding = Embedding()
        if not self.client.collection_exists(collection_name=self.collection):
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config=VectorParams(size=self.embedding.dimension, distance=Distance.COSINE)
            )

    def add_media(self, path: list[str], caption:str=None) -> list[str]:
        media_bytes = []
        media_path = []
        mime_types = []
        for i in path:
            if os.path.exists(i):
                with open(i, "rb") as f:
                    media_bytes.append(f.read())
                shutil.copy2(i, os.path.join(self.media_path, os.path.basename(i)))
                media_path.append(os.path.join(self.media_path, os.path.basename(i)))
                mime_types.append(mimetypes.guess_type(i)[0])
            else:
                raise FileNotFoundError(f"Media file not found: {i}")
        id = []
        for i in media_path:
            vectors = self.embedding.vector(teks=caption, image_binary=media_bytes[media_path.index(i)])
            point_id = str(uuid.uuid4())
            id.append(point_id)
            payload = {
                "type": "media",
                "sub_type": mime_types[media_path.index(i)],
                "path": media_path[media_path.index(i)],
                "created_at": now_local().isoformat()
            }
            point = PointStruct(
                id=point_id,
                vector=vectors,
                payload=payload
            )
            self.client.upsert(collection_name=self.collection, points=[point])
        return id

    def add_memory(self, teks: str, type: str, category: str, weight: float = 0.5, graph: list[str] = None) -> str:
        vector = self.embedding.vector(teks=teks)
        point_id = str(uuid.uuid4())
        payload = {
            "text": teks,
            "type": type,
            "category": category,
            "weight": weight,
            "graph": graph,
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

    def semantic_search(self, teks: str, limit: int = 5, category: str = None, type: str = None) -> list[dict]:
        vector = self.embedding.vector(teks=teks)
        
        must_conditions = []
        if category:
            must_conditions.append(FieldCondition(key="category", match={"value": category}))
        if type:
            must_conditions.append(FieldCondition(key="type", match={"value": type}))

        query_filter = Filter(must=must_conditions) if must_conditions else None

        results = self.client.search(
            collection_name=self.collection,
            query_vector=vector,
            query_filter=query_filter,
            limit=limit
        )
        return [{"id": result.id, "score": result.score, **result.payload} for result in results]

    def delete(self, ids: list[str] | list[int]) -> None:
        self.client.delete(
            collection_name=self.collection,
            points_selector=PointIdsList(points=ids)
        )

    def update(self, id: str | int, teks: str = None, weight: float = None, category: str = None, type: str = None, graph: list[str] = None) -> dict:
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
        if graph is not None:
            new_payload["graph"] = graph

        if teks is not None:
            new_payload["text"] = teks
            vector = self.embedding.vector(teks=teks)
        else:
            vector = self.client.retrieve(collection_name=self.collection, ids=[id], with_vectors=True)[0].vector

        new_payload["updated_at"] = now_local().isoformat()

        point = PointStruct(
            id=id,
            vector=vector,
            payload=new_payload
        )
        self.client.upsert(collection_name=self.collection, points=[point])
        return new_payload

memory_db = Memory()