from ..agent.generation_ops import get_client_snapshot
from google.genai import types
import mimetypes

class Embedding:
    def __init__(self):
        self.api, self.client = get_client_snapshot(self)
        self.model = "models/gemini-embedding-2"
        self.dimension = 1536
    
    def vector(self, teks: str=None, image_binary: bytes = None) -> list[float]:
        contents = []
        if teks:
            contents.append(types.EmbedContentInput(text=teks))
        if image_binary:
            contents.append(types.EmbedContentInput(image=types.ImageData(mime_type=mimetypes.guess_type(image_binary), data=image_binary)))
            

        if not contents:
            raise ValueError("At least one of teks or image_binary must be provided.")
        response = self.client.models.embed_content(
            model=self.model,
            contents=contents,
            config=types.EmbedContentConfig(
                output_dimensionality=self.dimension
            )
        )
        return response.embedding
