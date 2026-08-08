from google.genai import types
from src.services.agent.generation_ops import generate
from src.services.database.memory import memory_db
from typing import Dict

instruction = """Kamu adalah Memory Worker. Tugasmu adalah mengelola dan mencari memori dalam Long-Term Memory (LTM) menggunakan tool yang tersedia."""

declaration: Dict[str, types.FunctionDeclaration] = {
    "add_memory": types.FunctionDeclaration(
        name="add_memory",
        description="Menyimpan data memori teks baru ke dalam database Long-Term Memory (LTM).",
        parameters=types.Schema(
            type=types.Type.OBJECT,
            properties={
                "teks": types.Schema(type=types.Type.STRING, description="Konten teks memori yang ingin disimpan."),
                "type": types.Schema(type=types.Type.STRING, description="Tipe memori."),
                "category": types.Schema(type=types.Type.STRING, description="Kategori memori."),
                "weight": types.Schema(type=types.Type.NUMBER, description="Bobot prioritas memori dari 0.0 sampai 1.0."),
                "graph": types.Schema(type=types.Type.ARRAY, items=types.Schema(type=types.Type.STRING), description="Daftar entitas/relasi graf terkait opsional."),
            },
            required=["teks", "type", "category"],
        ),
    ),

    "category_search": types.FunctionDeclaration(
        name="category_search",
        description="Mencari daftar memori berdasarkan kategori spesifik.",
        parameters=types.Schema(
            type=types.Type.OBJECT,
            properties={
                "category": types.Schema(type=types.Type.STRING, description="Nama kategori yang dicari."),
                "limit": types.Schema(type=types.Type.INTEGER, description="Jumlah maksimal hasil yang dikembalikan (default 5)."),
            },
            required=["category"],
        ),
    ),

    "type_search": types.FunctionDeclaration(
        name="type_search",
        description="Mencari daftar memori berdasarkan tipe spesifik.",
        parameters=types.Schema(
            type=types.Type.OBJECT,
            properties={
                "type": types.Schema(type=types.Type.STRING, description="Tipe memori yang dicari."),
                "limit": types.Schema(type=types.Type.INTEGER, description="Jumlah maksimal hasil yang dikembalikan (default 5)."),
            },
            required=["type"],
        ),
    ),

    "weight_search": types.FunctionDeclaration(
        name="weight_search",
        description="Mencari daftar memori berdasarkan rentang bobot (weight).",
        parameters=types.Schema(
            type=types.Type.OBJECT,
            properties={
                "min_weight": types.Schema(type=types.Type.NUMBER, description="Bobot minimal (default 0.0)."),
                "max_weight": types.Schema(type=types.Type.NUMBER, description="Bobot maksimal (default 1.0)."),
                "limit": types.Schema(type=types.Type.INTEGER, description="Jumlah maksimal hasil yang dikembalikan (default 5)."),
            },
        ),
    ),

    "semantic_search": types.FunctionDeclaration(
        name="semantic_search",
        description="Mencari memori secara kemiripan makna/vektor (semantic search) berdasarkan query teks.",
        parameters=types.Schema(
            type=types.Type.OBJECT,
            properties={
                "teks": types.Schema(type=types.Type.STRING, description="Query teks pencarian."),
                "limit": types.Schema(type=types.Type.INTEGER, description="Jumlah maksimal hasil yang dikembalikan (default 5)."),
                "category": types.Schema(type=types.Type.STRING, description="Filter kategori opsional."),
                "type": types.Schema(type=types.Type.STRING, description="Filter tipe memori opsional."),
            },
            required=["teks"],
        ),
    ),

    "delete": types.FunctionDeclaration(
        name="delete",
        description="Menghapus satu atau beberapa data memori berdasarkan daftar ID point.",
        parameters=types.Schema(
            type=types.Type.OBJECT,
            properties={
                "ids": types.Schema(type=types.Type.ARRAY, items=types.Schema(type=types.Type.STRING), description="Daftar ID memori yang akan dihapus."),
            },
            required=["ids"],
        ),
    ),

    "update": types.FunctionDeclaration(
        name="update",
        description="Memperbarui isi, bobot, kategori, tipe, atau graf dari data memori yang sudah ada berdasarkan ID.",
        parameters=types.Schema(
            type=types.Type.OBJECT,
            properties={
                "id": types.Schema(type=types.Type.STRING, description="ID memori yang ingin diperbarui."),
                "teks": types.Schema(type=types.Type.STRING, description="Teks baru opsional."),
                "weight": types.Schema(type=types.Type.NUMBER, description="Bobot baru opsional."),
                "category": types.Schema(type=types.Type.STRING, description="Kategori baru opsional."),
                "type": types.Schema(type=types.Type.STRING, description="Tipe baru opsional."),
                "graph": types.Schema(type=types.Type.ARRAY, items=types.Schema(type=types.Type.STRING), description="Daftar relasi graf baru opsional."),
            },
            required=["id", "teks"],
        ),
    ),
}

class MemoryWorker:
    def __init__(self):
        self.history = []
        self.executable_tools = [
            memory_db.add_memory,
            memory_db.category_search,
            memory_db.type_search,
            memory_db.weight_search,
            memory_db.semantic_search,
            memory_db.delete,
            memory_db.update,
        ]
        self.config = types.GenerateContentConfig(
            system_instruction=instruction,
            tools=declaration,
            thinking_config=types.ThinkingConfig(
                thinking_level="high"
            )
        )

    def run(self, handler, input_text: str) -> tuple[str, str]:
        answer, thought = generate(
            handler=handler,
            model="gemini-3.6-flash",
            config=self.config,
            history=self.history,
            user_parts=[types.Part.from_text(text=input_text)],
            request_id='sub_worker_memory',
            max_tool_rounds=15
        )
        return answer, thought
