from google.genai import types
from src.services.agent.generation_ops import generate
from src.services.worker.sub_worker.memory.agent import MemoryWorker
from typing import Dict, List
import json
from src.config import WORKER_DIR
import os

instruction = """Kamu adalah Ellen, sub-agent yang bekerja untuk menjadi assistant dari agent utama, kamu tidak pernah berinteraksi langsung dengan user seluruh input berasal dari agent utama, kamu memiliki worker yang bisa kamu gunakan untuk membantu kamu mengerjakan atau mencari tau sesuatu tiap worker bekerja secara independent dengan tools dan state nya masing-masing."""

declaration: Dict[str, types.FunctionDeclaration] = {
    "memory_worker": types.FunctionDeclaration(
        name="memory_worker",
        description="Worker yang memiliki akses CRUD ke database memory LTM, kamu bisa memintanya untuk menjalankan atau mencari tau yang ada pada database memory.",
        parameters=types.Schema(
            type=types.Type.OBJECT,
            properties={
                "input": types.Schema(type=types.Type.STRING, description="Instruksi atau pertanyaan untuk diproses oleh Memory Worker."),
            },
            required=["input"],
        ),
    ),
}

class Ellen:
    def __init__(self, handler):
        self.handler = handler
        self.session_path = os.path.join(WORKER_DIR, "session.json")

        _memory_worker = MemoryWorker(handler)

        def memory_worker(input: str):
            return _memory_worker.run(input)

        self.tools = [memory_worker]
        self.config = types.GenerateContentConfig(
            system_instruction=instruction,
            thinking_config=types.ThinkingConfig(
                thinking_level="high"
            ),
            tools=[types.Tool(function_declarations=list(declaration.values()))],
            tool_config=types.ToolConfig(
                function_calling_config=types.FunctionCallingConfig(
                    mode=types.FunctionCallingConfigMode.AUTO
                )
            ),
            automatic_function_calling=types.AutomaticFunctionCallingConfig(
                disable=True,
            ),
        )

    def run(self, input: str) -> tuple[str, str]:
        os.makedirs(WORKER_DIR, exist_ok=True)

        raw_history = []
        if os.path.exists(self.session_path):
            try:
                with open(self.session_path, "r", encoding="utf-8") as f:
                    raw_history = json.load(f)
                if not isinstance(raw_history, list):
                    raw_history = []
            except Exception:
                raw_history = []

        history = _deserialize_history(raw_history)

        try:
            answer, thought = generate(
                handler=self.handler,
                model="gemini-3.5-flash",
                config=self.config,
                history=history,
                user_parts=[types.Part.from_text(text=input)],
                request_id='Worker',
                tools=self.tools,
                max_tool_rounds=15
            )
        except Exception as e:
            return f"Gagal memproses request pada Ellen: {e}", ""

        tool_history = list(getattr(self.handler._tool_call_local, "tool_history", []) or [])
        if answer:
            raw_history.append({"role": "user", "parts": [input]})
            raw_history.append({
                "role": "model",
                "parts": [answer],
                "tool_history": tool_history
            })
            try:
                with open(self.session_path, "w", encoding="utf-8") as f:
                    json.dump(raw_history[-50:], f, indent=4, ensure_ascii=False)
            except Exception:
                pass

        return answer or "Ellen tidak melempar respon.", thought or ""


def _deserialize_history(raw: list) -> List[types.Content]:
    from src.services.agent.internal_tags import INTERNAL_NOTE, tag
    result = []
    if not isinstance(raw, list):
        return result
    for item in raw:
        if not isinstance(item, dict):
            continue
        role = str(item.get("role") or "user")
        raw_parts = item.get("parts", [])
        if not isinstance(raw_parts, list):
            continue
        parts = [types.Part(text=str(p)) for p in raw_parts if p]

        turn_tools = item.get("tool_history", [])
        if role == "model" and isinstance(turn_tools, list) and turn_tools:
            tool_notes = ["Riwayat eksekusi tool pada putaran ini:"]
            for t in turn_tools:
                if isinstance(t, dict):
                    tool_notes.append(
                        f"- Tool: {t.get('name')} | args: {t.get('args')} -> output: {t.get('output')}"
                    )
            parts.append(types.Part(text=tag(INTERNAL_NOTE, "\n".join(tool_notes))))

        if parts:
            result.append(types.Content(role=role, parts=parts))
    return result
