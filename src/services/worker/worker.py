from google.genai import types
from src.services.agent.generation_ops import generate

instruction = """"""

class Worker:
    def __init__(self):
        self.history = []
        self.config = types.GenerateContentConfig(
            system_instruction=instruction,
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
            request_id='Worker',
            max_tool_rounds=15
        )
        return answer, thought
