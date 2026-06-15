from __future__ import annotations

import base64
import mimetypes
import os
from pathlib import Path
from typing import Any
from openai import OpenAI

DEFAULT_INSTRUCTIONS = (
    "You are a medical vision assistant that analyzes facial images for signs of facial palsy. "
    'If the image does not provide enough information to answer a question, reply with "insufficient evidence to answer".'
)
DEFAULT_PROMPT = (
    'Describe any visible signs of facial palsy in this image. If the image does not provide enough '
    'information, reply with "insufficient evidence to answer".'
)

def encode_image(image_path: str | Path) -> str:
    path = Path(image_path)
    with path.open("rb") as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")

def build_data_url(image_path: str | Path) -> str:
    path = Path(image_path)
    mime_type, _ = mimetypes.guess_type(path.name)
    if mime_type is None:
        mime_type = "application/octet-stream"
    return f"data:{mime_type};base64,{encode_image(path)}"

class VQAModel:
    def __init__(self, model=None, instructions=DEFAULT_INSTRUCTIONS, api_key=None):
        self.model = model or os.environ.get("OPENAI_MODEL", "gpt-4.1-mini")
        self.instructions = instructions

        resolved_api_key = api_key or os.environ.get("OPENAI_API_KEY")

        self.client = OpenAI(api_key=resolved_api_key)

    def _build_input(self, prompt: str, image_path: str | Path) -> list[dict[str, Any]]:
        path = Path(image_path)
        if not path.is_file():
            raise FileNotFoundError(f"Image not found: {path}")

        return [
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": prompt},
                    {"type": "input_image", "image_url": build_data_url(path)},
                ],
            }
        ]

    # Single sample prediction
    def predict(self, image_path, prompt=DEFAULT_PROMPT, instructions=None):
        response = self.client.responses.create(model=self.model, instructions=instructions or self.instructions, input=self._build_input(prompt=prompt, image_path=image_path))
        return response.output_text

    # Wrapper over single image prediction scaled to a batch
    def predict_questions(self, image_path, questions, instructions=None):
        return {
            question_name: self.predict(image_path=image_path, prompt=question_text, instructions=instructions) for question_name, question_text in questions.items()
        }