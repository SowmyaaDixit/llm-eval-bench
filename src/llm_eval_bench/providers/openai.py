"""OpenAI provider. Works when `openai` is installed and OPENAI_API_KEY is set."""
from __future__ import annotations
import os
from .base import Provider


class OpenAIProvider(Provider):
    price_per_1k = (0.0025, 0.01)  # update to current rates

    def __init__(self, model: str = "gpt-4o-mini"):
        self.model = model
        self.name = model

    def _generate(self, prompt: str) -> tuple[str, int, int]:
        try:
            from openai import OpenAI
        except ImportError as e:
            raise RuntimeError("pip install openai, or use the mock providers.") from e
        if not os.getenv("OPENAI_API_KEY"):
            raise RuntimeError("Set OPENAI_API_KEY or use the mock providers.")
        client = OpenAI()
        resp = client.chat.completions.create(model=self.model,
            messages=[{"role": "user", "content": prompt}])
        text = resp.choices[0].message.content
        u = resp.usage
        return text, u.prompt_tokens, u.completion_tokens
