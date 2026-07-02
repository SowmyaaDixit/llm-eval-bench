"""Anthropic provider. Works when `anthropic` is installed and ANTHROPIC_API_KEY is set."""
from __future__ import annotations
import os
from .base import Provider


class AnthropicProvider(Provider):
    price_per_1k = (0.003, 0.015)  # update to current rates

    def __init__(self, model: str = "claude-sonnet-4-6"):
        self.model = model
        self.name = model

    def _generate(self, prompt: str) -> tuple[str, int, int]:
        try:
            import anthropic
        except ImportError as e:
            raise RuntimeError("pip install anthropic, set ANTHROPIC_API_KEY, or use --models mock-good,mock-weak") from e
        if not os.getenv("ANTHROPIC_API_KEY"):
            raise RuntimeError("Set ANTHROPIC_API_KEY or use the mock providers.")
        client = anthropic.Anthropic()
        resp = client.messages.create(model=self.model, max_tokens=512,
            system="Answer in one concise sentence. No preamble.",
            messages=[{"role": "user", "content": prompt}])
        text = resp.content[0].text
        u = getattr(resp, "usage", None)
        p = getattr(u, "input_tokens", len(prompt.split())) if u else len(prompt.split())
        c = getattr(u, "output_tokens", len(text.split())) if u else len(text.split())
        return text, p, c
