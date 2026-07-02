"""Local HuggingFace model provider stub (wire up transformers when you want it)."""
from __future__ import annotations
from .base import Provider


class LocalHFProvider(Provider):
    def __init__(self, model: str = "mistralai/Mistral-7B-Instruct-v0.2"):
        self.model = model
        self.name = model.split("/")[-1]

    def _generate(self, prompt: str) -> tuple[str, int, int]:
        raise NotImplementedError("Wire up transformers here; stubbed so the repo runs offline via mocks.")
