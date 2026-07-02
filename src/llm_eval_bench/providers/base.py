"""Provider interface: takes a prompt, returns text + token usage."""
from __future__ import annotations
import time
from abc import ABC, abstractmethod
from ..schema import ModelOutput


class Provider(ABC):
    name: str
    price_per_1k: tuple[float, float] = (0.0, 0.0)  # (input, output) per 1K tokens

    @abstractmethod
    def _generate(self, prompt: str) -> tuple[str, int, int]:
        """Return (output_text, prompt_tokens, completion_tokens)."""

    def run(self, record_id: str, prompt: str) -> ModelOutput:
        start = time.perf_counter()
        text, p_tok, c_tok = self._generate(prompt)
        latency_ms = (time.perf_counter() - start) * 1000
        cost = (p_tok / 1000) * self.price_per_1k[0] + (c_tok / 1000) * self.price_per_1k[1]
        return ModelOutput(record_id=record_id, model=self.name, output=text,
            latency_ms=round(latency_ms, 2), prompt_tokens=p_tok,
            completion_tokens=c_tok, cost_usd=round(cost, 6))
