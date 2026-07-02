"""Core data structures for the eval harness."""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import Any


@dataclass
class EvalRecord:
    id: str
    prompt: str
    reference: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ModelOutput:
    record_id: str
    model: str
    output: str
    latency_ms: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0


@dataclass
class ScoredOutput:
    output: ModelOutput
    scores: dict[str, float] = field(default_factory=dict)

    def to_row(self) -> dict[str, Any]:
        row = asdict(self.output)
        row.update({f"metric_{k}": v for k, v in self.scores.items()})
        return row
