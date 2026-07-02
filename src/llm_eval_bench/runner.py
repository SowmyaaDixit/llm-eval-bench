"""Run a set of providers over a dataset and score each output."""
from __future__ import annotations
from .schema import EvalRecord, ScoredOutput
from .metrics import METRICS
from .providers import build_provider, register_reference


def run_eval(records: list[EvalRecord], model_keys: list[str],
             metric_keys: list[str]) -> list[ScoredOutput]:
    for rec in records:
        register_reference(rec.prompt, rec.reference)  # enables offline mocks
    providers = [build_provider(k) for k in model_keys]
    metrics = {k: METRICS[k] for k in metric_keys}
    results: list[ScoredOutput] = []
    for provider in providers:
        for rec in records:
            out = provider.run(rec.id, rec.prompt)
            scores = {name: round(fn(out.output, rec.reference, rec.prompt), 4)
                      for name, fn in metrics.items()}
            results.append(ScoredOutput(output=out, scores=scores))
    return results
