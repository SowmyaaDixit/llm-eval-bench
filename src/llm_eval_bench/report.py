"""Aggregate scored outputs into a per-model leaderboard (markdown + json)."""
from __future__ import annotations
import json
from collections import defaultdict
from pathlib import Path
from .schema import ScoredOutput


def aggregate(results: list[ScoredOutput]) -> dict[str, dict[str, float]]:
    by_model: dict[str, list[ScoredOutput]] = defaultdict(list)
    for r in results:
        by_model[r.output.model].append(r)
    summary = {}
    for model, rows in by_model.items():
        n = len(rows)
        names = rows[0].scores.keys()
        agg = {m: round(sum(r.scores[m] for r in rows) / n, 4) for m in names}
        agg["avg_latency_ms"] = round(sum(r.output.latency_ms for r in rows) / n, 2)
        agg["total_cost_usd"] = round(sum(r.output.cost_usd for r in rows), 6)
        agg["n"] = n
        summary[model] = agg
    return summary


def to_markdown(summary: dict[str, dict[str, float]]) -> str:
    if not summary:
        return "_No results._"
    cols = list(next(iter(summary.values())).keys())
    lines = ["| model | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 1)]
    for model, agg in sorted(summary.items()):
        lines.append("| " + model + " | " + " | ".join(str(agg[c]) for c in cols) + " |")
    return "\n".join(lines)


def write_report(results: list[ScoredOutput], out_dir: str | Path) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = aggregate(results)
    (out_dir / "leaderboard.json").write_text(json.dumps(summary, indent=2))
    (out_dir / "leaderboard.md").write_text("# Leaderboard\n\n" + to_markdown(summary) + "\n")
    (out_dir / "raw_results.json").write_text(json.dumps([r.to_row() for r in results], indent=2))
    return summary
