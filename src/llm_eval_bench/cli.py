"""CLI entrypoint. Runs offline by default with mock providers.

Example:
    python -m llm_eval_bench.cli --data data/sample_eval.jsonl \
        --models mock-good,mock-weak --metrics exact_match,f1,rouge_l,similarity,judge
"""
from __future__ import annotations
import argparse
from .datasets import load_dataset
from .runner import run_eval
from .report import write_report, to_markdown


def main() -> None:
    ap = argparse.ArgumentParser(description="LLM evaluation harness")
    ap.add_argument("--data", default="data/sample_eval.jsonl")
    ap.add_argument("--models", default="mock-good,mock-weak")
    ap.add_argument("--metrics", default="exact_match,f1,rouge_l,similarity,judge")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    records = load_dataset(args.data)
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    metrics = [m.strip() for m in args.metrics.split(",") if m.strip()]
    print(f"Loaded {len(records)} records | models={models} | metrics={metrics}")
    results = run_eval(records, models, metrics)
    summary = write_report(results, args.out)
    print("\n" + to_markdown(summary))
    print(f"\nWrote leaderboard + raw results to ./{args.out}/")


if __name__ == "__main__":
    main()
