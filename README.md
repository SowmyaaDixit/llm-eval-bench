# llm-eval-bench

A small, reproducible **LLM & agent evaluation harness**: feed it a dataset, run one or
more models, and get a multi-metric leaderboard with latency and cost in the loop —
plus an **agentic-evaluation track** that scores a tool-using agent on task accuracy
and step efficiency.

Runs **offline out of the box** (no API keys) via mock providers, so you can see the
metrics working immediately, then wire up real models.

## Quickstart

```bash
# zero dependencies — runs on the Python stdlib
python -m llm_eval_bench.cli \
  --data data/sample_eval.jsonl \
  --models mock-good,mock-weak \
  --metrics exact_match,f1,rouge_l,similarity,judge
```

Writes `results/leaderboard.md`, `results/leaderboard.json`, `results/raw_results.json`.

## Using real models

```bash
pip install anthropic openai
export ANTHROPIC_API_KEY=...        # and/or OPENAI_API_KEY
python -m llm_eval_bench.cli --models claude,gpt --metrics f1,similarity,judge
```

Real semantic similarity: `pip install sentence-transformers` (auto-detected; MiniLM).

## Metrics
- **exact_match** — normalized string match
- **f1** — token overlap (SQuAD-style)
- **rouge_l** — LCS F-measure (pure Python)
- **similarity** — embedding cosine similarity (MiniLM; lexical fallback if not installed)
- **judge** — LLM-as-judge 1–5 rubric (heuristic offline; real provider optional)

## Agentic evaluation

Evaluate a tool-using agent (ReAct-style loop with a calculator tool) on multi-step
tasks, scored on final-answer accuracy and steps taken:

```bash
python -m llm_eval_bench.agentic data/agent_tasks.jsonl   # needs an API key
```

## Bring your own dataset
Any `.jsonl` with `{"id","prompt","reference"}` per line (see `data/sample_eval.jsonl`).

## Layout
```
src/llm_eval_bench/
  datasets.py     # JSONL/CSV ingestion
  providers/      # mock (offline) + anthropic/openai/local-hf
  metrics/        # exact_match, f1, rouge_l, similarity, judge
  runner.py       # run models over dataset, score outputs
  report.py       # aggregate -> leaderboard (md + json)
  agentic.py      # tool-using-agent evaluation track
  cli.py          # entrypoint
```

## Roadmap
- [ ] More agent tools + multi-tool tasks
- [ ] Async/batched execution
- [ ] Multimodal (image+text) eval track
- [ ] Web dashboard over leaderboard.json
