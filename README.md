# llm-eval-bench

A small, reproducible **LLM & agent evaluation harness**: feed it a dataset, run one or more models, and get a multi-metric leaderboard with latency and cost tracked per model — plus an **agentic-evaluation track** that scores a tool-using agent on task accuracy and step efficiency.

Runs **offline out of the box** (no API keys) via deterministic mock providers, so you can see every metric working immediately, then wire up real models with a single flag.

Built to explore a question that matters in practice: **which evaluation metrics actually tell you a model is good — and which ones can be fooled?**

---

## Quickstart (offline, zero dependencies)

```bash
python -m llm_eval_bench.cli \
  --data data/sample_eval.jsonl \
  --models mock-good,mock-weak \
  --metrics exact_match,f1,rouge_l,similarity,judge
```

Writes `results/leaderboard.md`, `results/leaderboard.json`, and `results/raw_results.json`.

## Running real models

```bash
pip install anthropic          # and/or: pip install openai
export ANTHROPIC_API_KEY=...    # or OPENAI_API_KEY
python -m llm_eval_bench.cli --models claude,mock-weak --metrics exact_match,f1,similarity,judge
```

---

## Results & the core finding

Run over a 30-question domain set (distributed systems, streaming, and LLM concepts), comparing a real model (`claude-sonnet-4-6`) against a deliberately weak baseline (`mock-weak`, which returns the first half of each reference verbatim):

| model | exact_match | f1 | similarity | judge (1–5) | avg_latency_ms | cost_usd | n |
|---|---|---|---|---|---|---|---|
| claude-sonnet-4-6 | 0.00 | 0.41 | 0.28 | **4.97** | 2071 | 0.020 | 30 |
| mock-weak | 0.00 | **0.65** | **0.51** | 3.33 | 0.01 | 0.000 | 30 |

**The interesting part:** on the lexical metrics (F1, similarity), the *weak* baseline **scores higher** than the real model. That isn't noise — it's the whole point. `mock-weak` echoes chunks of the reference text verbatim, so token-overlap metrics reward it, even though its answers are truncated and worse. The **LLM-as-judge**, which scores meaning rather than word overlap, correctly ranks the real model far higher (4.97 vs 3.33).

**Takeaway:** lexical-overlap metrics (F1, ROUGE, exact-match) can be gamed by copying reference text and penalize correct-but-differently-worded answers. For open-ended generation, semantic and judge-based metrics are the ones that track real quality. A good harness reports both — and knowing which to trust for a given task *is* the eval-design problem.

> Note on exact_match = 0.00 for both: the reference answers are single sentences and neither model reproduces them token-for-token, so strict exact-match is uninformative here — a concrete example of choosing the wrong metric for the task.

---

## Agentic evaluation

Beyond static Q&A, the harness evaluates a **tool-using agent** on multi-step tasks. The agent runs a ReAct-style loop with a calculator tool (`CALC[...]` / `FINAL[...]`), and is scored on final-answer accuracy and how many steps it took:

```bash
python -m llm_eval_bench.agentic data/agent_tasks.jsonl
```

Result on the sample tasks:

```json
{ "model": "claude", "accuracy": 0.8, "avg_steps": 2.0, "n": 5 }
```

The agent solves the tasks in an efficient 2 steps on average (one tool call, then the answer). The one miss is a *formatting* mismatch — a correct numeric answer rejected by strict string equality — which mirrors the exact-match brittleness seen above and is a deliberate illustration of how scoring strictness, not model capability, can drive an eval result. The tool sandbox restricts evaluation to a safe namespace (no builtins) so tool calls can't execute arbitrary code.

---

## Metrics

| metric | measures | notes |
|---|---|---|
| `exact_match` | normalized string equality | strict; brittle for open-ended text |
| `f1` | token overlap (SQuAD-style) | rewards word overlap; gameable by copying |
| `rouge_l` | longest-common-subsequence F-measure | pure-Python, no deps |
| `similarity` | embedding cosine similarity | MiniLM if `sentence-transformers` installed; lexical fallback otherwise |
| `judge` | LLM-as-judge, 1–5 rubric | heuristic offline; real provider (e.g. Claude) when wired up |

## Bring your own dataset

Any `.jsonl` with one `{"id", "prompt", "reference"}` object per line (see `data/sample_eval.jsonl`). The included set is hand-designed around distributed-systems and LLM topics.

## Layout

```
src/llm_eval_bench/
  datasets.py     # JSONL/CSV ingestion
  providers/      # mock (offline) + anthropic / openai / local-hf
  metrics/        # exact_match, f1, rouge_l, similarity, judge (real LLM-as-judge)
  runner.py       # run models over a dataset, score outputs
  report.py       # aggregate -> leaderboard (markdown + json)
  agentic.py      # tool-using-agent evaluation track
  cli.py          # entrypoint
tests/            # metric unit tests
```

## Design notes

- **Offline-first:** deterministic mock providers make the whole pipeline runnable and testable with no keys or network, so CI and contributors aren't blocked on API access.
- **Cost & latency are first-class:** every run reports per-model latency and USD cost, because production model selection is a quality/latency/cost tradeoff, not quality alone.
- **Pluggable:** providers and metrics are small registries; adding a model or a metric is a few lines.

## Roadmap

- [ ] Multi-tool agent tasks and tool-selection scoring
- [ ] Async / batched execution for larger datasets
- [ ] Real embedding similarity by default (optional torch extra)
- [ ] Multimodal (image + text) evaluation track
- [ ] Lightweight web dashboard over `leaderboard.json`

---

*Built as a hands-on exploration of LLM and agent evaluation design.*